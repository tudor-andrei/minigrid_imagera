import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from sac.losses import train_actor, train_critic, train_temperature
from sac.nets import Actor, Critic, Temperature


class ReplayBuffer:
    """Fixed-size circular replay buffer storing RSSM latent transitions [h; z]."""

    def __init__(self, capacity: int, state_size: int):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.continues = np.zeros((capacity,), dtype=np.float32)

    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        cont: float,
    ):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.continues[self.ptr] = cont
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, key: jax.Array) -> dict:
        indices = np.asarray(jax.random.randint(key, (batch_size,), 0, self.size))
        return {
            "states": jnp.array(self.states[indices]),
            "actions": jnp.array(self.actions[indices]),
            "rewards": jnp.array(self.rewards[indices]),
            "next_states": jnp.array(self.next_states[indices]),
            "continues": jnp.array(self.continues[indices]),
        }

    @property
    def ready(self) -> bool:
        return self.size >= 256


class SACAgent:
    """Discrete Soft Actor-Critic trained on world-model imagination rollouts."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_size: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        buffer_capacity: int = 200_000,
        *,
        rngs: nnx.Rngs,
    ):
        self.action_size = action_size
        self.gamma = gamma
        self.tau = tau

        self.actor = Actor(state_size, action_size, hidden_size, rngs=rngs)
        self.critic_1 = Critic(state_size, action_size, hidden_size, rngs=rngs)
        self.critic_2 = Critic(state_size, action_size, hidden_size, rngs=rngs)
        self.target_1 = Critic(state_size, action_size, hidden_size, rngs=rngs)
        self.target_2 = Critic(state_size, action_size, hidden_size, rngs=rngs)
        self._hard_update()

        self.target_entropy = 0.5 * np.log(action_size)
        self.temperature = Temperature()
        self.temp = float(jnp.exp(self.temperature.log_temp.value))

        opt_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
        self.actor_opt = nnx.Optimizer(self.actor, opt_tx, wrt=nnx.Param)
        self.critic_1_opt = nnx.Optimizer(self.critic_1, opt_tx, wrt=nnx.Param)
        self.critic_2_opt = nnx.Optimizer(self.critic_2, opt_tx, wrt=nnx.Param)
        self.temp_opt = nnx.Optimizer(self.temperature, opt_tx, wrt=nnx.Param)

        self.buffer = ReplayBuffer(buffer_capacity, state_size)

    def choose_action(self, state: jax.Array) -> int:
        logits = self.actor(state[None, ...])
        return int(jnp.argmax(logits[0]))

    def sample_action(self, state: jax.Array, key: jax.Array) -> int:
        action, _, _ = self.actor.sample(state[None, ...], key)
        return int(action[0])

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        cont: float,
    ):
        self.buffer.store(state, action, reward, next_state, cont)

    def _hard_update(self):
        nnx.update(self.target_1, nnx.state(self.critic_1))
        nnx.update(self.target_2, nnx.state(self.critic_2))

    def _soft_update(self):
        for online, target in [
            (self.critic_1, self.target_1),
            (self.critic_2, self.target_2),
        ]:
            blended = jax.tree.map(
                lambda tp, op: self.tau * op + (1.0 - self.tau) * tp,
                nnx.state(target),
                nnx.state(online),
            )
            nnx.update(target, blended)

    def learn(self, batch_size: int, rngs: nnx.Rngs) -> dict | None:
        if not self.buffer.ready:
            return None

        batch = self.buffer.sample(batch_size, rngs())

        critic_1_loss = train_critic(
            self.critic_1,
            self.critic_1_opt,
            self.target_1,
            self.target_2,
            self.actor,
            batch,
            self.temp,
            self.gamma,
        )
        critic_2_loss = train_critic(
            self.critic_2,
            self.critic_2_opt,
            self.target_1,
            self.target_2,
            self.actor,
            batch,
            self.temp,
            self.gamma,
        )

        actor_loss, entropy = train_actor(
            self.actor,
            self.actor_opt,
            self.critic_1,
            self.critic_2,
            batch["states"],
            self.temp,
        )

        temp_loss = train_temperature(
            self.temperature,
            self.temp_opt,
            entropy,
            self.target_entropy,
        )
        self.temp = float(
            jnp.clip(jnp.exp(self.temperature.log_temp.value), 0.01, 10.0)
        )

        self._soft_update()

        return {
            "critic_1": float(critic_1_loss),
            "critic_2": float(critic_2_loss),
            "actor": float(actor_loss),
            "temperature": float(temp_loss),
            "temp": self.temp,
            "entropy": float(jnp.mean(entropy)),
        }
