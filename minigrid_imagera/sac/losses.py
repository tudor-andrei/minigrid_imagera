import jax
import jax.numpy as jnp
from flax import nnx

from minigrid_imagera.sac.nets import Actor, Critic, Temperature


def critic_loss(
    critic: Critic,
    target_1: Critic,
    target_2: Critic,
    actor: Actor,
    states: jax.Array,  # (B, state_size)
    actions: jax.Array,  # (B,) int32
    rewards: jax.Array,  # (B,)
    next_states: jax.Array,  # (B, state_size)
    continues: jax.Array,  # (B,)  0.0 = terminal
    temp: float,
    gamma: float,
) -> jax.Array:
    """
    Clipped double-Q Bellman regression (Haarnoja et al. 2018).
    Target: r + γ * cont * (min_Q'(s', π) - α * H[π(·|s')])
    V(s') is implicit: Σ_a π(a|s')[Q(s',a) - α log π(a|s')] — no value network needed.
    """
    B = states.shape[0]

    probs_next, log_probs_next, _ = actor.log_prob_and_entropy(next_states)
    q1_next = target_1(next_states)
    q2_next = target_2(next_states)
    min_q_next = jnp.minimum(q1_next, q2_next)

    # Implicit soft value: V(s') = Σ_a π(a|s') [Q(s',a) - α log π(a|s')]
    v_next = jnp.sum(probs_next * (min_q_next - temp * log_probs_next), axis=-1)
    q_target = rewards + gamma * continues * v_next
    q_target = jax.lax.stop_gradient(q_target)

    q_pred = critic(states)
    q_pred = q_pred[jnp.arange(B), actions]

    return 0.5 * jnp.mean((q_pred - q_target) ** 2)


def actor_loss(
    actor: Actor,
    critic_1: Critic,
    critic_2: Critic,
    states: jax.Array,
    temp: float,
) -> tuple[jax.Array, jax.Array]:
    """
    Discrete SAC actor objective: minimise α * log π - Q.
    Expectation taken over the full action distribution (no sampling needed).
    Returns (loss, entropy) — entropy forwarded to temperature update.
    """
    probs, log_probs, entropy = actor.log_prob_and_entropy(states)
    q1 = jax.lax.stop_gradient(critic_1(states))
    q2 = jax.lax.stop_gradient(critic_2(states))
    min_q = jnp.minimum(q1, q2)

    loss = jnp.mean(jnp.sum(probs * (temp * log_probs - min_q), axis=-1))
    return loss, entropy


def temperature_loss(
    log_temp: jax.Array,
    entropy: jax.Array,  # (B,)
    target_entropy: float,
) -> jax.Array:
    """
    Automatic entropy tuning (Haarnoja et al. 2019).
    Drives policy entropy toward target_entropy = log(action_size) * 0.98.
    """
    # FIX: removed leading minus and exponentiate log_temp — was maximizing divergence
    # from target_entropy instead of minimizing it, causing lambda to invert-collapse,
    # and differentiating log_temp linearly, drifting from the literal formula.
    return jnp.mean(jnp.exp(log_temp) * jax.lax.stop_gradient(entropy - target_entropy))


# -----------------------------------------------------------
# JIT-compiled train steps
# -----------------------------------------------------------


@nnx.jit
def train_critic(
    critic: Critic,
    optimizer: nnx.Optimizer,
    target_1: Critic,
    target_2: Critic,
    actor: Actor,
    batch: dict,
    temp: float,
    gamma: float,
) -> jax.Array:
    def loss_fn(c):
        return critic_loss(
            c,
            target_1,
            target_2,
            actor,
            batch["states"],
            batch["actions"],
            batch["rewards"],
            batch["next_states"],
            batch["continues"],
            temp,
            gamma,
        )

    loss, grads = nnx.value_and_grad(loss_fn)(critic)
    optimizer.update(critic, grads)
    return loss


@nnx.jit
def train_actor(
    actor: Actor,
    optimizer: nnx.Optimizer,
    critic_1: Critic,
    critic_2: Critic,
    states: jax.Array,
    temp: float,
) -> tuple[jax.Array, jax.Array]:
    def loss_fn(a):
        return actor_loss(a, critic_1, critic_2, states, temp)

    (loss, entropy), grads = nnx.value_and_grad(loss_fn, has_aux=True)(actor)
    optimizer.update(actor, grads)
    return loss, entropy


@nnx.jit
def train_temperature(
    temperature: Temperature,
    optimizer: nnx.Optimizer,
    entropy: jax.Array,
    target_entropy: float,
) -> jax.Array:
    def loss_fn(t):
        return temperature_loss(t.log_temp.value, entropy, target_entropy)

    loss, grads = nnx.value_and_grad(loss_fn)(temperature)
    optimizer.update(temperature, grads)
    return loss
