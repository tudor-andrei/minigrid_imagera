import jax
import jax.numpy as jnp
from flax import nnx


class Actor(nnx.Module):
    """Categorical actor mapping RSSM latent [h; z] to action logits."""

    def __init__(
        self, state_size: int, action_size: int, hidden_size: int, *, rngs: nnx.Rngs
    ):
        self.linear1 = nnx.Linear(state_size, hidden_size, rngs=rngs)
        self.linear2 = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.logits = nnx.Linear(hidden_size, action_size, rngs=rngs)

    def __call__(self, state: jax.Array) -> jax.Array:
        x = nnx.relu(self.linear1(state))
        x = nnx.relu(self.linear2(x))
        return self.logits(x)

    def log_prob_and_entropy(
        self, state: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        logits = self(state)
        probs = jax.nn.softmax(logits, axis=-1)
        log_probs = jnp.log(probs + 1e-8)
        entropy = -jnp.sum(probs * log_probs, axis=-1)
        return probs, log_probs, entropy

    def sample(
        self, state: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        logits = self(state)
        probs, log_probs, entropy = self.log_prob_and_entropy(state)
        action = jax.random.categorical(key, logits, axis=-1)
        log_prob = log_probs[jnp.arange(probs.shape[0]), action]
        return action, log_prob, entropy


class Critic(nnx.Module):
    """Discrete Q-network mapping RSSM latent [h; z] to Q(s, a) for all actions."""

    def __init__(
        self, state_size: int, action_size: int, hidden_size: int, *, rngs: nnx.Rngs
    ):
        self.linear1 = nnx.Linear(state_size, hidden_size, rngs=rngs)
        self.linear2 = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.q_values = nnx.Linear(hidden_size, action_size, rngs=rngs)

    def __call__(self, state: jax.Array) -> jax.Array:
        x = nnx.relu(self.linear1(state))
        x = nnx.relu(self.linear2(x))
        return self.q_values(x)


class Temperature(nnx.Module):
    """Learnable scalar log-temperature for automatic entropy tuning."""

    def __init__(self):
        self.log_temp = nnx.Param(jnp.array(0.0))
