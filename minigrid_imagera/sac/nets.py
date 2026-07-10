import jax
import jax.numpy as jnp
from flax import nnx


class Actor(nnx.Module):
    """
    Categorical actor for discrete action spaces.
    Maps latent state [h, z] → action logits → softmax policy.
    Entropy is computed analytically: H = -sum(pi * log pi).
    No reparameterisation trick needed — policy gradient via log-prob.
    """

    def __init__(
        self, state_size: int, action_size: int, hidden_size: int, *, rngs: nnx.Rngs
    ):
        self.linear1 = nnx.Linear(state_size, hidden_size, rngs=rngs)
        self.linear2 = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.logits = nnx.Linear(hidden_size, action_size, rngs=rngs)

    def __call__(self, state: jax.Array) -> jax.Array:
        """Returns raw logits: (B, action_size)."""
        x = nnx.relu(self.linear1(state))
        x = nnx.relu(self.linear2(x))
        return self.logits(x)

    def sample(self, state: jax.Array, key: jax.Array):
        """
        Sample action and compute log-probability + entropy.

        Returns:
            action   : (B,)   int32 sampled action index
            log_prob : (B,)   log π(a|s) of the sampled action
            entropy  : (B,)   H[π(·|s)] — used for temperature update
        """
        logits = self(state)
        probs = jax.nn.softmax(logits, axis=-1)
        action = jax.random.categorical(key, logits, axis=-1)
        log_prob = jnp.log(probs[jnp.arange(probs.shape[0]), action] + 1e-8)
        entropy = -jnp.sum(probs * jnp.log(probs + 1e-8), axis=-1)
        return action, log_prob, entropy

    def log_prob_and_entropy(self, state: jax.Array):
        """
        Full distribution quantities without sampling — gradients flow through probs.

        Returns:
            probs    : (B, A)
            log_prob : (B, A)   log π(a|s) for every action
            entropy  : (B,)     H[π(·|s)]
        """
        logits = self(state)
        probs = jax.nn.softmax(logits, axis=-1)
        log_prob = jnp.log(probs + 1e-8)
        entropy = -jnp.sum(probs * log_prob, axis=-1)
        return probs, log_prob, entropy


class Critic(nnx.Module):
    """
    State-action value function Q(s, a) for discrete actions.
    Outputs Q-values for all actions simultaneously: (B, action_size).
    Avoids a forward pass per action — standard discrete-SAC efficiency trick.
    """

    def __init__(
        self, state_size: int, action_size: int, hidden_size: int, *, rngs: nnx.Rngs
    ):
        self.linear1 = nnx.Linear(state_size, hidden_size, rngs=rngs)
        self.linear2 = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.q_values = nnx.Linear(hidden_size, action_size, rngs=rngs)

    def __call__(self, state: jax.Array) -> jax.Array:
        """Returns Q(s, ·): (B, action_size)."""
        x = nnx.relu(self.linear1(state))
        x = nnx.relu(self.linear2(x))
        return self.q_values(x)


class Temperature(nnx.Module):
    """Scalar log-temperature — wrapped as nnx.Module so the optimizer can track it."""

    def __init__(self):
        self.log_temp = nnx.Param(jnp.array(0.0))
