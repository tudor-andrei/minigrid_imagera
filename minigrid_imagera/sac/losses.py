import jax
import jax.numpy as jnp
from flax import nnx

from sac.nets import Actor, Critic, Temperature


def critic_loss(
    critic: Critic,
    target_1: Critic,
    target_2: Critic,
    actor: Actor,
    states: jax.Array,
    actions: jax.Array,
    rewards: jax.Array,
    next_states: jax.Array,
    continues: jax.Array,
    temp: float,
    gamma: float,
) -> jax.Array:
    """Clipped double-Q Bellman regression with implicit soft state value."""
    batch_size = states.shape[0]

    probs_next, log_probs_next, _ = actor.log_prob_and_entropy(next_states)
    min_q_next = jnp.minimum(target_1(next_states), target_2(next_states))

    v_next = jnp.sum(probs_next * (min_q_next - temp * log_probs_next), axis=-1)
    q_target = jax.lax.stop_gradient(rewards + gamma * continues * v_next)

    q_pred = critic(states)[jnp.arange(batch_size), actions]
    return 0.5 * jnp.mean((q_pred - q_target) ** 2)


def actor_loss(
    actor: Actor,
    critic_1: Critic,
    critic_2: Critic,
    states: jax.Array,
    temp: float,
) -> tuple[jax.Array, jax.Array]:
    """Discrete SAC policy objective over the full action distribution."""
    probs, log_probs, entropy = actor.log_prob_and_entropy(states)
    min_q = jax.lax.stop_gradient(jnp.minimum(critic_1(states), critic_2(states)))
    loss = jnp.mean(jnp.sum(probs * (temp * log_probs - min_q), axis=-1))
    return loss, entropy


def temperature_loss(
    log_temp: jax.Array,
    entropy: jax.Array,
    target_entropy: float,
) -> jax.Array:
    """Automatic entropy temperature tuning objective."""
    return jnp.mean(jnp.exp(log_temp) * jax.lax.stop_gradient(entropy - target_entropy))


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
    loss, grads = nnx.value_and_grad(
        lambda c: critic_loss(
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
    )(critic)
    optimizer.update(grads)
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
    (loss, entropy), grads = nnx.value_and_grad(
        lambda a: actor_loss(a, critic_1, critic_2, states, temp), has_aux=True
    )(actor)
    optimizer.update(grads)
    return loss, entropy


@nnx.jit
def train_temperature(
    temperature: Temperature,
    optimizer: nnx.Optimizer,
    entropy: jax.Array,
    target_entropy: float,
) -> jax.Array:
    loss, grads = nnx.value_and_grad(
        lambda t: temperature_loss(t.log_temp.value, entropy, target_entropy)
    )(temperature)
    optimizer.update(grads)
    return loss
