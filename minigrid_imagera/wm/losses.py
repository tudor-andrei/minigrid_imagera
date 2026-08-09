import jax
import jax.numpy as jnp
import optax
from flax import nnx

from minigrid_imagera.wm.nets import WorldModel, RSSMState

# DreamerV3: free nats floors the KL — gradient is zero when KL < FREE_NATS.
# 1.0 is too aggressive and causes posterior collapse; 0.1 allows free training.
FREE_NATS = 1.0  # DreamerV3 default — 1.0 nat floor on categorical KL,
# was 0.1 allows KL to train freely below 1 nat


def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    return jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1.0)


def categorical_kl(
    post_logits: jax.Array, prior_logits: jax.Array, latent_dim: int, categ_num: int
) -> jax.Array:
    """
    KL( q || p ) between two categorical distributions with 1% uniform mixing.
    Mixing matches straight_through_categorical and prevents degenerate KL values.

    Returns: (B,) — summed KL across all latent_dim variables.
    """
    B = post_logits.shape[0]
    q = jax.nn.softmax(post_logits.reshape((B, latent_dim, categ_num)), axis=-1)
    p = jax.nn.softmax(prior_logits.reshape((B, latent_dim, categ_num)), axis=-1)
    q = 0.99 * q + 0.01 / categ_num
    p = 0.99 * p + 0.01 / categ_num
    kl = jnp.sum(q * (jnp.log(q + 1e-8) - jnp.log(p + 1e-8)), axis=-1)
    return jnp.sum(kl, axis=-1)


def kl_loss(
    post_logits: jax.Array,
    prior_logits: jax.Array,
    latent_dim: int,
    categ_num: int,
    stop_post: bool,
) -> jax.Array:
    if stop_post:
        # Dynamics loss: stop-grad on posterior → trains prior to chase posterior
        post_logits = jax.lax.stop_gradient(post_logits)
    else:
        # Representation loss: stop-grad on prior → trains posterior toward prior
        prior_logits = jax.lax.stop_gradient(prior_logits)
    kl = categorical_kl(post_logits, prior_logits, latent_dim, categ_num)
    return jnp.maximum(kl, FREE_NATS)


def world_model_loss(model: WorldModel, batch: dict):
    """
    Single-pass rollout computing all losses simultaneously.
    Encoder runs once per step. Returns (total, log_dict).
    """
    images = batch["images"].astype(jnp.float32) / 255.0
    actions = batch["actions"]
    rewards = batch["rewards"]
    continues = batch["continues"]

    T = images.shape[0]
    state = model.rssm.init_state(batch_size=1)

    latent_dim = model.latent_dim
    categ_num = model.categ_num

    recon_losses = []
    reward_losses = []
    cont_losses = []
    dyn_losses = []
    repr_losses = []

    for t in range(T):
        img_t = images[t][None, ...]
        action_t = actions[t][None, :]
        embed = model.encode(img_t)

        # --- GRU transition: (h_{t-1}, z_{t-1}, a_t) → h_t ---
        _, h = model.rssm.gru(
            state.deter, jnp.concatenate([state.stoch, action_t], axis=-1)
        )

        # --- posterior q(z_t | h_t, e_t) ---
        z, post_logits = model.posterior(h, embed)

        # --- prior p(z_t | h_t) ---
        _, prior_logits = model.prior(h)

        # --- state for this timestep ---
        state = RSSMState(deter=h, stoch=z)

        # --- predictions from unmasked state ---
        x_hat = model.decode(state)
        r_hat = model.predict_reward(state).squeeze(-1)
        logits = model.predict_continue(state).squeeze(-1)

        # Reconstruction: plain MSE on normalised pixels.
        # symlog is NOT used here — targets are bounded [0,1] so scale
        # compression is unnecessary and penalises bright pixels (agent, goal).
        recon_losses.append(jnp.mean((x_hat - img_t) ** 2))

        # Reward: symlog MSE — rewards can span orders of magnitude across envs.
        reward_losses.append(jnp.mean((symlog(r_hat) - symlog(rewards[t])) ** 2))

        # Continue: binary cross-entropy on raw logits (numerically stable).
        cont_losses.append(
            jnp.mean(optax.sigmoid_binary_cross_entropy(logits, continues[t]))
        )

        # Dynamics loss: KL( stop(q) || p ) — trains prior only.
        dyn_losses.append(
            jnp.mean(
                kl_loss(
                    post_logits, prior_logits, latent_dim, categ_num, stop_post=True
                )
            )
        )

        # Representation loss: KL( q || stop(p) ) — trains posterior only.
        repr_losses.append(
            jnp.mean(
                kl_loss(
                    post_logits, prior_logits, latent_dim, categ_num, stop_post=False
                )
            )
        )

        # --- episode boundary reset AFTER all predictions ---
        # Zeroes carried state on terminal steps so next step starts fresh.
        state = RSSMState(
            deter=state.deter * continues[t],
            stoch=state.stoch * continues[t],
        )

    recon_loss = jnp.mean(jnp.stack(recon_losses))
    reward_loss = jnp.mean(jnp.stack(reward_losses))
    cont_loss = jnp.mean(jnp.stack(cont_losses))
    dyn_loss = jnp.mean(jnp.stack(dyn_losses))
    repr_loss = jnp.mean(jnp.stack(repr_losses))

    # DreamerV3 loss weights: prediction=1, dynamics=0.5, representation=0.1
    total = recon_loss + reward_loss + cont_loss + 0.5 * dyn_loss + 0.1 * repr_loss

    log = {
        "total": total,
        "reconstruction": recon_loss,
        "reward": reward_loss,
        "continue": cont_loss,
        "dynamics": dyn_loss,
        "representation": repr_loss,
    }
    return total, log


@nnx.jit
def train_step(model: WorldModel, optimizer: nnx.Optimizer, batch: dict):
    (loss, log), grads = nnx.value_and_grad(
        world_model_loss,
        has_aux=True,
    )(model, batch)
    optimizer.update(model, grads)
    return loss, log
