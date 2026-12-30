import jax
import jax.numpy as jnp
import optax
from flax import nnx

from minigrid_imagera.wm.nets import WorldModel, RSSMState

FREE_NATS = 1.0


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
    """
    batch_size = post_logits.shape[0]
    q = jax.nn.softmax(
        post_logits.reshape((batch_size, latent_dim, categ_num)), axis=-1
    )
    p = jax.nn.softmax(
        prior_logits.reshape((batch_size, latent_dim, categ_num)), axis=-1
    )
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


def world_model_loss(model: WorldModel, batch: dict, rngs: nnx.Rngs):
    """
    Single-pass rollout computing all losses simultaneously.
    Encoder runs once per step. Returns (total, log_dict).
    """
    images = batch["images"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    continues = batch["continues"]

    batch_size, batch_len = images.shape[0], images.shape[1]
    state = model.rssm.init_state(batch_size=batch_size)

    latent_dim = model.latent_dim
    categ_num = model.categ_num

    recon_losses = []
    reward_losses = []
    cont_losses = []
    dyn_losses = []
    repr_losses = []

    for batch_step in range(batch_len):
        image = images[:, batch_step]
        action = actions[:, batch_step]
        reward = rewards[:, batch_step]

        e = model.encode(image)

        h, _ = model.rssm.gru(
            state.deter, jnp.concatenate([state.stoch, action], axis=-1)
        )

        z, post_logits = model.posterior(h, e, rngs)
        _, prior_logits = model.prior(h, rngs)

        state = RSSMState(deter=h, stoch=z)

        x_hat = model.decode(state)
        r_hat = model.predict_reward(state).squeeze(-1)
        c_hat = model.predict_continue(state).squeeze(-1)

        recon_losses.append(
            jnp.mean(jnp.sum((x_hat - image / 255.0) ** 2, axis=(-3, -2, -1)))
        )
        reward_losses.append(jnp.mean((symlog(r_hat) - symlog(reward)) ** 2))
        cont_losses.append(
            jnp.mean(
                optax.sigmoid_binary_cross_entropy(c_hat, continues[:, batch_step])
            )
        )
        dyn_losses.append(
            jnp.mean(
                kl_loss(
                    post_logits, prior_logits, latent_dim, categ_num, stop_post=True
                )
            )
        )
        repr_losses.append(
            jnp.mean(
                kl_loss(
                    post_logits, prior_logits, latent_dim, categ_num, stop_post=False
                )
            )
        )

        state = RSSMState(
            deter=state.deter * continues[:, batch_step][:, None],
            stoch=state.stoch * continues[:, batch_step][:, None],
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
def train_step(
    model: WorldModel, optimizer: nnx.Optimizer, batch: dict, rngs: nnx.Rngs
):
    (loss, log), grads = nnx.value_and_grad(
        lambda m, b, r: world_model_loss(m, b, r), has_aux=True
    )(model, batch, rngs)
    optimizer.update(model, grads)
    return loss, log
