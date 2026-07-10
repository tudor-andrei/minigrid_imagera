from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx


class RSSMState(NamedTuple):
    deter: jax.Array
    stoch: jax.Array


class GRUCell(nnx.Module):
    def __init__(self, input_size: int, hidden_size: int, *, rngs: nnx.Rngs):
        self.hidden_size = hidden_size
        self.w_z = nnx.Linear(input_size + hidden_size, hidden_size, rngs=rngs)
        self.w_r = nnx.Linear(input_size + hidden_size, hidden_size, rngs=rngs)
        self.w_h = nnx.Linear(input_size + hidden_size, hidden_size, rngs=rngs)

    def __call__(self, h: jax.Array, x: jax.Array):
        hx = jnp.concatenate([h, x], axis=-1)
        z = jax.nn.sigmoid(self.w_z(hx))
        r = jax.nn.sigmoid(self.w_r(hx))
        rh = r * h
        rhx = jnp.concatenate([rh, x], axis=-1)
        h_tilde = jnp.tanh(self.w_h(rhx))
        new_h = (1.0 - z) * h + z * h_tilde
        return new_h, new_h


class S4Cell(nnx.Module):
    """Structured state space sequence (S4) cell as a replacement for GRU cell
    without HiPPO/DPLR parameterization and convolution kernel construction."""

    def __init__(self, input_size: int, hidden_size: int, *, rngs: nnx.Rngs):
        self.hidden_size = hidden_size

        self.A_log = nnx.Param(jnp.zeros((hidden_size,)))

        self.B = nnx.Param(jax.random.normal(rngs.params(), (hidden_size,)) * 0.1)

        self.C = nnx.Param(jax.random.normal(rngs.params(), (hidden_size,)) * 0.1)

        self.D = nnx.Param(jnp.ones((hidden_size,)))

        self.delta_bias = nnx.Param(
            jnp.log(-jnp.expm1(-0.1 * jnp.ones((hidden_size,))))
        )

        self.delta_proj = nnx.Linear(input_size, hidden_size, use_bias=False, rngs=rngs)
        self.input_proj = nnx.Linear(input_size, hidden_size, rngs=rngs)
        self.output_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)

    def __call__(self, h: jax.Array, x: jax.Array):
        u = self.input_proj(x)

        delta = jnp.clip(
            jax.nn.softplus(self.delta_proj(x) + self.delta_bias.value),
            1e-3,
            1e-1,
        )

        A = -jnp.exp(jnp.clip(self.A_log.value, -8.0, 4.0))

        dA = delta * A
        A_bar = jnp.exp(dA)

        # Exact diagonal zero-order hold discretization.
        B_bar = jnp.where(
            jnp.abs(dA) > 1e-6,
            (jnp.expm1(dA) / A) * self.B.value,
            delta * self.B.value,
        )

        new_h = A_bar * h + B_bar * u
        y = self.C.value * new_h + self.D.value * u
        out = self.output_proj(y)

        return out, new_h


class MambaCell(nnx.Module):
    """Conceptual Mamba cell without the parallel selective scan algorithm
    and the local convolution."""

    def __init__(self, input_size: int, hidden_size: int, *, rngs: nnx.Rngs):
        self.hidden_size = hidden_size

        self.A_log = nnx.Param(
            jax.random.uniform(
                rngs.params(),
                (hidden_size,),
                minval=jnp.log(1.0),
                maxval=jnp.log(16.0),
            )
        )

        self.D = nnx.Param(jnp.ones((hidden_size,)))

        self.delta_bias = nnx.Param(
            jnp.log(-jnp.expm1(-0.1 * jnp.ones((hidden_size,))))
        )

        self.input_proj = nnx.Linear(input_size, hidden_size, rngs=rngs)
        self.gate_proj = nnx.Linear(input_size, hidden_size, rngs=rngs)
        self.delta_proj = nnx.Linear(input_size, hidden_size, use_bias=False, rngs=rngs)
        self.B_proj = nnx.Linear(input_size, hidden_size, use_bias=False, rngs=rngs)
        self.C_proj = nnx.Linear(input_size, hidden_size, use_bias=False, rngs=rngs)
        self.output_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)

    def __call__(self, h: jax.Array, x: jax.Array):
        u = self.input_proj(x)
        gate = jax.nn.silu(self.gate_proj(x))

        delta = jnp.clip(
            jax.nn.softplus(self.delta_proj(x) + self.delta_bias.value),
            1e-3,
            1e-1,
        )

        B = self.B_proj(x)
        C = self.C_proj(x)

        A = -jnp.exp(jnp.clip(self.A_log.value, -8.0, 4.0))

        dA = delta * A
        A_bar = jnp.exp(dA)

        # Conceptual Euler discretization.
        # The full Mamba implementation uses a more accurate ZOH formulation.
        # B_bar = delta * B
        # FIX: exact diagonal zero-order hold discretization.
        B_bar = jnp.where(
            jnp.abs(dA) > 1e-6,
            (jnp.expm1(dA) / A) * B,
            delta * B,
        )

        new_h = A_bar * h + B_bar * u
        y = C * new_h + self.D.value * u
        out = self.output_proj(gate * y)

        return out, new_h


class Encoder(nnx.Module):
    """CNN Encoder. Converts image to embedding: x -> e"""

    def __init__(self, embed_size: int, *, rngs: nnx.Rngs):
        self.rngs = rngs
        self.conv1 = nnx.Conv(3, 32, (4, 4), strides=(2, 2), padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(32, 64, (4, 4), strides=(2, 2), padding="SAME", rngs=rngs)
        self.conv3 = nnx.Conv(
            64, 128, (4, 4), strides=(2, 2), padding="SAME", rngs=rngs
        )
        # FIX: input size changed from 128 (global avg pool output) to 5*5*128=3200
        # (flat spatial output) so the linear layer sees where each feature activates,
        # not just whether it activates. Agent position becomes representable.
        # self.linear = nnx.Linear(128, embed_size, rngs=rngs)
        self.linear = nnx.Linear(5 * 5 * 128, embed_size, rngs=rngs)

    def __call__(self, image: jax.Array) -> jax.Array:
        # FIX: caller is always responsible for the batch dim.
        # The silent x[None,...] guard is removed — shapes must be explicit.
        # Expected input: (B, H, W, C) float32 already normalised [0,1].
        x = image.astype(jnp.float32) / 255.0
        x = nnx.relu(self.conv1(x))
        x = nnx.relu(self.conv2(x))
        x = nnx.relu(self.conv3(x))
        # FIX: replace global average pooling with spatial flatten.
        # Global avg pool collapses (B, 5, 5, 128) → (B, 128) by averaging all
        # spatial positions — agent position (a few red pixels in one cell) gets
        # diluted by the other 24 cells and is effectively lost.
        # Flatten preserves all 3200 spatial activations so the linear layer
        # can learn position-sensitive projections.
        # x = jnp.mean(x, axis=(1, 2))   # OLD: global average pool → (B, 128)
        x = x.reshape((x.shape[0], -1))  # FIX: flatten → (B, 3200)
        embed = nnx.relu(self.linear(x))
        return embed  # (B, embed_size)


class Decoder(nnx.Module):
    """CNN Decoder. Converts RSSM state to reconstructed image: (h,z) -> x_hat"""

    def __init__(
        self, stoch_size: int, deter_size: int, embed_size: int, *, rngs: nnx.Rngs
    ):
        self.input_size = stoch_size + deter_size
        self.linear = nnx.Linear(self.input_size, embed_size, rngs=rngs)
        self.linear_expand = nnx.Linear(embed_size, 5 * 5 * 128, rngs=rngs)
        self.deconv1 = nnx.ConvTranspose(
            128, 64, (4, 4), strides=(2, 2), padding="SAME", rngs=rngs
        )
        self.deconv2 = nnx.ConvTranspose(
            64, 32, (4, 4), strides=(2, 2), padding="SAME", rngs=rngs
        )
        self.deconv3 = nnx.ConvTranspose(
            32, 3, (4, 4), strides=(2, 2), padding="SAME", rngs=rngs
        )

    def __call__(self, state: RSSMState) -> jax.Array:
        x = jnp.concatenate([state.deter, state.stoch], axis=-1)
        x = nnx.relu(self.linear(x))
        x = nnx.relu(self.linear_expand(x))
        x = x.reshape((x.shape[0], 5, 5, 128))
        x = nnx.relu(self.deconv1(x))
        x = nnx.relu(self.deconv2(x))
        x = self.deconv3(x)
        return jax.nn.sigmoid(x)  # (B, H, W, 3) in [0,1]


class RSSM(nnx.Module):
    def __init__(
        self,
        embed_size: int,
        latent_dim: int,
        categ_num: int,
        deter_size: int,
        action_size: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.rngs = rngs
        self.embed_size = embed_size
        self.latent_dim = latent_dim
        self.categ_num = categ_num
        self.deter_size = deter_size
        self.action_size = action_size
        self.stoch_size = latent_dim * categ_num
        self.gru = GRUCell(self.stoch_size + action_size, deter_size, rngs=rngs)
        self.prior = nnx.Linear(deter_size, latent_dim * categ_num, rngs=rngs)
        self.posterior = nnx.Linear(
            deter_size + embed_size, latent_dim * categ_num, rngs=rngs
        )

    def init_state(self, batch_size: int = 1) -> RSSMState:
        return RSSMState(
            deter=jnp.zeros((batch_size, self.deter_size)),
            stoch=jnp.zeros((batch_size, self.stoch_size)),
        )


class RewardPredictor(nnx.Module):
    def __init__(self, stoch_size: int, deter_size: int, *, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(stoch_size + deter_size, 128, rngs=rngs)
        self.linear2 = nnx.Linear(128, 1, rngs=rngs)

    def __call__(self, state: RSSMState) -> jax.Array:
        x = jnp.concatenate([state.deter, state.stoch], axis=-1)
        x = nnx.relu(self.linear1(x))
        return self.linear2(x)  # (B, 1) raw scalar


class ContinuePredictor(nnx.Module):
    def __init__(self, stoch_size: int, deter_size: int, *, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(stoch_size + deter_size, 128, rngs=rngs)
        self.linear2 = nnx.Linear(128, 1, rngs=rngs)

    def __call__(self, state: RSSMState) -> jax.Array:
        x = jnp.concatenate([state.deter, state.stoch], axis=-1)
        x = nnx.relu(self.linear1(x))
        return self.linear2(x)  # (B, 1) raw logits, no sigmoid


def straight_through_categorical(
    logits: jax.Array, key: jax.Array, latent_dim: int, categ_num: int
) -> jax.Array:
    """
    Straight-through categorical sampling with 1% uniform mixing (DreamerV3).

    Forward pass:  hard one-hot sample via Gumbel argmax.
    Backward pass: gradients flow through the soft mixed probabilities.

    The 1% uniform mixing prevents posterior collapse by ensuring every class
    always has a small nonzero probability, keeping gradients alive even when
    the posterior is confident about a particular class.

    Args:
        logits    : (B, latent_dim * categ_num)
        key       : JAX PRNG key
        latent_dim: number of categorical variables
        categ_num : number of classes per variable

    Returns:
        z_flat : (B, latent_dim * categ_num) — flat one-hot sample
    """
    B = logits.shape[0]
    logits_2d = logits.reshape((B, latent_dim, categ_num))
    probs = jax.nn.softmax(logits_2d, axis=-1)
    soft = 0.99 * probs + 0.01 / categ_num
    gumbel = -jnp.log(-jnp.log(jax.random.uniform(key, soft.shape) + 1e-20) + 1e-20)
    hard_idx = jnp.argmax(jnp.log(soft + 1e-20) + gumbel, axis=-1)
    hard = jax.nn.one_hot(hard_idx, categ_num)
    z = hard - jax.lax.stop_gradient(soft) + soft
    return z.reshape((B, latent_dim * categ_num))


class WorldModel(nnx.Module):
    def __init__(
        self,
        embed_size: int,
        latent_dim: int,
        categ_num: int,
        deter_size: int,
        action_size: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.latent_dim = latent_dim
        self.categ_num = categ_num
        stoch_size = latent_dim * categ_num
        self.encoder = Encoder(embed_size, rngs=rngs)
        self.rssm = RSSM(
            embed_size, latent_dim, categ_num, deter_size, action_size, rngs=rngs
        )
        self.decoder = Decoder(stoch_size, deter_size, embed_size, rngs=rngs)
        self.reward_predictor = RewardPredictor(stoch_size, deter_size, rngs=rngs)
        self.continue_predictor = ContinuePredictor(stoch_size, deter_size, rngs=rngs)

    def encode(self, x: jax.Array) -> jax.Array:
        # x must be (B, H, W, C) uint8 — caller adds batch dim
        return self.encoder(x)

    def decode(self, state: RSSMState) -> jax.Array:
        return self.decoder(state)

    def prior(self, h: jax.Array):
        logits = self.rssm.prior(h)
        key = self.rssm.rngs.noise()
        z = straight_through_categorical(logits, key, self.latent_dim, self.categ_num)
        return z, logits

    def posterior(self, h: jax.Array, e: jax.Array):
        logits = self.rssm.posterior(jnp.concatenate([h, e], axis=-1))
        key = self.rssm.rngs.noise()
        z = straight_through_categorical(logits, key, self.latent_dim, self.categ_num)
        return z, logits

    def predict_reward(self, state: RSSMState) -> jax.Array:
        return self.reward_predictor(state)

    def predict_continue(self, state: RSSMState) -> jax.Array:
        return self.continue_predictor(state)

    def sequence_step(
        self, prev_state: RSSMState, action: jax.Array, embed: jax.Array = None
    ) -> RSSMState:
        h, _ = self.rssm.gru(
            prev_state.deter, jnp.concatenate([prev_state.stoch, action], axis=-1)
        )

        # If embed was supplied, use_posterior; otherwise use_prior.
        # We materialise the condition as a concrete bool outside jit so the
        # branch selection happens at trace time, which is fine for this loop.
        if embed is not None:
            z, _ = self.posterior(h, embed)
        else:
            z, _ = self.prior(h)

        return RSSMState(deter=h, stoch=z)
