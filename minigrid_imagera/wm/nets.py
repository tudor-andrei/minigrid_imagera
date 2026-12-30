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
    """Diagonal S4 cell with zero-order hold discretization."""

    def __init__(self, input_size: int, hidden_size: int, *, rngs: nnx.Rngs):
        self.hidden_size = hidden_size

        n = jnp.arange(hidden_size, dtype=jnp.float32)
        A_magnitude = n + 1.0
        scale = 16.0 / hidden_size
        A_init = -scale * A_magnitude
        self.A_log = nnx.Param(jnp.log(-A_init))

        self.B = nnx.Param(jax.random.normal(rngs.params(), (hidden_size,)) * 0.1)

        self.C = nnx.Param(jax.random.normal(rngs.params(), (hidden_size,)) * 0.1)

        self.D = nnx.Param(jnp.ones((hidden_size,)))

        delta_min, delta_max = 1e-3, 1e-1
        delta_init = jnp.exp(
            jax.random.uniform(rngs.params(), (hidden_size,))
            * (jnp.log(delta_max) - jnp.log(delta_min))
            + jnp.log(delta_min)
        )
        self.delta_bias = nnx.Param(delta_init + jnp.log(-jnp.expm1(-delta_init)))

        self.input_proj = nnx.Linear(input_size, hidden_size, rngs=rngs)
        self.output_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)

        self.output_norm = nnx.LayerNorm(hidden_size, rngs=rngs)

    def __call__(self, h: jax.Array, x: jax.Array):
        u = self.input_proj(x)

        delta = jax.nn.softplus(self.delta_bias.value)

        A = -jnp.exp(jnp.clip(self.A_log.value, -8.0, 4.0))

        dA = delta * A
        A_bar = jnp.exp(dA)

        B_bar = jnp.where(
            jnp.abs(dA) > 1e-6,
            (jnp.expm1(dA) / A) * self.B.value,
            delta * self.B.value,
        )

        ssm_h = A_bar * h + B_bar * u
        y = self.C.value * ssm_h + self.D.value * u
        new_h = self.output_norm(self.output_proj(y))

        return new_h, new_h


class MambaCell(nnx.Module):
    """Selective state space (Mamba) cell without local 1D convolution."""

    def __init__(self, input_size: int, hidden_size: int, *, rngs: nnx.Rngs):
        self.hidden_size = hidden_size

        n = jnp.arange(hidden_size, dtype=jnp.float32)
        A_magnitude = n + 1.0
        scale = 16.0 / hidden_size
        A_init = -scale * A_magnitude
        self.A_log = nnx.Param(jnp.log(-A_init))

        self.D = nnx.Param(jnp.ones((hidden_size,)))

        delta_min, delta_max = 1e-3, 1e-1
        delta_init = jnp.exp(
            jax.random.uniform(rngs.params(), (hidden_size,))
            * (jnp.log(delta_max) - jnp.log(delta_min))
            + jnp.log(delta_min)
        )
        self.delta_bias = nnx.Param(delta_init + jnp.log(-jnp.expm1(-delta_init)))

        self.delta_proj = nnx.Linear(input_size, hidden_size, use_bias=False, rngs=rngs)
        self.input_proj = nnx.Linear(input_size, hidden_size, rngs=rngs)
        self.output_proj = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.gate_proj = nnx.Linear(input_size, hidden_size, rngs=rngs)
        self.B_proj = nnx.Linear(input_size, hidden_size, use_bias=False, rngs=rngs)
        self.C_proj = nnx.Linear(input_size, hidden_size, use_bias=False, rngs=rngs)
        # FIX: add output layer normalization for stability.
        self.output_norm = nnx.LayerNorm(hidden_size, rngs=rngs)

    def __call__(self, h: jax.Array, x: jax.Array):

        u = jax.nn.silu(self.input_proj(x))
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

        B_bar = jnp.where(
            jnp.abs(dA) > 1e-6,
            (jnp.expm1(dA) / A) * B,
            delta * B,
        )

        ssm_h = A_bar * h + B_bar * u
        y = C * ssm_h + self.D.value * u
        new_h = self.output_norm(self.output_proj(gate * y))

        return new_h, new_h


class EngramCellSparse(nnx.Module):
    def __init__(
        self,
        query_size: int,
        num_slots: int,
        *,
        top_k: int = 2,
        hebbian_lr: float = 0.1,
        rngs: nnx.Rngs,
    ):
        self.num_slots = num_slots
        self.query_size = query_size
        self.top_k = top_k
        self.hebbian_lr = hebbian_lr
        self.key_proj = nnx.Linear(query_size, query_size, use_bias=False, rngs=rngs)
        self.excitability = nnx.Param(jnp.zeros((num_slots,)))

    def init_slots(self, batch_size: int = 1) -> jax.Array:
        return jnp.zeros((batch_size, self.num_slots, self.query_size))

    def __call__(self, slots: jax.Array, h_local: jax.Array):
        key = self.key_proj(h_local)
        key_n = key / (jnp.linalg.norm(key, axis=-1, keepdims=True) + 1e-8)
        slots_n = slots / (jnp.linalg.norm(slots, axis=-1, keepdims=True) + 1e-8)
        similarity = jnp.einsum("bd,bnd->bn", key_n, slots_n) / jnp.sqrt(
            self.query_size
        )

        score = similarity + self.excitability.value[None, :]
        kth_val = jnp.sort(score, axis=-1)[:, -self.top_k][:, None]
        engram = (score >= kth_val).astype(jnp.float32)

        count = jnp.sum(engram, axis=-1, keepdims=True) + 1e-8
        read = jnp.sum(engram[..., None] * slots, axis=1) / count

        trace = jnp.einsum("bn,bd->bnd", engram, h_local)
        new_slots = jax.lax.stop_gradient(
            (1.0 - self.hebbian_lr * engram[..., None]) * slots
            + self.hebbian_lr * trace
        )

        return read, new_slots


class Encoder(nnx.Module):
    """CNN Encoder converts image observation (B, H, W, C) to embedding."""

    def __init__(
        self,
        embed_size: int,
        image_shape: tuple[int, int, int] = (56, 56, 3),
        kernel_size: tuple[int, int] = (4, 4),
        strides: tuple[int, int] = (2, 2),
        *,
        rngs: nnx.Rngs,
    ):
        h, w, c = image_shape
        self.conv1 = nnx.Conv(c, 32, kernel_size, strides, padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(32, 64, kernel_size, strides, padding="SAME", rngs=rngs)
        self.conv3 = nnx.Conv(64, 128, kernel_size, strides, padding="SAME", rngs=rngs)

        flat_size = (h // (strides[0] ** 3)) * (w // (strides[1] ** 3)) * 128
        self.linear = nnx.Linear(flat_size, embed_size, rngs=rngs)

    def __call__(self, image: jax.Array) -> jax.Array:
        x = image.astype(jnp.float32) / 255.0
        x = nnx.relu(self.conv1(x))
        x = nnx.relu(self.conv2(x))
        x = nnx.relu(self.conv3(x))
        x = x.reshape((x.shape[0], -1))
        return nnx.relu(self.linear(x))


class Decoder(nnx.Module):
    """CNN Decoder converts RSSM state to reconstructed image (B, H, W, C)."""

    def __init__(
        self,
        stoch_size: int,
        deter_size: int,
        embed_size: int,
        image_shape: tuple[int, int, int] = (56, 56, 3),
        kernel_size: tuple[int, int] = (4, 4),
        strides: tuple[int, int] = (2, 2),
        *,
        rngs: nnx.Rngs,
    ):
        h, w, c = image_shape
        self.spatial_shape = (h // (strides[0] ** 3), w // (strides[1] ** 3), 128)
        flat_size = (
            self.spatial_shape[0] * self.spatial_shape[1] * self.spatial_shape[2]
        )

        self.linear = nnx.Linear(stoch_size + deter_size, embed_size, rngs=rngs)
        self.linear_expand = nnx.Linear(embed_size, flat_size, rngs=rngs)
        self.deconv1 = nnx.ConvTranspose(
            128, 64, kernel_size, strides, padding="SAME", rngs=rngs
        )
        self.deconv2 = nnx.ConvTranspose(
            64, 32, kernel_size, strides, padding="SAME", rngs=rngs
        )
        self.deconv3 = nnx.ConvTranspose(
            32, c, kernel_size, strides, padding="SAME", rngs=rngs
        )

    def __call__(self, state: RSSMState) -> jax.Array:
        x = jnp.concatenate([state.deter, state.stoch], axis=-1)
        x = nnx.relu(self.linear(x))
        x = nnx.relu(self.linear_expand(x))
        x = x.reshape((x.shape[0], *self.spatial_shape))
        x = nnx.relu(self.deconv1(x))
        x = nnx.relu(self.deconv2(x))
        return jax.nn.sigmoid(self.deconv3(x))


class RSSM(nnx.Module):
    def __init__(
        self,
        embed_size: int,
        latent_dim: int,
        categ_num: int,
        deter_size: int,
        action_size: int,
        cell_type: str,
        *,
        rngs: nnx.Rngs,
    ):
        self.embed_size = embed_size
        self.latent_dim = latent_dim
        self.categ_num = categ_num
        self.deter_size = deter_size
        self.action_size = action_size
        self.stoch_size = latent_dim * categ_num
        cell_cls = {"gru": GRUCell, "s4": S4Cell, "mamba": MambaCell}[cell_type]
        self.gru = cell_cls(self.stoch_size + action_size, deter_size, rngs=rngs)
        self.prior = nnx.Linear(deter_size, latent_dim * categ_num, rngs=rngs)
        self.posterior = nnx.Linear(
            deter_size + embed_size, latent_dim * categ_num, rngs=rngs
        )

    def init_state(self, batch_size: int = 1) -> RSSMState:
        return RSSMState(
            deter=jnp.zeros((batch_size, self.deter_size)),
            stoch=jnp.zeros((batch_size, self.stoch_size)),
        )


class ScalarPredictor(nnx.Module):
    """2-layer MLP mapping RSSMState (h, z) to a raw scalar prediction (B, 1)."""

    def __init__(
        self,
        stoch_size: int,
        deter_size: int,
        hidden_size: int = 128,
        *,
        rngs: nnx.Rngs,
    ):
        self.linear1 = nnx.Linear(stoch_size + deter_size, hidden_size, rngs=rngs)
        self.linear2 = nnx.Linear(hidden_size, 1, rngs=rngs)

    def __call__(self, state: RSSMState) -> jax.Array:
        x = jnp.concatenate([state.deter, state.stoch], axis=-1)
        x = nnx.relu(self.linear1(x))
        return self.linear2(x)


def straight_through_categorical(
    logits: jax.Array, key: jax.Array, latent_dim: int, categ_num: int
) -> jax.Array:
    """Straight-through categorical sampling with 1% uniform mixing."""
    batch_size = logits.shape[0]
    categ_logits = logits.reshape((batch_size, latent_dim, categ_num))

    probs = jax.nn.softmax(categ_logits, axis=-1)
    soft_probs = 0.99 * probs + 0.01 / categ_num

    gumbel = jax.random.gumbel(key, soft_probs.shape)
    sample_indices = jnp.argmax(jnp.log(soft_probs + 1e-8) + gumbel, axis=-1)
    hard_samples = jax.nn.one_hot(sample_indices, categ_num)

    z = hard_samples - jax.lax.stop_gradient(soft_probs) + soft_probs
    return z.reshape((batch_size, latent_dim * categ_num))


class WorldModel(nnx.Module):
    def __init__(
        self,
        embed_size: int,
        latent_dim: int,
        categ_num: int,
        deter_size: int,
        action_size: int,
        cell_type: str,
        *,
        rngs: nnx.Rngs,
    ):
        self.latent_dim = latent_dim
        self.categ_num = categ_num
        stoch_size = latent_dim * categ_num
        self.encoder = Encoder(embed_size, rngs=rngs)
        self.rssm = RSSM(
            embed_size,
            latent_dim,
            categ_num,
            deter_size,
            action_size,
            cell_type=cell_type,
            rngs=rngs,
        )
        self.decoder = Decoder(stoch_size, deter_size, embed_size, rngs=rngs)
        self.reward_predictor = ScalarPredictor(stoch_size, deter_size, rngs=rngs)
        self.continue_predictor = ScalarPredictor(stoch_size, deter_size, rngs=rngs)

    def encode(self, x: jax.Array) -> jax.Array:
        # x must be (B, H, W, C) uint8 — caller adds batch dim
        return self.encoder(x)

    def decode(self, state: RSSMState) -> jax.Array:
        return self.decoder(state)

    def prior(self, h: jax.Array, rngs: nnx.Rngs):
        logits = self.rssm.prior(h)
        z = straight_through_categorical(
            logits, rngs(), self.latent_dim, self.categ_num
        )
        return z, logits

    def posterior(self, h: jax.Array, e: jax.Array, rngs: nnx.Rngs):
        logits = self.rssm.posterior(jnp.concatenate([h, e], axis=-1))
        z = straight_through_categorical(
            logits, rngs(), self.latent_dim, self.categ_num
        )
        return z, logits

    def predict_reward(self, state: RSSMState) -> jax.Array:
        return self.reward_predictor(state)

    def predict_continue(self, state: RSSMState) -> jax.Array:
        return self.continue_predictor(state)

    def sequence_step(
        self,
        prev_state: RSSMState,
        action: jax.Array,
        embed: jax.Array | None = None,
        *,
        rngs: nnx.Rngs,
    ) -> RSSMState:
        h, _ = self.rssm.gru(
            prev_state.deter, jnp.concatenate([prev_state.stoch, action], axis=-1)
        )
        if embed is not None:
            z, _ = self.posterior(h, embed, rngs)
        else:
            z, _ = self.prior(h, rngs)
        return RSSMState(deter=h, stoch=z)
