import os
import pickle

import matplotlib

matplotlib.use("Agg")  # FIX: set headless backend before importing pyplot,
# here in utils.py so it's guaranteed regardless of
# import order on hyperparamsC nodes with no display server.
import matplotlib.pyplot as plt
import matplotlib.animation as animation

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from minigrid_imagera.wm.nets import WorldModel
from minigrid_imagera.wm.logs import setup_logging

logger = setup_logging()


def _ensure_dir(path: str):
    """Create parent directories for path if they don't exist."""
    # FIX: without this, plt.savefig raises FileNotFoundError on hyperparamsC
    # when logs/figures/ hasn't been created yet.
    os.makedirs(os.path.dirname(path), exist_ok=True)


# -----------------------------------------------------------
# Checkpoint I/O
# -----------------------------------------------------------


def save_config(
    config: dict,
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    cell_type: str = "gru",
    tag: str = "best",
):
    """
    Serialise architecture hyperparameters independently of network weights.
    Mirrors sac/utils.py save_config — allows config inspection without
    loading the full state, and re-saving config after a weight-only update.

    Args:
        config : dict of architecture hyperparameters
        path   : checkpoint root directory
        tag    : 'best' or 'last'
    """
    abs_path = os.path.abspath(os.path.join(path, cell_type, tag))
    os.makedirs(abs_path, exist_ok=True)
    with open(os.path.join(abs_path, "config.pkl"), "wb") as f:
        pickle.dump(config, f)
    logger.info(f"Saved model config     [{tag}] → {abs_path}/config.pkl")


def load_config(
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    cell_type: str = "gru",
    tag: str = "best",
) -> dict:
    """
    Load the architecture hyperparameters saved alongside a checkpoint.

    Args:
        path : checkpoint root directory
        tag  : 'best' or 'last'

    Returns:
        config : dict of architecture hyperparameters
    """
    abs_path = os.path.join(os.path.abspath(path), cell_type, tag, "config.pkl")
    with open(abs_path, "rb") as f:
        config = pickle.load(f)
    logger.info(f"Loaded model config    [{tag}] ← {abs_path}")
    return config


def save_model(
    world_model: WorldModel,
    config: dict,
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    cell_type: str = "gru",
    tag: str = "best",
):
    """
    Serialise model parameters and architecture hyperparameters to disk.
    Avoids Orbax's NumPy 2.x incompatibility (np.array copy= API change)
    by relying on nnx.split + pickle for the weights.

    Saving `config` alongside the weights lets load_model reconstruct an
    identical WorldModel shell without hardcoding hyperparameters at the
    call site — the checkpoint becomes self-describing.

    Both 'best' (lowest training loss) and 'last' (end of training) tags
    are written by main.py — tag selects the subdirectory.

    Args:
        world_model : trained WorldModel instance
        config      : dict of architecture hyperparameters, e.g.
                      {"embed_size": ..., "latent_dim": ..., "categ_num": ...,
                       "deter_size": ..., "action_size": ...}
        path        : checkpoint root directory
        tag         : 'best' or 'last'
    """
    abs_path = os.path.abspath(os.path.join(path, cell_type, tag))
    os.makedirs(abs_path, exist_ok=True)

    _, state = nnx.split(world_model)
    with open(os.path.join(abs_path, "state.pkl"), "wb") as f:
        pickle.dump(state, f)
    with open(os.path.join(abs_path, "config.pkl"), "wb") as f:
        pickle.dump(config, f)

    logger.info(f"Saved model checkpoint [{tag}] → {abs_path}/state.pkl")
    logger.info(f"Saved model config     [{tag}] → {abs_path}/config.pkl")


def load_model(
    world_model: WorldModel,
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    cell_type: str = "gru",
    tag: str = "best",
) -> WorldModel:
    """
    Restore model parameters from a pickle checkpoint.

    Args:
        world_model : freshly initialised WorldModel with matching architecture
        path        : checkpoint root directory
        tag         : 'best' or 'last'

    Returns:
        world_model : same instance with weights restored
    """
    abs_path = os.path.join(os.path.abspath(path), cell_type, tag, "state.pkl")
    graphdef, _ = nnx.split(world_model)
    with open(abs_path, "rb") as f:
        state = pickle.load(f)
    world_model = nnx.merge(graphdef, state)
    logger.info(f"Loaded model checkpoint [{tag}] ← {abs_path}")
    return world_model


def save_logs(
    log_history: list,
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    cell_type: str = "gru",
    tag: str = "best",
):
    """
    Serialise the per-step training log history for later comparison across
    RSSM transition cells (GRU / S4 / Mamba).

    FIX: new function — mirrors save_config's path/tag convention but keys
    the checkpoint subdir on cell_type so runs don't overwrite each other.

    Args:
        log_history : list of dicts from train_step, one entry per log_every steps
        cell_type   : "gru", "s4", or "mamba" — identifies which RSSM cell was used
        path        : checkpoint root directory
        tag         : 'best' or 'last'
    """
    abs_path = os.path.abspath(os.path.join(path, cell_type, tag))
    os.makedirs(abs_path, exist_ok=True)
    with open(os.path.join(abs_path, "log_history.pkl"), "wb") as f:
        pickle.dump(log_history, f)
    logger.info(
        f"Saved log history      [{cell_type}/{tag}] → {abs_path}/log_history.pkl"
    )


def load_logs(
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    cell_type: str = "gru",
    tag: str = "best",
) -> list:
    """
    Restore a saved log_history for a given cell type — used to overlay
    GRU vs S4 vs Mamba training curves in a comparison plot.

    FIX: new function — counterpart to save_logs.
    """
    abs_path = os.path.join(os.path.abspath(path), cell_type, tag, "log_history.pkl")
    with open(abs_path, "rb") as f:
        log_history = pickle.load(f)
    logger.info(f"Loaded log history     [{cell_type}/{tag}] ← {abs_path}")
    return log_history


# -----------------------------------------------------------
# Diagnostic plots
# -----------------------------------------------------------


def warm_start(world_model, env, key, action_size: int, warmup: int = 4):
    """
    FIX: warm up h with real posterior steps that return the agent to its start pose.
    Actions alternate turn-left (0) / turn-right (1); turning never changes position,
    so after an even number of steps the observation equals the initial one.
    env must already be reset. Returns (state, last_frame, key).
    """
    assert warmup % 2 == 0, "warmup must be even so the agent ends in its start pose"
    state = world_model.rssm.init_state(batch_size=1)
    frame = None
    for i in range(warmup):
        a = i % 2  # 0 = left, 1 = right, 0, 1, ...
        obs, _, terminated, truncated, _ = env.step(a)
        frame = obs["image"]
        embed = world_model.encode(jnp.array(frame)[None, ...])
        action_t = jax.nn.one_hot(jnp.array([a]), action_size)
        state = world_model.sequence_step(state, action_t, embed)  # GRU + posterior
        if terminated or truncated:
            break
    return state, frame, key


def plot_conv_features(
    images: jax.Array,
    world_model: WorldModel,
    path: str = "minigrid_imagera/logs/figures/conv_features.png",
):
    """Plot conv1 filter activations from the last frame in the sequence."""
    _ensure_dir(path)

    # FIX: encoder now requires (B, H, W, C) — add batch dim explicitly.
    # FIX: scaling [0,1] pixels for images instead of symlog.
    # image       = images[-1][None, ...]                               # (1, H, W, C)
    # image       = symlog(images[-1][None, ...].astype(jnp.float32))
    image = images[-1][None, ...].astype(jnp.float32) / 255.0
    conv1_feats = nnx.relu(world_model.encoder.conv1(image))[0]  # (H', W', 32)

    num_to_plot = min(16, conv1_feats.shape[-1])
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))

    for i, ax in enumerate(axes.flat):
        if i < num_to_plot:
            feat = conv1_feats[:, :, i]
            feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
            ax.imshow(feat, cmap="viridis")
            ax.set_title(f"Feature {i}", fontsize=7)
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved conv features → {path}")


def plot_original_vs_reconstruction(
    images: jax.Array,
    recons: jax.Array,
    path: str = "minigrid_imagera/logs/figures/reconstruction.png",
):
    """Side-by-side plot of the last original frame and its reconstruction."""
    _ensure_dir(path)

    original = images[-1]  # (H, W, C) uint8
    # FIX: scaling in [0,1] pixels for images instead of symlog.
    # recon    = (recons[-1] * 255).astype(jnp.uint8)  # (H, W, C) uint8
    # recon    = jnp.clip(symexp(recons[-1]), 0, 255).astype(jnp.uint8)
    recon = jnp.clip(recons[-1] * 255, 0, 255).astype(jnp.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(recon)
    axes[1].set_title("Reconstruction", fontsize=9)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved reconstruction → {path}")


def plot_reconstruction_sequence(
    images: jax.Array,
    recons: jax.Array,
    path: str = "minigrid_imagera/logs/figures/reconstruction_sequence.png",
    num_frames: int = 10,
    stride: int = 5,
    initial_frame: np.ndarray = None,  # FIX: x_0, shown as an extra first column without reconstruction
):
    """
    Plot a sequence of original frames (top row) vs reconstructions (bottom row).
    Evenly samples num_frames across the full trajectory so you can see
    whether the dynamics model tracks the agent's position over time.

    Args:
        images     : (T, H, W, C) uint8   — raw collected frames
        recons     : (T, H, W, C) float32 — decoder output in [0, 1]
        path       : save destination
        num_frames : how many timesteps to show (columns)
        stride     : if set, takes every stride-th frame instead of even sampling
        initial_frame : (H, W, C) uint8 — reset observation x_0 (optional)
    """
    _ensure_dir(path)

    T = images.shape[0]

    # Pick which timestep indices to display
    if stride is not None:
        indices = list(range(0, T, stride))[:num_frames]
    else:
        # Evenly spaced across the full trajectory
        indices = [int(i * (T - 1) / (num_frames - 1)) for i in range(num_frames)]

    n = len(indices)
    # fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))
    # FIX: one extra leading column for x_0 when it is provided.
    offset = 0 if initial_frame is None else 1
    fig, axes = plt.subplots(2, n + offset, figsize=(2 * (n + offset), 4))

    # FIX: seed column — x_0 has no reconstruction because the model never encodes it.
    if initial_frame is not None:
        axes[0, 0].imshow(initial_frame)
        axes[0, 0].axis("off")
        axes[0, 0].set_title("t=0\n(initial)", fontsize=7)
        axes[1, 0].axis("off")

    for col, t in enumerate(indices):
        col += offset  # FIX: shift past the seed column
        # --- original ---
        axes[0, col].imshow(images[t])  # uint8, imshow handles it directly
        axes[0, col].axis("off")
        # axes[0, col].set_title(f"t={t}", fontsize=7)
        # FIX: images[t] is x_{t+1} (the frame produced by action a_t), so label t+1.
        axes[0, col].set_title(f"t={t + 1}", fontsize=7)

        # --- reconstruction ---
        # FIX: scaling in [0,1] pixels for images instead of symlog.
        # axes[1, col].imshow((recons[t] * 255).astype(jnp.uint8))
        # axes[1, col].imshow(jnp.clip(symexp(recons[t]), 0, 255).astype(jnp.uint8))
        axes[1, col].imshow(jnp.clip(recons[t] * 255, 0, 255).astype(jnp.uint8))
        axes[1, col].axis("off")

    # Row labels on the leftmost column only
    axes[0, 0].set_ylabel("Original", fontsize=9, rotation=90, labelpad=4)
    axes[1, 0].set_ylabel("Reconstruction", fontsize=9, rotation=90, labelpad=4)

    plt.suptitle("Dynamics rollout — original vs reconstruction", fontsize=10, y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved reconstruction sequence → {path}")


def plot_reconstruction_gif(
    images: jax.Array,
    recons: jax.Array,
    path: str = "minigrid_imagera/logs/figures/reconstruction_sequence.gif",
    fps: int = 1,
    initial_frame: np.ndarray = None,  # FIX: x_0, shown as the first GIF frame without reconstruction
):
    """
    Save an animated GIF comparing original frames (left) and reconstructions
    (right) side by side across the full sequence.

    Args:
        images : (T, H, W, C) uint8   — raw collected frames
        recons : (T, H, W, C) float32 — decoder output in [0, 1]
        path   : save destination (.gif)
        fps    : frames per second — lower is easier to read (4 recommended)
        initial_frame : (H, W, C) uint8 — reset observation x_0 (optional)
    """
    _ensure_dir(path)

    T = images.shape[0]
    frames = []

    # FIX: build (original, reconstruction, label) triples so x_0 can lead the GIF.
    # images[t] is x_{t+1}, so labels run 1..T; x_0 is labelled 0 and gets a gray
    # placeholder instead of a reconstruction.
    triples = []
    if initial_frame is not None:
        x0 = np.array(initial_frame)
        triples.append((x0, np.full_like(x0, 128), 0))
    for t in range(T):
        # FIX: scaling in [0,1] pixels for images instead of symlog.
        # recon     = np.array((recons[t] * 255).astype(jnp.uint8))  # (H, W, C) uint8
        triples.append(
            (
                np.array(images[t]),  # (H, W, C) uint8
                np.array(jnp.clip(recons[t] * 255, 0, 255).astype(jnp.uint8)),
                t + 1,
            )
        )

    # for t in range(T):
    for original, recon, label_t in triples:
        # Stack side by side with a 2-pixel white separator
        H, W, C = original.shape
        separator = np.full((H, 2, C), 255, dtype=np.uint8)
        frame = np.concatenate([original, separator, recon], axis=1)  # (H, 2W+2, C)

        # Add text labels via matplotlib — render to numpy array
        fig, ax = plt.subplots(1, 1, figsize=(4, 2))
        ax.imshow(frame)
        ax.set_title(f"t={label_t}    original | reconstruction", fontsize=7)
        ax.axis("off")
        plt.tight_layout(pad=0.2)

        # Render figure to numpy array
        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        arr = np.asarray(buf)[..., :3]  # drop alpha → (H', W', 3) uint8
        frames.append(arr)
        plt.close(fig)

    # Save as GIF using matplotlib's animation
    fig_gif, ax_gif = plt.subplots()
    ax_gif.axis("off")
    im = ax_gif.imshow(frames[0])

    def update(frame_idx):
        im.set_data(frames[frame_idx])
        return [im]

    ani = animation.FuncAnimation(
        fig_gif,
        update,
        # frames=T,
        frames=len(frames),  # FIX: T plus the optional x_0 frame
        interval=int(1000 / fps),  # milliseconds per frame
        blit=True,
    )
    ani.save(path, writer="pillow", fps=fps)
    plt.close(fig_gif)
    logger.info(f"Saved reconstruction sequence GIF → {path}")


def plot_imagined_sequence(
    seed_image: np.ndarray,
    imagined_frames: list,
    imagined_rewards: list,
    imagined_conts: list,
    real_frames: list = None,  # FIX: optional ground-truth frames → second row
    real_rewards: list = None,  # FIX: optional ground-truth rewards
    path: str = "minigrid_imagera/logs/figures/imagined_sequence.png",
):
    """
    Plot a sequence of imagined frames (single row, seed + H steps),
    with predicted reward and continue probability annotated per step.

    Matches the layout/dimension conventions of plot_reconstruction_sequence:
    a single row of frames via plt.subplots, fixed (2 * n_cols, 4) figsize,
    per-axis small titles, and a suptitle summarising the rollout.

    Args:
        seed_image       : (H, W, C) uint8 — real context frame
        imagined_frames  : list of (H, W, C) uint8 — decoder output per step
        imagined_rewards : list of float — predicted reward per step
        imagined_conts   : list of float — predicted continue probability per step
        path             : save destination
    """
    _ensure_dir(path)

    H_steps = len(imagined_frames)
    n = H_steps + 1  # seed + horizon
    rows = 1 if real_frames is None else 2  # FIX
    fig, axes = plt.subplots(rows, n, figsize=(2 * n, 2 * rows + 2))
    axes = np.asarray(axes).reshape(rows, n)  # FIX: 2-D indexing for both layouts

    # --- seed frame ---
    axes[0, 0].imshow(seed_image)
    axes[0, 0].axis("off")
    axes[0, 0].set_title("t=0\n(seed)", fontsize=7)

    # --- imagined frames, annotated with reward / continue ---
    for i, frame in enumerate(imagined_frames):
        axes[0, i + 1].imshow(frame)
        axes[0, i + 1].axis("off")
        axes[0, i + 1].set_title(
            f"t={i + 1}\nr={imagined_rewards[i]:+.3f}  c={imagined_conts[i]:.3f}",
            fontsize=7,
        )

    # FIX: ground-truth row, annotated with true reward and pixel MSE vs the imagined frame.
    if real_frames is not None:
        axes[1, 0].axis("off")
        for i, frame in enumerate(real_frames):
            mse = np.mean(
                (imagined_frames[i].astype(np.float32) - frame.astype(np.float32)) ** 2
            )
            axes[1, i + 1].imshow(frame)
            axes[1, i + 1].axis("off")
            axes[1, i + 1].set_title(
                f"true r={real_rewards[i]:+.3f}\nmse={mse:.0f}", fontsize=7
            )

    plt.suptitle(
        f"Imagination rollout — {H_steps}-step prior-only dynamics", fontsize=10, y=1.02
    )
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved imagined sequence → {path}")


# -----------------------------------------------------------
# Training diagnostics
# -----------------------------------------------------------


def _set_robust_ylim(ax, values, pad=0.12, quantiles=(0.001, 0.999)):
    """Set y-limits from robust quantiles with a small visual margin."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return

    lo, hi = np.quantile(values, quantiles)

    # Handle nearly constant curves
    if np.isclose(lo, hi):
        delta = max(abs(lo) * 0.05, 1e-3)
        ax.set_ylim(lo - delta, hi + delta)
        return

    margin = (hi - lo) * pad
    ax.set_ylim(lo - margin, hi + margin)


def plot_learning_losses(
    log_every: int,
    log_history: list,
    val_log_history: list = None,
    path: str = "minigrid_imagera/logs/figures/learning_losses.png",
    window: int = 20,
):
    _ensure_dir(path)

    steps = np.arange(len(log_history)) * log_every
    total_loss = [l["total"] for l in log_history]
    recon_loss = [l["reconstruction"] for l in log_history]
    reward_loss = [l["reward"] for l in log_history]
    cont_loss = [l["continue"] for l in log_history]
    dyn_loss = [l["dynamics"] for l in log_history]
    repr_loss = [l["representation"] for l in log_history]

    def _smooth(values):
        values = np.asarray(values, dtype=float)
        smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
        return steps[window - 1 :], smoothed

    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    for ax in axes.flat:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", alpha=0.5)

    total_x, total_y = _smooth(total_loss)
    axes[0, 0].plot(total_x, total_y, lw=0.8, label="train")
    if val_log_history is not None:
        val_total = [l["total"] for l in val_log_history]
        val_x, val_y = _smooth(val_total)
        axes[0, 0].plot(val_x, val_y, lw=0.8, color="tab:red", label="val")
        axes[0, 0].legend(fontsize=7)
    _set_robust_ylim(axes[0, 0], total_y)
    axes[0, 0].set_title("Total loss")
    axes[0, 0].set_xlabel("Training step")

    recon_x, recon_y = _smooth(recon_loss)  # FIX
    axes[0, 1].plot(recon_x, recon_y, lw=0.8, color="tab:orange")
    _set_robust_ylim(axes[0, 1], recon_y)  # FIX
    axes[0, 1].set_title("Reconstruction (MSE)")
    axes[0, 1].set_xlabel("Training step")

    reward_x, reward_y = _smooth(reward_loss)  # FIX
    axes[0, 2].plot(reward_x, reward_y, lw=0.8, color="tab:green")
    _set_robust_ylim(axes[0, 2], reward_y)  # FIX
    axes[0, 2].set_title("Reward (symlog MSE)")
    axes[0, 2].set_xlabel("Training step")

    cont_x, cont_y = _smooth(cont_loss)  # FIX
    axes[1, 0].plot(cont_x, cont_y, lw=0.8, color="tab:purple")
    _set_robust_ylim(axes[1, 0], cont_y)  # FIX
    axes[1, 0].set_title("Continue (BCE)")
    axes[1, 0].set_xlabel("Training step")

    dyn_x, dyn_y = _smooth(dyn_loss)  # FIX
    axes[1, 1].plot(dyn_x, dyn_y, lw=0.8, color="tab:brown")
    axes[1, 1].axhline(1.0, color="grey", linestyle=":", lw=0.8, label="free nats")
    axes[1, 1].legend(fontsize=7)

    _set_robust_ylim(axes[1, 1], dyn_y)
    _, ymax = axes[1, 1].get_ylim()
    axes[1, 1].set_ylim(1.0 - 0.05, max(ymax, 1.0 + 0.05))
    axes[1, 1].set_title("Dynamics KL")
    axes[1, 1].set_xlabel("Training step")

    repr_x, repr_y = _smooth(repr_loss)  # FIX
    axes[1, 2].plot(repr_x, repr_y, lw=0.8, color="tab:pink")
    axes[1, 2].axhline(1.0, color="grey", linestyle=":", lw=0.8, label="free nats")
    axes[1, 2].legend(fontsize=7)
    _set_robust_ylim(axes[1, 2], repr_y)  # FIX
    _, ymax = axes[1, 2].get_ylim()
    axes[1, 2].set_ylim(1.0 - 0.05, max(ymax, 1.0 + 0.05))
    axes[1, 2].set_title("Representation KL")
    axes[1, 2].set_xlabel("Training step")

    plt.suptitle("World model training — losses over time", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved learning losses → {path}")


def plot_learning_losses_comparison(
    log_every: int,
    logs_by_cell: dict,  # {"gru": log_history, "s4": log_history, "mamba": log_history}
    path: str = "minigrid_imagera/logs/figures/learning_losses_comparison.png",
    window: int = 20,
):
    """
    Six-panel training diagnostic — same layout as plot_learning_losses —
    but each panel overlays multiple RSSM cell types instead of a single
    train/val pair. Correctly labeled per cell type in every panel.

    Args:
        log_every    : number of steps between logged entries
        logs_by_cell : dict mapping cell_type name -> log_history list
                       (as returned by load_logs)
        path         : save destination
        window       : moving-average window in logged points
    """
    _ensure_dir(path)

    colors = {"gru": "tab:blue", "s4": "tab:orange", "mamba": "tab:green"}

    panels = [
        ("total", "Total loss"),
        ("reconstruction", "Reconstruction (MSE)"),
        ("reward", "Reward (symlog MSE)"),
        ("continue", "Continue (BCE)"),
        ("dynamics", "Dynamics KL"),
        ("representation", "Representation KL"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    for ax in axes.flat:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", alpha=0.5)

    for (key, title), ax in zip(panels, axes.flat):
        all_values = []
        for cell_type, log_history in logs_by_cell.items():
            steps = np.arange(len(log_history)) * log_every
            values = np.asarray([l[key] for l in log_history])
            # Moving average
            values = np.convolve(
                values,
                np.ones(window) / window,
                mode="valid",
            )
            steps = steps[window - 1 :]
            all_values.extend(values)
            ax.plot(
                steps,
                values,
                lw=0.8,
                color=colors.get(cell_type),
                label=cell_type.upper(),
            )

        _set_robust_ylim(ax, all_values)

        # Free-nats reference line on the two KL panels, matching plot_learning_losses
        if key in ("dynamics", "representation"):
            _, ymax = ax.get_ylim()
            ax.set_ylim(1.0 - 0.05, ymax / (1.0 - 0.05))
            ax.axhline(1.0, color="grey", linestyle=":", lw=0.8, label="free nats")

        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.legend(fontsize=6)

    plt.suptitle("World model training — GRU vs S4 vs Mamba", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved learning losses comparison → {path}")
