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
    # when minigrid_imagera/logs/figures/ hasn't been created yet.
    os.makedirs(os.path.dirname(path), exist_ok=True)


# -----------------------------------------------------------
# Checkpoint I/O
# -----------------------------------------------------------


def save_config(
    config: dict,
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    tag: str = "best",
):
    """
    Serialize architecture hyperparameters independently of network weights.
    Mirrors sac/utils.py save_config — allows config inspection without
    loading the full state, and re-saving config after a weight-only update.

    Args:
        config : dict of architecture hyperparameters
        path   : checkpoint root directory
        tag    : 'best' or 'last'
    """
    abs_path = os.path.abspath(os.path.join(path, tag))
    os.makedirs(abs_path, exist_ok=True)
    with open(os.path.join(abs_path, "config.pkl"), "wb") as f:
        pickle.dump(config, f)
    logger.info(f"Saved model config     [{tag}] → {abs_path}/config.pkl")


def save_model(
    world_model: WorldModel,
    config: dict,
    path: str = "minigrid_imagera/logs/checkpoints/wm",
    tag: str = "best",
):
    """
    Serialize model parameters and architecture hyperparameters to disk.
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
    abs_path = os.path.abspath(os.path.join(path, tag))
    os.makedirs(abs_path, exist_ok=True)

    _, state = nnx.split(world_model)
    with open(os.path.join(abs_path, "state.pkl"), "wb") as f:
        pickle.dump(state, f)
    with open(os.path.join(abs_path, "config.pkl"), "wb") as f:
        pickle.dump(config, f)

    logger.info(f"Saved model checkpoint [{tag}] → {abs_path}/state.pkl")
    logger.info(f"Saved model config     [{tag}] → {abs_path}/config.pkl")


def load_config(
    path: str = "minigrid_imagera/logs/checkpoints/wm",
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
    abs_path = os.path.join(os.path.abspath(path), tag, "config.pkl")
    with open(abs_path, "rb") as f:
        config = pickle.load(f)
    logger.info(f"Loaded model config    [{tag}] ← {abs_path}")
    return config


def load_model(
    world_model: WorldModel,
    path: str = "minigrid_imagera/logs/checkpoints/wm",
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
    abs_path = os.path.join(os.path.abspath(path), tag, "state.pkl")
    graphdef, _ = nnx.split(world_model)
    with open(abs_path, "rb") as f:
        state = pickle.load(f)
    world_model = nnx.merge(graphdef, state)
    logger.info(f"Loaded model checkpoint [{tag}] ← {abs_path}")
    return world_model


# -----------------------------------------------------------
# Diagnostic plots
# -----------------------------------------------------------


def plot_conv_features(
    images: jax.Array,
    world_model: WorldModel,
    path: str = "minigrid_imagera/logs/figures/conv_features.png",
):
    """Plot conv1 filter activations from the last frame in the sequence."""
    _ensure_dir(path)

    # FIX: encoder now requires (B, H, W, C) — add batch dim explicitly.
    image = images[-1][None, ...]  # (1, H, W, C)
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
    plt.savefig(path, dpi=300, bbox_inches="tight")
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
    recon = (recons[-1] * 255).astype(jnp.uint8)  # (H, W, C) uint8

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(recon)
    axes[1].set_title("Reconstruction", fontsize=9)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved reconstruction → {path}")


def plot_reconstruction_sequence(
    images: jax.Array,
    recons: jax.Array,
    path: str = "minigrid_imagera/logs/figures/reconstruction_sequence.png",
    num_frames: int = 10,
    stride: int = 5,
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
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))

    for col, t in enumerate(indices):
        # --- original ---
        axes[0, col].imshow(images[t])  # uint8, imshow handles it directly
        axes[0, col].axis("off")
        axes[0, col].set_title(f"t={t}", fontsize=7)

        # --- reconstruction ---
        axes[1, col].imshow((recons[t] * 255).astype(jnp.uint8))
        axes[1, col].axis("off")

    # Row labels on the leftmost column only
    axes[0, 0].set_ylabel("Original", fontsize=9, rotation=90, labelpad=4)
    axes[1, 0].set_ylabel("Reconstruction", fontsize=9, rotation=90, labelpad=4)

    plt.suptitle("Dynamics rollout — original vs reconstruction", fontsize=10, y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved reconstruction sequence → {path}")


def plot_reconstruction_gif(
    images: jax.Array,
    recons: jax.Array,
    path: str = "minigrid_imagera/logs/figures/reconstruction_sequence.gif",
    fps: int = 1,
):
    """
    Save an animated GIF comparing original frames (left) and reconstructions
    (right) side by side across the full sequence.

    Args:
        images : (T, H, W, C) uint8   — raw collected frames
        recons : (T, H, W, C) float32 — decoder output in [0, 1]
        path   : save destination (.gif)
        fps    : frames per second — lower is easier to read (4 recommended)
    """
    _ensure_dir(path)

    T = images.shape[0]
    frames = []

    for t in range(T):
        original = np.array(images[t])  # (H, W, C) uint8
        recon = np.array((recons[t] * 255).astype(jnp.uint8))  # (H, W, C) uint8

        # Stack side by side with a 2-pixel white separator
        H, W, C = original.shape
        separator = np.full((H, 2, C), 255, dtype=np.uint8)
        frame = np.concatenate([original, separator, recon], axis=1)  # (H, 2W+2, C)

        # Add text labels via matplotlib — render to numpy array
        fig, ax = plt.subplots(1, 1, figsize=(4, 2))
        ax.imshow(frame)
        ax.set_title(f"t={t}    original | reconstruction", fontsize=7)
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
        frames=T,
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

    fig, axes = plt.subplots(1, n, figsize=(2 * n, 4))

    # --- seed frame ---
    axes[0].imshow(seed_image)
    axes[0].axis("off")
    axes[0].set_title("t=0\n(seed)", fontsize=7)

    # --- imagined frames, annotated with reward / continue ---
    for i, frame in enumerate(imagined_frames):
        axes[i + 1].imshow(frame)
        axes[i + 1].axis("off")
        axes[i + 1].set_title(
            f"t={i + 1}\nr={imagined_rewards[i]:+.3f}  c={imagined_conts[i]:.3f}",
            fontsize=7,
        )

    plt.suptitle(
        f"Imagination rollout — {H_steps}-step prior-only dynamics", fontsize=10, y=1.02
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved imagined sequence → {path}")


# -----------------------------------------------------------
# Training diagnostics
# -----------------------------------------------------------


def plot_learning_losses(
    log_every: int,
    log_history: list,
    val_log_history: list = None,
    path: str = "minigrid_imagera/logs/figures/learning_losses.png",
):
    """
    Six-panel training diagnostic: total, reconstruction, reward, continue,
    dynamics KL, and representation KL losses over training steps.

    Args:
        log_every       : number of steps to log
        log_history     : list of dicts from train_step (one entry per
                           logged training step, e.g. every log_every steps)
        val_log_history : optional list of dicts from world_model_loss on
                           held-out chunks, same cadence as log_history —
                           overlaid on the total-loss panel to check
                           generalization vs the training buffer
        path            : save destination
    """
    _ensure_dir(path)

    steps = np.arange(len(log_history)) * log_every
    total_loss = [log["total"] for log in log_history]
    recon_loss = [log["reconstruction"] for log in log_history]
    reward_loss = [log["reward"] for log in log_history]
    cont_loss = [log["continue"] for log in log_history]
    dyn_loss = [log["dynamics"] for log in log_history]
    repr_loss = [log["representation"] for log in log_history]

    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    for ax in axes.flat:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)

    axes[0, 0].set_axisbelow(True)
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].plot(steps, total_loss, lw=0.8, label="train")
    # FIX: overlay held-out validation loss when available — the training
    # buffer alone can't reveal whether the model generalizes or memorizes
    # the single fixed layout.
    if val_log_history is not None:
        val_total = [log["total"] for log in val_log_history]
        axes[0, 0].plot(
            steps[: len(val_total)], val_total, lw=0.8, color="tab:red", label="val"
        )
        axes[0, 0].legend(fontsize=7)
    axes[0, 0].set_title("Total loss")
    axes[0, 0].set_xlabel("Training step")

    axes[0, 1].set_axisbelow(True)
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    axes[0, 1].plot(steps, recon_loss, lw=0.8, color="tab:orange")
    axes[0, 1].set_title("Reconstruction (MSE)")
    axes[0, 1].set_xlabel("Training step")

    axes[0, 2].set_axisbelow(True)
    axes[0, 2].grid(True, linestyle="--", alpha=0.5)
    axes[0, 2].plot(steps, reward_loss, lw=0.8, color="tab:green")
    axes[0, 2].set_title("Reward (symlog MSE)")
    axes[0, 2].set_xlabel("Training step")

    axes[1, 0].set_axisbelow(True)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    axes[1, 0].plot(steps, cont_loss, lw=0.8, color="tab:purple")
    axes[1, 0].set_title("Continue (BCE)")
    axes[1, 0].set_xlabel("Training step")

    axes[1, 1].set_axisbelow(True)
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)
    axes[1, 1].plot(steps, dyn_loss, lw=0.8, color="tab:brown")
    # FIX: mark the free-nats floor — dyn/repr losses are clipped below this
    # value, so the flat regions at 1.0 are the floor, not convergence.
    axes[1, 1].axhline(1.0, color="grey", linestyle=":", lw=0.8, label="free nats")
    axes[1, 1].legend(fontsize=7)
    axes[1, 1].set_title("Dynamics KL")
    axes[1, 1].set_xlabel("Training step")

    axes[1, 2].set_axisbelow(True)
    axes[1, 2].grid(True, linestyle="--", alpha=0.5)
    axes[1, 2].plot(steps, repr_loss, lw=0.8, color="tab:pink")
    axes[1, 2].axhline(1.0, color="grey", linestyle=":", lw=0.8, label="free nats")
    axes[1, 2].legend(fontsize=7)
    axes[1, 2].set_title("Representation KL")
    axes[1, 2].set_xlabel("Training step")

    plt.suptitle("World model training — losses over time", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved learning losses → {path}")
