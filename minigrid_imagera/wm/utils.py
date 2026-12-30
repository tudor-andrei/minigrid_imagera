import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from minigrid_imagera.wm.logs import setup_logging
from minigrid_imagera.wm.nets import RSSMState, WorldModel

logger = setup_logging()

DEFAULT_CHECKPOINT_DIR = "minigrid_imagera/logs/checkpoints/wm"

LOSS_PANELS = [
    ("total", "Total loss", "tab:blue"),
    ("reconstruction", "Reconstruction (MSE)", "tab:orange"),
    ("reward", "Reward (symlog MSE)", "tab:green"),
    ("continue", "Continue (BCE)", "tab:purple"),
    ("dynamics", "Dynamics KL", "tab:brown"),
    ("representation", "Representation KL", "tab:pink"),
]


def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _checkpoint_file(
    filename: str,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    tag: str = "best",
) -> str:
    directory = os.path.abspath(os.path.join(path, cell_type, tag))
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


def save_config(
    config: dict,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    tag: str = "best",
):
    filepath = _checkpoint_file("config.pkl", path, cell_type, tag)
    with open(filepath, "wb") as f:
        pickle.dump(config, f)
    logger.info(f"Saved model config     [{tag}] → {filepath}")


def load_config(
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    tag: str = "best",
) -> dict:
    filepath = _checkpoint_file("config.pkl", path, cell_type, tag)
    with open(filepath, "rb") as f:
        config = pickle.load(f)
    logger.info(f"Loaded model config    [{tag}] ← {filepath}")
    return config


def save_model(
    world_model: WorldModel,
    config: dict,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    tag: str = "best",
):
    state_path = _checkpoint_file("state.pkl", path, cell_type, tag)
    _, state = nnx.split(world_model)
    with open(state_path, "wb") as f:
        pickle.dump(state, f)
    logger.info(f"Saved model checkpoint [{tag}] → {state_path}")
    save_config(config, path, cell_type, tag)


def load_model(
    world_model: WorldModel,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    tag: str = "best",
) -> WorldModel:
    state_path = _checkpoint_file("state.pkl", path, cell_type, tag)
    with open(state_path, "rb") as f:
        state = pickle.load(f)
    nnx.update(world_model, state)
    logger.info(f"Loaded model checkpoint [{tag}] ← {state_path}")
    return world_model


def save_logs(
    log_history: list,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    tag: str = "best",
):
    filepath = _checkpoint_file("log_history.pkl", path, cell_type, tag)
    with open(filepath, "wb") as f:
        pickle.dump(log_history, f)
    logger.info(f"Saved log history      [{cell_type}/{tag}] → {filepath}")


def load_logs(
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    tag: str = "best",
) -> list:
    filepath = _checkpoint_file("log_history.pkl", path, cell_type, tag)
    with open(filepath, "rb") as f:
        log_history = pickle.load(f)
    logger.info(f"Loaded log history     [{cell_type}/{tag}] ← {filepath}")
    return log_history


def warm_start(
    world_model: WorldModel,
    env,
    rngs: nnx.Rngs,
    action_size: int,
    warmup: int = 4,
) -> tuple[RSSMState, np.ndarray | None]:
    """Warm up recurrent state h using alternating turn-left/turn-right steps."""
    assert warmup % 2 == 0, "warmup must be even so the agent ends in its start pose"
    state = world_model.rssm.init_state(batch_size=1)
    frame = None

    for step in range(warmup):
        action = step % 2
        observation, _, terminated, truncated, _ = env.step(action)
        frame = observation["image"]
        e = world_model.encode(jnp.array(frame)[None, ...])
        action_one_hot = nnx.one_hot(jnp.array([action]), action_size)
        state = world_model.sequence_step(state, action_one_hot, embed=e, rngs=rngs)
        if terminated or truncated:
            break

    return state, frame


def plot_conv_features(
    images: jax.Array,
    world_model: WorldModel,
    path: str = "minigrid_imagera/logs/figures/conv_features.png",
):
    """Plot conv1 filter activations from the last frame in the sequence."""
    _ensure_dir(path)

    image = images[-1][None, ...].astype(jnp.float32) / 255.0
    conv1_feats = nnx.relu(world_model.encoder.conv1(image))[0]

    num_to_plot = min(16, conv1_feats.shape[-1])
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))

    for i, ax in enumerate(axes.flat):
        if i < num_to_plot:
            feat = conv1_feats[:, :, i]
            feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
            ax.imshow(feat, cmap="viridis")
            ax.set_title(f"Feature {i}", fontsize=7)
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

    original = images[-1]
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
    initial_frame: np.ndarray | None = None,
):
    """Plot a sequence of original frames (top row) vs reconstructions (bottom row)."""
    _ensure_dir(path)

    num_steps = images.shape[0]
    if stride is not None:
        indices = list(range(0, num_steps, stride))[:num_frames]
    else:
        indices = [
            int(i * (num_steps - 1) / (num_frames - 1)) for i in range(num_frames)
        ]

    num_cols = len(indices)
    offset = 0 if initial_frame is None else 1
    fig, axes = plt.subplots(2, num_cols + offset, figsize=(2 * (num_cols + offset), 4))

    if initial_frame is not None:
        axes[0, 0].imshow(initial_frame)
        axes[0, 0].axis("off")
        axes[0, 0].set_title("t=0\n(initial)", fontsize=7)
        axes[1, 0].axis("off")

    for col, step in enumerate(indices):
        col += offset
        axes[0, col].imshow(images[step])
        axes[0, col].axis("off")
        axes[0, col].set_title(f"t={step + 1}", fontsize=7)

        axes[1, col].imshow(jnp.clip(recons[step] * 255, 0, 255).astype(jnp.uint8))
        axes[1, col].axis("off")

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
    initial_frame: np.ndarray | None = None,
):
    """Save an animated GIF comparing original frames (left) and reconstructions (right)."""
    _ensure_dir(path)

    num_steps = images.shape[0]
    triples = []

    if initial_frame is not None:
        first_frame = np.array(initial_frame)
        triples.append((first_frame, np.full_like(first_frame, 128), 0))

    for step in range(num_steps):
        triples.append(
            (
                np.array(images[step]),
                np.array(jnp.clip(recons[step] * 255, 0, 255).astype(jnp.uint8)),
                step + 1,
            )
        )

    frames = []
    for original, recon, label_step in triples:
        height, _, channels = original.shape
        separator = np.full((height, 2, channels), 255, dtype=np.uint8)
        combined = np.concatenate([original, separator, recon], axis=1)

        fig, ax = plt.subplots(1, 1, figsize=(4, 2))
        ax.imshow(combined)
        ax.set_title(f"t={label_step}    original | reconstruction", fontsize=7)
        ax.axis("off")
        plt.tight_layout(pad=0.2)

        fig.canvas.draw()
        arr = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(arr)
        plt.close(fig)

    fig_gif, ax_gif = plt.subplots()
    ax_gif.axis("off")
    im = ax_gif.imshow(frames[0])

    def update(frame_step):
        im.set_data(frames[frame_step])
        return [im]

    ani = animation.FuncAnimation(
        fig_gif,
        update,
        frames=len(frames),
        interval=int(1000 / fps),
        blit=True,
    )
    ani.save(path, writer="pillow", fps=fps)
    plt.close(fig_gif)
    logger.info(f"Saved reconstruction sequence GIF → {path}")


def plot_imagined_sequence(
    seed_image: np.ndarray,
    imagined_frames: list,
    imagined_rewards: list,
    imagined_continues: list,
    real_frames: list | None = None,
    real_rewards: list | None = None,
    path: str = "minigrid_imagera/logs/figures/imagined_sequence.png",
):
    """Plot imagined rollout frames vs optional ground-truth frames."""
    _ensure_dir(path)

    horizon = len(imagined_frames)
    num_cols = horizon + 1
    num_rows = 1 if real_frames is None else 2
    fig, axes = plt.subplots(
        num_rows, num_cols, figsize=(2 * num_cols, 2 * num_rows + 2)
    )
    axes = np.asarray(axes).reshape(num_rows, num_cols)

    axes[0, 0].imshow(seed_image)
    axes[0, 0].axis("off")
    axes[0, 0].set_title("t=0\n(seed)", fontsize=7)

    for step, frame in enumerate(imagined_frames):
        axes[0, step + 1].imshow(frame)
        axes[0, step + 1].axis("off")
        axes[0, step + 1].set_title(
            f"t={step + 1}\nr={imagined_rewards[step]:+.3f}  c={imagined_continues[step]:.3f}",
            fontsize=7,
        )

    if real_frames is not None:
        axes[1, 0].axis("off")
        for step, frame in enumerate(real_frames):
            mse = np.mean(
                (imagined_frames[step].astype(np.float32) - frame.astype(np.float32))
                ** 2
            )
            axes[1, step + 1].imshow(frame)
            axes[1, step + 1].axis("off")
            axes[1, step + 1].set_title(
                f"true r={real_rewards[step]:+.3f}\nmse={mse:.0f}", fontsize=7
            )

    plt.suptitle(
        f"Imagination rollout — {horizon}-step prior-only dynamics", fontsize=10, y=1.02
    )
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved imagined sequence → {path}")


def _smooth_series(
    steps: np.ndarray, values: list, window: int
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=float)
    smoothed = np.convolve(arr, np.ones(window) / window, mode="valid")
    return steps[window - 1 :], smoothed


def _set_robust_ylim(ax, values, pad: float = 0.12, quantiles: tuple = (0.001, 0.999)):
    """Set y-limits from robust quantiles with a small visual margin."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return

    lo, hi = np.quantile(arr, quantiles)
    if np.isclose(lo, hi):
        delta = max(abs(lo) * 0.05, 1e-3)
        ax.set_ylim(lo - delta, hi + delta)
        return

    margin = (hi - lo) * pad
    ax.set_ylim(lo - margin, hi + margin)


def _format_grid_axes(axes):
    for ax in axes.flat:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", alpha=0.5)


def plot_learning_losses(
    log_every: int,
    log_history: list,
    val_log_history: list | None = None,
    path: str = "minigrid_imagera/logs/figures/learning_losses.png",
    window: int = 20,
):
    """Plot smoothed 6-panel world model training losses over time."""
    _ensure_dir(path)

    steps = np.arange(len(log_history)) * log_every
    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    _format_grid_axes(axes)

    for (metric, title, color), ax in zip(LOSS_PANELS, axes.flat):
        train_x, train_y = _smooth_series(
            steps, [entry[metric] for entry in log_history], window
        )
        ax.plot(train_x, train_y, lw=0.8, color=color, label="train")

        if metric == "total" and val_log_history is not None:
            val_steps = np.arange(len(val_log_history)) * log_every
            val_x, val_y = _smooth_series(
                val_steps, [entry["total"] for entry in val_log_history], window
            )
            ax.plot(val_x, val_y, lw=0.8, color="tab:red", label="val")
            ax.legend(fontsize=7)

        _set_robust_ylim(ax, train_y)

        if metric in ("dynamics", "representation"):
            ax.axhline(1.0, color="grey", linestyle=":", lw=0.8, label="free nats")
            ax.legend(fontsize=7)
            _, ymax = ax.get_ylim()
            ax.set_ylim(1.0 - 0.05, max(ymax, 1.0 + 0.05))

        ax.set_title(title)
        ax.set_xlabel("Training step")

    plt.suptitle("World model training — losses over time", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved learning losses → {path}")


def plot_learning_losses_comparison(
    log_every: int,
    logs_by_cell: dict,
    path: str = "minigrid_imagera/logs/figures/learning_losses_comparison.png",
    window: int = 20,
):
    """Overlay 6-panel smoothed training curves across RSSM cell types (GRU, S4, Mamba)."""
    _ensure_dir(path)

    cell_colors = {"gru": "tab:blue", "s4": "tab:orange", "mamba": "tab:green"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    _format_grid_axes(axes)

    for (metric, title, _), ax in zip(LOSS_PANELS, axes.flat):
        all_values = []
        for cell_type, log_history in logs_by_cell.items():
            steps = np.arange(len(log_history)) * log_every
            smooth_x, smooth_y = _smooth_series(
                steps, [entry[metric] for entry in log_history], window
            )
            all_values.extend(smooth_y)
            ax.plot(
                smooth_x,
                smooth_y,
                lw=0.8,
                color=cell_colors.get(cell_type),
                label=cell_type.upper(),
            )

        _set_robust_ylim(ax, all_values)

        if metric in ("dynamics", "representation"):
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
