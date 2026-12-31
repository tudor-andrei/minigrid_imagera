import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx

from sac.logs import setup_logging

logger = setup_logging()

DEFAULT_CHECKPOINT_DIR = "minigrid_imagera/logs/checkpoints/sac"

AGENT_MODULES = ("actor", "critic_1", "critic_2", "target_1", "target_2", "temperature")


def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _checkpoint_file(
    filename: str,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    seed: int = 26,
    tag: str = "best",
) -> str:
    directory = os.path.abspath(os.path.join(path, cell_type, f"seed_{seed}", tag))
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


def save_config(
    config: dict,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    seed: int = 26,
    tag: str = "best",
):
    filepath = _checkpoint_file("config.pkl", path, cell_type, seed, tag)
    with open(filepath, "wb") as f:
        pickle.dump(config, f)
    logger.info(f"Saved SAC config       [{tag}] → {filepath}")


def load_config(
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    seed: int = 26,
    tag: str = "best",
) -> dict:
    filepath = _checkpoint_file("config.pkl", path, cell_type, seed, tag)
    with open(filepath, "rb") as f:
        config = pickle.load(f)
    logger.info(f"Loaded SAC config      [{tag}] ← {filepath}")
    return config


def save_model(
    agent,
    config: dict,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    seed: int = 26,
    tag: str = "best",
):
    for name in AGENT_MODULES:
        _, state = nnx.split(getattr(agent, name))
        filepath = _checkpoint_file(f"{name}.pkl", path, cell_type, seed, tag)
        with open(filepath, "wb") as f:
            pickle.dump(state, f)

    save_config(config, path, cell_type, seed, tag)
    checkpoint_dir = os.path.dirname(
        _checkpoint_file("config.pkl", path, cell_type, seed, tag)
    )
    logger.info(f"Saved SAC checkpoint   [{tag}] → {checkpoint_dir}")


def load_model(
    agent,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    seed: int = 26,
    tag: str = "best",
):
    for name in AGENT_MODULES:
        filepath = _checkpoint_file(f"{name}.pkl", path, cell_type, seed, tag)
        with open(filepath, "rb") as f:
            state = pickle.load(f)
        nnx.update(getattr(agent, name), state)

    checkpoint_dir = os.path.dirname(
        _checkpoint_file("config.pkl", path, cell_type, seed, tag)
    )
    logger.info(f"Loaded SAC checkpoint  [{tag}] ← {checkpoint_dir}")
    return agent


def save_logs(
    log_history: list,
    imag_returns: list,
    eval_returns: list,
    eval_avg_returns: list,
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    seed: int = 26,
    tag: str = "last",
):
    filepath = _checkpoint_file("logs.pkl", path, cell_type, seed, tag)
    with open(filepath, "wb") as f:
        pickle.dump(
            {
                "log_history": log_history,
                "imag_returns": imag_returns,
                "eval_returns": eval_returns,
                "eval_avg_returns": eval_avg_returns,
            },
            f,
        )
    logger.info(f"Saved SAC logs         [{tag}] → {filepath}")


def load_logs(
    path: str = DEFAULT_CHECKPOINT_DIR,
    cell_type: str = "gru",
    seed: int = 26,
    tag: str = "last",
) -> tuple[list, list, list, list]:
    filepath = _checkpoint_file("logs.pkl", path, cell_type, seed, tag)
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    logger.info(f"Loaded SAC logs        [{tag}] ← {filepath}")
    return (
        data["log_history"],
        data["imag_returns"],
        data["eval_returns"],
        data["eval_avg_returns"],
    )


def _format_grid_axes(axes):
    for ax in axes.flat:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", alpha=0.5)


def plot_learning_curves(
    log_history: list,
    imag_returns: list,
    eval_returns: list,
    eval_avg_returns: list,
    evaluate_every: int,
    path: str = "minigrid_imagera/logs/figures/learning_curves.png",
):
    """Four-panel training diagnostic: actor, critic, temperature, and real-env eval return."""
    _ensure_dir(path)

    steps = np.arange(len(log_history))
    actor_loss = [entry["actor"] for entry in log_history]
    critic_loss = [
        0.5 * (entry["critic_1"] + entry["critic_2"]) for entry in log_history
    ]
    temp = [entry["temp"] for entry in log_history]

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    _format_grid_axes(axes)

    for ax, series, color, title in [
        (axes[0, 0], actor_loss, "tab:blue", "Actor loss"),
        (axes[0, 1], critic_loss, "tab:orange", "Critic loss (average)"),
        (axes[1, 0], temp, "tab:green", "Temperature λ"),
    ]:
        ax.plot(steps, series, lw=0.8, color=color)
        ax.set_title(title)
        ax.set_xlabel("Update step")

    eval_x = np.arange(len(eval_returns)) * evaluate_every
    axes[1, 1].plot(
        eval_x, eval_returns, lw=0.3, color="tab:purple", alpha=0.3, label="raw"
    )
    axes[1, 1].plot(
        eval_x,
        eval_avg_returns,
        lw=1.4,
        color="tab:purple",
        label="moving average",
    )
    axes[1, 1].legend(fontsize=7)
    axes[1, 1].set_title("Average return")
    axes[1, 1].set_xlabel("Training step")

    plt.suptitle("SAC training on world model imagination rollouts", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved learning curves → {path}")


def plot_multi_seed_curves(
    seeds: list | tuple,
    evaluate_every: int,
    cell_type: str = "gru",
    path: str = "minigrid_imagera/logs/figures/learning_curves_seeds.png",
):
    """Four-panel aggregate across multiple training seeds with mean ± 1 std bands."""
    _ensure_dir(path)

    all_actor, all_critic, all_temp, all_eval = [], [], [], []
    for seed in seeds:
        log_history, _, _, eval_avg_returns = load_logs(
            cell_type=cell_type, seed=seed, tag="last"
        )
        all_actor.append([entry["actor"] for entry in log_history])
        all_critic.append(
            [0.5 * (entry["critic_1"] + entry["critic_2"]) for entry in log_history]
        )
        all_temp.append([entry["temp"] for entry in log_history])
        all_eval.append(eval_avg_returns)

    min_updates = min(len(series) for series in all_actor)
    min_evals = min(len(series) for series in all_eval)

    actor_arr = np.array([series[:min_updates] for series in all_actor])
    critic_arr = np.array([series[:min_updates] for series in all_critic])
    temp_arr = np.array([series[:min_updates] for series in all_temp])
    eval_arr = np.array([series[:min_evals] for series in all_eval])

    update_steps = np.arange(min_updates)
    eval_steps = np.arange(min_evals) * evaluate_every

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    _format_grid_axes(axes)

    for ax, x, arr, color, title, xlabel in [
        (axes[0, 0], update_steps, actor_arr, "tab:blue", "Actor loss", "Update step"),
        (
            axes[0, 1],
            update_steps,
            critic_arr,
            "tab:orange",
            "Critic loss (average)",
            "Update step",
        ),
        (
            axes[1, 0],
            update_steps,
            temp_arr,
            "tab:green",
            "Temperature λ",
            "Update step",
        ),
        (
            axes[1, 1],
            eval_steps,
            eval_arr,
            "tab:purple",
            "Real-environment eval return",
            "Training step",
        ),
    ]:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax.plot(x, mean, lw=1.2, color=color, label=f"mean (n={len(seeds)})")
        ax.fill_between(
            x, mean - std, mean + std, color=color, alpha=0.2, label="±1 std"
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.legend(fontsize=7)

    plt.suptitle(f"SAC training — {len(seeds)}-seed aggregate", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved multi-seed curves → {path}")


def plot_learning_curves_comparison(
    logs_by_cell: dict,
    evaluate_every: int,
    path: str = "minigrid_imagera/logs/figures/learning_curves_comparison.png",
):
    """Four-panel SAC comparison across RSSM cell types (mean ± 1 std over seeds)."""
    _ensure_dir(path)
    cell_colors = {"gru": "tab:blue", "s4": "tab:orange", "mamba": "tab:green"}

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    _format_grid_axes(axes)

    for cell_type, (actor, critic, temp, eval_stats) in logs_by_cell.items():
        color = cell_colors.get(cell_type)
        steps = np.arange(len(actor[0]))
        eval_x = np.arange(len(eval_stats[0])) * evaluate_every

        for ax, (mean, std), x, lw in [
            (axes[0, 0], actor, steps, 0.8),
            (axes[0, 1], critic, steps, 0.8),
            (axes[1, 0], temp, steps, 0.8),
            (axes[1, 1], eval_stats, eval_x, 1.2),
        ]:
            ax.plot(x, mean, lw=lw, color=color, label=cell_type.upper())
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)

    for ax, title, xlabel in [
        (axes[0, 0], "Actor loss", "Update step"),
        (axes[0, 1], "Critic loss (average)", "Update step"),
        (axes[1, 0], "Temperature λ", "Update step"),
        (axes[1, 1], "Real-environment eval return", "Training step"),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.legend(fontsize=7)

    plt.suptitle("SAC training — GRU vs S4 vs Mamba", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved SAC comparison → {path}")


def plot_evaluation_curves(
    returns: np.ndarray,
    lengths: np.ndarray,
    path: str = "minigrid_imagera/logs/figures/evaluation_curves.png",
):
    """Two-panel evaluation summary: per-episode return and episode length."""
    _ensure_dir(path)

    episodes = np.arange(1, len(returns) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, series, color, title, fmt in [
        (axes[0], returns, "tab:blue", "Episode return (real environment)", ".3f"),
        (axes[1], lengths, "tab:orange", "Episode length", ".1f"),
    ]:
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.plot(episodes, series, lw=0.9, marker="o", markersize=3, color=color)
        ax.axhline(
            series.mean(),
            color="tab:red",
            lw=1.2,
            linestyle="--",
            label=f"mean={series.mean():{fmt}}",
        )
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.legend(fontsize=8)

    plt.suptitle("SAC evaluation — posterior-grounded latent policy", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved evaluation curves → {path}")


def plot_policy_sequence(
    real_frames: list,
    actions: list,
    rewards: list,
    q_values: list,
    path: str = "minigrid_imagera/logs/figures/policy_sequence.png",
):
    """Per-step visualisation of an evaluation episode: frames + Q-value bars."""
    _ensure_dir(path)

    num_frames = len(real_frames)
    num_actions = len(actions)
    action_size = len(q_values[0])
    cum_return = float(np.sum(rewards))

    fig, axes = plt.subplots(2, num_frames, figsize=(2 * num_frames, 4))

    for step in range(num_frames):
        axes[0, step].imshow(real_frames[step])
        axes[0, step].axis("off")
        axes[0, step].set_title(
            f"t={step}" if step < num_actions else f"t={step}\n(terminal)", fontsize=7
        )

        if step < num_actions:
            q = np.array(q_values[step])
            colors = [
                "tab:red" if act == actions[step] else "tab:blue"
                for act in range(action_size)
            ]
            axes[1, step].bar(np.arange(action_size), q, color=colors, width=0.7)
            axes[1, step].set_axisbelow(True)
            axes[1, step].grid(axis="y", linestyle="--", alpha=0.5)
            axes[1, step].set_xticks(np.arange(action_size))
            axes[1, step].tick_params(axis="both", labelsize=5)
            if step == 0:
                axes[1, step].set_ylabel("Q", fontsize=6)
                axes[1, step].set_title("Q(s,·)\n(red=chosen)", fontsize=6)
        else:
            axes[1, step].axis("off")

    plt.suptitle(
        f"Policy rollout — T={num_actions}  G={cum_return:.3f}  (red bar = action taken)",
        fontsize=9,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved policy rollout → {path}")
