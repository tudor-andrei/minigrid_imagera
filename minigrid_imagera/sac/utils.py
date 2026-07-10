import os
import pickle

import matplotlib

matplotlib.use("Agg")  # FIX: set headless backend before importing pyplot,
# here in utils.py so it's guaranteed regardless of
# import order on hyperparamsC nodes with no display server.
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx

from minigrid_imagera.sac.logs import setup_logging

logger = setup_logging()


def _ensure_dir(path: str):
    """Create parent directories for path if they don't exist."""
    # FIX: without this, plt.savefig raises FileNotFoundError on hyperparamsC
    # when minigrid_imagera/logs/figures/ hasn't been created yet.
    os.makedirs(os.path.dirname(path), exist_ok=True)


# -----------------------------------------------------------
# Checkpoint I/O — mirrors wm/utils.py save_model / load_model
# -----------------------------------------------------------


def save_config(
    config: dict,
    path: str = "minigrid_imagera/logs/checkpoints/sac",
    tag: str = "best",
):
    """
    Serialise SAC hyperparameters independently of network weights.
    Mirrors wm/utils.py save_config — allows config inspection without
    loading the full state, and re-saving config after a weight-only update.

    Args:
        config : dict of SAC hyperparameters (hidden_size, lr, gamma, tau, …)
        path   : checkpoint root directory
        tag    : 'best' or 'last'
    """
    abs_path = os.path.abspath(os.path.join(path, tag))
    os.makedirs(abs_path, exist_ok=True)
    with open(os.path.join(abs_path, "config.pkl"), "wb") as f:
        pickle.dump(config, f)
    logger.info(f"Saved SAC config       [{tag}] → {abs_path}/config.pkl")


def load_config(
    path: str = "minigrid_imagera/logs/checkpoints/sac",
    tag: str = "best",
) -> dict:
    """
    Load SAC architecture hyperparameters from a checkpoint directory.
    Mirrors load_config convention from wm/utils.py.

    Args:
        path : checkpoint root directory
        tag  : 'best' or 'last'

    Returns:
        config : dict of architecture hyperparameters
    """
    abs_path = os.path.join(os.path.abspath(path), tag, "config.pkl")
    with open(abs_path, "rb") as f:
        config = pickle.load(f)
    logger.info(f"Loaded SAC config [{tag}] ← {abs_path}")
    return config


def save_model(
    agent,
    config: dict,
    path: str = "minigrid_imagera/logs/checkpoints/sac",
    tag: str = "best",
):
    """
    Serialise SAC agent networks and hyperparameter config to disk.
    Mirrors save_model convention from wm/utils.py.

    Both 'best' (highest avg imagined score) and 'last' (end of training)
    tags are written by main.py — tag selects the subdirectory.

    Args:
        agent  : trained SACAgent instance
        config : dict of architecture + training hyperparameters
        path   : checkpoint root directory
        tag    : 'best' or 'last'
    """
    abs_path = os.path.abspath(os.path.join(path, tag))
    os.makedirs(abs_path, exist_ok=True)

    for name, net in [
        ("actor", agent.actor),
        ("critic_1", agent.critic_1),
        ("critic_2", agent.critic_2),
        ("target_1", agent.target_1),
        ("target_2", agent.target_2),
        ("temperature", agent.temperature),
    ]:
        _, state = nnx.split(net)
        with open(os.path.join(abs_path, f"{name}.pkl"), "wb") as f:
            pickle.dump(state, f)

    with open(os.path.join(abs_path, "config.pkl"), "wb") as f:
        pickle.dump(config, f)

    logger.info(f"Saved SAC checkpoint   [{tag}] → {abs_path}")


def load_model(
    agent,
    path: str = "minigrid_imagera/logs/checkpoints/sac",
    tag: str = "best",
):
    """
    Restore SAC network weights from checkpoint.
    Mirrors load_model convention from wm/utils.py.

    Args:
        agent : freshly initialised SACAgent with matching architecture
        path  : checkpoint root directory
        tag   : 'best' or 'last'

    Returns:
        agent : same instance with weights restored
    """
    abs_path = os.path.abspath(os.path.join(path, tag))

    for name, net in [
        ("actor", agent.actor),
        ("critic_1", agent.critic_1),
        ("critic_2", agent.critic_2),
        ("target_1", agent.target_1),
        ("target_2", agent.target_2),
        ("temperature", agent.temperature),
    ]:
        gd, _ = nnx.split(net)
        with open(os.path.join(abs_path, f"{name}.pkl"), "rb") as f:
            state = pickle.load(f)
        setattr(agent, name, nnx.merge(gd, state))

    logger.info(f"Loaded SAC checkpoint  [{tag}] ← {abs_path}")
    return agent


# -----------------------------------------------------------
# Training diagnostics
# -----------------------------------------------------------


def plot_learning_curves(
    log_history: list,
    score_history: list,
    score_window: int = 50,
    path: str = "minigrid_imagera/logs/figures/learning_curves.png",
):
    """
    Four-panel training diagnostic: actor loss, critic loss,
    temperature α, and imagined episode score over training steps.

    Args:
        log_history   : list of dicts from SACAgent.learn()
        score_history : list of float — cumulative imagined reward per episode
        score_window  : rolling-mean window for the score panel — raw scores
                        are too noisy (sparse reward, variable episode length)
                        to read trend from directly
        path          : save destination
    """
    _ensure_dir(path)

    steps = np.arange(len(log_history))
    actor_loss = [log["actor"] for log in log_history]
    critic_loss = [0.5 * (log["critic_1"] + log["critic_2"]) for log in log_history]
    alpha = [log["alpha"] for log in log_history]
    # entropy = [log["entropy"] for log in log_history]

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))

    axes[0, 0].set_axisbelow(True)
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].plot(steps, actor_loss, lw=0.8)
    axes[0, 0].set_title("Actor loss")
    axes[0, 0].set_xlabel("Update step")

    axes[0, 1].set_axisbelow(True)
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    axes[0, 1].plot(steps, critic_loss, lw=0.8, color="tab:orange")
    axes[0, 1].set_title("Critic loss (avg)")
    axes[0, 1].set_xlabel("Update step")

    axes[1, 0].set_axisbelow(True)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    axes[1, 0].plot(steps, alpha, lw=0.8, color="tab:green")
    axes[1, 0].set_title("Temperature α")
    axes[1, 0].set_xlabel("Update step")

    # FIX: raw per-episode score is dominated by sparse-reward noise and
    # variable episode length — plot a rolling mean (window=score_window)
    # instead of the raw signal so the learning trend is actually legible.
    episodes = np.arange(len(score_history))
    if len(score_history) >= score_window:
        kernel = np.ones(score_window) / score_window
        rolling_score = np.convolve(score_history, kernel, mode="valid")
        rolling_x = episodes[score_window - 1 :]
        axes[1, 1].set_axisbelow(True)
        axes[1, 1].grid(True, linestyle="--", alpha=0.5)
        axes[1, 1].plot(
            episodes, score_history, lw=0.3, color="tab:red", alpha=0.25, label="raw"
        )
        axes[1, 1].plot(
            rolling_x,
            rolling_score,
            lw=1.4,
            color="tab:red",
            label=f"mean (w={score_window})",
        )
        axes[1, 1].legend(fontsize=7)
    else:
        axes[1, 1].plot(episodes, score_history, lw=0.8, color="tab:red")
    axes[1, 1].set_title("Imagined episode score")
    axes[1, 1].set_xlabel("Episode")

    plt.suptitle("SAC training on world model imagination rollouts", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved learning curves → {path}")


# -----------------------------------------------------------
# Evaluation diagnostics
# -----------------------------------------------------------


def plot_evaluation_curves(
    scores: np.ndarray,
    lengths: np.ndarray,
    path: str = "minigrid_imagera/logs/figures/evaluation_curves.png",
):
    """
    Two-panel evaluation summary: per-episode score and episode length
    in the real environment under the posterior-grounded latent policy.

    Args:
        scores  : (N,) float — undiscounted return per episode
        lengths : (N,) int   — step count per episode
        path    : save destination
    """
    _ensure_dir(path)

    episodes = np.arange(1, len(scores) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].set_axisbelow(True)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].plot(episodes, scores, lw=0.9, marker="o", markersize=3)
    axes[0].axhline(
        scores.mean(),
        color="tab:red",
        lw=1.2,
        linestyle="--",
        label=f"mean={scores.mean():.3f}",
    )
    axes[0].set_title("Episode score (real environment)")
    axes[0].set_xlabel("Episode")
    axes[0].legend(fontsize=8)

    axes[1].set_axisbelow(True)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].plot(
        episodes, lengths, lw=0.9, marker="o", markersize=3, color="tab:orange"
    )
    axes[1].axhline(
        lengths.mean(),
        color="tab:red",
        lw=1.2,
        linestyle="--",
        label=f"mean={lengths.mean():.1f}",
    )
    axes[1].set_title("Episode length")
    axes[1].set_xlabel("Episode")
    axes[1].legend(fontsize=8)

    plt.suptitle("SAC evaluation — posterior-grounded latent policy", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved evaluation curves → {path}")


def plot_policy_sequence(
    real_frames: list,
    actions: list,
    rewards: list,
    q_values: list,
    path: str = "minigrid_imagera/logs/figures/policy_sequence.png",
):
    """
    Per-step visualisation of a single evaluation episode — the RL analogue
    of wm/utils.py plot_reconstruction_sequence.

    real_frames has length T+1 (states s_0..s_T, including the terminal frame
    reached by the last action); actions/rewards/q_values have length T
    (a_0..a_{T-1}). Column t shows s_t alongside (a_t, r_t, Q(s_t,·)) for
    t < T, and the terminal frame s_T is shown with no action/reward beneath it.

    Three rows across T+1 timesteps:
      Row 1 — real environment frames (ground truth observations), including
               the final state reached after the last action.
      Row 2 — per-step Q-value bar chart: Q(s,a) for all actions,
               with the chosen action highlighted in red. Empty for the
               terminal column since no action was taken from s_T.
      Row 3 — reward signal and cumulative return annotated per step. Empty
               for the terminal column.

    This directly diagnoses whether the policy selects high-Q actions and
    whether the critic's value estimates align with actual returns — the
    two failure modes most common in model-based RL.

    Args:
        real_frames : list of (H, W, C) uint8 — env observations, length T+1
        actions     : list of int             — action taken at each step, length T
        rewards     : list of float           — reward received at each step, length T
        q_values    : list of (action_size,)  — Q(s,·) at each step, length T
        path        : save destination
    """
    _ensure_dir(path)

    n_frames = len(real_frames)  # T+1
    T = len(actions)  # T
    action_size = len(q_values[0])
    cum_return = np.cumsum(rewards)

    fig, axes = plt.subplots(2, n_frames, figsize=(2 * n_frames, 4))

    for t in range(n_frames):
        # --- Row 1: real frame ---
        axes[0, t].imshow(real_frames[t])
        axes[0, t].axis("off")
        title = f"t={t}" if t < T else f"t={t}\n(terminal)"
        axes[0, t].set_title(title, fontsize=7)

        if t < T:
            # --- Row 2: Q-value bar chart, chosen action highlighted ---
            q = np.array(q_values[t])
            colours = [
                "tab:red" if a == actions[t] else "tab:blue" for a in range(action_size)
            ]
            axes[1, t].bar(np.arange(action_size), q, color=colours, width=0.7)
            axes[1, t].set_axisbelow(True)
            axes[1, t].grid(axis="y", linestyle="--", alpha=0.5)
            axes[1, t].set_xticks(np.arange(action_size))
            axes[1, t].tick_params(axis="both", labelsize=5)
            if t == 0:
                axes[1, t].set_ylabel("Q", fontsize=6)
                axes[1, t].set_title("Q(s,·)\n(red=chosen)", fontsize=6)

            # --- Row 3: reward + cumulative return ---
            # axes[2, t].bar([0], [rewards[t]],    color="tab:green",  width=0.4, label="r")
            # axes[2, t].bar([1], [cum_return[t]], color="tab:purple", width=0.4, label="G")
            # axes[2, t].set_xticks([0, 1])
            # axes[2, t].set_xticklabels(["r", "G"], fontsize=6)
            # axes[2, t].tick_params(axis="y", labelsize=5)
            # if t == 0:
            #     axes[2, t].set_title("Reward / Return", fontsize=6)
        else:
            # Terminal column: no action was taken from s_T — leave blank
            axes[1, t].axis("off")
            # axes[2, t].axis("off")

    plt.suptitle(
        f"Policy rollout — T={T}  G={cum_return[-1]:.3f}  (red bar = action taken)",
        fontsize=9,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved policy rollout → {path}")
