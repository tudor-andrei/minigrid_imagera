import numpy as np

from sac.logs import setup_logging
from sac.utils import load_logs, plot_learning_curves_comparison

logger = setup_logging()

EVALUATE_EVERY = 2_000
CELL_TYPES = ("gru", "s4", "mamba")
SEEDS = (26, 27, 28, 29, 30)
TAG = "last"
FIGURE_PATH = "minigrid_imagera/logs/figures/learning_curves_comparison.png"


def _mean_std(
    series_list: list[list[float]], length: int
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray([series[:length] for series in series_list], dtype=np.float32)
    return arr.mean(axis=0), arr.std(axis=0)


if __name__ == "__main__":
    logs_by_cell = {}

    for cell_type in CELL_TYPES:
        actor_losses, critic_losses, temp_losses, eval_returns = [], [], [], []

        for seed in SEEDS:
            log_history, _, _, eval_avg_returns = load_logs(
                cell_type=cell_type, seed=seed, tag=TAG
            )
            actor_losses.append([entry["actor"] for entry in log_history])
            critic_losses.append(
                [0.5 * (entry["critic_1"] + entry["critic_2"]) for entry in log_history]
            )
            temp_losses.append([entry["temp"] for entry in log_history])
            eval_returns.append(eval_avg_returns)

        min_steps = min(len(losses) for losses in actor_losses)
        min_evals = min(len(returns) for returns in eval_returns)

        logs_by_cell[cell_type] = (
            _mean_std(actor_losses, min_steps),
            _mean_std(critic_losses, min_steps),
            _mean_std(temp_losses, min_steps),
            _mean_std(eval_returns, min_evals),
        )

    plot_learning_curves_comparison(
        logs_by_cell=logs_by_cell,
        evaluate_every=EVALUATE_EVERY,
        path=FIGURE_PATH,
    )
