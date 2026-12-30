from minigrid_imagera.wm.logs import setup_logging
from minigrid_imagera.wm.utils import load_logs, plot_learning_losses_comparison

logger = setup_logging()

LOG_EVERY = 1_000
CELL_TYPES = ("gru", "s4", "mamba")
TAG = "best"
FIGURE_PATH = "minigrid_imagera/logs/figures/learning_losses_comparison.png"


if __name__ == "__main__":
    logs_by_cell = {
        cell_type: load_logs(cell_type=cell_type, tag=TAG) for cell_type in CELL_TYPES
    }

    plot_learning_losses_comparison(
        log_every=LOG_EVERY,
        logs_by_cell=logs_by_cell,
        path=FIGURE_PATH,
    )
