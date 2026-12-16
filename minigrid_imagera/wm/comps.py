from minigrid_imagera.wm.utils import load_logs, plot_learning_losses_comparison
from minigrid_imagera.wm.logs import setup_logging

logger = setup_logging()

if __name__ == "__main__":
    LOG_EVERY = (
        1_000  # FIX: must match log_every used during the original training runs.
    )
    CELL_TYPES = ("gru", "s4", "mamba")
    TAG = "best"  # or "last"

    logs_by_cell = {}
    for cell_type in CELL_TYPES:
        logs_by_cell[cell_type] = load_logs(cell_type=cell_type, tag=TAG)

    plot_learning_losses_comparison(
        log_every=LOG_EVERY,
        logs_by_cell=logs_by_cell,
        path="minigrid_imagera/logs/figures/learning_losses_comparison.png",
    )

    logger.info(
        "Saved GRU vs S4 vs Mamba comparison → minigrid_imagera/logs/figures/learning_losses_comparison.png"
    )
