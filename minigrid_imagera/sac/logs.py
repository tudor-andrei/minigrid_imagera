import logging
import os
from datetime import datetime


def setup_logging(log_dir: str = "minigrid_imagera/logs/runs/sac") -> logging.Logger:
    """Create a named 'sac' logger with console and timestamped file handlers."""
    logger = logging.getLogger("sac")

    if not logger.handlers:
        run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = os.path.join(log_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

        file_handler = logging.FileHandler(os.path.join(run_dir, "train.log"))
        file_handler.setFormatter(formatter)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    return logger
