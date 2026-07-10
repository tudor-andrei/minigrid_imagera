import logging
import os
from datetime import datetime


def setup_logging(log_dir: str = "minigrid_imagera/logs/runs/sac") -> logging.Logger:
    """
    Create a named 'sac' logger with a timestamped file handler.
    Using a named logger (not basicConfig) prevents cross-contamination
    with the 'wm' logger when both modules are imported in the same process.
    """
    os.makedirs(log_dir, exist_ok=True)
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join(log_dir, run_id, "train.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("sac")

    # Guard against duplicate handlers when setup_logging is called more than once
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_file)
        sh = logging.StreamHandler()
        fh.setFormatter(fmt)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        logger.setLevel(logging.INFO)
        # FIX: propagate=False ensures records never bubble up to the root logger,
        # which would cause duplicate output in wm log files.
        logger.propagate = False  # never bubble up to root logger

    return logger
