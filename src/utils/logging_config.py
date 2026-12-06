"""Logging setup shared by the project.

`setup_logging()` is called once (usually by a script or the dashboard) and
`get_logger()` is then used everywhere else to grab a namespaced logger.
"""

import logging
import sys
from pathlib import Path

from src.config import LOG_DIR

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# All project loggers live under this name, e.g. "quantedge.data.downloader".
ROOT_LOGGER_NAME = "quantedge"
DEFAULT_LOG_FILE = LOG_DIR / "downloader.log"


def setup_logging(
    log_level: str = "INFO",
    log_file: str | Path | None = None,
    name: str = ROOT_LOGGER_NAME,
) -> logging.Logger:
    """Configure and return the project logger.

    Args:
        log_level: Minimum level to show (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path for a log file. Parent folders are created.
        name: Logger name to configure.

    Returns:
        The configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, str(log_level).upper(), logging.INFO))
    logger.propagate = False

    # Remove handlers added by a previous call to avoid duplicate log lines.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "utils") -> logging.Logger:
    """Return a project logger for the given module name.

    Args:
        name: Usually `__name__` of the calling module.
    """
    # "src.data.downloader" becomes "quantedge.data.downloader".
    if name.startswith("src."):
        name = name[len("src.") :]
    if name == ROOT_LOGGER_NAME or name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
