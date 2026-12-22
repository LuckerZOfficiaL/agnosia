import logging
import os
from pathlib import Path

from rich.logging import RichHandler
from rich.traceback import install

# Enable pretty tracebacks
install(show_locals=False)

# Set up Rich logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)

# The package root (holds conf/); the Hydra scripts read their configs from here.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))

__all__ = ["PROJECT_ROOT"]
