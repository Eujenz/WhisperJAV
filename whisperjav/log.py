"""The one logger, and the folder for WhisperJAV's own files."""

import logging
from pathlib import Path

logger = logging.getLogger("whisperjav")


def cache_root() -> Path:
    return Path.home() / ".cache" / "whisperjav"
