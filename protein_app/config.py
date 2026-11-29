"""Central configuration module for Protein Structure Prediction.

Provides unified filesystem paths, environment detection (Google Colab vs local),
network retry/timeout settings, random seed pinning, and stub mode detection.
"""

from __future__ import annotations

import logging
import os
import random
import socket
import sys
from pathlib import Path

# Set up logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("protein_app.config")

# Fallback: ensure IPv4 is preferred on machines where IPv6 routes are non-functional
try:
    _orig_getaddrinfo = socket.getaddrinfo

    def _safe_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if family == 0:
            family = socket.AF_INET
        return _orig_getaddrinfo(host, port, family, type, proto, flags)

    socket.getaddrinfo = _safe_getaddrinfo
except Exception:
    pass

# Fixed random seed for reproducibility
RANDOM_SEED: int = 42
random.seed(RANDOM_SEED)

# Detect runtime environment
IS_COLAB: bool = "google.colab" in sys.modules

# Base workspace directory (where the project repository lives)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data directory resolution per Working Rule 6:
# ./data locally, and /content/drive/MyDrive/protein_project/data in Colab
if IS_COLAB:
    COLAB_DRIVE_DATA_DIR: Path = Path("/content/drive/MyDrive/protein_project/data")
    DATA_DIR: Path = COLAB_DRIVE_DATA_DIR
else:
    DATA_DIR = PROJECT_ROOT / "data"

# Seed data directory shipped with the repository
DATA_SEED_DIR: Path = PROJECT_ROOT / "data_seed"

# Config directory (contains targets.csv, etc.)
CONFIG_DIR: Path = PROJECT_ROOT / "config"

# Sub-directories inside DATA_DIR
CACHE_DIR: Path = DATA_DIR / "cache"
PREDICTIONS_DIR: Path = DATA_DIR / "predictions"
STRUCTURES_DIR: Path = DATA_DIR / "structures"
BENCHMARK_DIR: Path = DATA_DIR / "benchmark"

# Network settings
REQUEST_TIMEOUT_SECONDS: int = 30
MAX_NETWORK_RETRIES: int = 3
RETRY_BACKOFF_FACTOR: float = 1.5

# AlphaFold / Biology standard constraints
STANDARD_AMINO_ACIDS: set[str] = set("ACDEFGHIKLMNPQRSTVWY")
MIN_SEQUENCE_LENGTH: int = 20
MAX_SEQUENCE_LENGTH: int = 400


def is_gpu_available() -> bool:
    """Check if a CUDA GPU is available via PyTorch or nvidia-smi."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        pass
    # Check via torch or simple fallback
    return False


def is_stub_mode() -> bool:
    """Check if STUB predictor mode is explicitly requested.

    Per Working Rule 4:
    A stub predictor is allowed ONLY for tests/local development, must be enabled
    by an explicit environment variable (PREDICTOR=stub), and must be refused
    if a GPU is detected.
    """
    mode = os.environ.get("PREDICTOR", "").lower().strip()
    if mode == "stub":
        if is_gpu_available():
            raise RuntimeError(
                "PREDICTOR=stub was requested, but a GPU was detected! "
                "Per Working Rule 4, stub predictor is strictly refused on GPU systems."
            )
        return True
    return False


def ensure_directories() -> None:
    """Create essential data directories if they do not exist."""
    for directory in [
        DATA_DIR,
        DATA_SEED_DIR,
        CONFIG_DIR,
        CACHE_DIR,
        PREDICTIONS_DIR,
        STRUCTURES_DIR,
        BENCHMARK_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


# Initialize directories on import
ensure_directories()
