"""Tests for Stage 0: Scaffolding and Environment.

Verifies:
1. Core third-party dependencies import without errors.
2. `tmtools` is installed and operational.
3. `protein_app.config` correctly resolves DATA_DIR and creates directories.
4. Stub mode logic honors PREDICTOR environment variable and GPU safety check.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import pytest


def test_core_imports() -> None:
    """Assert all required scientific and web packages can be imported."""
    import Bio
    import numpy as np
    import pandas as pd
    import scipy
    import requests
    import plotly
    import py3Dmol
    import gradio as gr
    import tmtools
    import yaml
    import nbformat

    assert Bio.__version__ is not None
    assert np.__version__ is not None
    assert pd.__version__ is not None
    assert scipy.__version__ is not None
    assert requests.__version__ is not None
    assert plotly.__version__ is not None
    assert py3Dmol is not None
    assert gr.__version__ is not None
    assert tmtools is not None
    assert yaml.__version__ is not None
    assert nbformat.__version__ is not None


def test_tmtools_functionality() -> None:
    """Assert tmtools can compute a basic TM-score alignment."""
    import numpy as np
    from tmtools import tm_align

    # Create two simple 3D coordinate sets (alpha-carbon trace)
    coords1 = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    coords2 = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    seq1 = "AAAA"
    seq2 = "AAAA"

    res = tm_align(coords1, coords2, seq1, seq2)
    assert res.tm_norm_chain1 > 0.99
    assert res.rmsd < 1e-4


def test_config_paths() -> None:
    """Assert config paths resolve properly and directories exist."""
    from protein_app.config import (
        PROJECT_ROOT,
        DATA_DIR,
        DATA_SEED_DIR,
        CONFIG_DIR,
        CACHE_DIR,
        IS_COLAB,
    )

    assert PROJECT_ROOT.exists()
    assert (PROJECT_ROOT / "requirements-local.txt").exists()
    assert DATA_DIR.exists()
    assert DATA_SEED_DIR.exists()
    assert CONFIG_DIR.exists()
    assert CACHE_DIR.exists()

    if not IS_COLAB:
        assert DATA_DIR == PROJECT_ROOT / "data"


def test_stub_mode_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    """Assert stub mode is only active when PREDICTOR=stub."""
    from protein_app import config

    monkeypatch.delenv("PREDICTOR", raising=False)
    assert config.is_stub_mode() is False

    monkeypatch.setenv("PREDICTOR", "stub")
    assert config.is_stub_mode() is True

    # If GPU is detected while PREDICTOR=stub, must raise RuntimeError
    monkeypatch.setattr(config, "is_gpu_available", lambda: True)
    with pytest.raises(RuntimeError, match="refused on GPU systems"):
        config.is_stub_mode()
