"""Tests for Stage 3: Structure and Confidence Parsing.

Tests on real files:
- Real experimental PDBs (1UBQ, 1LYZ).
- Real AlphaFold DB predictions (afdb_P0CG48, afdb_P00698, afdb_P02185).
- Real PAE matrices from AlphaFold DB JSON.
- Unit edge cases for pLDDT statistics and error handling.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from protein_app.config import CACHE_DIR
from protein_app.parse import (
    compute_plddt_stats,
    parse_pae_matrix,
    parse_pdb,
    parse_structure_and_confidence,
)


def test_parse_real_pdb_1ubq():
    """Verify parsing real experimental structure 1UBQ (Ubiquitin)."""
    pdb_file = CACHE_DIR / "1UBQ.pdb"
    assert pdb_file.exists(), "1UBQ.pdb must exist in cache from previous stages"

    data = parse_pdb(pdb_file, chain_id="A")
    assert data["pdb_id"] == "1UBQ"
    assert data["chain_id"] == "A"
    assert len(data["sequence"]) == 76
    assert data["sequence"].startswith("MQIFVKTLTG")
    assert len(data["residue_numbers"]) == 76
    assert data["residue_numbers"][0] == 1
    assert data["residue_numbers"][-1] == 76

    # Verify coordinates
    coords = data["coords"]
    assert isinstance(coords, np.ndarray)
    assert coords.shape == (76, 3)
    assert np.all(np.isfinite(coords))

    # B-factors
    b_factors = data["b_factors"]
    assert isinstance(b_factors, np.ndarray)
    assert b_factors.shape == (76,)
    assert np.all(b_factors > 0.0)


def test_parse_real_afdb_prediction_lysozyme():
    """Verify parsing real AlphaFold DB model for Lysozyme (P00698)."""
    pdb_file = CACHE_DIR / "afdb_P00698.pdb"
    pae_file = CACHE_DIR / "afdb_P00698_pae.json"
    assert pdb_file.exists() and pae_file.exists()

    res = parse_structure_and_confidence(pdb_file, pae_path=pae_file, chain_id="A")
    assert res["pdb_id"] == "afdb_P00698"
    assert len(res["sequence"]) == 147
    assert res["coords"].shape == (147, 3)
    assert res["b_factors"].shape == (147,)

    # AlphaFold pLDDT is high for lysozyme (>85 mean)
    assert res["mean_plddt"] > 80.0
    assert 0.0 <= res["fraction_above_90"] <= 1.0
    assert 0.0 <= res["fraction_above_70"] <= 1.0
    assert res["fraction_above_70"] >= res["fraction_above_90"]

    # PAE matrix
    pae = res["pae_matrix"]
    assert isinstance(pae, np.ndarray)
    assert pae.shape == (147, 147)
    assert np.all(pae >= 0.0)
    # Diagonal of PAE is close to 0 (residue compared to itself has negligible error)
    diag = np.diagonal(pae)
    assert np.all(diag < 2.0)


def test_compute_plddt_stats_unit():
    """Verify math for mean pLDDT and confidence fractions."""
    scores = np.array([95.0, 92.0, 85.0, 75.0, 60.0, 45.0, 30.0])
    stats = compute_plddt_stats(scores)

    # 95, 92 >= 90 (2 / 7 = 0.2857)
    # 95, 92, 85, 75 >= 70 (4 / 7 = 0.5714)
    # 45, 30 < 50 (2 / 7 = 0.2857)
    assert stats["fraction_above_90"] == round(2 / 7, 4)
    assert stats["fraction_above_70"] == round(4 / 7, 4)
    assert stats["fraction_below_50"] == round(2 / 7, 4)
    assert stats["mean_plddt"] == round(float(np.mean(scores)), 2)


def test_compute_plddt_stats_empty():
    """Verify empty input returns zeroes safely."""
    stats = compute_plddt_stats(np.array([]))
    assert stats["mean_plddt"] == 0.0
    assert stats["fraction_above_90"] == 0.0
    assert stats["fraction_above_70"] == 0.0


def test_parse_pae_matrix_formats(tmp_path):
    """Verify PAE parser handles both list and dictionary formats."""
    # 1. AlphaFold DB list format: [{"predicted_aligned_error": [[1.0, 2.0], [3.0, 4.0]]}]
    afdb_style = tmp_path / "afdb.json"
    afdb_style.write_text(json.dumps([{"predicted_aligned_error": [[1.0, 2.0], [3.0, 4.0]]}]))
    mat1 = parse_pae_matrix(afdb_style)
    assert mat1.shape == (2, 2)
    assert mat1[0, 1] == 2.0

    # 2. ColabFold dict format: {"predicted_aligned_error": [[0.5, 1.5], [2.5, 3.5]]}
    colab_style = tmp_path / "colab.json"
    colab_style.write_text(json.dumps({"predicted_aligned_error": [[0.5, 1.5], [2.5, 3.5]]}))
    mat2 = parse_pae_matrix(colab_style)
    assert mat2.shape == (2, 2)
    assert mat2[1, 0] == 2.5

    # 3. Direct 2D array
    direct_style = tmp_path / "direct.json"
    direct_style.write_text(json.dumps([[0.1, 0.2], [0.3, 0.4]]))
    mat3 = parse_pae_matrix(direct_style)
    assert mat3.shape == (2, 2)
    assert mat3[1, 1] == 0.4


def test_parse_pdb_missing_file_or_chain(tmp_path):
    """Verify proper error handling for non-existent files and missing chains."""
    with pytest.raises(FileNotFoundError):
        parse_pdb(tmp_path / "non_existent.pdb")

    # PDB with only chain A
    pdb_file = CACHE_DIR / "1UBQ.pdb"
    with pytest.raises(ValueError, match="Chain 'Z' not found"):
        parse_pdb(pdb_file, chain_id="Z")
