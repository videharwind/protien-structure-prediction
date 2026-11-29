"""Tests for Stage 4: Evaluation and Accuracy Metrics.

Verifies:
1. Self-comparison gives TM near 1.0 and RMSD near 0.0.
2. Randomly rotated and translated copy yields the same TM and RMSD.
3. Coordinate-shuffled reference yields low TM-score (< 0.35).
4. Truncated reference sequence still aligns and computes valid metrics.
5. Real Ubiquitin prediction (afdb_P0CG48) compared against experimental 1UBQ:
   - TM-score >= 0.90
   - RMSD < 1.5 Å
   - Verdict is "Very accurate model"
   - Superposed PDB file is correctly generated and readable.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from protein_app.config import CACHE_DIR
from protein_app.evaluate import (
    compute_gdt_ts_approx,
    compute_tm_score_custom,
    evaluate_prediction,
    evaluate_structures,
    get_verdict,
    match_residues_by_alignment,
)
from protein_app.parse import parse_pdb


@pytest.fixture
def ubiquitin_parsed():
    """Load and parse real 1UBQ chain A."""
    pdb_file = CACHE_DIR / "1UBQ.pdb"
    assert pdb_file.exists()
    return parse_pdb(pdb_file, chain_id="A")


def test_self_comparison_sanity(ubiquitin_parsed):
    """Sanity test: identical structure compared to itself must give TM near 1 and RMSD near 0."""
    res = evaluate_structures(ubiquitin_parsed, ubiquitin_parsed)
    assert res["tm_score"] > 0.99
    assert res["rmsd"] < 0.02
    assert res["gdt_ts_approx"] > 99.0
    assert "Very accurate" in res["verdict"]
    assert res["matched_residues_count"] == len(ubiquitin_parsed["sequence"])


def test_rotated_translated_sanity(ubiquitin_parsed):
    """Sanity test: rotated and translated structure must give TM near 1 and RMSD near 0."""
    mod_data = copy.deepcopy(ubiquitin_parsed)

    # Apply rigid rotation around Z axis and translation
    theta = np.pi / 3.0  # 60 degrees
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    trans = np.array([25.0, -15.0, 42.0])

    mod_data["coords"] = np.dot(mod_data["coords"], rot.T) + trans

    res = evaluate_structures(mod_data, ubiquitin_parsed)
    assert res["tm_score"] > 0.99
    assert res["rmsd"] < 0.05
    assert res["gdt_ts_approx"] > 99.0


def test_shuffled_coordinates_sanity(ubiquitin_parsed):
    """Sanity test: random scrambled coordinates must give low TM-score (< 0.35)."""
    shuffled_data = copy.deepcopy(ubiquitin_parsed)
    rng = np.random.default_rng(seed=42)
    rng.shuffle(shuffled_data["coords"])

    res = evaluate_structures(shuffled_data, ubiquitin_parsed)
    assert res["tm_score"] < 0.35
    assert res["rmsd"] > 5.0
    assert "Different fold" in res["verdict"]


def test_truncated_reference_sanity(ubiquitin_parsed):
    """Sanity test: truncated sequence (domain fragment) still aligns and evaluates."""
    trunc_data = copy.deepcopy(ubiquitin_parsed)
    # Keep only residues 10 to 60 (50 residues)
    trunc_data["sequence"] = trunc_data["sequence"][10:60]
    trunc_data["residue_numbers"] = trunc_data["residue_numbers"][10:60]
    trunc_data["coords"] = trunc_data["coords"][10:60]
    trunc_data["b_factors"] = trunc_data["b_factors"][10:60]

    res = evaluate_structures(trunc_data, ubiquitin_parsed)
    # The truncated 50 residues match perfectly, but normalized by full 76 residues
    assert res["matched_residues_count"] == 50
    assert res["rmsd"] < 0.05
    # TM normalized by 76 should be approx 50/76 ~ 0.65
    assert 0.50 <= res["tm_score"] <= 0.80
    assert "Correct overall fold" in res["verdict"]


def test_real_ubiquitin_evaluation(tmp_path):
    """Evaluate real AlphaFold DB model (afdb_P0CG48) against experimental (1UBQ)."""
    pred_pdb = CACHE_DIR / "afdb_P0CG48.pdb"
    exp_pdb = CACHE_DIR / "1UBQ.pdb"
    out_superposed = tmp_path / "1ubq_superposed.pdb"

    res = evaluate_prediction(
        pred_pdb=pred_pdb,
        exp_pdb=exp_pdb,
        pred_chain="A",
        exp_chain="A",
        out_superposed_pdb=out_superposed,
    )

    assert res["tm_score"] >= 0.90
    assert res["rmsd"] < 1.5
    assert res["gdt_ts_approx"] > 85.0
    assert "Very accurate" in res["verdict"]
    assert res["matched_residues_count"] == 76

    # Verify superposed PDB file exists and can be parsed
    assert out_superposed.exists()
    sup_data = parse_pdb(out_superposed)
    assert len(sup_data["coords"]) == len(parse_pdb(pred_pdb)["coords"])


def test_metric_helpers_unit():
    """Verify verdict categories and GDT-TS calculation."""
    assert "Very accurate" in get_verdict(0.95)
    assert "Correct overall fold" in get_verdict(0.72)
    assert "Different fold" in get_verdict(0.35)

    # GDT-TS
    # 4 distances: 0.5 (<=1,2,4,8), 1.5 (<=2,4,8), 3.0 (<=4,8), 6.0 (<=8)
    distances = np.array([0.5, 1.5, 3.0, 6.0])
    # p1 = 1/4 = 25%
    # p2 = 2/4 = 50%
    # p4 = 3/4 = 75%
    # p8 = 4/4 = 100%
    # GDT = (25 + 50 + 75 + 100) / 4 = 62.5%
    gdt = compute_gdt_ts_approx(distances)
    assert gdt == 62.5
