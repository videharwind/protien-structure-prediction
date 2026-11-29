"""Tests for Stage 6: Benchmark Runner and Statistical Summary.

Verifies:
1. Exact Wilson score confidence interval mathematical formulas on boundary and typical cases.
2. Summary statistics calculations on a small hand-made test table with known values.
3. Real benchmark execution across all curated benchmark targets, verifying:
   - Output `data/results.csv` is written.
   - Summary statistics (overall, training set, novel post-cutoff) are computed.
   - `data_seed/` directory is properly populated with precomputed results.
"""

from __future__ import annotations

import pandas as pd
import pytest

from protein_app.benchmark import (
    compute_benchmark_summary,
    compute_wilson_score_interval,
    run_benchmark,
    seed_benchmark_data,
)
from protein_app.config import DATA_DIR, DATA_SEED_DIR


def test_wilson_score_interval_math():
    """Verify Wilson score confidence interval formula with boundary cases."""
    # 1. Zero total
    assert compute_wilson_score_interval(0, 0) == (0.0, 0.0)

    # 2. Perfect 10/10 successes:
    # Wilson interval for 10/10 with z=1.96:
    # center = (1.0 + 1.96^2 / 20) / (1 + 1.96^2 / 10) = 1.192 / 1.384 ~ 0.86
    # lower bound should be around 0.72, upper bound capped at 1.0
    low, high = compute_wilson_score_interval(10, 10, confidence=0.95)
    assert high == 1.0
    assert 0.65 < low < 0.75

    # 3. 0/10 successes:
    low0, high0 = compute_wilson_score_interval(0, 10, confidence=0.95)
    assert low0 == 0.0
    assert 0.25 < high0 < 0.35

    # 4. 5/10 successes (50%):
    low5, high5 = compute_wilson_score_interval(5, 10, confidence=0.95)
    assert 0.20 < low5 < 0.30
    assert 0.70 < high5 < 0.80
    assert round(low5 + high5, 2) == 1.0  # symmetric


def test_compute_benchmark_summary_handmade_table():
    """Verify accuracy metrics on a small hand-made table with known numbers."""
    handmade = pd.DataFrame(
        [
            {
                "uniprot_id": "P1",
                "possibly_in_training_set": True,
                "tm_score": 0.95,  # High accuracy, success
                "rmsd": 1.2,
                "gdt_ts_approx": 90.0,
                "mean_plddt": 92.0,
            },
            {
                "uniprot_id": "P2",
                "possibly_in_training_set": True,
                "tm_score": 0.80,  # Success, not high acc
                "rmsd": 2.0,
                "gdt_ts_approx": 80.0,
                "mean_plddt": 85.0,
            },
            {
                "uniprot_id": "P3",
                "possibly_in_training_set": False,
                "tm_score": 0.60,  # Success, not high acc
                "rmsd": 3.0,
                "gdt_ts_approx": 65.0,
                "mean_plddt": 75.0,
            },
            {
                "uniprot_id": "P4",
                "possibly_in_training_set": False,
                "tm_score": 0.40,  # Different fold (failure)
                "rmsd": 6.0,
                "gdt_ts_approx": 40.0,
                "mean_plddt": 55.0,
            },
        ]
    )

    summary = compute_benchmark_summary(handmade)

    # Overall: 4 proteins, 3 successes (75%), 1 high accuracy (25%)
    ov = summary["overall"]
    assert ov["n_proteins"] == 4
    assert ov["success_rate"] == 0.75
    assert ov["high_accuracy_rate"] == 0.25
    assert ov["mean_tm_score"] == round((0.95 + 0.80 + 0.60 + 0.40) / 4, 4)
    assert ov["mean_gdt_ts"] == round((90.0 + 80.0 + 65.0 + 40.0) / 4, 2)
    assert ov["mean_rmsd"] == round((1.2 + 2.0 + 3.0 + 6.0) / 4, 3)

    # In training set (P1, P2): 2 proteins, 2 successes (100%), 1 high acc (50%)
    train = summary["in_training_set"]
    assert train["n_proteins"] == 2
    assert train["success_rate"] == 1.0
    assert train["high_accuracy_rate"] == 0.50
    assert train["mean_tm_score"] == round((0.95 + 0.80) / 2, 4)

    # Novel post-cutoff (P3, P4): 2 proteins, 1 success (50%), 0 high acc (0%)
    novel = summary["novel_post_cutoff"]
    assert novel["n_proteins"] == 2
    assert novel["success_rate"] == 0.50
    assert novel["high_accuracy_rate"] == 0.0
    assert novel["mean_tm_score"] == round((0.60 + 0.40) / 2, 4)


def test_real_benchmark_execution(tmp_path):
    """Run full benchmark on real cached target files and verify seed data generation."""
    out_csv = tmp_path / "test_results.csv"
    results_df, summary = run_benchmark(out_csv=out_csv)

    assert len(results_df) == 10
    assert out_csv.exists()

    # Check required columns
    expected_cols = [
        "uniprot_id",
        "pdb_id",
        "chain",
        "name",
        "length",
        "pdb_release_date",
        "possibly_in_training_set",
        "tm_score",
        "rmsd",
        "gdt_ts_approx",
        "mean_plddt",
        "fraction_above_90",
        "fraction_above_70",
        "matched_residues",
        "verdict",
    ]
    for col in expected_cols:
        assert col in results_df.columns, f"Missing column {col} in benchmark results"

    # Verify summary statistics
    ov = summary["overall"]
    assert ov["n_proteins"] == 10
    assert 0.0 <= ov["success_rate"] <= 1.0
    assert 0.0 <= ov["high_accuracy_rate"] <= 1.0
    assert ov["mean_tm_score"] > 0.50  # Real AlphaFold accuracy is high across these proteins
    assert ov["mean_gdt_ts"] > 50.0

    # Seed data
    seed_benchmark_data(results_df, summary)
    assert (DATA_SEED_DIR / "results.csv").exists()
    assert (DATA_SEED_DIR / "summary.json").exists()
    assert (DATA_SEED_DIR / "1UBQ.pdb").exists()
    assert (DATA_SEED_DIR / "P0CG48.fasta").exists()
