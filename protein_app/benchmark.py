"""Benchmark runner and statistical accuracy summary module.

Evaluates AlphaFold prediction accuracy across curated benchmark targets:
1. Runs every target in `config/targets.csv` through the AlphaFold DB route.
2. Evaluates 3D structural alignment against experimental RCSB PDB structures.
3. Records metrics (TM-score, RMSD, approx GDT-TS, pLDDT) into `data/results.csv`.
4. Computes statistical accuracy summaries:
   - Success rate (share with TM >= 0.50) with 95% Wilson score confidence interval.
   - High-accuracy rate (share with TM >= 0.90) with 95% Wilson score confidence interval.
   - Mean TM-score, mean GDT-TS (%), and mean RMSD (Å).
   - Stratified metrics comparing targets possibly in training set vs. novel post-cutoff structures.
5. Seeds `data_seed/` for instant demo loading in Google Colab.

Statistics explained in simple terms:
- Success Rate (Fold Accuracy): In structural biology, a TM-score >= 0.5 indicates that two
  proteins share the same overall 3D fold (topology). Random unrelated structures have an average
  TM-score of ~0.17.
- High-Accuracy Rate: A TM-score >= 0.9 represents near-experimental fidelity where major
  secondary structures and backbone paths match the real crystal structure closely.
- Wilson Score Interval: A standard, mathematically robust method for calculating confidence
  intervals for proportions, especially reliable for small sample sizes (such as 10 proteins)
  where simple normal approximations fail.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from protein_app.config import (
    BENCHMARK_DIR,
    CACHE_DIR,
    CONFIG_DIR,
    DATA_DIR,
    DATA_SEED_DIR,
)
from protein_app.evaluate import evaluate_prediction
from protein_app.fetch import fetch_alphafold_db, fetch_rcsb_pdb
from protein_app.parse import (
    parse_structure_and_confidence,
    slice_pae_by_residue_range,
    slice_pdb_by_residue_range,
)
from protein_app.validate_targets import load_targets

logger = logging.getLogger("protein_app.benchmark")


def compute_wilson_score_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion.

    Args:
        successes: Number of successful outcomes (e.g. count with TM >= 0.5).
        total: Total number of trials (total proteins evaluated).
        confidence: Confidence level (default 0.95 for 95% CI).

    Returns:
        Tuple of (lower_bound, upper_bound) in range [0.0, 1.0].
    """
    if total <= 0:
        return 0.0, 0.0

    k = float(successes)
    n = float(total)
    p_hat = k / n

    # z value for 95% confidence is 1.95996
    if confidence == 0.95:
        z = 1.959963984540054
    elif confidence == 0.99:
        z = 2.5758293035489004
    elif confidence == 0.90:
        z = 1.6448536269514722
    else:
        # Standard normal inverse approximation
        z = 1.95996

    z_sq = z * z
    denominator = 1.0 + z_sq / n
    center = (p_hat + z_sq / (2.0 * n)) / denominator
    spread = (z / denominator) * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z_sq / (4.0 * n * n)))

    lower = max(0.0, center - spread)
    upper = min(1.0, center + spread)

    return round(lower, 4), round(upper, 4)


def _compute_subset_summary(df_subset: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics for a given dataframe slice."""
    n = len(df_subset)
    if n == 0:
        return {
            "n_proteins": 0,
            "success_rate": 0.0,
            "success_rate_ci_95": (0.0, 0.0),
            "high_accuracy_rate": 0.0,
            "high_accuracy_ci_95": (0.0, 0.0),
            "mean_tm_score": 0.0,
            "mean_gdt_ts": 0.0,
            "mean_rmsd": 0.0,
            "mean_plddt": 0.0,
        }

    # TM >= 0.50 = success
    successes = int((df_subset["tm_score"] >= 0.50).sum())
    success_rate = round(successes / n, 4)
    success_ci = compute_wilson_score_interval(successes, n)

    # TM >= 0.90 = high accuracy
    high_acc = int((df_subset["tm_score"] >= 0.90).sum())
    high_acc_rate = round(high_acc / n, 4)
    high_acc_ci = compute_wilson_score_interval(high_acc, n)

    mean_tm = round(float(df_subset["tm_score"].mean()), 4)
    mean_gdt = round(float(df_subset["gdt_ts_approx"].mean()), 2)
    mean_rmsd = round(float(df_subset["rmsd"].mean()), 3)
    mean_plddt = (
        round(float(df_subset["mean_plddt"].mean()), 2)
        if "mean_plddt" in df_subset
        else 0.0
    )

    return {
        "n_proteins": n,
        "success_rate": success_rate,
        "success_rate_ci_95": success_ci,
        "high_accuracy_rate": high_acc_rate,
        "high_accuracy_ci_95": high_acc_ci,
        "mean_tm_score": mean_tm,
        "mean_gdt_ts": mean_gdt,
        "mean_rmsd": mean_rmsd,
        "mean_plddt": mean_plddt,
    }


def compute_benchmark_summary(
    results_input: list[dict[str, Any]] | pd.DataFrame,
) -> dict[str, Any]:
    """Compute overall and stratified benchmark accuracy statistics.

    Args:
        results_input: List of target result dictionaries or pandas DataFrame.

    Returns:
        Dictionary containing:
        - "overall": Summary dict for all targets.
        - "in_training_set": Summary dict for targets possibly in AlphaFold 2 training set.
        - "novel_post_cutoff": Summary dict for targets released after cutoff (April 2018).
    """
    if isinstance(results_input, list):
        df = pd.DataFrame(results_input)
    else:
        df = results_input.copy()

    if df.empty:
        empty_sub = _compute_subset_summary(df)
        return {
            "overall": empty_sub,
            "in_training_set": empty_sub,
            "novel_post_cutoff": empty_sub,
        }

    overall = _compute_subset_summary(df)

    # Split by possibly_in_training_set
    train_mask = df["possibly_in_training_set"].astype(bool)
    in_training = _compute_subset_summary(df[train_mask])
    novel_post = _compute_subset_summary(df[~train_mask])

    return {
        "overall": overall,
        "in_training_set": in_training,
        "novel_post_cutoff": novel_post,
    }


def run_benchmark(
    targets_csv: Path | None = None,
    out_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all benchmark targets through AlphaFold DB route and evaluation.

    Args:
        targets_csv: Optional custom path to targets.csv.
        out_csv: Optional destination path for results.csv.

    Returns:
        Tuple of (results_dataframe, summary_statistics_dict).
    """
    targets = load_targets(targets_csv)
    logger.info("Executing benchmark for %d curated targets...", len(targets))

    records: list[dict[str, Any]] = []

    for idx, target in enumerate(targets, start=1):
        uniprot_id = target["uniprot_id"]
        pdb_id = target["pdb_id"]
        chain = target["chain"]
        name = target["name"]

        logger.info(
            "[%d/%d] Evaluating %s (%s, PDB %s chain %s)...",
            idx,
            len(targets),
            uniprot_id,
            name,
            pdb_id,
            chain,
        )

        # 1. Fetch experimental structure
        exp_pdb = fetch_rcsb_pdb(pdb_id)

        # 2. Fetch AlphaFold DB model
        afdb_data = fetch_alphafold_db(uniprot_id)
        raw_pred_pdb = afdb_data["pdb_path"]
        raw_pae_path = afdb_data["pae_path"]

        # Apply domain range slicing if specified
        u_range = target.get("uniprot_range", "").strip()
        if u_range:
            parts = [int(p.strip()) for p in u_range.split("-")]
            start_r, end_r = parts[0], parts[1]
            sliced_pdb = DATA_DIR / "structures" / f"afdb_{uniprot_id}_{start_r}_{end_r}.pdb"
            pred_pdb = slice_pdb_by_residue_range(raw_pred_pdb, start_r, end_r, sliced_pdb)
            if raw_pae_path and Path(raw_pae_path).exists():
                sliced_pae = DATA_DIR / "structures" / f"afdb_{uniprot_id}_{start_r}_{end_r}_pae.json"
                pae_path = slice_pae_by_residue_range(raw_pae_path, start_r, end_r, sliced_pae)
            else:
                pae_path = None
        else:
            pred_pdb = raw_pred_pdb
            pae_path = raw_pae_path

        # Parse confidence
        conf_data = parse_structure_and_confidence(pred_pdb, pae_path=pae_path)
        mean_plddt = conf_data["mean_plddt"]
        frac_90 = conf_data["fraction_above_90"]
        frac_70 = conf_data["fraction_above_70"]

        # 3. Evaluate alignment and accuracy
        eval_res = evaluate_prediction(
            pred_pdb=pred_pdb,
            exp_pdb=exp_pdb,
            pred_chain="A",
            exp_chain=chain,
        )

        records.append(
            {
                "uniprot_id": uniprot_id,
                "pdb_id": pdb_id,
                "chain": chain,
                "name": name,
                "length": target["length"],
                "uniprot_range": u_range,
                "pdb_release_date": target["pdb_release_date"],
                "possibly_in_training_set": target["possibly_in_training_set"],
                "tm_score": eval_res["tm_score"],
                "rmsd": eval_res["rmsd"],
                "gdt_ts_approx": eval_res["gdt_ts_approx"],
                "coverage": eval_res.get("coverage", 1.0),
                "mean_plddt": mean_plddt,
                "fraction_above_90": frac_90,
                "fraction_above_70": frac_70,
                "matched_residues": eval_res["matched_residues_count"],
                "verdict": eval_res["verdict"],
            }
        )

    df_results = pd.DataFrame(records)

    # Output paths
    destination_csv = Path(out_csv) if out_csv else (DATA_DIR / "results.csv")
    destination_csv.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(destination_csv, index=False)

    # Also save to benchmark folder
    bm_csv = BENCHMARK_DIR / "results.csv"
    bm_csv.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(bm_csv, index=False)

    summary = compute_benchmark_summary(df_results)
    bm_summary = BENCHMARK_DIR / "summary.json"
    bm_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("Benchmark complete. Evaluated %d targets.", len(df_results))
    logger.info(
        "Overall Success Rate (TM >= 0.5): %.1f%% (95%% CI: %.1f%% - %.1f%%)",
        summary["overall"]["success_rate"] * 100,
        summary["overall"]["success_rate_ci_95"][0] * 100,
        summary["overall"]["success_rate_ci_95"][1] * 100,
    )
    logger.info("Overall Mean TM-score: %.3f", summary["overall"]["mean_tm_score"])
    logger.info("Overall Mean GDT-TS: %.1f%%", summary["overall"]["mean_gdt_ts"])

    return df_results, summary


def seed_benchmark_data(results_df: pd.DataFrame, summary: dict[str, Any]) -> None:
    """Copy small cached results and sample files into data_seed/ for fast Colab demos."""
    DATA_SEED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Save benchmark tables in data_seed
    results_df.to_csv(DATA_SEED_DIR / "results.csv", index=False)
    (DATA_SEED_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # 2. Copy sample cached targets to data_seed (e.g. Ubiquitin, Lysozyme, MTH1)
    seed_stems = ["1UBQ", "1LYZ", "8A0T", "P0CG48", "P00698", "P36639"]
    for pattern in ["*.pdb", "*.fasta", "*meta.json", "*pae.json"]:
        for f in CACHE_DIR.glob(pattern):
            if any(stem in f.name for stem in seed_stems):
                dest = DATA_SEED_DIR / f.name
                shutil.copy2(f, dest)

    logger.info("Seeded data_seed/ directory with precomputed tables and sample models.")
