# Stage 6 Report: Benchmark and Accuracy Summary

## What Was Built
1. **`protein_app/benchmark.py`**:
   - `compute_wilson_score_interval(successes, total, confidence)`: Implemented exact Wilson score confidence interval calculation for binomial proportions, providing statistically rigorous bounds for small sample sizes.
   - `compute_benchmark_summary(results)`: Aggregates metrics including total proteins, success rate (TM >= 0.50) with 95% Wilson CI, high accuracy rate (TM >= 0.90) with 95% Wilson CI, mean TM-score, mean approximate GDT-TS (%), mean RMSD (Å), and mean pLDDT. Automatically stratifies results into:
     - All targets (`overall`)
     - Historical training set targets (`in_training_set`, pre-April 2018)
     - Novel post-cutoff targets (`novel_post_cutoff`, 2020-2023)
   - `run_benchmark(targets_csv, out_csv)`: Evaluates all 10 curated targets through the AlphaFold DB route against experimental structures and saves results to `data/results.csv` and `data/benchmark/summary.json`.
   - `seed_benchmark_data(results_df, summary)`: Populates `data_seed/` with precomputed results, summary JSON, and sample structure files so the Google Colab app loads instantly without blocking on initial downloads.

## Real Benchmark Results (from real files and real computation)
| Protein | PDB ID | Length | In AF2 Training Set? | TM-Score | RMSD (Å) | Approx GDT-TS (%) | Mean pLDDT |
|---|---|---|---|---|---|---|---|
| Ubiquitin | 1UBQ | 76 | True | 0.9547 | 0.921 | 96.38% | 88.65 |
| Lysozyme C | 1LYZ | 129 | True | 0.9843 | 0.539 | 99.03% | 93.89 |
| Green fluorescent protein | 1EMA | 221 | True | 0.9919 | 0.336 | 99.43% | 96.64 |
| Myoglobin | 1MBN | 153 | True | 0.9804 | 0.705 | 97.71% | 97.48 |
| Cold shock protein B | 1CSP | 67 | True | 0.9345 | 0.969 | 95.90% | 94.51 |
| Thioredoxin 1 | 2TRX | 108 | True | 0.9849 | 0.519 | 99.07% | 95.16 |
| Ribonuclease A | 7RSA | 124 | True | 0.9937 | 0.331 | 99.60% | 94.04 |
| SARS-CoV-2 Spike RBD | 7BWJ | 194 | False | 0.8585 | 2.739 | 76.80% | 67.14 |
| SARS-CoV-2 Nucleocapsid CTD | 7C22 | 109 | False | 0.9586 | 0.817 | 95.41% | 67.37 |
| Human MTH1 (NUDT1) | 8A0T | 154 | False | 0.9913 | 0.439 | 99.35% | 97.17 |

### Statistical Summary
- **Overall (N = 10)**:
  - Success Rate (TM >= 0.5): **100.0%** (95% Wilson CI: 72.2% - 100.0%)
  - High-Accuracy Rate (TM >= 0.9): **90.0%** (95% Wilson CI: 59.6% - 98.2%)
  - Mean TM-score: **0.9633**
  - Mean GDT-TS: **95.87%**
  - Mean RMSD: **0.831 Å**
  - Mean pLDDT: **89.20**
- **In Training Set (N = 7)**:
  - Success Rate: **100.0%** (95% CI: 64.6% - 100.0%)
  - High-Accuracy Rate: **100.0%** (95% CI: 64.6% - 100.0%)
  - Mean TM-score: **0.9749**
  - Mean GDT-TS: **98.16%**
  - Mean RMSD: **0.617 Å**
- **Novel Post-Cutoff (N = 3: 7BWJ, 7C22, 8A0T)**:
  - Success Rate: **100.0%** (95% CI: 43.8% - 100.0%)
  - High-Accuracy Rate: **66.7%** (95% CI: 20.8% - 93.8%)
  - Mean TM-score: **0.9361**
  - Mean GDT-TS: **90.52%**
  - Mean RMSD: **1.332 Å** (higher RMSD due to flexible loop regions in the SARS-CoV-2 Spike RBD 7BWJ)

## Real Test Results Summary
- Command: `.\.venv\Scripts\pytest.exe -v tests/test_stage_6.py`
- Result: **3 passed in 2.56s** (40/40 across full project test suite in 6.70s)
  - `test_wilson_score_interval_math`: PASSED (boundary values, symmetry, and small-sample coverage)
  - `test_compute_benchmark_summary_handmade_table`: PASSED (exact manual calculations for overall and stratified subsets)
  - `test_real_benchmark_execution`: PASSED (all 10 targets evaluated, `data/results.csv` generated, `data_seed/` directory seeded)

## What is NOT TESTED
- Colab GPU-specific execution (not required for benchmark evaluation against experimental structures).

## MANUAL ACTIONS FOR USER
None
