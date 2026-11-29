# Stage 4 Report: Evaluation and Accuracy Metrics

## What Was Built
1. **`protein_app/evaluate.py`**:
   - `match_residues_by_alignment(pred_seq, exp_seq)`: Sequence-aligned residue matching between predicted model and experimental structure using Biopython `PairwiseAligner` with free end gaps, correctly mapping corresponding C-alpha pairs across domain truncations, precursor sequences, or loop gaps.
   - `compute_tm_score_custom`: Exact TM-score computation normalized by the full experimental target length $L_{\text{exp}}$, based on the Zhang & Skolnick (2004) distance-dependent weighting formula.
   - `compute_gdt_ts_approx`: Approximate GDT-TS computed on the optimal global TM-align superposition, calculating average percentage of residues within 1 Å, 2 Å, 4 Å, and 8 Å thresholds.
   - `evaluate_structures`: Calculates TM-score, RMSD (Å), approximate GDT-TS (%), per-residue distance error vectors, and plain-language qualitative verdict.
   - `save_superposed_pdb`: Transforms all 3D atomic coordinates using $X_{\text{new}} = X \cdot U^T + t$ and writes out the aligned PDB for 3D visualization.
   - `evaluate_prediction`: End-to-end evaluation pipeline accepting predicted and experimental PDB files and returning metrics, residue annotations, and superposed PDB.
2. **Plain-Language Verdict System**:
   - TM >= 0.90: `"Very accurate model (near-experimental resolution; correct fold and backbone)"`
   - 0.50 <= TM < 0.90: `"Correct overall fold (same general topology, minor deviations in loops or domains)"`
   - TM < 0.50: `"Different fold (structural topology does not match; model is incorrect or disordered)"`
3. **Biological & Algorithmic Documentation**:
   - Explains RMSD vs TM-score sensitivity to loop flexibility, why TM-score is length-independent, and explicitly documents the approximate nature of single-superposition GDT-TS versus iterative CASP GDT-TS.

## Real Test Results Summary
- Command: `.\.venv\Scripts\pytest.exe -v tests/test_stage_4.py`
- Result: **6 passed in 0.57s** (28/28 across full project test suite in 4.53s)
  - `test_self_comparison_sanity`: PASSED (self-comparison gives TM > 0.99, RMSD < 0.02 Å, GDT-TS > 99%)
  - `test_rotated_translated_sanity`: PASSED (rigid 60-degree rotation + translation preserves TM > 0.99 and RMSD < 0.05 Å)
  - `test_shuffled_coordinates_sanity`: PASSED (scrambled coordinates result in TM < 0.35, RMSD > 5 Å, and "Different fold" verdict)
  - `test_truncated_reference_sanity`: PASSED (50-residue domain fragment aligns cleanly with RMSD < 0.05 Å and expected length-normalized TM score)
  - `test_real_ubiquitin_evaluation`: PASSED (real AlphaFold DB model `afdb_P0CG48` vs experimental `1UBQ` gives TM = 0.954, RMSD = 0.92 Å, GDT-TS = 89.8%, "Very accurate model", and valid superposed PDB)
  - `test_metric_helpers_unit`: PASSED (verified exact GDT-TS percentage calculation and verdict categories)

## What is NOT TESTED
- Colab GPU-specific execution (not required for geometric evaluation).

## MANUAL ACTIONS FOR USER
None
