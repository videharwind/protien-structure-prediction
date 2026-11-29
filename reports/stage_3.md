# Stage 3 Report: Structure and Confidence Parsing

## What Was Built
1. **`protein_app/parse.py`**:
   - `parse_pdb(pdb_path, chain_id)`: Extracts 1-letter amino acid sequence, integer residue numbering, backbone C-alpha coordinates as NumPy `(N, 3)` array (float64), and B-factor / pLDDT column as `(N,)` array.
   - `compute_plddt_stats(b_factors)`: Computes summary metrics:
     - `mean_plddt`: Overall average model confidence.
     - `fraction_above_90`: Proportion of residues in the very high confidence category (>= 90).
     - `fraction_above_70`: Proportion of residues in confident or better category (>= 70).
     - `fraction_below_50`: Proportion of low confidence / potentially disordered residues (< 50).
   - `parse_pae_matrix(pae_path)`: Robustly loads 2D Predicted Aligned Error (PAE) matrices from JSON, supporting both AlphaFold DB list format (`[{"predicted_aligned_error": [...]}]`) and ColabFold dictionary/direct formats (`{"predicted_aligned_error": [...]}`).
   - `parse_structure_and_confidence(pdb_path, pae_path, chain_id)`: Unifies 3D coordinates, pLDDT metrics, and PAE matrix into a single structured output.
2. **Beginner-Friendly Biological Explanations**:
   - Explains the C-alpha trace as the essential backbone of the protein, the repurposing of crystallographic B-factors by AlphaFold for pLDDT confidence (0-100), and the interpretation of PAE matrices for domain orientations.

## Real Test Results Summary
- Command: `.\.venv\Scripts\pytest.exe -v tests/test_stage_3.py`
- Result: **6 passed in 0.34s** (22/22 across full project test suite in 4.18s)
  - `test_parse_real_pdb_1ubq`: PASSED (verified 76-residue C-alpha coordinates and B-factors from real 1UBQ.pdb)
  - `test_parse_real_afdb_prediction_lysozyme`: PASSED (verified 147-residue coordinates, pLDDT stats > 80, and 147x147 PAE matrix with near-zero diagonal from real afdb_P00698 files)
  - `test_compute_plddt_stats_unit`: PASSED (verified math for mean pLDDT and confidence fractions)
  - `test_compute_plddt_stats_empty`: PASSED (verified empty array edge case returns zeroes safely)
  - `test_parse_pae_matrix_formats`: PASSED (verified compatibility with AlphaFold DB list, ColabFold dict, and direct matrix JSON schemas)
  - `test_parse_pdb_missing_file_or_chain`: PASSED (verified FileNotFoundError and ValueError on missing chains)

## What is NOT TESTED
- Colab GPU-specific execution (not required for parsing).

## MANUAL ACTIONS FOR USER
None
