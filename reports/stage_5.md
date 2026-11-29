# Stage 5 Report: Prediction Module

## What Was Built
1. **`protein_app/predict.py`**:
   - `validate_sequence(raw_sequence)`: Strips FASTA headers, trims whitespace/digits, converts to uppercase, strictly enforces the 20 standard amino acid alphabet (`ACDEFGHIKLMNPQRSTVWY`), and validates length between 20 and 400 residues with friendly error messages.
   - `apply_mutation_and_truncation(sequence, mutation, truncation)`:
     - Point mutation engine: Parses substitutions like "L8P", checks that residue 8 in the wild-type matches the specified original amino acid ('L'), validates the new amino acid, and updates the sequence.
     - Truncation engine: Slices sequence to 1-based inclusive range (e.g. "1-60").
   - `compute_prediction_cache_key`: Generates deterministic 16-character SHA256 hex digest based on sequence, model count, recycling count, and MSA mode.
   - `build_colabfold_command`: Constructs official `colabfold_batch` CLI command with `--num-models 1`, `--num-recycle 3`, `--msa-mode MMseqs2`.
   - `predict_structure`:
     - Checks cache for precomputed PDB and scores.
     - Manages stub predictor mode when `PREDICTOR=stub` (generating synthetic 3D alpha-helix trace and valid PAE matrix for local development).
     - Gated by GPU detection: strictly refuses stub execution if a GPU is detected (per Working Rule 4).
     - When run without a GPU and without stub mode, raises a friendly `RuntimeError` explaining that live AlphaFold prediction runs in Google Colab with GPU acceleration.
2. **ColabFold Setup Verified**:
   - Researched and confirmed the current official ColabFold installation syntax:
     `pip install -q --no-warn-conflicts 'colabfold[alphafold-minus-jax] @ git+https://github.com/sokrypton/ColabFold'`

## Real Test Results Summary
- Command: `.\.venv\Scripts\pytest.exe -v tests/test_stage_5.py`
- Result: **9 passed in 0.32s** (37/37 across full project test suite in 4.51s)
  - `test_validate_sequence_valid`: PASSED (FASTA header stripping, whitespace removal, uppercase conversion)
  - `test_validate_sequence_invalid_characters`: PASSED (detected and rejected non-standard amino acid characters)
  - `test_validate_sequence_length_bounds`: PASSED (enforced 20 to 400 residue bounds)
  - `test_apply_mutation_and_truncation`: PASSED (tested L8P substitution, wild-type mismatch check, truncation range)
  - `test_compute_prediction_cache_key`: PASSED (verified SHA256 determinism across identical and modified inputs)
  - `test_build_colabfold_command`: PASSED (verified CLI argument construction for colabfold_batch)
  - `test_stub_predictor_execution`: PASSED (verified synthetic PDB and scores JSON generation and parsing)
  - `test_stub_predictor_refused_on_gpu`: PASSED (verified stub mode is strictly refused on GPU systems per Rule 4)
  - `test_missing_colabfold_raises_clear_error`: PASSED (verified clear error message directing user to Colab GPU)

## What is NOT TESTED
- **NOT TESTED (needs Colab GPU)**: Live execution of `colabfold_batch` and neural network inference (requires Colab GPU and ColabFold installation; tested command construction, cache keys, and stub mode locally).

## MANUAL ACTIONS FOR USER
None
