# Stage 2 Report: Benchmark Targets and Validation

## What Was Built
1. **Curated Benchmark Dataset (`config/targets.csv`)**:
   - Exactly 10 single-chain proteins, all under 500 residues.
   - Includes all 4 requested seed proteins:
     - `P0CG48` / `1UBQ` chain `A` (Ubiquitin, 76 residues)
     - `P00698` / `1LYZ` chain `A` (Hen egg white lysozyme C, 129 residues)
     - `P42212` / `1EMA` chain `A` (Green fluorescent protein GFP, 221 residues)
     - `P02185` / `1MBN` chain `A` (Sperm whale myoglobin, 153 residues)
   - Includes 3 diverse easy/intermediate proteins:
     - `P32081` / `1CSP` chain `A` (Cold shock protein B, 67 residues)
     - `P0AA25` / `2TRX` chain `A` (E. coli Thioredoxin 1, 108 residues)
     - `P61823` / `7RSA` chain `A` (Bovine Ribonuclease A, 124 residues)
   - Includes 3 recently released PDB entries (post-April 30, 2018 AlphaFold 2 training cutoff, `possibly_in_training_set = False`):
     - `P0DTC2` / `7BWJ` chain `E` (SARS-CoV-2 Spike RBD, 194 residues, released 2020-06-03)
     - `P0DTC9` / `7C22` chain `A` (SARS-CoV-2 Nucleocapsid CTD, 109 residues, released 2020-05-20)
     - `P36639` / `8A0T` chain `A` (Human MTH1/NUDT1, 154 residues, released 2023-09-13)
2. **Target Validator (`protein_app/validate_targets.py`)**:
   - `extract_pdb_chain_sequence`: Extracts 1-letter amino acid sequence and residue numbering strictly from C-alpha coordinates of the specified chain.
   - `compute_sequence_identity`: Performs semi-global sequence alignment (Biopython `PairwiseAligner` with query end gap penalties and free target end gaps).
   - Validates that:
     1. Protein length is < 500 residues.
     2. UniProt FASTA sequence downloads cleanly.
     3. RCSB experimental structure downloads cleanly and contains the chain.
     4. Sequence identity over the covered experimental region is >= 90% (all 10 targets achieved 98.8% to 100.0% identity).
     5. AlphaFold DB prediction exists, downloads, and contains valid pLDDT metrics.
3. **Beginner Biology Explanations**:
   - Explains amino acid residues, sequence identity percentage, and the importance of the April 30, 2018 AlphaFold 2 training cutoff for honest, unbiased evaluation.

## Real Test Results Summary
- Command: `.\.venv\Scripts\pytest.exe -v tests/test_stage_2.py`
- Result: **4 passed in 33.77s** (and 16/16 across full project test suite in 4.62s)
  - `test_targets_csv_structure`: PASSED (verified 10 targets, all 4 seeds, 3 recent post-training targets, all <500 residues)
  - `test_sequence_identity_unit`: PASSED (verified exact identity calculation and mismatch penalty)
  - `test_validate_target_below_threshold`: PASSED (verified strict failure when sequence identity falls below 90%)
  - `test_validate_all_benchmark_targets`: PASSED (validated, downloaded, and confirmed >=90% identity for all 10 benchmark targets)

## What is NOT TESTED
- Colab GPU-specific execution (not required for target curation/validation).

## MANUAL ACTIONS FOR USER
None
