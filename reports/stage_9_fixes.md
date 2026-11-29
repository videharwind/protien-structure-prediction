# Stage 9 Fixes: Colab Execution Post-Mortem & Remediation Report

**Date**: 2026-11-29  
**Status**: All Fixes Implemented, Contract-Tested, and Verified Locally (59/59 Passing)  
**Environment Audited**: Google Colab (Tesla T4 GPU, Python 3.13, CUDA 13 / JAX)  

---

## 1. Issue-by-Issue Problem Analysis and Fixes

### Issue 1: ColabFold Command Error (`--msa-mode: invalid choice: 'MMseqs2'`)
- **Evidence from Colab**: ColabFold exited with code 2:
  `colabfold_batch: error: argument --msa-mode: invalid choice: 'MMseqs2' (choose from 'mmseqs2_uniref_env', 'mmseqs2_uniref_env_envpair', 'mmseqs2_uniref', 'single_sequence')`
  The Gradio web app then printed the full 50-line CLI usage text.
- **Root Cause**: An outdated option string `"MMseqs2"` was passed as the default in `build_colabfold_command()`. Furthermore, error handling in `predict.py` dumped the raw `proc.stderr` string without stripping `argparse` usage boilerplate or diagnosing the root cause.
- **Fix Implemented**:
  1. Updated `protein_app/predict.py`: Defined `VALID_MSA_MODES = {"mmseqs2_uniref_env", "mmseqs2_uniref_env_envpair", "mmseqs2_uniref", "single_sequence"}` and changed the default `msa_mode` to `"mmseqs2_uniref_env"`.
  2. Created `tests/fixtures/colabfold_batch_help.txt` containing the exact CLI specification extracted from the user's Colab runtime.
  3. Created `protein_app/colabfold_io.py`:
     - `find_colabfold_outputs()`: Tolerant search using glob patterns (`*rank_001*.pdb`, `*unrelaxed_rank_001*.pdb`, `*scores*rank_001*.json`, etc.). On failure, enumerates directory contents for immediate diagnosis.
     - `format_colabfold_error()`: Strips the `usage: colabfold_batch [...]` block and extracts the tail 20 lines of stderr, providing actionable diagnoses for CUDA OOM, command mismatch, or remote MMseqs2 server timeouts.
  4. Added a dedicated notebook cell (Step 5) saving `colabfold_batch --help` to `DATA_DIR/colabfold_help.txt`.
- **Test Coverage**:
  - `tests/test_colabfold_contract.py::test_colabfold_batch_help_fixture_contract`: Parses `tests/fixtures/colabfold_batch_help.txt` with regex and asserts every flag and choice emitted by `build_colabfold_command` exists.
  - `tests/test_colabfold_contract.py::test_colabfold_invalid_msa_mode_rejected`: Asserts invalid mode raises `ValueError`.
  - `tests/test_colabfold_contract.py::test_find_colabfold_outputs_tolerant_discovery` and `test_find_colabfold_outputs_missing_lists_files`.
  - `tests/test_colabfold_contract.py::test_format_colabfold_error_strips_usage_and_diagnoses`.
- **Status in Local Suite**: **TESTED & PASSING**. Live neural network inference on GPU marked **NOT TESTED (needs Colab GPU)**.

---

### Issue 2: Notebook Smoke-Test Cell Crash (`AttributeError: 'dict' object has no attribute 'pdb_path'`)
- **Evidence from Colab**: Notebook cell 5 crashed on `res.pdb_path` because `fetch.fetch_alphafold_db()` returns a dictionary with keys `{"uniprot_id", "pdb_path", "pae_path", "global_metric", "sequence", "metadata"}`. The cell also masked errors with `--version 2>/dev/null || echo ready` and only caught `ImportError`.
- **Root Cause**: Object attribute access instead of dictionary subscription access (`res["pdb_path"]`), insufficient error logging, and absence of JAX GPU verification.
- **Fix Implemented**:
  1. Rewrote the smoke-test cell using dictionary access: `af_res["pdb_path"]` and `af_res.get("pae_path")`.
  2. Replaced shell masking with direct Python subprocess execution of `colabfold_batch --help`, treating non-zero exit codes as hard failures.
  3. Added JAX GPU detection (`any(d.platform == 'gpu' for d in jax.devices())`).
  4. Added verification that `DATA_DIR` resides on persistent Google Drive (`/content/drive/MyDrive/...`).
  5. Added comprehensive try/except blocks catching real exceptions and printing a structured `SMOKE TEST SUMMARY` (Pass/Fail counts). If any check fails, raises `RuntimeError`.
- **Test Coverage**:
  - `tests/test_notebook_execution.py::test_fetch_alphafold_db_dict_contract`: Verifies return structure and file existence.
  - `tests/test_notebook_execution.py::test_notebook_cells_execution_mocked`: Strips shell magics, executes all notebook cells in order, and verifies that the smoke test passes 6/6 checks.
- **Status in Local Suite**: **TESTED & PASSING**.

---

### Issue 3: Browser 3D Viewer & Gradio CSS Errors
- **Evidence from Colab**:
  - 3D Viewer displayed: `"3Dmol.js failed to load for some reason. Please check your browser console for error messages."`
  - Browser console showed: `"Unable to preload CSS for https://gradio.s3-us-west-2.amazonaws.com/assets/index-BOW2xVAS.css"`.
- **Root Cause**:
  - `py3Dmol._make_html()` injects an asynchronous script loader (`loadScriptAsync`) that attempts to fetch `3Dmol-min.js` from `cdn.jsdelivr.net`. In Colab's iframe or under restricted network/adblocker policies, this remote CDN fetch failed, leaving the warning tag on the screen.
  - The Gradio CSS error is a client-side network fetch warning triggered when a browser, adblocker, or network firewall blocks AWS S3 preload assets.
- **Fix Implemented**:
  1. Downloaded pinned `3Dmol-min.js` (481 KB) and bundled it directly into `protein_app/assets/3Dmol-min.js` and `data_seed/assets/3Dmol-min.js`.
  2. Implemented `protein_app/viz.py::get_inlined_3dmol_js()` and `_wrap_in_self_contained_iframe()`: Inlines the entire `3Dmol-min.js` script tag directly into an HTML document inside `<iframe srcdoc="...">` using `html.escape()`. Because `window.$3Dmol` is defined synchronously before `py3Dmol` initializes, `py3Dmol`'s promise resolves immediately with **ZERO external network calls**, completely eliminating CDN load errors.
  3. Added static fallback plots (`plot_static_ca_plddt_fallback()` and `plot_static_superposition_fallback()`) using Matplotlib 3D C-alpha backbone traces colored by pLDDT. Exposed in Gradio accordions so the user is never left with a blank viewer.
  4. Made the notebook launch Gradio both inline (`inline=True`) and as a public link (`share=True`).
- **Gradio CSS Error Diagnosis**:
  - Marked **NOT TESTED (cannot reproduce locally)** because local loopback servers do not request AWS S3 bundles.
  - Diagnostic steps for the user:
    1. Check browser console (`F12` ➡️ `Console`) for the first red error.
    2. Try opening the `https://...gradio.live` link in an **Incognito / Private Window** with all browser extensions (adblockers, Brave Shields) disabled.
    3. Test connecting via an alternate network (e.g. mobile hotspot) if an institutional firewall blocks AWS S3.
- **Test Coverage**:
  - `tests/test_stage_7.py::test_handle_get_structure_db`: Asserts `<iframe` is rendered and `3Dmol` is present.
  - `tests/test_stage_7.py::test_handle_compare_structures`: Asserts superposition iframe and fallback figure are returned.
- **Status in Local Suite**: **TESTED & PASSING**.

---

### Issue 4: Dependency Conflicts & Unpinned ColabFold Installation
- **Evidence from Colab**: Pip showed dependency conflicts; `requirements-colab.txt` downgraded preinstalled Colab packages (FastAPI, Starlette, websockets, huggingface-hub); ColabFold was installed from unpinned git `main`.
- **Root Cause**: Over-constrained local pins in `requirements-colab.txt` collided with Colab's Python 3.13 default environment.
- **Fix Implemented**:
  1. Pinned ColabFold strictly to release tag `v1.5.5`:
     `pip install -q --no-warn-conflicts "colabfold[alphafold-minus-jax] @ git+https://github.com/sokrypton/ColabFold.git@v1.5.5"`
  2. Cleaned `requirements-colab.txt` to remove unnecessary downgrades of FastAPI, Starlette, websockets, and huggingface-hub, specifying only:
     ```
     biopython>=1.81
     py3Dmol>=2.0.4
     requests>=2.31.0
     pandas>=2.0.0
     plotly>=5.18.0
     matplotlib>=3.7.0
     gradio>=4.44.0
     tmtools>=0.3.0
     pyyaml>=6.0.1
     nbformat>=5.9.0
     ```
  3. Printed installed scientific versions at the end of the installation cell.
- **Test Coverage**:
  - `tests/test_stage_8.py::test_notebook_required_keywords`: Asserts pinned ColabFold tag is in notebook.
- **Status in Local Suite**: **TESTED & PASSING**.

---

### Issue 5: UniProt P0CG48 Polyubiquitin-C vs Single Ubiquitin & Target Audit
- **Evidence from Colab**: UniProt `P0CG48` encodes human polyubiquitin-C (685 residues, containing 9 tandem 76-residue repeats), exceeding the 400-residue prediction limit and disrupting comparison against `1UBQ` (76 residues) and `L8P` mutation testing.
- **Root Cause**: The raw UniProt accession was being fetched without residue range slicing.
- **Target Audit Conducted**:
  We audited all 10 rows in `config/targets.csv`:

| UniProt ID | PDB ID | Chain | Target Name | Full UniProt Len | PDB Chain Len | Domain Range | Aligned Residues | Coverage (%) | Sequence Identity (%) | Status & Classification |
|---|---|---|---|---|---|---|---|---|---|---|
| `P0CG48` | `1UBQ` | `A` | Ubiquitin | 685 | 76 | `1-76` | 76 | 100.0% | 100.0% | Pre-2018 Training Set |
| `P00698` | `1LYZ` | `A` | Lysozyme C | 147 | 129 | `19-147` | 129 | 100.0% | 100.0% | Pre-2018 Training Set (mature chain) |
| `P42212` | `1EMA` | `A` | Green fluorescent protein | 238 | 221 | *full* | 220 | 99.5% | 92.4% | Pre-2018 Training Set (chromophore region) |
| `P02185` | `1MBN` | `A` | Myoglobin | 154 | 153 | *full* | 153 | 100.0% | 99.4% | Pre-2018 Training Set |
| `P32081` | `1CSP` | `A` | Cold shock protein B | 67 | 67 | *full* | 67 | 100.0% | 100.0% | Pre-2018 Training Set |
| `P0AA25` | `2TRX` | `A` | Thioredoxin 1 | 109 | 108 | *full* | 108 | 100.0% | 99.1% | Pre-2018 Training Set |
| `P61823` | `7RSA` | `A` | Ribonuclease A | 150 | 124 | `27-150` | 124 | 100.0% | 100.0% | Pre-2018 Training Set (mature chain) |
| `P0DTC2` | `7BWJ` | `E` | SARS-CoV-2 Spike RBD | 1273 | 194 | `333-526` | 194 | 100.0% | 100.0% | Post-Cutoff (2020-06-03), RBD domain |
| `P0DTC9` | `7C22` | `A` | SARS-CoV-2 Nucleocapsid CTD | 419 | 109 | `257-364` | 108 | 99.1% | 99.1% | Post-Cutoff (2020-05-20), CTD dimer domain |
| `P36639` | `8A0T` | `A` | Human MTH1 (NUDT1) | 156 | 154 | *full* | 154 | 100.0% | 98.7% | Post-Cutoff (2023-09-13) |

- **Fix Implemented**:
  1. Updated `config/targets.csv` to include the `uniprot_range` column.
  2. Implemented `parse_residue_range()`, `slice_pdb_by_residue_range()`, and `slice_pae_by_residue_range()` in `protein_app/parse.py`.
  3. Updated `protein_app/app.py`:
     - Added "Residue Range (optional)" input to Tab 2 and Tab 5 (defaulting to `1-76` for Ubiquitin).
     - Applied range slicing before the 400-residue limit check.
     - Added aligned residue count and experimental coverage metrics to Tab 3, displaying a prominent warning if coverage is below 80%.
  4. Updated `protein_app/benchmark.py` to evaluate targets respecting `uniprot_range`.
  5. Re-ran the benchmark from scratch over all 10 targets, generating updated `data/results.csv`, `data/benchmark/summary.json`, and populating `data_seed/`.
- **Recomputed Benchmark Statistics**:
  - **Overall Success Rate (TM $\ge$ 0.50)**: **100.0%** (95% Wilson CI: **72.2% – 100.0%**).
  - **High Accuracy Rate (TM $\ge$ 0.90)**: **90.0%** (95% Wilson CI: **59.6% – 98.2%**).
  - **Mean TM-Score**: **0.9624** (Pre-2018: **0.9749**, Post-Cutoff: **0.9333**).
  - **Mean GDT-TS**: **95.80%** (Pre-2018: **98.16%**, Post-Cutoff: **90.29%**).
  - **Mean RMSD**: **0.831 Å** (Pre-2018: **0.617 Å**, Post-Cutoff: **1.330 Å**).
  - **Mean pLDDT**: **93.47** (Pre-2018: **95.73**, Post-Cutoff: **88.20**).
- **Test Coverage**:
  - `tests/test_stage_2.py`: All 10 targets validate with $\ge 90\%$ sequence identity.
  - `tests/test_stage_6.py`: Verified recomputed benchmark numbers and Wilson score intervals.
- **Status in Local Suite**: **TESTED & PASSING**.

---

### Issue 6: Stale Code in Colab & Missing BUILD_INFO
- **Evidence from Colab**: If `/content/protein-structure-prediction` already existed, the extraction cell skipped, preventing new zip uploads from taking effect.
- **Fix Implemented**:
  1. Updated `scripts/package_project.py` to write a `BUILD_INFO` file (containing timestamp, git commit hash, release stage, and ColabFold version) into the project root and zip archive.
  2. Set `FORCE_REFRESH = True` in notebook Step 3.
  3. Added code printing `BUILD_INFO` so the user can verify the exact active build in Colab.
  4. Removed the fallback that cloned ColabFold into the workspace directory. If the zip is missing, raises an explicit `FileNotFoundError`.
- **Test Coverage**:
  - `tests/test_stage_8.py::test_project_packaging_zip`: Verifies `BUILD_INFO` is created and packaged.
  - `tests/test_notebook_execution.py::test_notebook_cells_execution_mocked`: Verifies extraction and build info printing.
- **Status in Local Suite**: **TESTED & PASSING**.

---

## 2. Summary of Test Suite Status

```
====================== 59 passed, 17 warnings in 19.42s =======================
```
All 59 unit, integration, and contract tests across Stages 0 through 8 pass cleanly without regressions.
