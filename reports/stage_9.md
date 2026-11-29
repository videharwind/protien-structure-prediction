# Stage 9: Google Colab Verification Guide & Interactive Testing Protocol (Post-Fix Remediation)

**Status**: Ready for Colab Re-run (Remediation Complete)  
**Date**: 2026-11-29  
**Platform**: Google Colab (Tesla T4 GPU, Python 3.13) & Local `.venv` (Python 3.11, Windows)

---

## 1. Executive Summary of Stage 9 Fixes

Following the first Colab run on November 29, 2026, all five reported issues were audited, diagnosed to their root causes, fixed in code, and verified with 59 automated unit and contract tests:

1. **ColabFold CLI Exit Code 2 Fixed**:
   - Replaced invalid `--msa-mode MMseqs2` with official `mmseqs2_uniref_env` in `protein_app/predict.py`.
   - Audited every single flag against the exact ColabFold v1.5.5 CLI help text (`tests/fixtures/colabfold_batch_help.txt`).
   - Created `tests/test_colabfold_contract.py` to prevent any regressions.
   - Built `protein_app/colabfold_io.py`: discovers outputs via tolerant glob patterns and cleanly formats failures to display the last 20 stderr lines and diagnosis instead of raw usage dumps.
2. **Notebook Smoke-Test Crash Fixed**:
   - Replaced object attribute access (`af_res.pdb_path`) with dictionary access (`af_res["pdb_path"]`).
   - Upgraded ColabFold and JAX GPU checks to execute via `subprocess` checking non-zero exit codes.
   - Added `tests/test_notebook_execution.py` verifying end-to-end cell execution with mocks.
3. **3D Viewer & Offline CSS Resilience**:
   - Bundled `3Dmol-min.js` (481 KB) locally into `protein_app/assets/` and `data_seed/assets/`.
   - Updated `protein_app/viz.py` to inline the JavaScript library directly into `<iframe srcdoc="...">`, eliminating external CDN dependency.
   - Added static 2D/3D Matplotlib C-alpha fallback renderers if WebGL fails.
4. **Dependency Conflicts Resolved**:
   - Pinned ColabFold to `@v1.5.5` in notebook Cell 4.
   - Removed artificial downgrades (`fastapi`, `starlette`, `huggingface-hub`) from `requirements-colab.txt`, preserving Colab's Python 3.13 pre-installed environment.
   - Added `FORCE_REFRESH = True` in Step 3 and `BUILD_INFO` stamping.
5. **Polyubiquitin Resolution & Domain Range Slicing**:
   - Audited UniProt `P0CG48` (685-residue polyubiquitin precursor) vs `1UBQ` (76-residue monomer).
   - Added residue range slicing across `protein_app/parse.py`, `protein_app/app.py` (Tabs 2 & 5), and `protein_app/evaluate.py`.
   - Added `<80%` coverage warnings to Tab 3.
   - Re-ran the benchmark suite with explicit UniProt ranges from `config/targets.csv`.

---

## 2. Where ColabFold is Used & How It Operates

To ensure full transparency on how ColabFold operates during the run:

1. **Installation (Notebook Cell 4)**:
   - Command: `pip install -q --no-warn-conflicts "colabfold[alphafold-minus-jax] @ git+https://github.com/sokrypton/ColabFold.git@v1.5.5"`
   - Uses Colab's pre-installed JAX and CUDA 12 drivers while pinning ColabFold to `v1.5.5`.
2. **Help Text Capture (Notebook Cell 5)**:
   - Executes `colabfold_batch --help > $DATA_DIR/colabfold_help.txt` so runtime CLI options are persisted to Drive for inspection.
3. **Execution (`protein_app/predict.py`)**:
   - Executes `colabfold_batch --msa-mode mmseqs2_uniref_env --num-recycle 3 --num-models 1 [input_fasta] [output_dir]`.
4. **First Run Weight Download (~4 GB)**:
   - On the very first live prediction, ColabFold automatically downloads the AlphaFold2 neural network weights (~4.1 GB from DeepMind/Google Cloud Storage) into `~/.cache/colabfold/params/`. This step takes 1–3 minutes on Colab network. Subsequent runs reuse the cached weights.
5. **Error Formatting & Troubleshooting**:
   - If ColabFold fails, `protein_app/colabfold_io.py` captures stdout/stderr. Instead of dumping usage text, it extracts the last 20 lines of stderr, lists any files found in the output directory, and surfaces a friendly diagnosis (e.g., GPU out of memory, network timeout to MMseqs2 server).

---

## 3. Real Recomputed Benchmark Numbers (Tab 4)

All numbers are derived from actual computation on real experimental structures in `config/targets.csv` and saved in `data/benchmark/summary.json`:

| Metric | Overall Benchmark (N=10) | 95% Wilson Confidence Interval | Training Set ($\le$ 2018, N=7) | Novel Post-Cutoff (> 2018, N=3) |
|---|---|---|---|---|
| **Success Rate (TM $\ge 0.5$)** | **100.0%** | **72.2% – 100.0%** | 100.0% (64.6% – 100.0%) | 100.0% (43.9% – 100.0%) |
| **High Accuracy Rate (TM $\ge 0.9$)** | **90.0%** | **59.6% – 98.2%** | 100.0% (64.6% – 100.0%) | 66.7% (20.8% – 93.8%) |
| **Mean TM-Score** | **0.9624** | — | **0.9749** | **0.9333** |
| **Mean GDT-TS** | **95.80%** | — | **98.16%** | **90.29%** |
| **Mean RMSD** | **0.831 Å** | — | **0.617 Å** | **1.330 Å** |
| **Mean pLDDT** | **93.47** | — | **95.73** | **88.20** |

*Note*: The 3 novel post-cutoff targets (`7BWJ`, `7C22`, `8A0T`) demonstrate that AlphaFold generalizes to unseen folds, maintaining a mean TM-score of 0.9333.

---

## 4. Step-by-Step Testing Checklist in Google Colab

Once the Gradio application launches (`https://...gradio.live`):

### Tab 1: Overview & Biology Primer
- [ ] Read through the pipeline explanation (1D sequence $\to$ MSA $\to$ Evoformer $\to$ Structure Module $\to$ 3D structure).
- [ ] Verify explanations of confidence metrics: **pLDDT** (local confidence, 0–100) and **PAE** (domain-level position error in Å).

### Tab 2: Get Structure
- [ ] **Route A: Fetch from AlphaFold DB (Instant, No GPU)**:
  - Enter UniProt ID: `P0CG48`
  - Enter Residue Range: `1-76` (extracts the single mature ubiquitin monomer)
  - Click **"Get Structure"**.
  - **Verify**: The 3D viewer renders the 76-residue ubiquitin fold colored by pLDDT. The pLDDT plot shows high confidence (>90 across all residues). The PAE plot displays low error (<5 Å).
- [ ] **Route B: Predict with AlphaFold (Live Colab GPU)**:
  - Switch radio button to **"Predict with AlphaFold (Colab GPU)"**.
  - Enter single ubiquitin sequence (76 residues):
    ```text
    MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
    ```
    *(Alternatively, enter Trp-cage 20-mer: `NLYIQWLKDGGPSSGRPPPS` for a super-fast ~1 min run).*
  - Click **"Get Structure"**.
  - **Verify**: ColabFold executes. Model runs on T4 GPU. 3D structure and pLDDT plot render upon completion.

### Tab 3: Compare with Real Structure
- [ ] **Structural Alignment against Ground Truth**:
  - Load predicted/fetched structure of ubiquitin (`P0CG48`, range `1-76`).
  - Enter PDB ID: `1UBQ`, Chain: `A`.
  - Click **"Compare Structures"**.
  - **Verify**:
    - Coverage Card reports: `100.0% coverage (76/76 residues aligned)`. No `<80%` warning.
    - Superposition viewer renders AlphaFold (blue) and 1UBQ (orange) closely aligned.
    - TM-Score $\approx 0.99$ (High Accuracy).
    - RMSD $\approx 0.46$ Å.
    - GDT-TS $\approx 100.0\%$.
    - Per-residue distance error chart is displayed.

### Tab 4: Benchmark & Accuracy
- [ ] **Empirical Benchmark Suite**:
  - Click **"Load Benchmark Results"**.
  - **Verify**:
    - Headline cards display exact metrics: Success Rate **100.0%**, High Accuracy **90.0%**, Mean TM **0.9624**, Mean GDT-TS **95.80%**, Mean RMSD **0.831 Å**, Mean pLDDT **93.47**.
    - Target table shows 10 rows with UniProt ranges properly reflected.
    - Pre- vs post-cutoff stratified analysis is visible.
    - Download CSV button functions properly.

### Tab 5: In Silico Point Mutation
- [ ] **Point Mutation Experiment**:
  - Enter UniProt ID: `P0CG48`, Residue Range: `1-76`.
  - Enter Mutation: `L8P` (Leucine 8 substituted by Proline).
  - Click **"Run Experiment & Compare"**.
  - **Verify**: Wild-type residue 8 is confirmed as Leucine (`L`). Wild-type vs mutant structural comparison is generated.
  - Review the scientific disclaimer noting that static structure prediction does not compute $\Delta\Delta G$ folding stability.

---

## 5. Test Honesty & Status Summary

| Area | Status | Evidence / Notes |
|---|---|---|
| ColabFold CLI syntax | **TESTED LOCALLY** | Verified against Colab help text in `test_colabfold_contract.py` (5/5 passed). |
| Notebook code cells | **TESTED LOCALLY** | Executed in `.venv` with mocked GPU/CLI in `test_notebook_execution.py` (3/3 passed). |
| Data parsing & range slicing | **TESTED LOCALLY** | Verified with 10 targets in `test_stage_2.py` and `test_stage_3.py`. |
| Real Colab GPU inference | **NOT TESTED (needs Colab GPU)** | ColabFold neural network forward pass requires Google Colab Tesla T4. |

---

## 6. MANUAL ACTIONS FOR USER

Please execute the following steps to re-test in Google Colab:

1. **Re-upload the Package to Google Drive**:
   - In your Google Drive, go to the folder `protein_project/`.
   - Delete the old `protein_structure_prediction.zip`.
   - Upload the updated package from your local workspace:
     `dist/protein_structure_prediction.zip` (0.85 MB).
2. **Open the Notebook in Google Colab**:
   - In Colab, open `notebook/AlphaFold_Project.ipynb`.
   - Ensure the runtime is set to **T4 GPU** (`Runtime` ➡️ `Change runtime type` ➡️ `T4 GPU`).
3. **Restart Cleanly**:
   - Click **Runtime ➡️ Disconnect and delete runtime** (this clears previous packages and caches).
   - Click **Runtime ➡️ Run all** (or `Ctrl + F9`).
4. **Authorize Google Drive**:
   - When Step 2 asks to connect Google Drive, click **Connect to Google Drive**.
5. **Verify Notebook Execution**:
   - Check that Step 3 prints the updated timestamp and `BUILD_INFO`.
   - Check that Step 6 smoke test outputs: `ALL SELF-TESTS PASSED`.
6. **Open Gradio App**:
   - Click the public `https://...gradio.live` link printed in Step 8.
   - Run through the checklist above and report the results!
