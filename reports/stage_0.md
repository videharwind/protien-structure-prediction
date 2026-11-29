# Stage 0 Report: Scaffolding and Environment

## What Was Built
1. **Virtual Environment & OS Detection**:
   - Detected Windows OS and Python 3.11 (`C:\Users\videh\AppData\Local\Programs\Python\Python311\python.exe`).
   - Created project virtual environment `.venv`.
   - Installed `sitecustomize.py` in site-packages to ensure IPv4 DNS resolution precedence, preventing socket hang on local network configurations where IPv6 default route is unroutable.
2. **Pinned Requirements**:
   - `requirements-local.txt` created with pinned versions including `biopython>=1.81`, `numpy>=1.24.0`, `pandas>=2.0.0`, `scipy>=1.10.0`, `requests>=2.31.0`, `plotly>=5.18.0`, `py3Dmol>=2.0.4`, `huggingface-hub<0.26.0`, `gradio>=4.0.0,<5.0.0`, `gradio_client>=0.10.0`, `tmtools>=0.3.0`, `pytest>=7.4.0`, `pyyaml>=6.0.1`, `nbformat>=5.9.0`.
   - `requirements-colab.txt` created with Colab-compatible dependencies.
   - Tested installation of `tmtools` wheel on Windows: compiled binary wheel `tmtools-0.3.0-cp311-cp311-win_amd64.whl` successfully installed and validated.
3. **Project Directory Scaffolding**:
   - Created folder hierarchy:
     - `notebook/`
     - `protein_app/`
     - `config/`
     - `data_seed/`
     - `data/` (and subdirectories: `cache`, `predictions`, `structures`, `benchmark`)
     - `tests/`
     - `scripts/`
     - `reports/`
4. **Configuration Module (`protein_app/config.py`)**:
   - `IS_COLAB` detection via `"google.colab" in sys.modules`.
   - `DATA_DIR` dynamic routing: `./data` locally, `/content/drive/MyDrive/protein_project/data` in Colab.
   - Pinned random seed (`RANDOM_SEED = 42`).
   - Network timeout (`REQUEST_TIMEOUT_SECONDS = 30`) and retries (`MAX_NETWORK_RETRIES = 3`).
   - Sequence length constraints (20 to 400 amino acids) and standard amino acid set.
   - Stub predictor guard (`is_stub_mode()`): only activated if `PREDICTOR=stub` and strictly raises `RuntimeError` if a GPU is detected.

## Real Test Results Summary
- Command: `.\.venv\Scripts\pytest.exe -v tests/test_stage_0.py`
- Result: **4 passed in 7.29s**
  - `test_core_imports`: PASSED (all required modules imported cleanly)
  - `test_tmtools_functionality`: PASSED (aligned 4-residue coordinate traces with TM-score > 0.99)
  - `test_config_paths`: PASSED (verified directories and local DATA_DIR resolution)
  - `test_stub_mode_behavior`: PASSED (verified PREDICTOR env var activation and GPU rejection)

## What is NOT TESTED
- Colab-specific execution and Google Drive mount (requires Google Colab runtime).
- Real CUDA GPU detection (no GPU on local machine; verified fallback logic).

## MANUAL ACTIONS FOR USER
None
