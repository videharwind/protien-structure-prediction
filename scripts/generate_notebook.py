"""Colab notebook generator script.

Constructs `notebook/AlphaFold_Project.ipynb` programmatically using `nbformat`.
Each code cell is preceded by an accessible, plain-language markdown cell explaining
biological concepts (amino acids, tertiary fold, pLDDT, RMSD, TM-score) and AI workflows.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def generate_colab_notebook(output_path: Path | None = None) -> Path:
    """Generate the complete AlphaFold coursework Colab notebook."""
    if output_path is None:
        root = Path(__file__).resolve().parent.parent
        output_path = root / "notebook" / "AlphaFold_Project.ipynb"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {
            "name": "AlphaFold_Project.ipynb",
            "provenance": [],
            "toc_visible": True,
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12",
        },
    }

    cells = []

    # -------------------------------------------------------------
    # Title & Introduction
    # -------------------------------------------------------------
    intro_md = """# 🧬 Protein Structure Prediction with AlphaFold
### Coursework Project in Applied AI & Structural Bioinformatics
**Interactive Web Application & Empirical Benchmark Suite**

---

### What is this project about?
Proteins are the microscopic molecular machines that perform virtually all essential functions in living cells — from digesting food (enzymes) and fighting viruses (antibodies) to carrying oxygen in red blood cells (hemoglobin).

A protein begins as a **linear sequence of amino acids** (chemical building blocks represented by 20 single-letter codes like `M`, `A`, `L`, `K`). To become functional, this chain must spontaneously twist and fold into a precise **three-dimensional shape (tertiary structure)**. For over 50 years, predicting a protein's 3D shape solely from its 1D genetic sequence was considered one of biology's greatest grand challenges ("the protein folding problem").

In 2020, DeepMind introduced **AlphaFold**, an AI system that achieves near-atomic experimental accuracy. This notebook launches an **interactive Gradio web application** that lets you:
1. **Predict structures in real time** on a Google Colab GPU using **ColabFold** (powered by fast MMseqs2 multiple sequence alignment and JAX neural network execution).
2. **Retrieve precomputed structures instantly** from the 200-million-structure AlphaFold Database (EMBL-EBI).
3. **Compare predictions against experimental ground-truth structures** determined by X-ray crystallography or Cryo-EM from the Protein Data Bank (RCSB PDB).
4. **Evaluate accuracy mathematically** using length-normalized TM-score, RMSD (in Ångströms), approximate GDT-TS, and per-residue distance error profiles.
5. **Explore in silico mutations** (such as `L8P` for Ubiquitin) to test structural resilience.

---
### Notebook Workflow Overview
```
[Step 1: JAX/GPU Check] ──> [Step 2: Drive Mount] ──> [Step 3: Code Retrieval]
                                                              │
[Step 6: Smoke Test] <── [Step 5: Export Help] <── [Step 4: Dependency Install]
         │
[Step 7: Seed Benchmark] ──> [Step 8: Launch Gradio App (Inline + Public Link)]
```
"""
    cells.append(nbf.v4.new_markdown_cell(intro_md))

    # -------------------------------------------------------------
    # Step 1: Check GPU & JAX
    # -------------------------------------------------------------
    cell_1_md = """## 🖥️ Step 1: Verify Hardware Accelerator (GPU) & JAX Environment

### Why do we need a GPU?
AlphaFold's neural network consists of the **Evoformer** (which uses axial attention mechanisms to extract co-evolutionary patterns from sequence alignments) and a **Structure Module** (which uses invariant point attention to iteratively place 3D backbone frames in Euclidean space). ColabFold executes these neural network computations using Google's **JAX** deep learning framework.

Executing these attention matrices on a CPU can take hours per protein, but takes just a few minutes on an NVIDIA GPU (e.g. Tesla T4).

*Note: If no GPU is found, enable it via **Runtime > Change runtime type > Hardware accelerator > T4 GPU**.*"""
    cells.append(nbf.v4.new_markdown_cell(cell_1_md))

    cell_1_code = """# Check if an NVIDIA GPU is attached and visible to JAX and the operating system
import sys
import subprocess

print("Python version:", sys.version.split()[0])

# 1. Run nvidia-smi to verify GPU driver
print("\\n--- NVIDIA System Management Interface (nvidia-smi) ---")
try:
    ret = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    if ret.returncode == 0:
        print(ret.stdout)
    else:
        print("nvidia-smi returned non-zero code. Trying shell magic:")
        !nvidia-smi
except Exception as e:
    print(f"nvidia-smi check notice: {e}")

# 2. Check JAX device detection (ColabFold uses JAX)
print("\\n--- JAX Accelerator Verification ---")
try:
    import jax
    jax_devices = jax.devices()
    print("JAX version:", jax.__version__)
    print("JAX detected devices:", jax_devices)
    has_gpu = any(d.platform == "gpu" for d in jax_devices)
    if has_gpu:
        print("✅ JAX GPU accelerator is active and ready for neural network inference!")
    else:
        print("⚠️ WARNING: JAX does not see a GPU (platform is CPU).")
        print("Live AlphaFold predictions will be slow or disabled. Go to Runtime > Change runtime type > T4 GPU.")
except ImportError:
    print("Notice: JAX not imported yet. It will be verified during dependency installation.")"""
    cells.append(nbf.v4.new_code_cell(cell_1_code))

    # -------------------------------------------------------------
    # Step 2: Mount Google Drive
    # -------------------------------------------------------------
    cell_2_md = """## 💾 Step 2: Connect Google Drive for Persistent Storage

### Why connect Google Drive?
Google Colab runtimes are temporary virtual machines. When a session disconnects or times out, locally stored files are discarded.

By mounting Google Drive, we store downloaded experimental PDB files, AlphaFold DB models, and benchmark evaluation outputs in `/content/drive/MyDrive/protein_project/data`. When you restart or return later, your cached computations remain immediately available."""
    cells.append(nbf.v4.new_markdown_cell(cell_2_md))

    cell_2_code = """import os
import sys
from pathlib import Path

# Detect if we are running inside Google Colab
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    from google.colab import drive
    print("Mounting Google Drive...")
    drive.mount("/content/drive")
    
    # Configure project data directory inside Google Drive
    DATA_DIR = Path("/content/drive/MyDrive/protein_project/data")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✅ Persistent storage configured at: {DATA_DIR}")
else:
    DATA_DIR = Path("./data").resolve()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running locally outside Colab. Data stored at: {DATA_DIR}")"""
    cells.append(nbf.v4.new_code_cell(cell_2_code))

    # -------------------------------------------------------------
    # Step 3: Code Retrieval
    # -------------------------------------------------------------
    cell_3_md = """## 📦 Step 3: Retrieve Project Codebase

We unpack the project modules (`protein_app/`, `config/targets.csv`, `data_seed/`). You can clone directly from a Git repository or extract an uploaded zip archive from your Google Drive.

By default, `FORCE_REFRESH = True` ensures that whenever you upload an updated zip to Google Drive, it is immediately re-extracted over the workspace."""
    cells.append(nbf.v4.new_markdown_cell(cell_3_md))

    cell_3_code = """import os
import sys
import shutil
import zipfile
import datetime
from pathlib import Path

# Configuration options
FORCE_REFRESH = True  # Always re-extract to ensure the latest code is active
ZIP_PATH_ON_DRIVE = Path("/content/drive/MyDrive/protein_project/protein_structure_prediction.zip")
REPO_URL = ""  # Optional: e.g. "https://github.com/your-username/protein-structure-prediction.git"
WORKSPACE_DIR = Path("/content/protein-structure-prediction")

retrieved = False

# Local execution fallback for tests
if not IN_COLAB and not ZIP_PATH_ON_DRIVE.exists():
    local_dist = Path("dist/protein_structure_prediction.zip").resolve()
    if local_dist.exists():
        ZIP_PATH_ON_DRIVE = local_dist
    else:
        WORKSPACE_DIR = Path(".").resolve()
        retrieved = True

# Method A: Extract from uploaded Google Drive Zip Archive
if not retrieved and ZIP_PATH_ON_DRIVE.exists():
    mtime = datetime.datetime.fromtimestamp(ZIP_PATH_ON_DRIVE.stat().st_mtime)
    size_mb = ZIP_PATH_ON_DRIVE.stat().st_size / (1024 * 1024)
    print(f"Found project archive on Google Drive: {ZIP_PATH_ON_DRIVE}")
    print(f"Archive modified: {mtime} | Size: {size_mb:.2f} MB")
    
    if FORCE_REFRESH or not WORKSPACE_DIR.exists():
        print(f"Extracting archive to {WORKSPACE_DIR}...")
        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH_ON_DRIVE, "r") as zf:
            zf.extractall(WORKSPACE_DIR)
        print("✅ Archive extraction complete.")
    retrieved = True

# Method B: Clone from Git Repository
elif REPO_URL.strip():
    print(f"Cloning from Git repository: {REPO_URL}...")
    status = os.system(f"git clone {REPO_URL} {WORKSPACE_DIR}")
    if status == 0:
        retrieved = True
        print("✅ Repository cloned successfully.")

if not retrieved:
    raise FileNotFoundError(
        f"Project codebase archive not found at:\\n  {ZIP_PATH_ON_DRIVE}\\n"
        "Please upload 'dist/protein_structure_prediction.zip' from your local workspace "
        "into your Google Drive under 'protein_project/', then re-run this cell."
    )

# Register project root in Python path and switch directory
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))
os.chdir(WORKSPACE_DIR)

# Display BUILD_INFO if present to confirm active version
build_info = WORKSPACE_DIR / "BUILD_INFO"
if build_info.exists():
    print("\\n--- Active Build Metadata (BUILD_INFO) ---")
    print(build_info.read_text(encoding="utf-8").strip())
    print("-" * 42)

print(f"\\nCurrent working directory: {os.getcwd()}")"""
    cells.append(nbf.v4.new_code_cell(cell_3_code))

    # -------------------------------------------------------------
    # Step 4: Dependency Installation
    # -------------------------------------------------------------
    cell_4_md = """## ⚙️ Step 4: Install ColabFold & Python Dependencies

### Pinned ColabFold Installation
ColabFold ([Mirdita et al., *Nature Methods* 2022](https://doi.org/10.1038/s41592-022-01488-1)) uses the remote **MMseqs2** server to search massive genetic sequence databases and generate Multiple Sequence Alignments (MSAs) rapidly, which are then passed to AlphaFold's neural network running in JAX.

We install a pinned, stable release of ColabFold (`v1.5.5`) to prevent unpinned regressions, followed by the project dependencies."""
    cells.append(nbf.v4.new_markdown_cell(cell_4_md))

    cell_4_code = """# 1. Install ColabFold pinned to release tag v1.5.5
print("Installing ColabFold (v1.5.5)...")
!pip install -q --no-warn-conflicts "colabfold[alphafold-minus-jax] @ git+https://github.com/sokrypton/ColabFold.git@v1.5.5"

# 2. Install project dependencies from requirements-colab.txt
if os.path.exists("requirements-colab.txt"):
    print("Installing requirements-colab.txt...")
    !pip install -q -r requirements-colab.txt
else:
    print("Installing individual packages...")
    !pip install -q biopython py3Dmol requests pandas plotly gradio tmtools pyyaml matplotlib

# 3. Print installed package versions
import sys
import Bio
import gradio
import jax

print("\\n=== Installed Scientific Environment ===")
print("Python:", sys.version.split()[0])
print("Biopython:", Bio.__version__)
print("Gradio:", gradio.__version__)
print("JAX:", jax.__version__)
try:
    import colabfold
    print("ColabFold: installed")
except ImportError:
    print("ColabFold: not found")
print("========================================")"""
    cells.append(nbf.v4.new_code_cell(cell_4_code))

    # -------------------------------------------------------------
    # Step 5: Export ColabFold Help
    # -------------------------------------------------------------
    cell_5_md = """## 📋 Step 5: Export ColabFold CLI Help Specification

To verify the exact options supported by `colabfold_batch` in this Colab environment, this step exports the CLI help text directly to `DATA_DIR/colabfold_help.txt`."""
    cells.append(nbf.v4.new_markdown_cell(cell_5_md))

    cell_5_code = """import shutil
from pathlib import Path
from protein_app import config

cf_bin = shutil.which("colabfold_batch")
help_out = config.DATA_DIR / "colabfold_help.txt"

if cf_bin:
    print(f"Exporting 'colabfold_batch --help' to {help_out}...")
    res = subprocess.run([cf_bin, "--help"], capture_output=True, text=True)
    help_out.write_text(res.stdout or res.stderr, encoding="utf-8")
    if help_out.exists():
        print(f"✅ Saved ColabFold help ({help_out.stat().st_size} bytes).")
else:
    print("Notice: colabfold_batch executable not yet in PATH.")"""
    cells.append(nbf.v4.new_code_cell(cell_5_code))

    # -------------------------------------------------------------
    # Step 6: Smoke Test
    # -------------------------------------------------------------
    cell_6_md = """## 🔍 Step 6: Comprehensive Automated Smoke Test

Before launching the web application, we run a self-check verifying:
1. Python module imports and versions.
2. JAX GPU accessibility.
3. Persistent storage on Google Drive.
4. `colabfold_batch --help` non-zero exit check.
5. Live network query to the AlphaFold DB API for Human Ubiquitin (`P0CG48`) using dictionary access."""
    cells.append(nbf.v4.new_markdown_cell(cell_6_md))

    cell_6_code = """import os
import shutil
import subprocess
import sys
from pathlib import Path

passes = []
failures = []

print("=== 1. Package Versions & Environment ===")
print(f"Python: {sys.version.split()[0]}")

try:
    import gradio as gr
    print(f"Gradio: {gr.__version__}")
    passes.append("Gradio import")
except Exception as e:
    failures.append(f"Gradio import failed: {e}")

try:
    import jax
    print(f"JAX: {jax.__version__}")
    devices = jax.devices()
    print(f"JAX Devices: {devices}")
    gpu_found = any(d.platform == "gpu" for d in devices)
    if gpu_found:
        passes.append("JAX GPU detection")
    else:
        failures.append("JAX did not find any GPU devices (platform != 'gpu')")
except Exception as e:
    failures.append(f"JAX check failed: {e}")

try:
    import colabfold
    print(f"ColabFold module installed at: {Path(colabfold.__file__).parent.as_posix()}")
    passes.append("ColabFold import")
except Exception as e:
    failures.append(f"ColabFold import failed: {e}")

print("\\n=== 2. Project Modules & Data Storage ===")
try:
    from protein_app import config, fetch, parse, evaluate, predict, benchmark, viz, app
    passes.append("protein_app modules import")
    print("DATA_DIR:", config.DATA_DIR)
    if "drive/MyDrive" in str(config.DATA_DIR):
        passes.append("Persistent DATA_DIR on Google Drive")
    else:
        print("Notice: DATA_DIR is local (files will not persist on Drive across runtime disconnects).")
except Exception as e:
    failures.append(f"protein_app import failed: {e}")

print("\\n=== 3. ColabFold CLI Executable ===")
cf_bin = shutil.which("colabfold_batch")
if cf_bin:
    res_help = subprocess.run([cf_bin, "--help"], capture_output=True, text=True)
    if res_help.returncode == 0:
        print(f"colabfold_batch executable verified at {cf_bin}")
        passes.append("colabfold_batch --help check")
    else:
        failures.append(f"colabfold_batch --help exited with code {res_help.returncode}: {res_help.stderr[:200]}")
else:
    failures.append("colabfold_batch executable not found in PATH.")

print("\\n=== 4. AlphaFold DB API Live Fetch ===")
try:
    af_res = fetch.fetch_alphafold_db("P0CG48")
    if isinstance(af_res, dict) and af_res.get("pdb_path"):
        pdb_p = Path(af_res["pdb_path"])
        if pdb_p.exists():
            print(f"AlphaFold DB fetch succeeded: {pdb_p.name} ({pdb_p.stat().st_size:,} bytes)")
            passes.append("AlphaFold DB fetch (P0CG48)")
        else:
            failures.append(f"Downloaded PDB file missing at {pdb_p}")
    else:
        failures.append(f"Invalid response from fetch_alphafold_db: {type(af_res)}")
except Exception as e:
    failures.append(f"AlphaFold DB fetch error: {e}")

print("\\n" + "=" * 50)
print(f"SMOKE TEST SUMMARY: {len(passes)} PASSED, {len(failures)} FAILED")
for p in passes:
    print(f"  [PASS] {p}")
for f in failures:
    print(f"  [FAIL] {f}")
print("=" * 50)
if failures:
    raise RuntimeError(f"Smoke test failed with {len(failures)} error(s). Review log above.")"""
    cells.append(nbf.v4.new_code_cell(cell_6_code))

    # -------------------------------------------------------------
    # Step 7: Benchmark Seed Population
    # -------------------------------------------------------------
    cell_7_md = """## 📊 Step 7: Pre-populate Benchmark Data (Quick Start)

To ensure the web app loads without waiting for downloads, this step copies our precomputed benchmark dataset (`data_seed/`) directly into your active `DATA_DIR`.

This enables the **Benchmark & Accuracy** tab in the Gradio app to immediately display our full empirical results table (10 single-chain targets) with Wilson score confidence intervals and interactive distribution charts."""
    cells.append(nbf.v4.new_markdown_cell(cell_7_md))

    cell_7_code = """import shutil
from pathlib import Path
from protein_app import config

# Populate local DATA_DIR with verified seed data
seed_source = Path("data_seed")
dest_dir = config.DATA_DIR

if seed_source.exists():
    print(f"Populating benchmark cache from {seed_source} to {dest_dir}...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    copied = 0
    for item in seed_source.rglob("*"):
        if item.is_file():
            rel_path = item.relative_to(seed_source)
            target_path = dest_dir / rel_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if not target_path.exists():
                shutil.copy2(item, target_path)
                copied += 1
                
    print(f"✅ Pre-populated {copied} benchmark files. The benchmark tab will load instantly!")
else:
    print("Notice: data_seed/ directory not found. Benchmark data will download on first run.")"""
    cells.append(nbf.v4.new_code_cell(cell_7_code))

    # -------------------------------------------------------------
    # Step 8: Launch Gradio App
    # -------------------------------------------------------------
    cell_8_md = """## 🚀 Step 8: Launch Interactive Gradio Web Application

Click **Run** on the cell below to launch the web app. Gradio displays the interface **inline directly inside this notebook** and also provides a public `https://...gradio.live` link that you can open in any browser tab!

### First Live Run Note:
On the very first live AlphaFold prediction, ColabFold downloads neural network parameter weights from Google Cloud storage (~4 GB), which takes 2–4 minutes. Subsequent predictions reuse the cached weights and run much faster."""
    cells.append(nbf.v4.new_markdown_cell(cell_8_md))

    cell_8_code = """from protein_app import app

# Build the 5-tab Gradio Blocks interface
demo = app.build_app()

# Enable request queuing (ensures GPU folding jobs run one at a time without crashing memory)
demo.queue(default_concurrency_limit=1)

# Launch with share=True to generate a public https://xxxx.gradio.live link
print("\\n" + "="*70)
print("Launching Gradio Web App! Look for the public gradio.live URL below:")
print("="*70 + "\\n")

demo.launch(
    share=True,
    inline=True,
    show_error=True,
    debug=True,
)"""
    cells.append(nbf.v4.new_code_cell(cell_8_code))

    nb.cells = cells

    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Generated Colab notebook with {len(cells)} cells at {output_path}")
    return output_path


if __name__ == "__main__":
    generate_colab_notebook()
