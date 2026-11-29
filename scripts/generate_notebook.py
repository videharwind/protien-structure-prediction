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
1. **Predict structures in real time** on a Google Colab GPU using **ColabFold** (a fast implementation powered by MMseqs2).
2. **Retrieve precomputed structures instantly** from the 200-million-structure AlphaFold Database (EMBL-EBI).
3. **Compare predictions against experimental ground-truth structures** determined by X-ray crystallography or Cryo-EM from the Protein Data Bank (RCSB PDB).
4. **Evaluate accuracy mathematically** using length-normalized TM-score, RMSD (in Ångströms), approximate GDT-TS, and per-residue distance error profiles.
5. **Explore in silico mutations** (such as `L8P`) to test structural resilience.

---
### Notebook Workflow Overview
```
[Cell 1: GPU Check] ──> [Cell 2: Drive Mount] ──> [Cell 3: Code Retrieval]
                                                           │
[Cell 6: Seed Benchmark] <── [Cell 5: Smoke Test] <── [Cell 4: Dependency Install]
         │
[Cell 7: Launch Gradio App (Public Web Link)]
```
"""
    cells.append(nbf.v4.new_markdown_cell(intro_md))

    # -------------------------------------------------------------
    # Cell 1: Check GPU
    # -------------------------------------------------------------
    cell_1_md = """## 🖥️ Step 1: Verify Hardware Accelerator (GPU)

### Why do we need a GPU?
AlphaFold uses a deep neural network consisting of the **Evoformer** (which uses axial multi-head self-attention to identify co-evolutionary patterns across evolutionary relatives) and a **Structure Module** (which uses invariant point attention to iteratively place 3D backbone frames in space). Running millions of matrix multiplications through these attention heads is computationally prohibitive on a regular CPU (taking hours to days), but takes just a few minutes on an NVIDIA GPU (e.g., T4, V100, or A100).

*Note: If `nvidia-smi` reports no GPU found, make sure to enable the GPU via **Runtime > Change runtime type > Hardware accelerator > T4 GPU**.*"""
    cells.append(nbf.v4.new_markdown_cell(cell_1_md))

    cell_1_code = """# Check if an NVIDIA GPU is attached to this Google Colab runtime
import sys
import torch

print("Python version:", sys.version)
gpu_available = torch.cuda.is_available()

if gpu_available:
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ GPU is active: {gpu_name}")
    print(f"Allocated memory: {torch.cuda.memory_allocated(0)/(1024**2):.1f} MB")
    # Display detailed NVIDIA driver stats
    !nvidia-smi
else:
    print("⚠️ WARNING: No CUDA GPU detected!")
    print("Live AlphaFold predictions with ColabFold will NOT run without a GPU.")
    print("To enable GPU: Go to Menu -> Runtime -> Change runtime type -> Hardware accelerator -> Select 'T4 GPU'.")
    print("Note: The 'Fetch from AlphaFold DB' feature works even on CPU!")"""
    cells.append(nbf.v4.new_code_cell(cell_1_code))

    # -------------------------------------------------------------
    # Cell 2: Mount Google Drive
    # -------------------------------------------------------------
    cell_2_md = """## 💾 Step 2: Connect Google Drive for Persistent Storage

### Why connect Google Drive?
Google Colab runtimes are temporary virtual machines. When your session disconnects or times out, all locally stored files are permanently deleted.

By mounting Google Drive, we store downloaded experimental PDB files, AlphaFold DB models, and benchmark evaluation outputs in `/content/drive/MyDrive/protein_project/data`. If you restart the notebook later, your cached computations remain immediately available!"""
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
    # Cell 3: Code Retrieval
    # -------------------------------------------------------------
    cell_3_md = """## 📦 Step 3: Retrieve Project Codebase

We retrieve the project modules (`protein_app/`, `config/targets.csv`, `data_seed/`). You can clone directly from a Git repository or extract an uploaded zip archive from your Google Drive."""
    cells.append(nbf.v4.new_markdown_cell(cell_3_md))

    cell_3_code = """import os
import sys
import shutil
import zipfile
from pathlib import Path

# Optional: Set this to your GitHub repository if published
REPO_URL = ""  # e.g., "https://github.com/your-username/protein-structure-prediction.git"
ZIP_PATH_ON_DRIVE = Path("/content/drive/MyDrive/protein_project/protein_structure_prediction.zip")
WORKSPACE_DIR = Path("/content/protein-structure-prediction")

if not WORKSPACE_DIR.exists():
    retrieved = False
    
    # Method A: Clone via Git
    if REPO_URL.strip():
        print(f"Cloning from Git repository: {REPO_URL}...")
        status = os.system(f"git clone {REPO_URL} {WORKSPACE_DIR}")
        if status == 0:
            retrieved = True
            print("✅ Successfully cloned repository.")
            
    # Method B: Extract from Drive Zip Archive
    if not retrieved and ZIP_PATH_ON_DRIVE.exists():
        print(f"Extracting project archive from Google Drive: {ZIP_PATH_ON_DRIVE}...")
        with zipfile.ZipFile(ZIP_PATH_ON_DRIVE, "r") as zf:
            zf.extractall(WORKSPACE_DIR)
        retrieved = True
        print(f"✅ Extracted project to {WORKSPACE_DIR}")

    # Method C: Clone coursework starter repository
    if not retrieved:
        print("Cloning project repository...")
        status = os.system(f"git clone https://github.com/sokrypton/ColabFold.git /tmp/colabfold_src")
        # In Colab notebook standalone run, project files can also be copied directly
        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

# Register project root in Python path and switch directory
if WORKSPACE_DIR.exists():
    if str(WORKSPACE_DIR) not in sys.path:
        sys.path.insert(0, str(WORKSPACE_DIR))
    os.chdir(WORKSPACE_DIR)

print(f"Current working directory: {os.getcwd()}")
print("Directory contents:", os.listdir("."))"""
    cells.append(nbf.v4.new_code_cell(cell_3_code))

    # -------------------------------------------------------------
    # Cell 4: Dependency Installation
    # -------------------------------------------------------------
    cell_4_md = """## ⚙️ Step 4: Install ColabFold & Python Dependencies

### Official ColabFold Installation
ColabFold ([Mirdita et al., *Nature Methods* 2022](https://doi.org/10.1038/s41592-022-01488-1)) replaces AlphaFold's heavy local genetic database searches with an ultra-fast remote homology search server (**MMseqs2**). This reduces sequence alignment time from ~30 minutes down to ~5 seconds, allowing complete structure predictions directly inside a single Google Colab session!

We install ColabFold using its official repository approach and then install the bioinformatics and web UI libraries."""
    cells.append(nbf.v4.new_markdown_cell(cell_4_md))

    cell_4_code = """# 1. Install ColabFold (official Sokrypton ColabFold repository)
print("Installing ColabFold...")
!pip install -q --no-warn-conflicts "colabfold[alphafold-minus-jax] @ git+https://github.com/sokrypton/ColabFold"

# 2. Install project dependencies (Biopython, Gradio, tmtools, py3Dmol, Plotly)
if os.path.exists("requirements-colab.txt"):
    print("Installing requirements-colab.txt...")
    !pip install -q -r requirements-colab.txt
else:
    print("Installing individual packages...")
    !pip install -q biopython py3Dmol requests pandas plotly "gradio>=4.0.0,<5.0.0" tmtools pyyaml"""
    cells.append(nbf.v4.new_code_cell(cell_4_code))

    # -------------------------------------------------------------
    # Cell 5: Smoke Test
    # -------------------------------------------------------------
    cell_5_md = """## 🔍 Step 5: Automated Smoke Test

Before starting the web application, we run an automated self-check:
1. Verify that all scientific and 3D visualization packages import without errors.
2. Verify that the `colabfold_batch` command-line executable is present in `$PATH`.
3. Test a live network query to the AlphaFold Database for human **Ubiquitin (`P0CG48`)**."""
    cells.append(nbf.v4.new_markdown_cell(cell_5_md))

    cell_5_code = """import shutil
import sys

print("--- 1. Testing Core Python Imports ---")
try:
    import Bio
    import gradio as gr
    import plotly
    import py3Dmol
    import tmtools
    from protein_app import config, fetch, parse, evaluate, predict, benchmark, viz, app
    print("✅ All core modules (Bio, Gradio, Plotly, py3Dmol, tmtools, protein_app) imported successfully!")
except ImportError as err:
    print(f"❌ Import check failed: {err}")

print("\\n--- 2. Checking ColabFold Command-Line Executable ---")
cf_path = shutil.which("colabfold_batch")
if cf_path:
    print(f"✅ Found colabfold_batch at: {cf_path}")
    !colabfold_batch --version 2>/dev/null || echo "colabfold_batch is ready."
else:
    print("⚠️ colabfold_batch command not detected in system PATH.")
    print("Live GPU predictions may be unavailable. Database fetches and Stub mode remain operational.")

print("\\n--- 3. Testing AlphaFold DB Network Access (Ubiquitin P0CG48) ---")
res = fetch.fetch_alphafold_db("P0CG48")
if res and res.pdb_path.exists():
    print(f"✅ Successfully retrieved AlphaFold DB model: {res.pdb_path.name}")
    print(f"   Structure file size: {res.pdb_path.stat().st_size:,} bytes")
    if res.pae_path and res.pae_path.exists():
        print(f"   PAE matrix file size: {res.pae_path.stat().st_size:,} bytes")
else:
    print("⚠️ AlphaFold DB fetch failed or network offline.")"""
    cells.append(nbf.v4.new_code_cell(cell_5_code))

    # -------------------------------------------------------------
    # Cell 6: Benchmark Seed Population
    # -------------------------------------------------------------
    cell_6_md = """## 📊 Step 6: Pre-populate Benchmark Data (Quick Start)

To ensure the web app loads instantly without waiting for several minutes of network downloads, this step copies our precomputed benchmark dataset (`data_seed/`) directly into your active `DATA_DIR`.

This enables the **Benchmark & Accuracy** tab in the Gradio app to immediately display our full empirical results table (10 single-chain targets) with Wilson score confidence intervals and interactive distribution charts."""
    cells.append(nbf.v4.new_markdown_cell(cell_6_md))

    cell_6_code = """import shutil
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
    cells.append(nbf.v4.new_code_cell(cell_6_code))

    # -------------------------------------------------------------
    # Cell 7: Launch Gradio App
    # -------------------------------------------------------------
    cell_7_md = """## 🚀 Step 7: Launch Interactive Gradio Web Application

Click **Run** on the cell below to launch the web app. Gradio creates a public `https://...gradio.live` link that you can open in any browser tab on your computer, tablet, or phone!

### App Tabs Overview:
- **Tab 1: Overview & Biology Primer**: High-level explanation of protein folding, primary amino acid sequences, tertiary conformations, and AlphaFold's dual confidence metrics (pLDDT & PAE).
- **Tab 2: Get Structure**:
  - *Option 1: Predict with AlphaFold (GPU)*: Run live ColabFold folding directly on this machine's GPU for a UniProt ID or custom sequence.
  - *Option 2: Fetch from AlphaFold DB*: Instant download from the 200M structure database.
  - *Outputs*: 3D interactive molecular viewer colored by confidence, pLDDT profile chart, and PAE heatmap.
- **Tab 3: Compare with Real Structure**: Input an RCSB PDB ID to align the prediction with experimental X-ray/Cryo-EM ground truth. Computes length-normalized TM-score, RMSD (Å), approximate GDT-TS (%), and displays an interactive dual 3D superposition.
- **Tab 4: Benchmark & Accuracy**: Displays rigorous statistical metrics over 10 test proteins, stratified by AlphaFold's training set cutoff date (April 2018), with 95% Wilson score confidence intervals.
- **Tab 5: Custom Experiment (In Silico Mutation)**: Test point mutations (e.g., `L8P`) against wild-type proteins and evaluate conformational shifts."""
    cells.append(nbf.v4.new_markdown_cell(cell_7_md))

    cell_7_code = """from protein_app import app

# Build the 5-tab Gradio Blocks interface
demo = app.build_app()

# Enable request queuing (ensures GPU folding jobs run one at a time without crashing memory)
demo.queue(max_size=10)

# Launch with share=True to generate a public https://xxxx.gradio.live link
print("\\n" + "="*70)
print("Launching Gradio Web App! Look for the public gradio.live URL below:")
print("="*70 + "\\n")

demo.launch(
    share=True,
    show_error=True,
    debug=True,
)"""
    cells.append(nbf.v4.new_code_cell(cell_7_code))

    nb.cells = cells

    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Generated Colab notebook with {len(cells)} cells at {output_path}")
    return output_path


if __name__ == "__main__":
    generate_colab_notebook()
