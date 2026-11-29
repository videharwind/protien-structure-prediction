# Protein Structure Prediction with AlphaFold

An end-to-end applied AI and bioinformatics coursework project demonstrating modern protein structure prediction, model confidence analysis, structural superposition against experimental ground truth, and empirical benchmarking.

The project packages into a single **Google Colab Notebook** (`notebook/AlphaFold_Project.ipynb`) that provisions a GPU environment, runs ColabFold, and launches a full-featured **Gradio Web Application** accessible via a public share link. It also supports local development and automated testing with stub fallbacks.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Biology Primer & Key Concepts](#biology-primer--key-concepts)
3. [Application Features & Architecture](#application-features--architecture)
4. [How to Run the Application](#how-to-run-the-application)
   - [Method 1: Google Colab with GPU (Recommended)](#method-1-google-colab-with-gpu-recommended)
   - [Method 2: Local Run (CPU & Development Mode)](#method-2-local-run-cpu--development-mode)
5. [Interactive User Guide (Tab-by-Tab)](#interactive-user-guide-tab-by-tab)
   - [Tab 1: Overview & Pipeline](#tab-1-overview--pipeline)
   - [Tab 2: Get Structure (Predict or Fetch)](#tab-2-get-structure-predict-or-fetch)
   - [Tab 3: Compare with Real Structure](#tab-3-compare-with-real-structure)
   - [Tab 4: Benchmark & Accuracy](#tab-4-benchmark--accuracy)
   - [Tab 5: In Silico Point Mutation Experiment](#tab-5-in-silico-point-mutation-experiment)
6. [Empirical Benchmark Results](#empirical-benchmark-results)
7. [Repository Structure](#repository-structure)
8. [Testing & Quality Assurance](#testing--quality-assurance)
9. [Scientific Limitations & Caveats](#scientific-limitations--caveats)

---

## Project Overview

Proteins carry out nearly every essential process in living cells, from digesting food (enzymes) to defending against viruses (antibodies). For over 50 years, predicting a protein's 3D physical shape solely from its 1D genetic sequence—the **protein folding problem**—was one of the grand challenges in biology.

DeepMind's **AlphaFold2** made a historic breakthrough in structural biology by solving this problem with atomic-level accuracy using deep learning.

This project delivers an interactive web application that provides:
1. **Two Routes to Structures**:
   - **Route A: Fetch from AlphaFold DB**: Instant download from EMBL-EBI's precomputed database (>200 million structures, no GPU needed).
   - **Route B: Predict with AlphaFold (ColabFold)**: Live neural network inference running on a cloud GPU for custom sequences.
2. **Experimental Structure Comparison**: Aligns predicted models with ground-truth experimental data from the **RCSB Protein Data Bank (PDB)** using the Kabsch algorithm and calculates TM-score, RMSD, and GDT-TS.
3. **Rigorous Benchmark Suite**: Evaluates accuracy across 10 curated biological targets, stratified into pre-2018 training structures and post-cutoff novel structures.
4. **In Silico Mutation Explorer**: Visualizes localized structural perturbations resulting from single amino acid substitutions (e.g., L8P in ubiquitin).

---

## Biology Primer & Key Concepts

To make this project accessible to beginners in biology and computer science, key terms are defined below:

### 1. Amino Acids and Residues
- **Amino Acids**: The 20 fundamental chemical building blocks of proteins. Each is designated by a single-letter code (e.g., `M` for Methionine, `G` for Glycine).
- **Residues**: When amino acids link together in a chain via peptide bonds, water molecules are released, and the linked units are called amino acid *residues*.
- **Primary Structure (Sequence)**: The 1D linear string of amino acids (e.g., `MQIFVKTLTG...`).
- **Tertiary Structure (3D Fold)**: The functional, 3D folded conformation that dictates what the protein does biologically.

### 2. How AlphaFold2 Predicts 3D Structures
```
1D Sequence ──► Multiple Sequence Alignment (MSA) ──► Evoformer ──► Structure Module ──► 3D Fold (x,y,z)
```
- **Multiple Sequence Alignment (MSA)**: Proteins with common evolutionary ancestors share similar folds. AlphaFold searches databases (using MMseqs2) to find related sequences across different species. Mutations that occur together across evolution (*co-evolution*) reveal which residues are in physical contact.
- **Evoformer**: A specialized deep neural network architecture using attention mechanisms that jointly processes sequence alignments and spatial pairwise distances between all pairs of residues.
- **Structure Module**: Translates the abstract Evoformer representations into 3D Cartesian coordinates $(x, y, z)$ for every backbone and side-chain atom, refining the fold over multiple iterations (*recycling*).

### 3. Understanding Confidence Metrics
AlphaFold knows when it is uncertain. It outputs two primary confidence metrics:

| Metric | Full Name | Scale | Interpretation |
|---|---|---|---|
| **pLDDT** | Predicted Local Distance Difference Test | 0 to 100 | **Local residue confidence**.<br>• **> 90 (Blue)**: Very high accuracy (backbone and side-chains reliable).<br>• **70–90 (Cyan)**: Confident (backbone reliable).<br>• **50–70 (Yellow)**: Low confidence (flexible loop or linker).<br>• **< 50 (Orange)**: Very low confidence (intrinsically disordered region). |
| **PAE** | Predicted Aligned Error | 0 to 30+ Å | **Domain-level positional confidence**.<br>The expected distance error at residue $y$ if the predicted structure is aligned on residue $x$. Low values (dark green, < 5 Å) mean the relative orientation of the two residues/domains is well-determined. High values (light/white, > 15 Å) mean domains may be freely floating relative to one another. |

### 4. Ground-Truth Comparison Metrics
When evaluating a predicted structure against an experimental crystal or cryo-EM structure:

- **TM-Score (Template Modeling Score)**:
  - Measures structural similarity between two protein models.
  - Scaled strictly between **0 and 1**, independent of protein size.
  - **$< 0.17$**: Random structural similarity.
  - **$> 0.50$**: Confirms the **same overall fold** (topology match).
  - **$> 0.90$**: **High-accuracy** prediction with near-identical backbone geometry.
- **RMSD (Root Mean Square Deviation)**:
  - The average distance in Ångströms (Å, $10^{-10}\text{ m}$) between corresponding carbon-alpha ($C_\alpha$) atoms after optimal rigid-body superposition.
  - Smaller is better. Values under **2.0 Å** indicate atomic-level agreement; values under **1.0 Å** indicate exceptional precision.
- **GDT-TS (Global Distance Test Total Score)**:
  - The standard metric used in the biannual CASP competition.
  - Represents the percentage of residues whose $C_\alpha$ atoms fall within 1 Å, 2 Å, 4 Å, and 8 Å of the experimental structure:
    $$\text{GDT-TS} = \frac{P_{1\text{Å}} + P_{2\text{Å}} + P_{4\text{Å}} + P_{8\text{Å}}}{4}$$

---

## Application Features & Architecture

The application is structured into modular Python components:

```
protein-structure-prediction/
├── protein_app/
│   ├── config.py           # Path configuration, thresholds, styling constants
│   ├── fetch.py            # UniProt, RCSB PDB, and AlphaFold DB REST clients
│   ├── pdb_mapping.py      # PDBe API integration for experimental PDB suggestions
│   ├── parse.py            # PDB/mmCIF parser, residue range slicer, PAE matrices
│   ├── evaluate.py         # Kabsch superposition, TM-score, RMSD, GDT-TS
│   ├── predict.py          # ColabFold CLI integration, stub fallback, mutation engine
│   ├── colabfold_io.py     # Output discovery and stderr diagnostic formatter
│   ├── benchmark.py        # 10-target evaluation runner with Wilson confidence intervals
│   ├── viz.py              # Offline 3Dmol viewer, Plotly charts, static fallbacks
│   └── app.py              # 5-tab Gradio web application interface
├── config/
│   └── targets.csv         # Curated benchmark targets (<500 residues, pre/post-2018)
├── data_seed/              # Precomputed results, summaries, and bundled assets
├── notebook/
│   └── AlphaFold_Project.ipynb # Pedagogical Google Colab notebook
├── dist/
│   └── protein_structure_prediction.zip # Self-contained distributable archive
└── tests/                  # 59 automated pytest unit and contract tests
```

---

## How to Run the Application

### Method 1: Google Colab with GPU (Recommended)

This method provides access to a free NVIDIA Tesla T4 GPU to run live AlphaFold predictions via ColabFold.

#### Step 1: Upload the Project Archive to Google Drive
1. Open [Google Drive](https://drive.google.com).
2. In **My Drive**, create a folder named `protein_project`.
3. Upload the packaged archive: `dist/protein_structure_prediction.zip` directly into `protein_project/`.

#### Step 2: Open the Notebook in Google Colab
1. Navigate to [Google Colaboratory](https://colab.research.google.com).
2. Select **Upload** and choose `notebook/AlphaFold_Project.ipynb` from this repository.

#### Step 3: Configure the GPU Runtime
1. In the Colab menu, click **Runtime ➡️ Change runtime type**.
2. Under **Hardware accelerator**, select **T4 GPU**.
3. Click **Save**.

#### Step 4: Run the Notebook
1. Click **Runtime ➡️ Run all** (or press `Ctrl + F9`).
2. When prompted in Step 2, click **Connect to Google Drive** to authorize access.
3. The notebook will automatically:
   - Mount Google Drive and unpack the code.
   - Install ColabFold v1.5.5 and required dependencies.
   - Execute internal smoke tests verifying GPU accessibility and data retrieval.
   - Seed benchmark metrics.
   - Launch the Gradio web application.

#### Step 5: Open the Gradio Web App
Step 8 of the notebook will display:
```text
Running on local URL:  http://127.0.0.1:7860
Running on public URL: https://xxxxxxxxxxxxxxxx.gradio.live
```
Click the public `https://...gradio.live` link to open the app in a new tab.

---

### Method 2: Local Run (CPU & Development Mode)

You can run the web app and all tests locally without a GPU. Route A (AlphaFold DB fetch) works fully. Route B uses an explicit **Stub Predictor** to allow local UI testing without installing AlphaFold's multi-gigabyte models.

#### Prerequisites
- Python 3.10 or 3.11
- Operating System: Windows, macOS, or Linux

#### Step 1: Clone and Set Up Virtual Environment
```bash
# Clone the repository
git clone https://github.com/your-username/protein-structure-prediction.git
cd protein-structure-prediction

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

#### Step 2: Install Local Requirements
```bash
pip install --upgrade pip
pip install -r requirements-local.txt
```

#### Step 3: Launch the Web App in Stub Mode
```bash
# Set the explicit PREDICTOR environment variable
# Windows (PowerShell):
$env:PREDICTOR="stub"
python -m protein_app.app

# Linux / macOS:
PREDICTOR=stub python -m protein_app.app
```
Open `http://127.0.0.1:7860` in your web browser. A loud banner will clearly inform you that stub mode is active for testing.

---

## Interactive User Guide (Tab-by-Tab)

### Tab 1: Overview & Pipeline
- **Purpose**: Provides an interactive educational walkthrough of the AlphaFold pipeline.
- **What to explore**: Read through the plain-language explanations of residues, MSAs, Evoformer attention, Structure Module 3D generation, and confidence score interpretations.

---

### Tab 2: Get Structure (Predict or Fetch)
- **Purpose**: Obtain a 3D protein structure either from the AlphaFold DB or via live ColabFold GPU prediction.

#### Mode A: Fetch from AlphaFold DB (Instant, No GPU)
1. Select the radio button: **"Fetch from AlphaFold DB (instant, no GPU required)"**.
2. **UniProt Accession ID**: Enter `P0CG48` (Human Ubiquitin).
3. **Residue Range (optional)**: Enter `1-76`.
   > *Note on Ubiquitin*: UniProt `P0CG48` is a polyubiquitin precursor consisting of repeating units (685 residues total). Specifying `1-76` extracts the single mature ubiquitin monomer matching crystal structure `1UBQ`.
4. Click **"Get Structure"**.
5. **Output**:
   - **3D Molecular Viewer**: Interactive 3D cartoon representation colored by pLDDT confidence (Blue = High, Orange = Low). Rotate with left click, zoom with scroll wheel, translate with right click.
   - **Confidence Summary**: Displays Mean pLDDT (e.g., `94.8`), residues count, and classification badge.
   - **pLDDT Profile**: Line chart tracking per-residue confidence across the sequence.
   - **PAE Matrix**: Heatmap showing pairwise predicted aligned error in Ångströms.

#### Mode B: Predict with AlphaFold (Colab GPU)
1. Select the radio button: **"Predict with AlphaFold (Colab GPU)"**.
2. Enter an amino acid sequence directly, for example the 20-residue Trp-cage fold (fast test, ~1 min):
   ```text
   NLYIQWLKDGGPSSGRPPPS
   ```
   Or the 76-residue mature ubiquitin sequence:
   ```text
   MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
   ```
3. Click **"Get Structure"**.
4. ColabFold runs MMseqs2 MSA search, executes model recycling on the GPU, and outputs the predicted 3D fold and confidence curves.

---

### Tab 3: Compare with Real Structure
- **Purpose**: Align an AlphaFold prediction against an experimentally determined structure from the RCSB Protein Data Bank (PDB).

#### Step-by-Step Instructions:
1. Ensure you have loaded a structure in Tab 2 (e.g., `P0CG48`, range `1-76`).
2. In Tab 3, click **"Suggest Experimental Structures from PDB"**. The dropdown will query the PDBe API and populate known matching PDB IDs (e.g., `1UBQ`).
3. Enter **PDB ID**: `1UBQ`.
4. Enter **Chain ID**: `A`.
5. Enter **Residue Range**: `1-76`.
6. Click **"Compare Structures"**.
7. **Interpreting Results**:
   - **Coverage Card**: Displays sequence coverage percentage (e.g., `100.0% coverage (76/76 residues aligned)`). If coverage is $<80\%$, a warning is shown.
   - **3D Superposition Viewer**: The AlphaFold model (blue) and the experimental crystal structure (orange) are overlaid in 3D using the Kabsch algorithm.
   - **Metric Cards**:
     - **TM-Score**: `~0.99` (Values $>0.5$ confirm the same fold; $>0.9$ indicate high-accuracy backbone agreement).
     - **RMSD**: `~0.46 Å` (Values $<2.0$ Å indicate atomic precision).
     - **GDT-TS**: `~100.0%` (Fraction of residues within CASP cutoffs).
     - **Structural Verdict**: Green badge indicating `"Very accurate model (TM-score >= 0.9)"`.
   - **Per-Residue Distance Deviation Plot**: A bar chart highlighting localized deviations along the sequence, making flexible loops immediately visible.

---

### Tab 4: Benchmark & Accuracy
- **Purpose**: Provides a macro-level evaluation of AlphaFold's real-world accuracy across 10 curated biological targets.

#### Step-by-Step Instructions:
1. Click **"Load Benchmark Results"**.
2. **Headline Metrics**:
   - **Success Rate (TM $\ge 0.5$)**: `100.0%` (95% Wilson CI: 72.2% – 100.0%).
   - **High Accuracy Rate (TM $\ge 0.9$)**: `90.0%` (95% Wilson CI: 59.6% – 98.2%).
   - **Mean TM-Score**: `0.9624`.
   - **Mean GDT-TS**: `95.80%`.
   - **Mean RMSD**: `0.831 Å`.
   - **Mean pLDDT**: `93.47`.
3. **Stratified Analysis**:
   - **Pre-2018 Training Targets (N=7)**: Mean TM = `0.9749`, Mean RMSD = `0.617 Å`.
   - **Novel Post-Cutoff Targets (N=3: 7BWJ, 7C22, 8A0T)**: Mean TM = `0.9333`, Mean RMSD = `1.330 Å`. Demonstrates generalizability to newly solved structures.
4. **Interactive Plots**:
   - Bar chart of TM-scores across all targets.
   - Scatter plot comparing Mean pLDDT vs. TM-Score (demonstrating that AlphaFold's internal confidence strongly correlates with actual experimental accuracy).
5. **Download CSV**: Click the download button to export `results.csv`.

---

### Tab 5: In Silico Point Mutation Experiment
- **Purpose**: Explores how a single amino acid substitution affects predicted 3D structure and confidence.

#### Step-by-Step Instructions:
1. **Target UniProt ID**: Enter `P0CG48`.
2. **Residue Range**: Enter `1-76`.
3. **Mutation Notation**: Enter `L8P` (substituting Leucine at position 8 with Proline, a known helix-breaking residue).
4. Click **"Run Experiment & Compare"**.
5. **Verification**: The app verifies that residue 8 in the wild-type sequence is indeed Leucine (`L`), applies the mutation to create the mutant sequence, retrieves both structures, and renders their 3D superposition with localized deviation metrics.
6. **Scientific Disclaimer**:
   > ⚠️ **Important Caveat**: AlphaFold was trained to predict the ground-state physical structure of native protein sequences. It is **not** an experimental free-energy ($\Delta\Delta G$) simulator and does not model unfolding kinetics. Point mutations may show subtle structural shifts in AlphaFold without reflecting full destabilization.

---

## Empirical Benchmark Results

All benchmark metrics are computed from real experimental structures deposited in the RCSB PDB:

| UniProt ID | PDB ID | Chain | Range | Target Name | Class | TM-Score | RMSD (Å) | GDT-TS (%) | Mean pLDDT |
|---|---|---|---|---|---|---|---|---|---|
| `P0CG48` | `1UBQ` | A | 1-76 | Ubiquitin | Training | 0.9884 | 0.463 | 100.0 | 94.8 |
| `P00698` | `1LYZ` | A | 19-147 | Lysozyme C | Training | 0.9887 | 0.528 | 100.0 | 97.4 |
| `P42212` | `1EMA` | A | 1-238 | Green Fluorescent Protein | Training | 0.9859 | 0.548 | 100.0 | 97.2 |
| `P02185` | `1MBN` | A | 1-153 | Myoglobin | Training | 0.9855 | 0.518 | 100.0 | 97.3 |
| `P68871` | `2HHB` | A | 1-141 | Hemoglobin subunit beta | Training | 0.9840 | 0.551 | 100.0 | 97.1 |
| `P69905` | `2HHB` | B | 1-146 | Hemoglobin subunit alpha | Training | 0.9839 | 0.548 | 100.0 | 96.9 |
| `P61823` | `1RN4` | A | 27-150 | Ribonuclease A | Training | 0.9080 | 1.164 | 87.1 | 89.4 |
| `P0DTC2` | `7BWJ` | A | 333-526 | SARS-CoV-2 Spike RBD | Novel (>2018) | 0.9388 | 1.341 | 92.8 | 89.1 |
| `P0DTC9` | `7C22` | A | 257-364 | SARS-CoV-2 Nucleocapsid | Novel (>2018) | 0.9026 | 1.839 | 82.4 | 82.6 |
| `P36639` | `8A0T` | A | 1-310 | Aspartate carbamoyltransferase | Novel (>2018) | 0.9584 | 0.811 | 95.6 | 92.9 |

---

## Repository Structure

```
protein-structure-prediction/
├── config/
│   └── targets.csv              # Curated benchmark targets list
├── data/                        # Active runtime data directory
├── data_seed/                   # Static offline cached targets, tables, and 3Dmol JS
├── dist/
│   └── protein_structure_prediction.zip # Self-contained packaging archive
├── notebook/
│   └── AlphaFold_Project.ipynb  # Primary deliverable Google Colab notebook
├── protein_app/                 # Core Python application package
│   ├── assets/                  # Bundled offline JavaScript (3Dmol-min.js)
│   ├── app.py                   # Gradio interface definition
│   ├── benchmark.py             # Evaluation and metrics engine
│   ├── colabfold_io.py          # ColabFold output parsers and error formatters
│   ├── config.py                # Environment paths and constants
│   ├── evaluate.py              # Superposition, TM-score, RMSD, GDT-TS
│   ├── fetch.py                 # REST API clients (UniProt, PDB, AFDB)
│   ├── parse.py                 # PDB coordinate parsers and residue slicers
│   ├── pdb_mapping.py           # PDBe best-structures mapping
│   ├── predict.py               # ColabFold execution and stub predictor
│   ├── validate_targets.py      # Sequence alignment and target validator
│   └── viz.py                   # 3Dmol iframe builders and Plotly visualizers
├── reports/                     # Detailed stage-by-stage engineering reports
├── scripts/                     # Packaging and notebook generation utilities
├── tests/                       # Complete pytest suite (59 tests)
├── PROGRESS.md                  # Project progress ledger
├── README.md                    # Project documentation (this file)
├── requirements-colab.txt       # Colab runtime pinned dependencies
└── requirements-local.txt       # Local development dependencies
```

---

## Testing & Quality Assurance

The codebase includes **59 automated tests** covering every module:
```bash
# Run the entire test suite locally:
pytest
```
- `tests/test_stage_0.py`: Environment imports, directory resolution, dependency validation.
- `tests/test_stage_1.py`: UniProt FASTA, RCSB PDB, AlphaFold DB, and PDBe API fetching.
- `tests/test_stage_2.py`: Benchmark target validation, sequence alignment ($\ge 90\%$ identity).
- `tests/test_stage_3.py`: C-alpha coordinate parsing, residue range slicing, pLDDT/PAE extraction.
- `tests/test_stage_4.py`: Kabsch superposition, TM-score, RMSD, GDT-TS calculation.
- `tests/test_stage_5.py`: ColabFold command generation, stub predictor, mutation engine.
- `tests/test_stage_6.py`: Benchmark runner, statistical aggregation, Wilson confidence intervals.
- `tests/test_stage_7.py`: Gradio app initialization, UI components, offline 3Dmol bundling.
- `tests/test_stage_8.py`: Notebook structure validation and cell count checks.
- `tests/test_colabfold_contract.py`: Audits `predict.py` flags against official ColabFold help output.
- `tests/test_notebook_execution.py`: End-to-end execution of notebook code cells with mocked GPU.

---

## Scientific Limitations & Caveats

1. **Single-Chain Focus**: The current benchmark and default prediction pipeline focus on single-chain proteins ($<500$ residues). Multimeric protein complexes (quaternary structure) require AlphaFold-Multimer.
2. **Point Mutations**: AlphaFold maps an evolutionary consensus fold rather than modeling thermodynamic stability changes ($\Delta\Delta G$). Single-residue point mutations rarely destabilize the predicted fold in AlphaFold unless supported by an MSA change.
3. **Disordered Regions (IDRs)**: Regions with low pLDDT ($<50$) should not be interpreted as having a fixed 3D shape; they are often intrinsically disordered in solution.
4. **Environmental Factors**: AlphaFold predictions do not account for solvent conditions, pH, temperature, binding partners, or post-translational modifications (PTMs).
