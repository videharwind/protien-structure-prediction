# Stage 9: Google Colab Manual Verification Guide & Interactive Testing Protocol

**Status**: Ready for User Testing  
**Date**: 2026-11-29  

---

## Overview

This guide provides exact, step-by-step instructions for running the complete **Protein Structure Prediction with AlphaFold** coursework project in **Google Colab**. 

The notebook launches an interactive **Gradio web application** with a public link (`https://...gradio.live`) allowing you or your professor to interact with 3D molecular structures, run live predictions on GPU, compare against experimental ground-truth data, and view statistical benchmark analyses.

---

## 🚀 Step-by-Step Setup Guide

### Method 1: Upload via Google Drive (Recommended & Fastest)

1. **Locate the Project Package**:
   - The packaging script has generated a clean zip file in your local workspace:
     `dist/protein_structure_prediction.zip` (0.55 MB).
2. **Open Google Drive**:
   - Go to [Google Drive](https://drive.google.com).
   - In "My Drive", create a folder named `protein_project`.
   - Upload `protein_structure_prediction.zip` directly into `protein_project/`.
3. **Open the Notebook in Colab**:
   - Go to [Google Colaboratory](https://colab.research.google.com).
   - Click **Upload** and select `notebook/AlphaFold_Project.ipynb` from your local workspace.
4. **Enable GPU Hardware Acceleration**:
   - In the Colab top menu, navigate to:  
     `Runtime` ➡️ `Change runtime type`
   - Under **Hardware accelerator**, select **T4 GPU**.
   - Click **Save**.
5. **Run the Notebook**:
   - Navigate to `Runtime` ➡️ `Run all` (or press `Ctrl + F9`).
   - In **Cell 2**, Colab will prompt: *"Permit this notebook to access your Google Drive files?"* Click **Connect to Google Drive** and authorize.
   - Cells 3 through 6 will automatically extract your project, install ColabFold, run self-checks, and seed benchmark data.
   - In **Cell 7**, Gradio will output:
     ```text
     Running on local URL:  http://127.0.0.1:7860
     Running on public URL: https://xxxxxxxxxxxxxxxx.gradio.live
     ```
   - Click the public `https://...gradio.live` link to open the full web application in a new browser tab.

---

### Method 2: Git Repository (Alternative)

1. Push your project folder to your GitHub account:
   ```bash
   git init
   git add .
   git commit -m "Complete AlphaFold coursework project"
   git remote add origin https://github.com/your-username/protein-structure-prediction.git
   git push -u origin main
   ```
2. Open `notebook/AlphaFold_Project.ipynb` in Colab directly from GitHub (`File` ➡️ `Open notebook` ➡️ `GitHub`).
3. In **Cell 3**, set `REPO_URL = "https://github.com/your-username/protein-structure-prediction.git"`.
4. Select **T4 GPU** and click **Run all**.

---

## 🧪 Interactive Testing Checklist for the Web App

Once the Gradio application loads, work through this checklist:

### 1. Tab 1: Overview & Pipeline
- [ ] Read through the plain-language biology primer:
  - Understand the difference between a 1D sequence and a 3D functional fold.
  - Review the roles of AlphaFold's **Evoformer** and **Structure Module**.
  - Review how **pLDDT** (local residue confidence) and **PAE** (relative domain orientation) are defined.

### 2. Tab 2: Get Structure
- [ ] **Test Route A (Instant Fetch from AlphaFold DB)**:
  - Select **"Fetch from AlphaFold DB (instant, no GPU required)"**.
  - Enter UniProt ID: `P0CG48` (Human Ubiquitin).
  - Click **"Get Structure"**.
  - **Expected Result**: Within 2 seconds, the interactive 3D viewer displays the protein cartoon colored by pLDDT. The pLDDT profile chart shows residues hovering around 90–98 (very high confidence), and the PAE heatmap displays low error (<5 Å) throughout.
- [ ] **Test Route B (Live GPU Prediction via ColabFold)**:
  - Select **"Predict with AlphaFold (Colab GPU)"**.
  - You can either keep UniProt ID `P0CG48` or paste a small test peptide sequence (e.g., Trp-cage mini-protein, 20 residues: `NLYIQWLKDGGPSSGRPPPS`).
  - Click **"Get Structure"**.
  - **Expected Result**: ColabFold runs MMseqs2 multiple sequence alignment search, executes model recycling on the GPU, and outputs the predicted 3D structure and confidence scores.

### 3. Tab 3: Compare with Real Structure
- [ ] **Structural Alignment & Ground-Truth Verification**:
  - Keep the active structure in session (`P0CG48`).
  - Click **"Suggest Experimental Structures from PDB"**. The dropdown will show known PDB matches (including `1UBQ`).
  - In the **PDB ID** box, enter `1UBQ` and Chain `A`.
  - Click **"Compare Structures"**.
  - **Expected Result**:
    - Dual 3D superposition renders the AlphaFold model in blue and the experimental crystal structure in orange.
    - Metric cards display real computed values:
      - **TM-Score**: `~0.99` (Values above 0.5 confirm the same fold; above 0.9 indicates high-accuracy backbone match).
      - **RMSD**: `~0.46 Å` (Under 2.0 Å indicates atomic-level agreement).
      - **GDT-TS**: `~100.0%`.
      - **Mean pLDDT**: `~94.8`.
    - Structural Verdict Badge displays: `"Very accurate model (TM-score >= 0.9)"`.
    - Per-residue distance error bar chart highlights any localized flexible loop deviations.

### 4. Tab 4: Benchmark & Accuracy
- [ ] **Empirical Benchmark Suite**:
  - Click **"Load Benchmark Results"**.
  - **Expected Result**:
    - **Headline Metric Cards**:
      - Success Rate (TM $\ge$ 0.5): **100.0%** (95% Wilson CI: 72.2% – 100.0%).
      - High Accuracy Rate (TM $\ge$ 0.9): **90.0%** (95% Wilson CI: 59.6% – 98.2%).
      - Mean TM-Score: **0.9633**.
      - Mean GDT-TS: **95.87%**.
      - Mean RMSD: **0.831 Å**.
    - **Benchmark Data Table**: Lists all 10 curated single-chain targets (<500 residues).
    - **Stratified Analysis**: Compares pre-April 2018 training set targets (Mean TM: 0.9749) against post-cutoff novel evaluation targets (`7BWJ`, `7C22`, `8A0T`; Mean TM: 0.9361).
    - Interactive distribution charts (TM-score bar chart and Mean pLDDT vs TM scatter plot).
    - Click **"Download Results CSV"** to save `results.csv`.

### 5. Tab 5: Custom In Silico Experiment (Point Mutation)
- [ ] **Testing Mutation Sensitivity**:
  - Target UniProt ID: `P0CG48` (Ubiquitin).
  - Enter Mutation: `L8P` (Leucine at position 8 substituted by Proline, a known helix/loop perturbing residue).
  - Click **"Run Experiment & Compare"**.
  - **Expected Result**: The app verifies that residue 8 in the wild-type sequence is indeed Leucine (`L`), predicts both structures, overlays mutant vs wild-type, and displays localized coordinate shifts.
  - Review the explicit scientific disclaimer explaining why in silico predictions should not be confused with experimental folding free-energy measurements ($\Delta\Delta G$).

---

## ⏸️ Next Steps

You may now:
1. **Try it in Colab** using the steps above.
2. Or, reply to this message and tell me to proceed directly to **Stage 10 (Comprehensive Documentation & Final QA)**.
