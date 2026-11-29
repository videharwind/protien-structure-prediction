# Stage 7 Report: Gradio Web Application & Interactive Visualizations

**Status**: Completed  
**Date**: 2026-11-29  

---

## 1. Summary of What Was Built

In Stage 7, we implemented the interactive web application interface and visualization modules for the "Protein Structure Prediction with AlphaFold" project:

### 1. Visualization Module (`protein_app/viz.py`)
- **Interactive 3D Structure Viewer (`render_3dmol_plddt`)**: Embedded `py3Dmol` WebGL viewer rendering the protein cartoon structure colored by AlphaFold's per-residue confidence metric (pLDDT):
  - **Very High (>90)**: Deep Navy Blue (`#0053D6`)
  - **Confident (70–90)**: Cyan / Light Blue (`#65CBF3`)
  - **Low (50–70)**: Golden Yellow (`#FFDB13`)
  - **Very Low (<50)**: Bright Orange (`#FF7D45`)
  - Includes responsive zoom, rotation, spin toggle, and visual color-bar legend.
- **Interactive 3D Superposition Overlay (`render_3dmol_superposition`)**: Dual-structure 3D superposition rendering the predicted AlphaFold model in Royal Blue and the experimental RCSB PDB structure in Coral Orange.
- **pLDDT Per-Residue Profile Plot (`plot_plddt_profile`)**: Plotly interactive line chart with color-band thresholds at 50, 70, and 90, showing local backbone model confidence across all residue indices.
- **PAE Heatmap (`plot_pae_heatmap`)**: Plotly 2D heatmap showing the Predicted Aligned Error matrix (0 Å to 30 Å), visualizing domain definitions and inter-domain relative orientation confidence.
- **Per-Residue Alignment Distance Error Plot (`plot_per_residue_error`)**: Plotly bar chart displaying the $C_\alpha - C_\alpha$ spatial deviation ($\text{\AA}$) across all matched residue positions between predicted and experimental structures.
- **Benchmark Interactive Figures (`plot_benchmark_overview`, `plot_plddt_vs_tm`)**:
  - Stratified bar chart of TM-scores across all 10 curated benchmark targets with threshold lines at 0.5 (fold boundary) and 0.9 (high accuracy).
  - Scatter plot of Mean pLDDT vs TM-score illustrating empirical correlation between confidence and actual accuracy.

### 2. Gradio Web App (`protein_app/app.py`)
- Constructed a 5-tab user interface with custom modern CSS styling, clean typography, soft container borders, and plain-language biology primers:
  - **Tab 1: Overview & Pipeline**: Introduces primary protein sequences vs 3D shapes, AlphaFold's Evoformer/Structure module concepts, confidence metrics, and structural alignment algorithms in accessible language.
  - **Tab 2: Get Structure**:
    - Dual route: "Predict with AlphaFold (Colab GPU)" or "Fetch from AlphaFold DB (Instant, REST API)".
    - Inputs: UniProt ID or raw FASTA sequence (validated for standard 20 amino acids).
    - Status banner displaying active mode (including loud red warning banner if running in `PREDICTOR=stub` mode).
    - Outputs: 3D py3Dmol viewer, pLDDT curve, PAE heatmap, and PDB file download.
    - Preserves prediction in Gradio session state for downstream tabs.
  - **Tab 3: Compare with Real Structure**:
    - Inputs: Target RCSB PDB ID and chain identifier.
    - Automated PDBe helper button to fetch and populate known experimental PDB matches for the current UniProt accession.
    - Outputs: Superposed 3D viewer (Prediction Blue vs Real Orange), 4 metric cards (TM-score, RMSD $\text{\AA}$, GDT-TS %, Mean pLDDT), plain-language structural verdict badge, per-residue distance error plot, and superposed PDB file download.
  - **Tab 4: Benchmark & Accuracy**:
    - One-click benchmark report loading cached results (`data_seed/` fallback).
    - Headline summary cards: Overall Success Rate ($100.0\%$, $95\%$ Wilson CI: $72.2\% - 100.0\%$), High Accuracy Rate ($90.0\%$, $95\%$ Wilson CI: $59.6\% - 98.2\%$), Mean TM-score ($0.9633$), Mean GDT-TS ($95.87\%$), Mean RMSD ($0.831\,\text{\AA}$).
    - Detailed data table and CSV download button.
    - Stratified visualizations (Pre-April 2018 Training Set vs Post-Cutoff Evaluation).
    - Academic disclaimer discussing training data overlap, small sample size, and single-chain limitations.
  - **Tab 5: Custom In Silico Experiment (Point Mutation)**:
    - Allows testing single-residue substitutions (e.g. `L8P`).
    - Validates wild-type residue at specified sequence index.
    - Predicts mutant model, compares against wild-type, and displays 3D superposition, TM-score, RMSD, and local coordinate shift.
    - Clear caveat emphasizing that in silico mutation comparisons reflect model sensitivity rather than wet-lab validated folding free energy changes ($\Delta\Delta G$).
- **Concurrency & Resource Management**: Enabled Gradio queue (`demo.queue(max_size=10)`) to ensure single-job serialized execution on GPU instances.

---

## 2. Test Execution Summary

Tests are implemented in `tests/test_stage_7.py`.

```
============================= test session starts =============================
platform win32 -- Python 3.11.4, pytest-9.2.0, pluggy-1.7.0
tests/test_stage_7.py::test_handle_get_structure_db PASSED               [ 16%]
tests/test_stage_7.py::test_handle_suggest_pdbs PASSED                   [ 33%]
tests/test_stage_7.py::test_handle_compare_structures PASSED             [ 50%]
tests/test_stage_7.py::test_load_benchmark_data PASSED                   [ 66%]
tests/test_stage_7.py::test_handle_custom_experiment_stub PASSED         [ 83%]
tests/test_stage_7.py::test_gradio_app_build_and_client PASSED           [100%]

======================== 6 passed, 7 warnings in 6.36s ========================
```

Total project test suite status across Stages 0 through 7: **46 passed in 10.66s**.

---

## 3. What is NOT TESTED

- **Live ColabFold GPU Execution in UI**: Live neural network inference inside Tab 2 and Tab 5 requires a CUDA GPU environment and ColabFold installation. In the local environment, the UI gracefully executes the instant AlphaFold DB REST API route or safe stub testing mode (`PREDICTOR=stub`). Full end-to-end GPU inference is marked **NOT TESTED (needs Colab GPU)**.
- **Public Gradio Tunneling (`share=True`)**: Not launched locally to avoid generating ephemeral WAN tunnels during automated test execution. Tested with local loopback `Client(local_url)`.

---

## 4. Manual Actions for User

**None**. All local UI handlers, visualization builders, and API client bindings operate autonomously and pass test suites.
