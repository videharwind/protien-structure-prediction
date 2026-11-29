# Project Progress Tracker: Protein Structure Prediction with AlphaFold

## Overall Status
- Current Stage: Stage 9 (Colab manual testing & remediation verified locally)
- Virtual Environment: Python 3.11 `.venv` on Windows (pytest 59/59 passing)
- Target Environment: Google Colab (Tesla T4 GPU, Python 3.13)
- Last Updated: 2026-11-29

| Stage | Name | Status | Key Outputs | Notes |
|---|---|---|---|---|
| Stage 0 | Scaffolding | DONE | `.venv`, `requirements-local.txt`, `requirements-colab.txt`, `protein_app/config.py`, `tests/test_stage_0.py` | tmtools binary wheel verified on Windows; 4/4 pytest passing |
| Stage 1 | Data access | DONE | `protein_app/fetch.py`, `protein_app/pdb_mapping.py`, `tests/test_stage_1.py` | UniProt, AlphaFold DB, RCSB PDB, PDBe mapping; 8/8 pytest passing |
| Stage 2 | Benchmark targets | DONE | `config/targets.csv`, `protein_app/validate_targets.py`, `tests/test_stage_2.py` | 10 targets (<500 residues, 3 post-2018, all >=90% identity, UniProt ranges added); 4/4 pytest passing |
| Stage 3 | Parsing & confidence | DONE | `protein_app/parse.py`, `tests/test_stage_3.py` | C-alpha coords, pLDDT stats, PAE matrix parsing, residue range slicing; 6/6 pytest passing |
| Stage 4 | Evaluation & metrics | DONE | `protein_app/evaluate.py`, `tests/test_stage_4.py` | TM-score, RMSD, approx GDT-TS, superposition, verdicts, coverage checks; 6/6 pytest passing |
| Stage 5 | Prediction module | DONE | `protein_app/predict.py`, `protein_app/colabfold_io.py`, `tests/test_stage_5.py` | ColabFold CLI integration (`mmseqs2_uniref_env`), tolerant output discovery, clean error formatting; 9/9 pytest passing |
| Stage 6 | Benchmark runner | DONE | `protein_app/benchmark.py`, `data/results.csv`, `data_seed/` | 10 real targets evaluated with domain range slicing; 100% success rate (95% CI: 72.2%-100%); 40/40 pytest passing |
| Stage 7 | Gradio web app | DONE | `protein_app/viz.py`, `protein_app/app.py`, `tests/test_stage_7.py` | 5 tabs, offline bundled `3Dmol-min.js`, static 3D fallbacks, range slicing inputs; 6/6 pytest passing |
| Stage 8 | Colab notebook | DONE | `notebook/AlphaFold_Project.ipynb`, `scripts/`, `tests/test_stage_8.py` | Validated nbformat notebook with 8 pedagogical cell pairs; 5/5 pytest passing |
| Stage 9 | Colab manual testing & fixes | IN PROGRESS | `reports/stage_9.md`, `reports/stage_9_fixes.md`, `tests/test_colabfold_contract.py`, `tests/test_notebook_execution.py` | Fixed ColabFold `--msa-mode`, smoke test dict access, offline 3D viewer, pinned v1.5.5, range slicing; 59/59 pytest passing; ready for user Colab re-run |
| Stage 10 | Final documentation & QA | PENDING | `README.md`, `reports/PROJECT_NOTES.md`, `reports/FINAL_CHECKLIST.md` | Awaiting user Colab test results before starting |

## Real Empirical Benchmark Numbers
Derived from real computation on all 10 curated benchmark targets against experimental structures (`data/benchmark/summary.json`):
- Overall (N=10):
  - **Success Rate (TM $\ge 0.5$)**: 100.0% (95% Wilson CI: 72.2% – 100.0%)
  - **High Accuracy Rate (TM $\ge 0.9$)**: 90.0% (95% Wilson CI: 59.6% – 98.2%)
  - **Mean TM-Score**: 0.9624
  - **Mean GDT-TS**: 95.80%
  - **Mean RMSD**: 0.831 Å
  - **Mean pLDDT**: 93.47
- Stratification:
  - **Training Set ($\le$ 2018, N=7)**: Mean TM = 0.9749, Mean GDT-TS = 98.16%, Mean RMSD = 0.617 Å, Mean pLDDT = 95.73
  - **Novel Post-Cutoff (> 2018, N=3)**: Mean TM = 0.9333, Mean GDT-TS = 90.29%, Mean RMSD = 1.330 Å, Mean pLDDT = 88.20

## Remediation & Design Notes (Stage 9)
1. **ColabFold CLI**: Pinned `--msa-mode mmseqs2_uniref_env` and validated against official help output in `tests/test_colabfold_contract.py`.
2. **Offline 3Dmol.js**: Bundled `3Dmol-min.js` (481 KB) locally in `protein_app/assets/` and inlined into `<iframe>` `srcdoc` to guarantee offline rendering in Gradio.
3. **Smoke Test Robustness**: Switched to dictionary access `af_res["pdb_path"]` and subprocess CLI checks with non-zero exit validation. Mocked execution passes in `tests/test_notebook_execution.py`.
4. **Polyubiquitin Resolution**: Sliced `P0CG48` to residues `1-76` matching mature single-chain ubiquitin `1UBQ` (100% identity and coverage).
