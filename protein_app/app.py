"""Gradio Web Application for Protein Structure Prediction with AlphaFold.

Provides an interactive, beginner-friendly graphical interface with 5 core tabs:
1. Overview: Problem intro, pipeline explanation, and system diagnostics.
2. Get Structure: Instant retrieval from AlphaFold DB or live ColabFold GPU prediction.
3. Compare with Real Structure: RCSB PDB superposition, TM-score, RMSD, GDT-TS, and verdict.
4. Benchmark & Accuracy: 10-protein validation, 95% Wilson CI, and stratified training set analysis.
5. Custom Experiment: In silico point mutations (e.g. L8P) and structural shift comparisons.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import gradio as gr
import gradio_client.utils as client_utils
import numpy as np
import pandas as pd

# Compatibility patch: prevent TypeError in gradio_client when JSON schema has boolean additionalProperties
_orig_json_schema = client_utils._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema(schema, defs)


client_utils._json_schema_to_python_type = _safe_json_schema_to_python_type

from protein_app import benchmark, config, evaluate, fetch, parse, pdb_mapping, predict, viz
from protein_app.config import DATA_DIR, DATA_SEED_DIR, is_gpu_available, is_stub_mode

logger = logging.getLogger("protein_app.app")

# Ensure directories exist
config.ensure_directories()


def get_status_banner_html() -> str:
    """Generate system status header banner."""
    gpu = is_gpu_available()
    stub = is_stub_mode()

    if stub:
        return """
        <div style="background-color: #fee2e2; border: 2px solid #ef4444; color: #991b1b; padding: 12px 16px; border-radius: 8px; margin-bottom: 16px; font-weight: 600; text-align: center; font-size: 15px;">
            ⚠️ STUB MODE: not real AlphaFold output (for local development/testing only)
        </div>
        """
    if not gpu:
        return """
        <div style="background-color: #f0fdf4; border: 1px solid #bbf7d0; color: #166534; padding: 10px 16px; border-radius: 8px; margin-bottom: 16px; font-size: 14px;">
            💡 <b>Running in CPU / Database Mode:</b> 'Fetch from AlphaFold DB' works instantly for any UniProt protein without a GPU.
            Live ColabFold neural network predictions run when hosted on a GPU in Google Colab.
        </div>
        """
    return """
    <div style="background-color: #ecfdf5; border: 1px solid #6ee7b7; color: #065f46; padding: 10px 16px; border-radius: 8px; margin-bottom: 16px; font-size: 14px;">
        🚀 <b>GPU Acceleration Active:</b> Ready for live AlphaFold 2 / ColabFold structure predictions.
    </div>
    """


# -----------------------------------------------------------------------------
# TAB 2 HANDLERS: GET STRUCTURE
# -----------------------------------------------------------------------------

def handle_get_structure(
    method: str,
    uniprot_id: str,
    sequence_input: str,
    residue_range: str = "",
    progress=gr.Progress(track_tqdm=True),
) -> tuple[str, str, str, str, Any, Any, Any, str | None, dict[str, Any]]:
    """Handler for obtaining a 3D structure via AlphaFold DB or prediction."""
    clean_unp = (uniprot_id or "").strip().upper()
    clean_seq = (sequence_input or "").strip()
    range_str = (residue_range or "").strip()

    try:
        range_tuple = parse.parse_residue_range(range_str) if range_str else None

        if method == "Fetch from AlphaFold DB (instant, no GPU)":
            if not clean_unp:
                raise ValueError("Please provide a valid UniProt accession (e.g. 'P0CG48' for Ubiquitin).")

            progress(0.2, desc="Querying AlphaFold DB API...")
            af_res = fetch.fetch_alphafold_db(clean_unp)
            raw_pdb = af_res["pdb_path"]
            raw_pae = af_res["pae_path"]

            if range_tuple:
                start_r, end_r = range_tuple
                progress(0.4, desc=f"Slicing structure to residues {start_r}-{end_r}...")
                sliced_pdb = DATA_DIR / "structures" / f"afdb_{clean_unp}_{start_r}_{end_r}.pdb"
                pdb_path = parse.slice_pdb_by_residue_range(raw_pdb, start_r, end_r, sliced_pdb)
                if raw_pae and Path(raw_pae).exists():
                    sliced_pae = DATA_DIR / "structures" / f"afdb_{clean_unp}_{start_r}_{end_r}_pae.json"
                    pae_path = parse.slice_pae_by_residue_range(raw_pae, start_r, end_r, sliced_pae)
                else:
                    pae_path = None
                source_name = f"AlphaFold DB ({clean_unp}:{start_r}-{end_r})"
            else:
                pdb_path = raw_pdb
                pae_path = raw_pae
                source_name = f"AlphaFold DB ({clean_unp})"

            is_stub = False
        else:
            # Predict with AlphaFold
            progress(0.1, desc="Validating sequence...")
            if clean_seq:
                if range_tuple:
                    start_r, end_r = range_tuple
                    target_seq = clean_seq[start_r - 1 : end_r]
                else:
                    target_seq = clean_seq
                target_name = clean_unp if clean_unp else "custom_protein"
            elif clean_unp:
                progress(0.2, desc="Fetching sequence from UniProt...")
                _, full_seq = fetch.fetch_uniprot_sequence(clean_unp)
                if range_tuple:
                    start_r, end_r = range_tuple
                    target_seq = full_seq[start_r - 1 : end_r]
                    target_name = f"{clean_unp}_{start_r}_{end_r}"
                else:
                    target_seq = full_seq
                    target_name = clean_unp
                    if len(target_seq) > 400:
                        raise ValueError(
                            f"UniProt sequence for {clean_unp} has {len(target_seq)} residues, which exceeds the 400-residue limit for Colab GPU.\n"
                            f"Please specify a domain residue range (e.g. '1-76' for Ubiquitin) in the 'Residue range' box."
                        )
            else:
                raise ValueError("Please enter a UniProt ID or paste an amino acid sequence.")

            progress(0.4, desc="Running structure prediction...")
            pred_res = predict.predict_structure(
                sequence=target_seq,
                name=target_name,
            )
            pdb_path = pred_res["pdb_path"]
            pae_path = pred_res["scores_path"]
            source_name = f"AlphaFold Prediction ({target_name})"
            is_stub = pred_res["is_stub"]

        progress(0.7, desc="Parsing coordinates and confidence scores...")
        parsed = parse.parse_structure_and_confidence(pdb_path, pae_path=pae_path)
        pdb_text = pdb_path.read_text(encoding="utf-8")

        # 1. 3D Viewer HTML (Self-contained inlined iframe)
        viewer_html = viz.render_3dmol_plddt(pdb_text)

        # 2. Metric Cards
        mean_plddt = f"{parsed['mean_plddt']:.1f} / 100"
        high_acc = f"{parsed['fraction_above_90'] * 100:.1f}%"
        confident = f"{parsed['fraction_above_70'] * 100:.1f}%"

        # 3. Plots
        plddt_fig = viz.plot_plddt_per_residue(
            residue_numbers=parsed["residue_numbers"],
            plddt_values=parsed["b_factors"],
            protein_name=source_name,
        )

        if parsed["pae_matrix"] is not None:
            pae_fig = viz.plot_pae_heatmap(
                pae_matrix=parsed["pae_matrix"],
                protein_name=source_name,
            )
        else:
            pae_fig = None

        # 4. Static 3D Fallback Figure (Matplotlib C-alpha trace)
        fallback_fig = viz.plot_static_ca_plddt_fallback(
            coords=parsed["coords"],
            plddt_scores=parsed["b_factors"],
            title=f"Static 3D Fallback: {source_name}",
        )

        state_data = {
            "source": source_name,
            "pdb_path": str(pdb_path),
            "pae_path": str(pae_path) if pae_path else None,
            "sequence": parsed["sequence"],
            "uniprot_id": clean_unp,
            "mean_plddt": parsed["mean_plddt"],
            "is_stub": is_stub,
        }

        progress(1.0, desc="Done!")
        return (
            viewer_html,
            mean_plddt,
            high_acc,
            confident,
            plddt_fig,
            pae_fig,
            fallback_fig,
            str(pdb_path),
            state_data,
        )

    except Exception as exc:
        logger.exception("Error in handle_get_structure: %s", exc)
        err_msg = f"<div style='color: #dc2626; padding: 12px; background: #fee2e2; border-radius: 6px;'><b>Error:</b> {exc}</div>"
        return err_msg, "--", "--", "--", None, None, None, None, {}


# -----------------------------------------------------------------------------
# TAB 3 HANDLERS: COMPARE WITH REAL STRUCTURE
# -----------------------------------------------------------------------------

def handle_suggest_pdbs(uniprot_id: str) -> pd.DataFrame:
    """Find candidate experimental PDB structures for a UniProt ID."""
    clean_unp = (uniprot_id or "").strip().upper()
    if not clean_unp:
        return pd.DataFrame()

    suggestions = pdb_mapping.suggest_pdb_structures(clean_unp, max_results=6)
    if not suggestions:
        return pd.DataFrame([{"Notice": f"No experimental structures found for {clean_unp}. You can enter a PDB ID manually."}])

    df = pd.DataFrame(suggestions)[["pdb_id", "chain_id", "resolution", "coverage", "experimental_method"]]
    df.columns = ["PDB Code", "Chain", "Resolution (Å)", "Coverage", "Method"]
    return df


def handle_compare_structures(
    current_state: dict[str, Any],
    pdb_id: str,
    chain_id: str,
    progress=gr.Progress(track_tqdm=True),
) -> tuple[str, str, str, str, str, str, str, Any, Any, str | None]:
    """Compare the currently loaded predicted structure with an experimental RCSB PDB."""
    if not current_state or "pdb_path" not in current_state:
        err = "<div style='color: #dc2626; padding: 12px; background: #fee2e2; border-radius: 6px;'><b>No prediction loaded:</b> Please retrieve a structure in Tab 2 ('Get Structure') first.</div>"
        return err, "", "--", "--", "--", "--", "--", None, None, None

    clean_pdb = (pdb_id or "").strip().upper()
    clean_chain = (chain_id or "A").strip()

    if len(clean_pdb) != 4 or not clean_pdb.isalnum():
        err = "<div style='color: #dc2626; padding: 12px; background: #fee2e2; border-radius: 6px;'><b>Invalid PDB ID:</b> Please enter a 4-character code (e.g. '1UBQ').</div>"
        return err, "", "--", "--", "--", "--", "--", None, None, None

    try:
        progress(0.2, desc=f"Downloading experimental PDB {clean_pdb}...")
        exp_pdb_path = fetch.fetch_rcsb_pdb(clean_pdb)
        pred_pdb_path = Path(current_state["pdb_path"])
        exp_data = parse.parse_pdb(exp_pdb_path, chain_id=clean_chain)

        progress(0.5, desc="Aligning sequences and superposing 3D structures...")
        out_superposed = Path(DATA_DIR / "structures" / f"superposed_{clean_pdb}.pdb")

        eval_res = evaluate.evaluate_prediction(
            pred_pdb=pred_pdb_path,
            exp_pdb=exp_pdb_path,
            pred_chain="A",
            exp_chain=clean_chain,
            out_superposed_pdb=out_superposed,
        )

        progress(0.8, desc="Rendering 3D overlay and metrics...")
        sup_text = out_superposed.read_text(encoding="utf-8")
        exp_text = exp_pdb_path.read_text(encoding="utf-8")

        viewer_html = viz.render_3dmol_superposition(sup_text, exp_text)

        # Verdict card with appropriate styling
        tm = eval_res["tm_score"]
        if tm >= 0.90:
            badge_color = "#166534"
            bg_color = "#dcfce7"
            badge_text = "VERY ACCURATE"
        elif tm >= 0.50:
            badge_color = "#854d0e"
            bg_color = "#fef9c3"
            badge_text = "CORRECT OVERALL FOLD"
        else:
            badge_color = "#991b1b"
            bg_color = "#fee2e2"
            badge_text = "DIFFERENT FOLD"

        cov_warning_html = ""
        if eval_res.get("coverage_warning"):
            cov_warning_html = (
                f'<div style="margin-top: 8px; padding: 8px 12px; background: #fffbeb; '
                f'border: 1px solid #f59e0b; border-radius: 6px; color: #92400e; font-size: 13px;">'
                f'<b>⚠️ Coverage Alert:</b> Experimental structure coverage is {eval_res["coverage"]*100:.1f}% '
                f'(<80%). Evaluation metrics reflect only the aligned region.</div>'
            )

        verdict_html = f"""
        <div style="background-color: {bg_color}; border: 1px solid {badge_color}; border-radius: 8px; padding: 14px 18px; margin-top: 10px;">
            <div style="font-weight: 700; color: {badge_color}; font-size: 15px; margin-bottom: 4px;">VERDICT: {badge_text}</div>
            <div style="font-size: 14px; color: #333;">{eval_res['verdict']}</div>
            <div style="font-size: 12px; color: #666; margin-top: 6px;">
                Aligned {eval_res['matched_residues_count']} C-alpha residues against experimental chain {clean_chain} (total exp length: {eval_res['exp_length']} residues).
            </div>
            {cov_warning_html}
        </div>
        """

        tm_card = f"{eval_res['tm_score']:.4f}"
        rmsd_card = f"{eval_res['rmsd']:.2f} Å"
        gdt_card = f"{eval_res['gdt_ts_approx']:.1f}%"
        plddt_card = f"{current_state.get('mean_plddt', 0.0):.1f}"
        coverage_card = f"{eval_res.get('coverage', 1.0)*100:.1f}% ({eval_res['matched_residues_count']}/{eval_res['exp_length']} res)"

        error_plot = viz.plot_per_residue_error(
            residue_details=eval_res["matched_residues"],
            protein_name=f"Prediction vs {clean_pdb}:{clean_chain}",
        )

        fallback_sup_fig = viz.plot_static_superposition_fallback(
            pred_coords=eval_res["superposed_pred_coords"],
            exp_coords=exp_data["coords"],
            title=f"Static 3D Overlay: Prediction vs {clean_pdb}:{clean_chain}",
        )

        progress(1.0, desc="Comparison complete!")
        return (
            viewer_html,
            verdict_html,
            tm_card,
            rmsd_card,
            gdt_card,
            plddt_card,
            coverage_card,
            error_plot,
            fallback_sup_fig,
            str(out_superposed),
        )

    except Exception as exc:
        logger.exception("Error comparing structures: %s", exc)
        err = f"<div style='color: #dc2626; padding: 12px; background: #fee2e2; border-radius: 6px;'><b>Comparison failed:</b> {exc}</div>"
        return err, "", "--", "--", "--", "--", "--", None, None, None


# -----------------------------------------------------------------------------
# TAB 4 HANDLERS: BENCHMARK
# -----------------------------------------------------------------------------

def load_or_run_benchmark_data(
    recompute: bool = False,
    progress=gr.Progress(track_tqdm=True),
) -> tuple[pd.DataFrame, str, str, str, str, Any, Any, str | None]:
    """Load cached benchmark results or recompute all targets."""
    results_path = DATA_DIR / "results.csv"
    seed_results = DATA_SEED_DIR / "results.csv"
    summary_path = DATA_DIR / "benchmark" / "summary.json"
    seed_summary = DATA_SEED_DIR / "summary.json"

    if not recompute:
        for candidate_csv, candidate_json in [
            (results_path, summary_path),
            (seed_results, seed_summary),
        ]:
            if candidate_csv.exists() and candidate_json.exists():
                try:
                    df = pd.read_csv(candidate_csv)
                    summary = json.loads(candidate_json.read_text(encoding="utf-8"))
                    return _format_benchmark_outputs(df, summary, str(candidate_csv))
                except Exception as exc:
                    logger.warning("Failed loading cached benchmark: %s", exc)

    # Recompute benchmark
    progress(0.1, desc="Executing benchmark across all curated targets...")
    df, summary = benchmark.run_benchmark()
    benchmark.seed_benchmark_data(df, summary)
    return _format_benchmark_outputs(df, summary, str(results_path))


def _format_benchmark_outputs(
    df: pd.DataFrame,
    summary: dict[str, Any],
    csv_path: str,
) -> tuple[pd.DataFrame, str, str, str, str, Any, Any, str]:
    """Format benchmark metrics for display."""
    ov = summary["overall"]
    train = summary.get("in_training_set", {})
    novel = summary.get("novel_post_cutoff", {})

    success_str = f"{ov['success_rate']*100:.1f}%\n(95% CI: {ov['success_rate_ci_95'][0]*100:.1f}%–{ov['success_rate_ci_95'][1]*100:.1f}%)"
    high_acc_str = f"{ov['high_accuracy_rate']*100:.1f}%\n(95% CI: {ov['high_accuracy_ci_95'][0]*100:.1f}%–{ov['high_accuracy_ci_95'][1]*100:.1f}%)"
    mean_tm_str = f"{ov['mean_tm_score']:.4f}\n(Novel: {novel.get('mean_tm_score', 0):.3f})"
    mean_gdt_str = f"{ov['mean_gdt_ts']:.1f}%\n(Novel: {novel.get('mean_gdt_ts', 0):.1f}%)"

    bar_fig = viz.plot_benchmark_bar_chart(df)
    scatter_fig = viz.plot_plddt_vs_tm_scatter(df)

    display_df = df[
        [
            "name",
            "pdb_id",
            "length",
            "pdb_release_date",
            "possibly_in_training_set",
            "tm_score",
            "rmsd",
            "gdt_ts_approx",
            "mean_plddt",
            "verdict",
        ]
    ].copy()
    display_df.columns = [
        "Protein",
        "PDB",
        "Length",
        "Release Date",
        "In Training?",
        "TM-Score",
        "RMSD (Å)",
        "GDT-TS (%)",
        "Mean pLDDT",
        "Verdict",
    ]

    return (
        display_df,
        success_str,
        high_acc_str,
        mean_tm_str,
        mean_gdt_str,
        bar_fig,
        scatter_fig,
        csv_path,
    )


# -----------------------------------------------------------------------------
# TAB 5 HANDLERS: CUSTOM EXPERIMENT (MUTATION & SHIFT)
# -----------------------------------------------------------------------------

def handle_custom_experiment(
    uniprot_id: str,
    raw_sequence: str,
    mutation: str,
    truncation: str,
    progress=gr.Progress(track_tqdm=True),
) -> tuple[str, str, str, str, Any, str]:
    """Run in silico point mutation experiment comparing mutant vs wild-type."""
    clean_unp = (uniprot_id or "").strip().upper()
    clean_seq = (raw_sequence or "").strip()

    try:
        trunc_clean = (truncation or "").strip()
        range_tuple = parse.parse_residue_range(trunc_clean) if trunc_clean else None

        if clean_seq:
            if range_tuple:
                s_r, e_r = range_tuple
                raw_wt = clean_seq[s_r - 1 : e_r]
            else:
                raw_wt = clean_seq
            exp_name = clean_unp if clean_unp else "custom_wt"
        elif clean_unp:
            progress(0.1, desc=f"Fetching wild-type sequence for {clean_unp}...")
            _, full_seq = fetch.fetch_uniprot_sequence(clean_unp)
            if range_tuple:
                s_r, e_r = range_tuple
                raw_wt = full_seq[s_r - 1 : e_r]
                exp_name = f"{clean_unp}_{s_r}_{e_r}"
            else:
                raw_wt = full_seq
                exp_name = clean_unp
        else:
            raise ValueError("Please provide a UniProt ID or paste a wild-type sequence.")

        wt_seq = predict.validate_sequence(raw_wt)

        progress(0.2, desc="Applying point mutation...")
        mut_seq, change_desc = predict.apply_mutation_and_truncation(
            sequence=wt_seq,
            mutation=mutation,
            truncation=None,  # Already applied above
        )

        progress(0.4, desc="Predicting wild-type structure...")
        wt_pred = predict.predict_structure(sequence=wt_seq, name=f"{exp_name}_wt")

        progress(0.6, desc="Predicting mutant structure...")
        mut_pred = predict.predict_structure(sequence=mut_seq, name=f"{exp_name}_mut")

        progress(0.8, desc="Evaluating structural shift...")
        out_superposed = Path(DATA_DIR / "predictions" / f"superposed_mut_{mutation}.pdb")
        eval_res = evaluate.evaluate_prediction(
            pred_pdb=mut_pred["pdb_path"],
            exp_pdb=wt_pred["pdb_path"],
            pred_chain="A",
            exp_chain="A",
            out_superposed_pdb=out_superposed,
        )

        sup_text = out_superposed.read_text(encoding="utf-8")
        wt_text = Path(wt_pred["pdb_path"]).read_text(encoding="utf-8")

        viewer_html = viz.render_3dmol_superposition(sup_text, wt_text)

        tm_card = f"{eval_res['tm_score']:.4f}"
        rmsd_card = f"{eval_res['rmsd']:.2f} Å"
        matched_card = f"{eval_res['matched_residues_count']} residues"

        error_plot = viz.plot_per_residue_error(
            residue_details=eval_res["matched_residues"],
            protein_name=f"Mutant Shift vs Wild-Type ({change_desc})",
        )

        summary_text = f"""
        <div style="background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; margin-top: 10px;">
            <b>Experiment Summary:</b> {change_desc}<br>
            <b>Structural Deviation:</b> TM-score = {eval_res['tm_score']:.4f}, RMSD = {eval_res['rmsd']:.2f} Å.<br>
            <span style="color: #64748b; font-size: 13px;">
                (Note: Wild-type shown in Orange; Mutant shown in Blue).
            </span>
        </div>
        """

        progress(1.0, desc="Experiment complete!")
        return (
            viewer_html,
            tm_card,
            rmsd_card,
            matched_card,
            error_plot,
            summary_text,
        )

    except Exception as exc:
        logger.exception("Error in custom experiment: %s", exc)
        err = f"<div style='color: #dc2626; padding: 12px; background: #fee2e2; border-radius: 6px;'><b>Experiment failed:</b> {exc}</div>"
        return err, "--", "--", "--", None, ""


# -----------------------------------------------------------------------------
# APP BUILDER
# -----------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    """Build the complete Gradio Blocks application."""
    logger.info("Initializing Gradio app (Gradio %s)...", gr.__version__)
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="amber",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    )

    with gr.Blocks(theme=theme, title="Protein Structure Prediction with AlphaFold") as demo:
        # Session State for currently active structure
        current_structure_state = gr.State()

        # Title & System Status Banner
        gr.Markdown(
            """
            # 🧬 Protein Structure Prediction with AlphaFold
            ### Artificial Intelligence Coursework Project
            Explore how deep learning predicts 3D biological nano-machines from 1D amino acid sequences.
            """
        )
        gr.HTML(value=get_status_banner_html)

        with gr.Tabs() as tabs:
            # =================================================================
            # TAB 1: OVERVIEW & PIPELINE
            # =================================================================
            with gr.Tab("📖 Overview & Science"):
                gr.Markdown(
                    """
                    ### 🔬 The Protein Folding Problem in Plain Words
                    Proteins are the microscopic machines that make biology work: antibodies fight viruses, enzymes digest food,
                    and hemoglobin carries oxygen in your blood.

                    Every protein is assembled as a **linear chain of chemical building blocks called amino acids** (like letters in a sentence).
                    To perform its biological function, this 1D chain must spontaneously fold into an intricate **3D origami shape**.
                    For over 50 years, predicting a protein's 3D shape strictly from its sequence of letters was one of biology's greatest grand challenges.

                    In 2020, DeepMind introduced **AlphaFold 2**, demonstrating that attention-based neural networks (the Evoformer architecture)
                    could predict protein 3D structures with atomic accuracy comparable to multimillion-dollar experimental methods like X-ray crystallography or cryo-EM.
                    """
                )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown(
                            """
                            #### 🚀 How This Application Works
                            1. **Get Structure (Tab 2)**:
                               - **Predict with AlphaFold**: Runs ColabFold live using the remote MMseqs2 server to generate an MSA, then feeds it through AlphaFold neural network weights on the Colab GPU.
                               - **Fetch from AlphaFold DB**: Instantly downloads precomputed 3D coordinates and error matrices from EMBL-EBI without needing a GPU.
                            2. **Compare with Real Structure (Tab 3)**:
                               - Pulls experimental crystal structures from the worldwide Protein Data Bank (RCSB PDB).
                               - Uses structural superposition to overlay prediction and reality in 3D.
                               - Computes quantitative accuracy metrics: **TM-score**, **RMSD**, and **approximate GDT-TS**.
                            3. **Benchmark & Accuracy (Tab 4)**:
                               - Runs a 10-protein benchmark comparing pre-cutoff training targets against novel post-2018 structures.
                               - Computes statistical confidence intervals using the 95% Wilson score formula.
                            4. **Custom Experiment (Tab 5)**:
                               - Introduces in silico point mutations (e.g., L8P) to explore predicted structural impacts.
                            """
                        )
                    with gr.Column():
                        gr.Markdown(
                            """
                            #### 📐 Structural Accuracy Metrics Explained
                            - **pLDDT (0 to 100)**: AlphaFold's *confidence* in its own prediction.
                              - **>90 (Dark Blue)**: Near-crystallographic accuracy.
                              - **70–90 (Light Blue)**: Reliable backbone prediction.
                              - **50–70 (Yellow)**: Low confidence.
                              - **<50 (Orange)**: Very low confidence (often disordered in nature).
                            - **RMSD (Ångströms)**: Average spatial distance between atomic coordinates. Lower is better (<2.0 Å is very close).
                            - **TM-Score (0.0 to 1.0)**: Measures global fold topology similarity (length-independent).
                              - **>= 0.90**: Very accurate model.
                              - **0.50 to 0.90**: Correct overall fold.
                              - **< 0.50**: Different fold (random pairs average ~0.17).
                            - **GDT-TS (%)**: CASP competition benchmark measuring the percentage of residues falling within 1, 2, 4, and 8 Å distance thresholds.
                            """
                        )

            # =================================================================
            # TAB 2: GET STRUCTURE
            # =================================================================
            with gr.Tab("🔍 Get Structure"):
                gr.Markdown("### Retrieve or Predict a 3D Protein Structure")

                with gr.Row():
                    with gr.Column(scale=1):
                        method_choice = gr.Radio(
                            choices=[
                                "Fetch from AlphaFold DB (instant, no GPU)",
                                "Predict with AlphaFold (GPU)",
                            ],
                            value="Fetch from AlphaFold DB (instant, no GPU)",
                            label="Method Selection",
                            info="Select database download (instant) or live neural network prediction (requires Colab GPU).",
                        )

                        uniprot_input = gr.Textbox(
                            label="UniProt Accession ID",
                            placeholder="e.g. P0CG48 (Ubiquitin), P00698 (Lysozyme), P36639 (MTH1)",
                            value="P0CG48",
                            info="Enter the alphanumeric UniProt ID.",
                        )

                        residue_range_input = gr.Textbox(
                            label="Residue Range (optional)",
                            placeholder="e.g. 1-76 for Ubiquitin domain",
                            value="1-76",
                            info="Slice to a specific domain (1-based, start-end) before prediction or DB fetch.",
                        )

                        sequence_input = gr.Textbox(
                            label="Paste Amino Acid Sequence (Optional for Live Prediction)",
                            placeholder="Paste 1-letter FASTA sequence (20 to 400 amino acids)...",
                            lines=3,
                        )

                        with gr.Row():
                            btn_get_struct = gr.Button("🚀 Get Structure", variant="primary")

                        gr.Markdown("#### Quick Sample Proteins:")
                        with gr.Row():
                            btn_ex_ubq = gr.Button("Ubiquitin (P0CG48: 1-76)", size="sm")
                            btn_ex_lyz = gr.Button("Lysozyme (P00698)", size="sm")
                            btn_ex_mth = gr.Button("MTH1 (P36639)", size="sm")
                            btn_ex_rbd = gr.Button("Spike RBD (P0DTC2: 333-526)", size="sm")

                        pdb_download_file = gr.File(label="Download Predicted PDB File", interactive=False)

                    with gr.Column(scale=2):
                        viewer_3d_output = gr.HTML(label="3D Molecular Structure (py3Dmol)")

                        with gr.Row():
                            card_mean_plddt = gr.Textbox(label="Mean pLDDT Confidence", value="--", interactive=False)
                            card_high_acc = gr.Textbox(label="Residues > 90 pLDDT", value="--", interactive=False)
                            card_confident = gr.Textbox(label="Residues > 70 pLDDT", value="--", interactive=False)

                        with gr.Accordion("Static 3D Fallback View (pLDDT Colored C-alpha Trace)", open=False):
                            plot_fallback_get = gr.Plot()

                with gr.Row():
                    with gr.Column():
                        plot_plddt_output = gr.Plot(label="Per-Residue pLDDT Confidence Profile")
                    with gr.Column():
                        plot_pae_output = gr.Plot(label="Predicted Aligned Error (PAE) Matrix")

                # Sample quick click actions
                btn_ex_ubq.click(lambda: ("P0CG48", "1-76", ""), outputs=[uniprot_input, residue_range_input, sequence_input])
                btn_ex_lyz.click(lambda: ("P00698", "19-147", ""), outputs=[uniprot_input, residue_range_input, sequence_input])
                btn_ex_mth.click(lambda: ("P36639", "", ""), outputs=[uniprot_input, residue_range_input, sequence_input])
                btn_ex_rbd.click(lambda: ("P0DTC2", "333-526", ""), outputs=[uniprot_input, residue_range_input, sequence_input])

                # Get Structure submit action
                btn_get_struct.click(
                    fn=handle_get_structure,
                    inputs=[method_choice, uniprot_input, sequence_input, residue_range_input],
                    outputs=[
                        viewer_3d_output,
                        card_mean_plddt,
                        card_high_acc,
                        card_confident,
                        plot_plddt_output,
                        plot_pae_output,
                        plot_fallback_get,
                        pdb_download_file,
                        current_structure_state,
                    ],
                )

            # =================================================================
            # TAB 3: COMPARE WITH REAL STRUCTURE
            # =================================================================
            with gr.Tab("⚖️ Compare with Real Structure"):
                gr.Markdown(
                    """
                    ### 3D Superposition & Experimental Validation
                    Compare the predicted structure against real experimental data determined via X-ray crystallography or cryo-EM.
                    """
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        comp_pdb_input = gr.Textbox(
                            label="Experimental RCSB PDB ID",
                            value="1UBQ",
                            placeholder="e.g. 1UBQ, 1LYZ, 8A0T",
                        )
                        comp_chain_input = gr.Textbox(
                            label="Target Chain",
                            value="A",
                            placeholder="e.g. A",
                        )

                        btn_suggest = gr.Button("🔎 Suggest PDBs for Current Protein", size="sm")
                        df_suggestions = gr.DataFrame(
                            headers=["PDB Code", "Chain", "Resolution (Å)", "Coverage", "Method"],
                            label="Recommended Experimental Structures from PDBe",
                            interactive=False,
                        )

                        btn_compare = gr.Button("⚡ Compare & Superpose", variant="primary")
                        superposed_download_file = gr.File(label="Download Superposed PDB File", interactive=False)

                    with gr.Column(scale=2):
                        viewer_comp_output = gr.HTML(label="Superposed 3D Structures")
                        verdict_output = gr.HTML()

                        with gr.Row():
                            card_tm = gr.Textbox(label="TM-Score (Length-Normalized)", value="--", interactive=False)
                            card_rmsd = gr.Textbox(label="RMSD (Ångströms)", value="--", interactive=False)
                            card_gdt = gr.Textbox(label="Approx. GDT-TS", value="--", interactive=False)
                            card_comp_plddt = gr.Textbox(label="Model Mean pLDDT", value="--", interactive=False)
                            card_coverage = gr.Textbox(label="Coverage (Aligned / Exp)", value="--", interactive=False)

                        with gr.Accordion("Static 3D Overlay Fallback", open=False):
                            plot_fallback_comp = gr.Plot()

                        plot_error_output = gr.Plot(label="Per-Residue Distance Deviation vs Experiment (Å)")

                # Suggest PDB button logic
                def _suggest_from_state(state):
                    unp = state.get("uniprot_id", "P0CG48") if state else "P0CG48"
                    return handle_suggest_pdbs(unp)

                btn_suggest.click(
                    fn=_suggest_from_state,
                    inputs=[current_structure_state],
                    outputs=[df_suggestions],
                )

                # Compare button logic
                btn_compare.click(
                    fn=handle_compare_structures,
                    inputs=[current_structure_state, comp_pdb_input, comp_chain_input],
                    outputs=[
                        viewer_comp_output,
                        verdict_output,
                        card_tm,
                        card_rmsd,
                        card_gdt,
                        card_comp_plddt,
                        card_coverage,
                        plot_error_output,
                        plot_fallback_comp,
                        superposed_download_file,
                    ],
                )

            # =================================================================
            # TAB 4: BENCHMARK & ACCURACY
            # =================================================================
            with gr.Tab("📊 Benchmark & Accuracy"):
                gr.Markdown(
                    """
                    ### 10-Target Accuracy Benchmark
                    Evaluates AlphaFold's performance across 10 single-chain proteins, comparing targets
                    that were in AlphaFold's historical training set (pre-April 2018) against **novel targets released post-cutoff (2020–2023)**.
                    """
                )

                with gr.Row():
                    card_bm_success = gr.Textbox(label="Success Rate (TM >= 0.5)", value="--", interactive=False)
                    card_bm_high_acc = gr.Textbox(label="High-Accuracy Rate (TM >= 0.9)", value="--", interactive=False)
                    card_bm_tm = gr.Textbox(label="Mean TM-Score", value="--", interactive=False)
                    card_bm_gdt = gr.Textbox(label="Mean Approx. GDT-TS", value="--", interactive=False)

                with gr.Row():
                    btn_load_bm = gr.Button("📂 Load Cached Benchmark", variant="primary")
                    btn_run_bm = gr.Button("🔄 Recompute Full Benchmark", variant="secondary")
                    bm_csv_download = gr.File(label="Download Full Benchmark CSV (results.csv)", interactive=False)

                df_benchmark_table = gr.DataFrame(label="Benchmark Results Table", interactive=False)

                with gr.Row():
                    with gr.Column():
                        plot_bm_bar = gr.Plot(label="TM-Scores by Protein Target")
                    with gr.Column():
                        plot_bm_scatter = gr.Plot(label="Confidence (pLDDT) vs Accuracy (TM-score)")

                gr.Markdown(
                    """
                    > [!NOTE] **Scientific Limitations & Interpretation**:
                    > - **Sample Size**: A benchmark of 10 proteins provides an illustrative demonstration rather than an exhaustive proteome-wide validation.
                    > - **Generalization**: AlphaFold achieves higher average TM scores (>0.97) on targets released before its training cutoff. On novel post-2018 proteins, accuracy remains high (>0.93), but deviations increase in flexible loops (such as SARS-CoV-2 Spike RBD 7BWJ, RMSD 2.74 Å).
                    > - **Static Approximation**: AlphaFold predicts a single static conformational state, whereas experimental proteins fluctuate dynamically in physiological solution.
                    """
                )

                btn_load_bm.click(
                    fn=lambda: load_or_run_benchmark_data(recompute=False),
                    inputs=[],
                    outputs=[
                        df_benchmark_table,
                        card_bm_success,
                        card_bm_high_acc,
                        card_bm_tm,
                        card_bm_gdt,
                        plot_bm_bar,
                        plot_bm_scatter,
                        bm_csv_download,
                    ],
                )

                btn_run_bm.click(
                    fn=lambda: load_or_run_benchmark_data(recompute=True),
                    inputs=[],
                    outputs=[
                        df_benchmark_table,
                        card_bm_success,
                        card_bm_high_acc,
                        card_bm_tm,
                        card_bm_gdt,
                        plot_bm_bar,
                        plot_bm_scatter,
                        bm_csv_download,
                    ],
                )

            # =================================================================
            # TAB 5: CUSTOM EXPERIMENT (MUTATIONS)
            # =================================================================
            with gr.Tab("🧪 Custom Experiment: In Silico Mutation"):
                gr.Markdown(
                    """
                    ### Point Mutation & Structural Shift Analysis
                    Introduce a point mutation (e.g. `L8P` for Ubiquitin) to compare the predicted mutant structure against wild-type.

                    > [!WARNING] **Disclaimer on Accuracy**:
                    > *No ground-truth accuracy can be claimed without an experimental structure (crystal/cryo-EM/NMR). This tab evaluates in silico predicted structural shifts only.*
                    """
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        mut_unp_input = gr.Textbox(
                            label="Wild-Type UniProt ID",
                            value="P0CG48",
                            placeholder="e.g. P0CG48 (Ubiquitin)",
                        )
                        mut_seq_input = gr.Textbox(
                            label="Or Paste Wild-Type Sequence (Optional)",
                            placeholder="Paste 1-letter amino acid sequence...",
                            lines=2,
                        )
                        mut_code_input = gr.Textbox(
                            label="Point Mutation (Format: OrigPosNew)",
                            value="L8P",
                            placeholder="e.g. L8P, K48R",
                            info="Format: <OriginalAA><1-based Position><NewAA>",
                        )
                        mut_trunc_input = gr.Textbox(
                            label="Residue Range / Truncation (Format: Start-End)",
                            value="1-76",
                            placeholder="e.g. 1-76 for Ubiquitin domain",
                            info="Select a specific sequence domain before applying point mutation.",
                        )

                        btn_run_mut = gr.Button("🧬 Run In Silico Experiment", variant="primary")

                    with gr.Column(scale=2):
                        viewer_mut_output = gr.HTML(label="Overlay: Mutant (Blue) vs Wild-Type (Orange)")
                        mut_summary_output = gr.HTML()

                        with gr.Row():
                            card_mut_tm = gr.Textbox(label="Shift TM-Score", value="--", interactive=False)
                            card_mut_rmsd = gr.Textbox(label="Shift RMSD (Å)", value="--", interactive=False)
                            card_mut_matched = gr.Textbox(label="Aligned Residues", value="--", interactive=False)

                        plot_mut_error = gr.Plot(label="Per-Residue Positional Deviation (Å)")

                btn_run_mut.click(
                    fn=handle_custom_experiment,
                    inputs=[mut_unp_input, mut_seq_input, mut_code_input, mut_trunc_input],
                    outputs=[
                        viewer_mut_output,
                        card_mut_tm,
                        card_mut_rmsd,
                        card_mut_matched,
                        plot_mut_error,
                        mut_summary_output,
                    ],
                )

    return demo


def launch_app() -> None:
    """Launch the Gradio application."""
    demo = build_app()
    # Queue single concurrent job to protect GPU memory
    demo.queue(default_concurrency_limit=1)
    demo.launch(share=False, server_port=7860)


if __name__ == "__main__":
    launch_app()
