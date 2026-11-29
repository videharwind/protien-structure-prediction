"""Tests for Stage 7: Gradio Web Application and Visualization.

Verifies:
1. Direct execution of each UI handler function with real cached benchmark data:
   - `handle_get_structure` (AlphaFold DB fetch, 3D viewer, pLDDT plot, PAE plot)
   - `handle_suggest_pdbs` (PDBe mapping recommendations dataframe)
   - `handle_compare_structures` (3D superposition, TM-score, RMSD, verdict, error plot)
   - `load_or_run_benchmark_data` (summary cards, bar chart, scatter plot, table)
   - `handle_custom_experiment` (in silico mutation comparison)
2. App construction and background local launch verified via gradio_client.
"""

from __future__ import annotations

import time
import pandas as pd
import pytest

from protein_app import app, config


def test_handle_get_structure_db():
    """Verify Tab 2 handler retrieves real Ubiquitin structure from cache with domain range."""
    (
        viewer_html,
        mean_plddt,
        high_acc,
        confident,
        plddt_fig,
        pae_fig,
        fallback_fig,
        pdb_path,
        state_data,
    ) = app.handle_get_structure(
        method="Fetch from AlphaFold DB (instant, no GPU)",
        uniprot_id="P0CG48",
        sequence_input="",
        residue_range="1-76",
    )

    assert "<iframe" in viewer_html and "3Dmol" in viewer_html
    assert float(mean_plddt.split()[0]) > 80.0
    assert "%" in high_acc
    assert "%" in confident
    assert plddt_fig is not None
    assert pae_fig is not None
    assert fallback_fig is not None
    assert pdb_path is not None
    assert state_data["uniprot_id"] == "P0CG48"


def test_handle_suggest_pdbs():
    """Verify Tab 3 PDB structure suggestion handler."""
    df = app.handle_suggest_pdbs("P0CG48")
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert "PDB Code" in df.columns
    assert "Coverage" in df.columns


def test_handle_compare_structures():
    """Verify Tab 3 structure comparison handler between prediction and 1UBQ."""
    # Fake state simulating prior get_structure call on Ubiquitin
    pdb_path = config.CACHE_DIR / "afdb_P0CG48.pdb"
    assert pdb_path.exists()
    state = {
        "source": "AlphaFold DB (P0CG48)",
        "pdb_path": str(pdb_path),
        "mean_plddt": 88.65,
        "uniprot_id": "P0CG48",
    }

    (
        viewer_html,
        verdict_html,
        tm_card,
        rmsd_card,
        gdt_card,
        plddt_card,
        coverage_card,
        error_plot,
        fallback_sup_fig,
        superposed_path,
    ) = app.handle_compare_structures(
        current_state=state,
        pdb_id="1UBQ",
        chain_id="A",
    )

    assert "<iframe" in viewer_html and "3D Structural Overlay" in viewer_html
    assert "VERY ACCURATE" in verdict_html
    assert float(tm_card) >= 0.90
    assert float(rmsd_card.split()[0]) < 1.5
    assert float(gdt_card.replace("%", "")) > 85.0
    assert "%" in coverage_card
    assert error_plot is not None
    assert fallback_sup_fig is not None
    assert superposed_path is not None


def test_load_benchmark_data():
    """Verify Tab 4 benchmark loading handler."""
    (
        df_display,
        success_str,
        high_acc_str,
        mean_tm_str,
        mean_gdt_str,
        bar_fig,
        scatter_fig,
        csv_path,
    ) = app.load_or_run_benchmark_data(recompute=False)

    assert len(df_display) == 10
    assert "100.0%" in success_str
    assert "90.0%" in high_acc_str
    assert "0.96" in mean_tm_str
    assert "95." in mean_gdt_str
    assert bar_fig is not None
    assert scatter_fig is not None
    assert csv_path.endswith(".csv")


def test_handle_custom_experiment_stub(monkeypatch):
    """Verify Tab 5 custom mutation handler in stub mode."""
    monkeypatch.setenv("PREDICTOR", "stub")
    monkeypatch.setattr(config, "is_gpu_available", lambda: False)

    (
        viewer_html,
        tm_card,
        rmsd_card,
        matched_card,
        error_plot,
        summary_text,
    ) = app.handle_custom_experiment(
        uniprot_id="",
        raw_sequence="MQIFVKTLTGKTITLEVEPS",
        mutation="L8P",
        truncation="",
    )

    assert "<iframe" in viewer_html
    assert float(tm_card) > 0.0
    assert "L8P" in summary_text
    assert error_plot is not None


def test_gradio_app_build_and_client():
    """Verify building the Blocks app, launching locally, and connecting via gradio_client."""
    from gradio_client import Client

    demo = app.build_app()
    # Launch in a background thread on an ephemeral port
    port = 7868
    app_instance, local_url, _ = demo.launch(
        prevent_thread_lock=True,
        server_port=port,
        show_error=True,
    )

    try:
        # Give the server 1 second to bind
        time.sleep(1.0)
        target_url = local_url or f"http://127.0.0.1:{port}/"
        client = Client(target_url)
        # Verify client can inspect available endpoints
        endpoints = client.view_api(all_endpoints=True, print_info=False, return_format="dict")
        assert isinstance(endpoints, dict)
        assert len(client.endpoints) > 0
    finally:
        demo.close()
