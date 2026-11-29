"""Visualization module for 3D molecular structures, pLDDT plots, and PAE heatmaps.

Renders:
1. Interactive 3D molecular structures using py3Dmol:
   - Colored by AlphaFold pLDDT confidence (Dark Blue >90, Light Blue 70-90, Yellow 50-70, Orange <50).
   - Dual-structure superposition (Prediction in Blue, Experimental in Orange).
2. Plotly per-residue pLDDT confidence plots with colored bands.
3. Plotly 2D Predicted Aligned Error (PAE) heatmaps.
4. Plotly per-residue distance error plots for structure comparison.
5. Plotly benchmark summary charts (TM-score bar charts, pLDDT vs TM scatter).
"""

from __future__ import annotations

import html
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless web rendering
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import py3Dmol

from protein_app.config import DATA_DIR, DATA_SEED_DIR

logger = logging.getLogger("protein_app.viz")

# Cached 3Dmol javascript string
_INLINED_3DMOL_JS: str | None = None


def get_inlined_3dmol_js() -> str:
    """Retrieve self-contained 3Dmol-min.js content to inline in viewer iframes.

    Avoids any external CDN network requests, preventing '3Dmol.js failed to load'
    browser errors caused by network blocks or Content Security Policies.
    """
    global _INLINED_3DMOL_JS
    if _INLINED_3DMOL_JS is not None:
        return _INLINED_3DMOL_JS

    search_paths = [
        Path(__file__).resolve().parent / "assets" / "3Dmol-min.js",
        DATA_DIR / "assets" / "3Dmol-min.js",
        DATA_SEED_DIR / "assets" / "3Dmol-min.js",
    ]

    for p in search_paths:
        if p.exists() and p.stat().st_size > 10000:
            try:
                _INLINED_3DMOL_JS = p.read_text(encoding="utf-8")
                logger.info("Loaded inlined 3Dmol.js from %s (%d bytes)", p, len(_INLINED_3DMOL_JS))
                return _INLINED_3DMOL_JS
            except Exception as e:
                logger.warning("Failed reading 3Dmol.js from %s: %e", p, e)

    logger.warning("Local 3Dmol-min.js not found in assets; falling back to empty inlined script.")
    _INLINED_3DMOL_JS = ""
    return _INLINED_3DMOL_JS

# AlphaFold standard color palette
COLOR_VERY_HIGH = "#0053D6"  # Dark Blue: pLDDT > 90
COLOR_CONFIDENT = "#65CBF3"  # Light Blue: 70 <= pLDDT < 90
COLOR_LOW = "#FFDB13"        # Yellow: 50 <= pLDDT < 70
COLOR_VERY_LOW = "#FF7D45"   # Orange: pLDDT < 50

# Superposition color palette
COLOR_PREDICTION = "#1f77b4"  # Distinct Blue
COLOR_EXPERIMENT = "#ff7f0e"  # Distinct Orange


def _wrap_in_self_contained_iframe(body_content: str, width: int, height: int) -> str:
    """Wrap 3Dmol viewer content inside an isolated iframe with inlined 3Dmol.js.

    Uses html.escape to safely inject into srcdoc, ensuring the browser executes
    scripts in a clean context with no external CDN dependency.
    """
    inlined_js = get_inlined_3dmol_js()
    script_tag = (
        f"<script>\n{inlined_js}\n</script>"
        if inlined_js
        else '<script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js"></script>'
    )

    doc = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    {script_tag}
    <style>
        body {{ margin: 0; padding: 4px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: transparent; overflow-x: hidden; }}
    </style>
</head>
<body>
    {body_content}
</body>
</html>"""

    escaped_doc = html.escape(doc, quote=True)
    iframe_height = height + 75
    return (
        f'<iframe style="width: 100%; height: {iframe_height}px; border: 1px solid #e2e8f0; '
        f'border-radius: 8px; background: #ffffff;" srcdoc="{escaped_doc}"></iframe>'
    )


def render_3dmol_plddt(pdb_text: str, width: int = 600, height: int = 420) -> str:
    """Render an interactive 3D protein structure coloured by AlphaFold pLDDT confidence.

    Args:
        pdb_text: PDB coordinate file text content.
        width: Canvas width in pixels.
        height: Canvas height in pixels.

    Returns:
        Self-contained HTML string with py3Dmol interactive viewer and legend.
    """
    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")

    # Apply AlphaFold pLDDT discrete coloring scheme based on B-factor
    # Default / base: Very Low (<50)
    view.setStyle({"cartoon": {"color": COLOR_VERY_LOW}})
    # Low confidence (50 to 70)
    view.setStyle({"b": {"between": [50.0, 70.0]}}, {"cartoon": {"color": COLOR_LOW}})
    # Confident (70 to 90)
    view.setStyle({"b": {"between": [70.0, 90.0]}}, {"cartoon": {"color": COLOR_CONFIDENT}})
    # Very high confidence (>=90)
    view.setStyle({"b": {"gte": 90.0}}, {"cartoon": {"color": COLOR_VERY_HIGH}})

    view.zoomTo()
    raw_html = view._make_html()

    legend_html = f"""
    <div style="font-family: Arial, sans-serif; margin-top: 8px; padding: 8px 12px; background: #f8f9fa; border: 1px solid #e9ecef; border-radius: 6px; font-size: 13px;">
        <span style="font-weight: 600; margin-right: 12px; color: #333;">AlphaFold Confidence (pLDDT):</span>
        <span style="display: inline-block; margin-right: 12px;">
            <span style="display: inline-block; width: 14px; height: 14px; background: {COLOR_VERY_HIGH}; vertical-align: middle; border-radius: 3px; margin-right: 4px;"></span>
            &gt;90 (Very High)
        </span>
        <span style="display: inline-block; margin-right: 12px;">
            <span style="display: inline-block; width: 14px; height: 14px; background: {COLOR_CONFIDENT}; vertical-align: middle; border-radius: 3px; margin-right: 4px;"></span>
            70–90 (Confident)
        </span>
        <span style="display: inline-block; margin-right: 12px;">
            <span style="display: inline-block; width: 14px; height: 14px; background: {COLOR_LOW}; vertical-align: middle; border-radius: 3px; margin-right: 4px;"></span>
            50–70 (Low)
        </span>
        <span style="display: inline-block;">
            <span style="display: inline-block; width: 14px; height: 14px; background: {COLOR_VERY_LOW}; vertical-align: middle; border-radius: 3px; margin-right: 4px;"></span>
            &lt;50 (Very Low / Disordered)
        </span>
    </div>
    """

    inner_content = f'<div style="width: 100%; max-width: {width}px; margin: 0 auto;">{raw_html}{legend_html}</div>'
    return _wrap_in_self_contained_iframe(inner_content, width, height)


def render_3dmol_superposition(
    pred_pdb_text: str,
    exp_pdb_text: str,
    width: int = 600,
    height: int = 420,
) -> str:
    """Render superposed 3D structures with dual-color overlay.

    Args:
        pred_pdb_text: Superposed prediction PDB coordinates.
        exp_pdb_text: Experimental reference PDB coordinates.
        width: Canvas width in pixels.
        height: Canvas height in pixels.

    Returns:
        Self-contained HTML string with 3D superposition viewer and legend.
    """
    view = py3Dmol.view(width=width, height=height)

    # Model 0: Prediction (Blue)
    view.addModel(pred_pdb_text, "pdb")
    view.setStyle({"model": 0}, {"cartoon": {"color": COLOR_PREDICTION}})

    # Model 1: Experiment (Orange)
    view.addModel(exp_pdb_text, "pdb")
    view.setStyle({"model": 1}, {"cartoon": {"color": COLOR_EXPERIMENT}})

    view.zoomTo()
    raw_html = view._make_html()

    legend_html = f"""
    <div style="font-family: Arial, sans-serif; margin-top: 8px; padding: 8px 12px; background: #f8f9fa; border: 1px solid #e9ecef; border-radius: 6px; font-size: 13px;">
        <span style="font-weight: 600; margin-right: 14px; color: #333;">3D Structural Overlay:</span>
        <span style="display: inline-block; margin-right: 20px;">
            <span style="display: inline-block; width: 14px; height: 14px; background: {COLOR_PREDICTION}; vertical-align: middle; border-radius: 3px; margin-right: 5px;"></span>
            <span style="font-weight: 500;">AlphaFold Prediction</span>
        </span>
        <span style="display: inline-block;">
            <span style="display: inline-block; width: 14px; height: 14px; background: {COLOR_EXPERIMENT}; vertical-align: middle; border-radius: 3px; margin-right: 5px;"></span>
            <span style="font-weight: 500;">Experimental Structure (PDB)</span>
        </span>
    </div>
    """

    inner_content = f'<div style="width: 100%; max-width: {width}px; margin: 0 auto;">{raw_html}{legend_html}</div>'
    return _wrap_in_self_contained_iframe(inner_content, width, height)


def plot_static_ca_plddt_fallback(
    coords: np.ndarray,
    plddt_scores: np.ndarray | list[float],
    title: str = "Static 3D Fallback: C-alpha Backbone Trace",
) -> plt.Figure:
    """Generate a static 3D Matplotlib figure of C-alpha backbone trace colored by pLDDT.

    Guarantees that a 3D structural representation is always displayed even if
    WebGL or interactive browser rendering encounters issues.
    """
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")

    coords = np.asarray(coords, dtype=float)
    plddt = np.asarray(plddt_scores, dtype=float)

    if len(coords) > 1:
        ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], color="#888888", alpha=0.6, linewidth=1.2, label="Backbone")

    # Categorize by pLDDT
    mask_vh = plddt >= 90.0
    mask_conf = (plddt >= 70.0) & (plddt < 90.0)
    mask_low = (plddt >= 50.0) & (plddt < 70.0)
    mask_vl = plddt < 50.0

    if np.any(mask_vh):
        ax.scatter(coords[mask_vh, 0], coords[mask_vh, 1], coords[mask_vh, 2], c=COLOR_VERY_HIGH, s=35, label=f">90 ({np.sum(mask_vh)})")
    if np.any(mask_conf):
        ax.scatter(coords[mask_conf, 0], coords[mask_conf, 1], coords[mask_conf, 2], c=COLOR_CONFIDENT, s=35, label=f"70-90 ({np.sum(mask_conf)})")
    if np.any(mask_low):
        ax.scatter(coords[mask_low, 0], coords[mask_low, 1], coords[mask_low, 2], c=COLOR_LOW, s=35, label=f"50-70 ({np.sum(mask_low)})")
    if np.any(mask_vl):
        ax.scatter(coords[mask_vl, 0], coords[mask_vl, 1], coords[mask_vl, 2], c=COLOR_VERY_LOW, s=35, label=f"<50 ({np.sum(mask_vl)})")

    ax.set_title(title, fontsize=11, pad=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("X (Å)")
    ax.set_ylabel("Y (Å)")
    ax.set_zlabel("Z (Å)")
    plt.tight_layout()
    return fig


def plot_static_superposition_fallback(
    pred_coords: np.ndarray,
    exp_coords: np.ndarray,
    title: str = "Static 3D Fallback: Superposition Overlay",
) -> plt.Figure:
    """Generate a static 3D Matplotlib overlay of prediction vs experimental C-alpha traces."""
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")

    p_c = np.asarray(pred_coords, dtype=float)
    e_c = np.asarray(exp_coords, dtype=float)

    if len(p_c) > 1:
        ax.plot(p_c[:, 0], p_c[:, 1], p_c[:, 2], color=COLOR_PREDICTION, alpha=0.8, linewidth=1.8, label="AlphaFold Prediction")
        ax.scatter(p_c[:, 0], p_c[:, 1], p_c[:, 2], color=COLOR_PREDICTION, s=20)

    if len(e_c) > 1:
        ax.plot(e_c[:, 0], e_c[:, 1], e_c[:, 2], color=COLOR_EXPERIMENT, alpha=0.8, linewidth=1.8, linestyle="--", label="Experimental PDB")
        ax.scatter(e_c[:, 0], e_c[:, 1], e_c[:, 2], color=COLOR_EXPERIMENT, s=20)

    ax.set_title(title, fontsize=11, pad=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("X (Å)")
    ax.set_ylabel("Y (Å)")
    ax.set_zlabel("Z (Å)")
    plt.tight_layout()
    return fig


def plot_plddt_per_residue(
    residue_numbers: list[int],
    plddt_values: list[float] | np.ndarray,
    protein_name: str = "",
) -> go.Figure:
    """Plot per-residue pLDDT score along the sequence with confidence bands."""
    fig = go.Figure()

    res_nums = list(residue_numbers)
    plddt = [float(v) for v in plddt_values]
    min_x = min(res_nums) if res_nums else 1
    max_x = max(res_nums) if res_nums else 100

    # Add colored confidence background bands
    fig.add_hrect(y0=90, y1=100, fillcolor=COLOR_VERY_HIGH, opacity=0.15, line_width=0)
    fig.add_hrect(y0=70, y1=90, fillcolor=COLOR_CONFIDENT, opacity=0.15, line_width=0)
    fig.add_hrect(y0=50, y1=70, fillcolor=COLOR_LOW, opacity=0.15, line_width=0)
    fig.add_hrect(y0=0, y1=50, fillcolor=COLOR_VERY_LOW, opacity=0.15, line_width=0)

    # Add main pLDDT curve
    fig.add_trace(
        go.Scatter(
            x=res_nums,
            y=plddt,
            mode="lines+markers",
            line=dict(color="#1f77b4", width=2.5),
            marker=dict(size=4),
            name="pLDDT",
            hovertemplate="Residue: %{x}<br>pLDDT: %{y:.1f}<extra></extra>",
        )
    )

    title_text = f"Per-Residue Confidence (pLDDT) - {protein_name}" if protein_name else "Per-Residue Confidence (pLDDT)"
    fig.update_layout(
        title=title_text,
        xaxis_title="Residue Number",
        yaxis_title="pLDDT Score (0–100)",
        yaxis=dict(range=[0, 102], tickmode="linear", tick0=0, dtick=20),
        xaxis=dict(range=[min_x - 1, max_x + 1]),
        margin=dict(l=40, r=40, t=50, b=40),
        height=320,
        template="plotly_white",
    )
    return fig


def plot_pae_heatmap(
    pae_matrix: np.ndarray,
    protein_name: str = "",
) -> go.Figure:
    """Plot 2D Predicted Aligned Error (PAE) heatmap in Ångströms."""
    arr = np.asarray(pae_matrix, dtype=float)
    n = arr.shape[0]

    fig = go.Figure(
        data=go.Heatmap(
            z=arr,
            x=list(range(1, n + 1)),
            y=list(range(1, n + 1)),
            colorscale="Greens_r",
            zmin=0,
            zmax=30,
            colorbar=dict(title="PAE (Å)"),
            hovertemplate="Scored Residue: %{x}<br>Aligned Residue: %{y}<br>Expected Error: %{z:.1f} Å<extra></extra>",
        )
    )

    title_text = f"Predicted Aligned Error (PAE) - {protein_name}" if protein_name else "Predicted Aligned Error (PAE)"
    fig.update_layout(
        title=title_text,
        xaxis_title="Scored Residue",
        yaxis_title="Aligned Residue",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=40, r=40, t=50, b=40),
        height=380,
        width=480,
        template="plotly_white",
    )
    return fig


def plot_per_residue_error(
    residue_details: list[dict[str, Any]],
    protein_name: str = "",
) -> go.Figure:
    """Plot per-residue distance deviation (Å) between prediction and experimental structure."""
    if not residue_details:
        fig = go.Figure()
        fig.update_layout(title="No alignment data available")
        return fig

    indices = [r["index"] for r in residue_details]
    distances = [r["distance_error_angstrom"] for r in residue_details]
    labels = [f"{r['amino_acid']}{r['exp_resnum']}" for r in residue_details]

    fig = go.Figure()

    # Threshold guidelines
    fig.add_hline(y=2.0, line_dash="dash", line_color="green", annotation_text="2.0 Å (High precision)")
    fig.add_hline(y=4.0, line_dash="dash", line_color="orange", annotation_text="4.0 Å (Moderate deviation)")

    fig.add_trace(
        go.Bar(
            x=indices,
            y=distances,
            marker_color=np.where(np.array(distances) <= 2.0, "#2ca02c", np.where(np.array(distances) <= 4.0, "#ff7f0e", "#d62728")),
            customdata=labels,
            hovertemplate="Residue: %{customdata}<br>Distance Error: %{y:.2f} Å<extra></extra>",
            name="Error (Å)",
        )
    )

    title_text = f"Per-Residue Distance Deviation vs Experiment - {protein_name}" if protein_name else "Per-Residue Distance Deviation vs Experiment"
    fig.update_layout(
        title=title_text,
        xaxis_title="Aligned Residue Index",
        yaxis_title="Distance Error (Å)",
        margin=dict(l=40, r=40, t=50, b=40),
        height=320,
        template="plotly_white",
    )
    return fig


def plot_benchmark_bar_chart(df_results: pd.DataFrame) -> go.Figure:
    """Plot benchmark comparison bar chart of TM-scores across targets."""
    if df_results.empty:
        fig = go.Figure()
        fig.update_layout(title="No benchmark results available")
        return fig

    df = df_results.copy()
    df["Category"] = np.where(
        df["possibly_in_training_set"].astype(bool),
        "In AF2 Training Set (Pre-2018)",
        "Novel Post-Cutoff (2020-2023)",
    )

    fig = go.Figure()

    # Add TM-score threshold lines
    fig.add_hline(
        y=0.9,
        line_dash="dot",
        line_color="#2ca02c",
        line_width=2,
        annotation_text="TM = 0.9 (Very Accurate)",
    )
    fig.add_hline(
        y=0.5,
        line_dash="dot",
        line_color="#d62728",
        line_width=2,
        annotation_text="TM = 0.5 (Correct Fold)",
    )

    for cat, color in [
        ("In AF2 Training Set (Pre-2018)", "#1f77b4"),
        ("Novel Post-Cutoff (2020-2023)", "#ff7f0e"),
    ]:
        sub = df[df["Category"] == cat]
        if not sub.empty:
            fig.add_trace(
                go.Bar(
                    x=sub["name"],
                    y=sub["tm_score"],
                    name=cat,
                    marker_color=color,
                    customdata=sub[["pdb_id", "length", "rmsd", "gdt_ts_approx"]],
                    hovertemplate="<b>%{x}</b> (%{customdata[0]})<br>Length: %{customdata[1]} aa<br>TM-Score: %{y:.4f}<br>RMSD: %{customdata[2]:.2f} Å<br>GDT-TS: %{customdata[3]:.1f}%<extra></extra>",
                )
            )

    fig.update_layout(
        title="Benchmark Accuracy: TM-Score across 10 Protein Targets",
        xaxis_title="Protein Target",
        yaxis_title="TM-Score (0.0 to 1.0)",
        yaxis=dict(range=[0.0, 1.05]),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=90),
        height=380,
        template="plotly_white",
        xaxis_tickangle=-35,
    )
    return fig


def plot_plddt_vs_tm_scatter(df_results: pd.DataFrame) -> go.Figure:
    """Plot scatter plot correlating predicted mean pLDDT with actual TM-score."""
    if df_results.empty:
        fig = go.Figure()
        fig.update_layout(title="No benchmark results available")
        return fig

    df = df_results.copy()
    df["Category"] = np.where(
        df["possibly_in_training_set"].astype(bool),
        "In AF2 Training Set",
        "Novel Post-Cutoff",
    )

    fig = px.scatter(
        df,
        x="mean_plddt",
        y="tm_score",
        color="Category",
        color_discrete_map={
            "In AF2 Training Set": "#1f77b4",
            "Novel Post-Cutoff": "#ff7f0e",
        },
        hover_name="name",
        hover_data={"pdb_id": True, "length": True, "rmsd": True, "Category": False},
        labels={"mean_plddt": "Mean Predicted Confidence (pLDDT)", "tm_score": "Actual TM-Score vs Experiment"},
        title="Confidence vs Reality: Mean pLDDT vs True TM-Score",
    )

    # Reference threshold lines
    fig.add_hline(y=0.9, line_dash="dash", line_color="gray", annotation_text="TM=0.9")
    fig.add_vline(x=90.0, line_dash="dash", line_color="gray", annotation_text="pLDDT=90")

    fig.update_traces(marker=dict(size=12, line=dict(width=1.5, color="DarkSlateGrey")))
    fig.update_layout(
        height=360,
        margin=dict(l=40, r=40, t=50, b=40),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
