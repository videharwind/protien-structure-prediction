"""Evaluation and accuracy metrics module.

Compares predicted 3D protein structures against experimental (reference) structures
using sequence-aligned C-alpha traces, TM-score, RMSD, approximate GDT-TS,
and per-residue distance deviations.

Biology and structural concepts explained in simple terms:
- Superposition: Rotating and shifting (translating) one 3D structure in space so that
  it overlaps as closely as possible with another structure.
- RMSD (Root Mean Square Deviation): The average distance (in Ångströms, Å) between
  superposed atomic coordinates. Lower RMSD means closer match (e.g. < 2.0 Å is very close).
  However, RMSD is sensitive to local flexible loops: a single swinging tail can make RMSD huge
  even if the protein core is perfectly predicted.
- TM-score (Template Modeling Score): A length-independent score between 0.0 and 1.0 designed
  specifically to evaluate global protein fold similarity (Zhang & Skolnick, 2004).
  Unlike RMSD, TM-score uses a distance-dependent weighting that discounts outliers (flexible tails):
  - TM >= 0.9: Very accurate model (near-experimental accuracy; backbone closely matches real structure).
  - 0.5 <= TM < 0.9: Correct overall fold (the general 3D architecture matches).
  - TM < 0.5: Different fold (global topology does not match; random structural pairs average ~0.17).
  TM-score is normalized by the length of the experimental reference structure.
- GDT-TS (Global Distance Test - Total Score): A benchmark metric widely used in CASP competitions.
  Calculated as the average percentage of residues that fall within 1 Å, 2 Å, 4 Å, and 8 Å
  distance cutoffs of the experimental structure.
  *Note on approximation*: Official GDT-TS performs multiple local superpositions; here,
  an approximate GDT-TS is computed on the global TM-align superposition, providing a
  fast and consistent proxy for CASP accuracy.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBIO, PDBParser
from tmtools import tm_align

from protein_app.parse import parse_pdb

logger = logging.getLogger("protein_app.evaluate")


def match_residues_by_alignment(
    pred_seq: str,
    exp_seq: str,
) -> list[tuple[int, int, str]]:
    """Match residue positions between predicted and experimental sequences via sequence alignment.

    Handles differences in sequence length, missing loop residues in experimental structures,
    precursor cleavage, or domain truncations. Uses global alignment with free end gaps
    on both sequences.

    Args:
        pred_seq: 1-letter amino acid sequence from predicted structure.
        exp_seq: 1-letter amino acid sequence from experimental structure.

    Returns:
        List of tuples: (pred_index, exp_index, matching_amino_acid).
    """
    aligner = PairwiseAligner()
    aligner.mode = "global"

    # Free end gaps on both sequences to support fragments and domains
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aligner.target_end_gap_score = 0.0
        aligner.query_end_gap_score = 0.0

    alignments = aligner.align(pred_seq, exp_seq)
    if not alignments:
        return []

    best = alignments[0]
    aligned_pred, aligned_exp = best[0], best[1]

    matched_pairs: list[tuple[int, int, str]] = []
    p_idx = 0
    e_idx = 0

    for char_p, char_e in zip(aligned_pred, aligned_exp):
        current_p = p_idx if char_p != "-" else None
        current_e = e_idx if char_e != "-" else None

        if char_p != "-":
            p_idx += 1
        if char_e != "-":
            e_idx += 1

        # Match only when both positions are present and identical
        if current_p is not None and current_e is not None and char_p == char_e:
            matched_pairs.append((current_p, current_e, char_p))

    return matched_pairs


def get_verdict(tm_score: float) -> str:
    """Return a plain-language accuracy verdict for a given TM-score."""
    if tm_score >= 0.90:
        return "Very accurate model (near-experimental resolution; correct fold and backbone)"
    if tm_score >= 0.50:
        return "Correct overall fold (same general topology, minor deviations in loops or domains)"
    return "Different fold (structural topology does not match; model is incorrect or disordered)"


def compute_tm_score_custom(
    distances: np.ndarray,
    norm_length: int,
) -> float:
    """Calculate exact TM-score normalized by target length norm_length.

    Formula from Zhang & Skolnick (2004):
    d0 = 1.24 * (L_target - 15)**(1/3) - 1.8
    TM = (1 / L_target) * sum(1 / (1 + (d_i / d0)**2))
    """
    if norm_length <= 15:
        d0 = 0.5
    else:
        d0 = 1.24 * ((norm_length - 15) ** (1.0 / 3.0)) - 1.8
        if d0 < 0.5:
            d0 = 0.5

    d0_sq = d0 * d0
    d_sq = distances * distances
    tm_val = float(np.sum(1.0 / (1.0 + (d_sq / d0_sq))) / norm_length)
    return min(1.0, max(0.0, round(tm_val, 4)))


def compute_gdt_ts_approx(
    distances: np.ndarray,
    norm_length: int | None = None,
) -> float:
    """Compute approximate GDT-TS (Global Distance Test - Total Score).

    Note: Official CASP GDT-TS performs iterative multiple superpositions.
    This approximate GDT-TS is computed on the optimal global TM-align superposition,
    measuring the average percentage of residues within 1 Å, 2 Å, 4 Å, and 8 Å.

    Args:
        distances: 1D NumPy array of C-alpha distance errors in Ångströms.
        norm_length: Optional normalizing length (defaults to len(distances)).

    Returns:
        Approximate GDT-TS percentage (0.0% to 100.0%).
    """
    if len(distances) == 0:
        return 0.0

    denom = float(norm_length if (norm_length is not None and norm_length > 0) else len(distances))

    p1 = np.sum(distances <= 1.0) / denom * 100.0
    p2 = np.sum(distances <= 2.0) / denom * 100.0
    p4 = np.sum(distances <= 4.0) / denom * 100.0
    p8 = np.sum(distances <= 8.0) / denom * 100.0

    gdt = (p1 + p2 + p4 + p8) / 4.0
    return round(float(min(100.0, max(0.0, gdt))), 2)


def evaluate_structures(
    pred_data: dict[str, Any],
    exp_data: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate structural similarity between parsed predicted and experimental models.

    Args:
        pred_data: Parsed structure dictionary (from parse.parse_pdb).
        exp_data: Parsed experimental structure dictionary (from parse.parse_pdb).

    Returns:
        Dictionary containing:
        - "tm_score": TM-score normalized by experimental length.
        - "rmsd": Root-Mean-Square Deviation (Å) of matched C-alpha coordinates.
        - "gdt_ts_approx": Approximate GDT-TS percentage (0-100%).
        - "verdict": Plain-language qualitative verdict.
        - "matched_residues_count": Number of matched C-alpha pairs.
        - "exp_length": Total experimental sequence length.
        - "pred_length": Total predicted sequence length.
        - "per_residue_distances": List of float distance errors per matched residue.
        - "matched_residues": List of dicts with residue details for plotting.
        - "rotation_matrix": Optimal 3x3 rotation matrix U.
        - "translation_vector": Optimal 3D translation vector t.
        - "superposed_pred_coords": Full predicted coordinates superposed onto experimental space.
    """
    pred_seq = pred_data["sequence"]
    exp_seq = exp_data["sequence"]

    matched_pairs = match_residues_by_alignment(pred_seq, exp_seq)
    if len(matched_pairs) < 3:
        raise ValueError(
            f"Insufficient sequence matches ({len(matched_pairs)}) between prediction "
            f"and experiment to compute 3D structural superposition."
        )

    pred_indices = [p[0] for p in matched_pairs]
    exp_indices = [p[1] for p in matched_pairs]
    matched_seq_pred = "".join([pred_seq[i] for i in pred_indices])
    matched_seq_exp = "".join([exp_seq[j] for j in exp_indices])

    matched_pred_coords = pred_data["coords"][pred_indices]
    matched_exp_coords = exp_data["coords"][exp_indices]

    # Run TM-align via tmtools
    # tm_align(coords1, coords2, seq1, seq2):
    # calculates rotation matrix U and translation vector t to superpose coords1 onto coords2
    res = tm_align(
        matched_pred_coords,
        matched_exp_coords,
        matched_seq_pred,
        matched_seq_exp,
    )

    u_mat = np.asarray(res.u, dtype=np.float64)  # shape (3, 3)
    t_vec = np.asarray(res.t, dtype=np.float64)  # shape (3,)

    # Apply superposition: X' = X * U.T + t
    all_pred_coords = pred_data["coords"]
    superposed_all_pred = np.dot(all_pred_coords, u_mat.T) + t_vec
    superposed_matched_pred = np.dot(matched_pred_coords, u_mat.T) + t_vec

    # Compute Euclidean distance errors for each matched C-alpha pair
    diffs = superposed_matched_pred - matched_exp_coords
    distances = np.linalg.norm(diffs, axis=1)

    exp_total_length = len(exp_seq)
    matched_count = len(matched_pairs)
    coverage = round(matched_count / exp_total_length, 4) if exp_total_length > 0 else 0.0
    coverage_warning = (coverage < 0.80)
    coverage_message = (
        f"Coverage: {coverage*100:.1f}% ({matched_count}/{exp_total_length} experimental residues aligned)."
    )
    if coverage_warning:
        coverage_message += " ⚠️ Warning: Coverage is below 80%. Metrics reflect only the aligned region."

    tm_score = compute_tm_score_custom(distances, norm_length=exp_total_length)
    rmsd = round(float(res.rmsd), 3)
    gdt_ts = compute_gdt_ts_approx(distances, norm_length=exp_total_length)
    verdict = get_verdict(tm_score)

    # Detailed residue annotations for plotting
    residue_details: list[dict[str, Any]] = []
    for k, (pi, ei, aa) in enumerate(matched_pairs):
        p_resnum = pred_data["residue_numbers"][pi]
        e_resnum = exp_data["residue_numbers"][ei]
        dist_k = float(distances[k])
        plddt_k = float(pred_data["b_factors"][pi]) if "b_factors" in pred_data else None

        residue_details.append(
            {
                "index": k + 1,
                "pred_resnum": p_resnum,
                "exp_resnum": e_resnum,
                "amino_acid": aa,
                "distance_error_angstrom": round(dist_k, 3),
                "plddt": round(plddt_k, 2) if plddt_k is not None else None,
            }
        )

    return {
        "tm_score": tm_score,
        "rmsd": rmsd,
        "gdt_ts_approx": gdt_ts,
        "verdict": verdict,
        "matched_residues_count": matched_count,
        "exp_length": exp_total_length,
        "pred_length": len(pred_seq),
        "coverage": coverage,
        "coverage_warning": coverage_warning,
        "coverage_message": coverage_message,
        "per_residue_distances": [round(float(d), 3) for d in distances],
        "matched_residues": residue_details,
        "rotation_matrix": u_mat,
        "translation_vector": t_vec,
        "superposed_pred_coords": superposed_all_pred,
    }


def save_superposed_pdb(
    input_pdb: Path,
    output_pdb: Path,
    rotation_matrix: np.ndarray,
    translation_vector: np.ndarray,
) -> Path:
    """Save superposed atom coordinates of a PDB structure to a new file.

    Transforms all atomic coordinates with: x_new = x * U.T + t.

    Args:
        input_pdb: Source PDB path.
        output_pdb: Destination path for superposed structure.
        rotation_matrix: 3x3 rotation matrix U.
        translation_vector: 3D translation vector t.

    Returns:
        Path to the saved superposed PDB file.
    """
    in_path = Path(input_pdb)
    out_path = Path(output_pdb)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(in_path.stem, str(in_path))

    u_t = rotation_matrix.T
    t = translation_vector

    for atom in structure.get_atoms():
        coord = atom.get_coord()
        new_coord = np.dot(coord, u_t) + t
        atom.set_coord(new_coord)

    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_path))

    return out_path


def evaluate_prediction(
    pred_pdb: Path,
    exp_pdb: Path,
    pred_chain: str | None = None,
    exp_chain: str | None = None,
    out_superposed_pdb: Path | None = None,
) -> dict[str, Any]:
    """End-to-end evaluation pipeline comparing a predicted PDB against an experimental PDB.

    Parses both structures, aligns matching C-alpha residues, computes TM-score, RMSD,
    approximate GDT-TS, per-residue distance errors, and optionally writes out the
    superposed prediction PDB.

    Args:
        pred_pdb: Path to predicted structure (.pdb).
        exp_pdb: Path to experimental reference (.pdb).
        pred_chain: Optional chain ID in predicted model.
        exp_chain: Optional chain ID in experimental model.
        out_superposed_pdb: Optional output path to save superposed prediction.

    Returns:
        Evaluation results dictionary with all metrics, verdicts, and file paths.
    """
    pred_data = parse_pdb(pred_pdb, chain_id=pred_chain)
    exp_data = parse_pdb(exp_pdb, chain_id=exp_chain)

    eval_results = evaluate_structures(pred_data, exp_data)

    superposed_path: Path | None = None
    if out_superposed_pdb is not None:
        superposed_path = save_superposed_pdb(
            input_pdb=pred_pdb,
            output_pdb=out_superposed_pdb,
            rotation_matrix=eval_results["rotation_matrix"],
            translation_vector=eval_results["translation_vector"],
        )

    return {
        **eval_results,
        "pred_pdb": Path(pred_pdb),
        "exp_pdb": Path(exp_pdb),
        "superposed_pdb": superposed_path,
    }
