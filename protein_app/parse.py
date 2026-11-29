"""PDB structure and AlphaFold confidence parsing module.

Extracts:
1. Backbone C-alpha (CA) coordinates, 1-letter sequence, and residue numbering.
2. Per-residue pLDDT confidence scores from the PDB B-factor column.
3. Summary statistics: mean pLDDT, fraction of residues above 70, fraction above 90.
4. Predicted Aligned Error (PAE) matrices from JSON outputs.

Biology concepts explained in simple terms:
- C-alpha (Cα) atom: The central carbon in every amino acid's chemical backbone.
  The sequence of Cα atoms forms the standard "trace" of a protein's 3D shape.
- B-factor column: In experimental crystallography PDB files, this column measures
  atomic displacement/vibration (thermal motion). In AlphaFold models, DeepMind repurposes
  this column to store the per-residue pLDDT confidence score (0 to 100).
- pLDDT (predicted Local Distance Difference Test):
  - > 90 (Dark Blue): Very high confidence. Backbone and side chains are highly accurate.
  - 70-90 (Light Blue): Confident. Backbone geometry is well-predicted.
  - 50-70 (Yellow): Low confidence. Overall topology may be correct, but details are uncertain.
  - < 50 (Orange): Very low confidence. Often indicates intrinsically disordered regions.
- PAE (Predicted Aligned Error): An N x N matrix (where N = sequence length).
  The cell at row x, column y shows the expected distance error (in Ångströms) for residue y
  if the predicted model is aligned on residue x. A low value across domains indicates
  high confidence in their relative orientation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

logger = logging.getLogger("protein_app.parse")


def parse_pdb(pdb_path: Path, chain_id: str | None = None) -> dict[str, Any]:
    """Parse a PDB file to extract C-alpha coordinates, sequence, and B-factors (pLDDT).

    Args:
        pdb_path: Path to the .pdb file.
        chain_id: Optional chain identifier (e.g. 'A'). If None, defaults to the first chain.

    Returns:
        Dictionary containing:
        - "pdb_id": File stem identifier.
        - "chain_id": Selected chain identifier.
        - "sequence": 1-letter amino acid sequence.
        - "residue_numbers": List of integer PDB residue indices.
        - "coords": NumPy array of shape (N, 3), float64, representing C-alpha coordinates.
        - "b_factors": NumPy array of shape (N,), float64, representing per-residue B-factors / pLDDT.

    Raises:
        FileNotFoundError: If pdb_path does not exist.
        ValueError: If the file is malformed, has no chains, or no C-alpha atoms.
    """
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(path.stem, str(path))
    model = structure[0]

    available_chains = [c.id for c in model]
    if not available_chains:
        raise ValueError(f"No chains found in PDB file: {path.name}")

    selected_chain_id = chain_id if chain_id is not None else available_chains[0]
    if selected_chain_id not in model:
        raise ValueError(
            f"Chain '{selected_chain_id}' not found in {path.name}. "
            f"Available chains: {available_chains}"
        )

    chain = model[selected_chain_id]
    seq_chars: list[str] = []
    res_nums: list[int] = []
    coords_list: list[list[float]] = []
    b_factors_list: list[float] = []

    for residue in chain:
        # hetero-flag ' ' selects standard amino acids; ignore water (HOH) and hetero ligands
        if residue.id[0] == " " and residue.has_id("CA"):
            try:
                aa_letter = seq1(residue.resname)
            except KeyError:
                continue

            ca_atom = residue["CA"]
            coord = ca_atom.get_coord()
            bfactor = ca_atom.get_bfactor()

            seq_chars.append(aa_letter)
            res_nums.append(int(residue.id[1]))
            coords_list.append([float(coord[0]), float(coord[1]), float(coord[2])])
            b_factors_list.append(float(bfactor))

    if not seq_chars:
        raise ValueError(
            f"No C-alpha residues found in chain '{selected_chain_id}' of {path.name}."
        )

    return {
        "pdb_id": path.stem,
        "chain_id": selected_chain_id,
        "sequence": "".join(seq_chars),
        "residue_numbers": res_nums,
        "coords": np.array(coords_list, dtype=np.float64),
        "b_factors": np.array(b_factors_list, dtype=np.float64),
    }


def compute_plddt_stats(b_factors: np.ndarray) -> dict[str, float]:
    """Compute summary statistics from per-residue pLDDT scores.

    Args:
        b_factors: 1D NumPy array of pLDDT scores (0 to 100).

    Returns:
        Dictionary containing:
        - "mean_plddt": Arithmetic average of all pLDDT values.
        - "fraction_above_90": Fraction of residues with pLDDT >= 90.0 (very high confidence).
        - "fraction_above_70": Fraction of residues with pLDDT >= 70.0 (confident or better).
        - "fraction_below_50": Fraction of residues with pLDDT < 50.0 (very low confidence / disordered).
    """
    if len(b_factors) == 0:
        return {
            "mean_plddt": 0.0,
            "fraction_above_90": 0.0,
            "fraction_above_70": 0.0,
            "fraction_below_50": 0.0,
        }

    arr = np.asarray(b_factors, dtype=np.float64)
    total = len(arr)

    mean_val = float(np.mean(arr))
    above_90 = float(np.sum(arr >= 90.0) / total)
    above_70 = float(np.sum(arr >= 70.0) / total)
    below_50 = float(np.sum(arr < 50.0) / total)

    return {
        "mean_plddt": round(mean_val, 2),
        "fraction_above_90": round(above_90, 4),
        "fraction_above_70": round(above_70, 4),
        "fraction_below_50": round(below_50, 4),
    }


def parse_pae_matrix(pae_path: Path) -> np.ndarray:
    """Parse Predicted Aligned Error (PAE) matrix from JSON.

    Handles both AlphaFold DB and ColabFold formats:
    - AlphaFold DB: `[{"predicted_aligned_error": [[...], ...], ...}]`
    - ColabFold: `{"predicted_aligned_error": [[...], ...]}` or `{"pae": [...]}`
    - Direct 2D matrix: `[[...], ...]`

    Args:
        pae_path: Path to the .json PAE file.

    Returns:
        2D NumPy array of shape (N, N), float32.

    Raises:
        FileNotFoundError: If pae_path does not exist.
        ValueError: If JSON does not contain a valid 2D matrix.
    """
    path = Path(pae_path)
    if not path.exists():
        raise FileNotFoundError(f"PAE file not found: {path}")

    raw_data = json.loads(path.read_text(encoding="utf-8"))

    matrix_data: list[list[float]] | None = None

    if isinstance(raw_data, list):
        if len(raw_data) > 0 and isinstance(raw_data[0], dict):
            # AlphaFold DB format
            matrix_data = raw_data[0].get("predicted_aligned_error")
        elif len(raw_data) > 0 and isinstance(raw_data[0], list):
            # Direct 2D list
            matrix_data = raw_data
    elif isinstance(raw_data, dict):
        # ColabFold or dictionary format
        matrix_data = raw_data.get("predicted_aligned_error") or raw_data.get("pae")

    if matrix_data is None or not isinstance(matrix_data, list) or len(matrix_data) == 0:
        raise ValueError(f"Could not locate 2D predicted aligned error matrix in {path.name}.")

    arr = np.asarray(matrix_data, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D PAE matrix in {path.name}, but parsed array with shape {arr.shape}."
        )

    return arr


def parse_structure_and_confidence(
    pdb_path: Path,
    pae_path: Path | None = None,
    chain_id: str | None = None,
) -> dict[str, Any]:
    """Parse structure coordinates, confidence scores, and optional PAE matrix.

    Args:
        pdb_path: Path to PDB file.
        pae_path: Optional path to PAE JSON file.
        chain_id: Optional chain letter.

    Returns:
        Dictionary containing:
        - "pdb_id": Stem ID.
        - "chain_id": Selected chain.
        - "sequence": Amino acid sequence string.
        - "residue_numbers": List of residue numbers.
        - "coords": NumPy array (N, 3).
        - "b_factors": NumPy array (N,).
        - "mean_plddt": Float.
        - "fraction_above_90": Float.
        - "fraction_above_70": Float.
        - "fraction_below_50": Float.
        - "pae_matrix": NumPy array (N, N) or None if not provided.
    """
    struct_data = parse_pdb(pdb_path, chain_id=chain_id)
    plddt_stats = compute_plddt_stats(struct_data["b_factors"])

    pae_mat: np.ndarray | None = None
    if pae_path is not None and Path(pae_path).exists():
        try:
            pae_mat = parse_pae_matrix(pae_path)
        except Exception as exc:
            logger.warning("Failed to parse PAE matrix from %s: %s", pae_path, exc)

    return {
        **struct_data,
        **plddt_stats,
        "pae_matrix": pae_mat,
    }


def parse_residue_range(range_str: str | None) -> tuple[int, int] | None:
    """Parse a 1-based residue range string like '1-76' or ' 19 - 147 ' into (start, end).

    Returns None if range_str is empty or None. Raises ValueError if invalid.
    """
    if not range_str or not range_str.strip():
        return None
    clean = range_str.strip()
    parts = clean.split("-")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid residue range '{range_str}'. Expected format '<start>-<end>', e.g., '1-76'."
        )
    try:
        start = int(parts[0].strip())
        end = int(parts[1].strip())
    except ValueError:
        raise ValueError(
            f"Invalid numbers in residue range '{range_str}'. Start and end must be integers."
        )
    if start < 1:
        raise ValueError(f"Residue range start ({start}) must be >= 1 (1-based indexing).")
    if end < start:
        raise ValueError(f"Residue range end ({end}) cannot be less than start ({start}).")
    return start, end


def slice_pdb_by_residue_range(
    pdb_path: Path,
    start_res: int,
    end_res: int,
    output_path: Path,
    renumber: bool = False,
) -> Path:
    """Slice a PDB file to retain only residues within [start_res, end_res] (1-based)."""
    path = Path(pdb_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    lines = path.read_text(encoding="utf-8").splitlines()
    out_lines = []
    found_count = 0

    for line in lines:
        if line.startswith("ATOM  ") or line.startswith("HETATM"):
            try:
                res_num = int(line[22:26].strip())
            except ValueError:
                continue
            if start_res <= res_num <= end_res:
                if renumber:
                    new_num = res_num - start_res + 1
                    new_line = line[:22] + f"{new_num:4d}" + line[26:]
                    out_lines.append(new_line)
                else:
                    out_lines.append(line)
                if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                    found_count += 1
        elif line.startswith("TER   ") or line.startswith("END"):
            out_lines.append(line)

    out_lines.append("END")
    out_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    logger.info(
        "Sliced PDB %s to residues %d-%d: %d CA atoms -> %s",
        path.name,
        start_res,
        end_res,
        found_count,
        out_p.name,
    )
    return out_p


def slice_pae_by_residue_range(
    pae_path: Path,
    start_res: int,
    end_res: int,
    output_path: Path,
) -> Path:
    """Slice a PAE JSON file to retain only residues within [start_res, end_res]."""
    in_p = Path(pae_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    raw = json.loads(in_p.read_text(encoding="utf-8"))
    mat = parse_pae_matrix(in_p)

    s_idx = max(0, start_res - 1)
    e_idx = min(mat.shape[0], end_res)
    sliced_mat = mat[s_idx:e_idx, s_idx:e_idx]

    if isinstance(raw, list) and len(raw) > 0 and "predicted_aligned_error" in raw[0]:
        out_payload = [{
            "max_predicted_aligned_error": raw[0].get("max_predicted_aligned_error", 31.75),
            "predicted_aligned_error": sliced_mat.tolist(),
        }]
    else:
        out_payload = {
            "max_predicted_aligned_error": raw.get("max_predicted_aligned_error", 31.75) if isinstance(raw, dict) else 31.75,
            "predicted_aligned_error": sliced_mat.tolist(),
        }

    out_p.write_text(json.dumps(out_payload), encoding="utf-8")
    return out_p
