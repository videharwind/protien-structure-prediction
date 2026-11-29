"""AlphaFold structure prediction module using ColabFold.

Orchestrates:
1. Sequence validation and cleaning (standard 20 amino acids, length 20 to 400).
2. Point mutations ("L8P" substitution with wild-type check) and truncations ("1-60").
3. Deterministic SHA256 caching by sequence and run parameters.
4. Command construction for ColabFold CLI (`colabfold_batch`).
5. Live ColabFold execution (on GPU in Google Colab).
6. Local development stub predictor (strictly gated by PREDICTOR=stub and refused on GPU).

Biology and ML concepts explained in simple terms:
- ColabFold: An accelerated, community-developed implementation of AlphaFold 2
  (Mirdita et al., 2022) that uses the fast MMseqs2 server to generate Multiple
  Sequence Alignments (MSAs) in seconds rather than hours.
- Recycling: AlphaFold passes its predicted representations back through its neural
  network layers multiple times (typically 3 recycles) to refine geometry and resolve
  steric clashes.
- Point Mutation: A single amino acid substitution in a protein sequence (e.g., L8P means
  the Leucine at position 8 is replaced with a Proline). In medicine and research,
  mutations can disrupt critical interactions, cause disease, or improve stability.
- Truncation: Slicing a protein to study a specific domain or remove unstructured tails
  (e.g., residues 1 to 60).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from Bio.SeqUtils import seq3

from protein_app.colabfold_io import find_colabfold_outputs, format_colabfold_error
from protein_app.config import (
    MAX_SEQUENCE_LENGTH,
    MIN_SEQUENCE_LENGTH,
    PREDICTIONS_DIR,
    STANDARD_AMINO_ACIDS,
    is_gpu_available,
    is_stub_mode,
)

logger = logging.getLogger("protein_app.predict")


def validate_sequence(raw_sequence: str) -> str:
    """Validate, clean, and standardize an amino acid sequence.

    Strips FASTA headers, removes whitespace and digits, converts to uppercase,
    verifies standard 20 amino acids, and validates length between 20 and 400 residues.

    Args:
        raw_sequence: Input sequence string (or multi-line FASTA).

    Returns:
        Cleaned uppercase sequence string.

    Raises:
        ValueError: If sequence format, character set, or length violates constraints.
    """
    if not raw_sequence or not raw_sequence.strip():
        raise ValueError("Protein sequence cannot be empty.")

    lines = raw_sequence.strip().splitlines()
    seq_lines = [line.strip() for line in lines if line.strip() and not line.strip().startswith(">")]
    cleaned = "".join(seq_lines).upper()

    # Remove internal spaces or tabs
    cleaned = re.sub(r"\s+", "", cleaned)

    if not cleaned:
        raise ValueError("Sequence contains no amino acid residues after removing FASTA header.")

    # Check for invalid characters
    invalid_chars = set(cleaned) - STANDARD_AMINO_ACIDS
    if invalid_chars:
        sorted_invalid = sorted(list(invalid_chars))
        raise ValueError(
            f"Sequence contains invalid amino acid characters: {sorted_invalid}. "
            f"Only the 20 standard amino acids (ACDEFGHIKLMNPQRSTVWY) are accepted."
        )

    seq_len = len(cleaned)
    if seq_len < MIN_SEQUENCE_LENGTH:
        raise ValueError(
            f"Sequence is too short ({seq_len} residues). "
            f"Minimum length for 3D structure prediction is {MIN_SEQUENCE_LENGTH} amino acids."
        )

    if seq_len > MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"Sequence is too long ({seq_len} residues). "
            f"Maximum length for ColabFold demo runs is {MAX_SEQUENCE_LENGTH} amino acids."
        )

    return cleaned


def apply_mutation_and_truncation(
    sequence: str,
    mutation: str | None = None,
    truncation: str | None = None,
) -> tuple[str, str]:
    """Apply an optional point mutation (e.g. 'L8P') and truncation (e.g. '1-60') to a sequence.

    Mutation syntax: '<OriginalAA><1-based Position><NewAA>' (e.g., 'L8P', 'K48R').
    Truncation syntax: '<Start>-<End>' (1-based inclusive, e.g., '1-60').

    Args:
        sequence: Validated wild-type amino acid sequence.
        mutation: Optional mutation string (e.g., 'L8P').
        truncation: Optional range string (e.g., '1-60').

    Returns:
        Tuple of (modified_sequence, plain_language_description).

    Raises:
        ValueError: If the original amino acid does not match, indices are out of range,
                    or syntax is invalid.
    """
    seq = list(sequence)
    descriptions: list[str] = []

    # 1. Apply Mutation
    if mutation and mutation.strip():
        mut_str = mutation.strip().upper()
        match = re.match(r"^([A-Z])(\d+)([A-Z])$", mut_str)
        if not match:
            raise ValueError(
                f"Invalid mutation format '{mutation}'. "
                f"Expected format like 'L8P' (Original Residue, 1-based Position, New Residue)."
            )

        orig_aa, pos_str, new_aa = match.groups()
        pos = int(pos_str)

        if pos < 1 or pos > len(seq):
            raise ValueError(
                f"Mutation position {pos} is out of range for sequence of length {len(seq)}."
            )

        actual_orig = seq[pos - 1]
        if actual_orig != orig_aa:
            raise ValueError(
                f"Mutation mismatch at position {pos}: specified original amino acid '{orig_aa}', "
                f"but found '{actual_orig}' in the sequence."
            )

        if new_aa not in STANDARD_AMINO_ACIDS:
            raise ValueError(
                f"Replacement amino acid '{new_aa}' is not one of the 20 standard amino acids."
            )

        seq[pos - 1] = new_aa
        descriptions.append(f"Substituted {orig_aa}{pos}{new_aa}")

    # 2. Apply Truncation
    if truncation and truncation.strip():
        trunc_str = truncation.strip()
        match = re.match(r"^(\d+)-(\d+)$", trunc_str)
        if not match:
            raise ValueError(
                f"Invalid truncation format '{truncation}'. "
                f"Expected format like '1-60' (Start-End, 1-based inclusive)."
            )

        start, end = int(match.group(1)), int(match.group(2))
        if start < 1 or end > len(seq) or start > end:
            raise ValueError(
                f"Invalid truncation range {start}-{end} for sequence of length {len(seq)}."
            )

        seq = seq[start - 1 : end]
        descriptions.append(f"Truncated to residues {start}-{end} (length {len(seq)})")

    final_seq = "".join(seq)
    summary = "; ".join(descriptions) if descriptions else "Wild-type sequence (unmodified)"
    return final_seq, summary


def compute_prediction_cache_key(
    sequence: str,
    num_models: int = 1,
    num_recycles: int = 3,
    msa_mode: str = "MMseqs2",
) -> str:
    """Generate a deterministic SHA256 cache key based on sequence and ColabFold settings."""
    payload = f"{sequence.strip().upper()}_m{num_models}_r{num_recycles}_{msa_mode}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


VALID_MSA_MODES = {
    "mmseqs2_uniref_env",
    "mmseqs2_uniref_env_envpair",
    "mmseqs2_uniref",
    "single_sequence",
}


def build_colabfold_command(
    fasta_path: Path,
    out_dir: Path,
    num_models: int = 1,
    num_recycles: int = 3,
    msa_mode: str = "mmseqs2_uniref_env",
) -> list[str]:
    """Construct the command-line argument list for colabfold_batch.

    Audited strictly against colabfold_batch CLI specification.
    Allowed msa-modes: mmseqs2_uniref_env, mmseqs2_uniref_env_envpair, mmseqs2_uniref, single_sequence.
    """
    if msa_mode not in VALID_MSA_MODES:
        raise ValueError(
            f"Invalid msa_mode '{msa_mode}'. Allowed choices: {sorted(VALID_MSA_MODES)}"
        )
    if num_models < 1 or num_models > 5:
        raise ValueError(f"num_models must be between 1 and 5 (got {num_models})")
    if num_recycles < 1:
        raise ValueError(f"num_recycles must be >= 1 (got {num_recycles})")

    return [
        "colabfold_batch",
        str(fasta_path),
        str(out_dir),
        "--num-models",
        str(num_models),
        "--num-recycle",
        str(num_recycles),
        "--msa-mode",
        msa_mode,
    ]


def _generate_stub_prediction(
    sequence: str,
    target_dir: Path,
    name: str = "stub_model",
) -> tuple[Path, Path]:
    """Generate a synthetic 3D backbone trace and mock PAE scores for local testing.

    Per Working Rule 4:
    - Allowed ONLY when PREDICTOR=stub.
    - Strictly refused if a GPU is detected.
    - Yields real, syntactically valid PDB and JSON files so downstream parsing,
      evaluation, and visualization code can be tested locally.
    """
    if is_gpu_available():
        raise RuntimeError("Stub predictor is refused when a GPU is detected!")

    target_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = target_dir / f"{name}_rank_001.pdb"
    scores_path = target_dir / f"{name}_scores_rank_001.json"

    n_res = len(sequence)

    # 1. Generate an idealized alpha-helix backbone trace
    # Alpha helix parameters: pitch 5.4 Å per turn, 3.6 residues/turn, radius 2.3 Å
    lines: list[str] = [
        f"HEADER    STUB PREDICTION FOR TESTING           01-JAN-26   STUB",
        f"TITLE     SYNTHETIC STUB PREDICTION (NOT REAL ALPHAFOLD OUTPUT)",
    ]

    r = 2.3
    pitch = 1.5  # 1.5 Å rise per residue along z-axis
    d_theta = 2.0 * np.pi / 3.6

    for i, aa in enumerate(sequence):
        res_num = i + 1
        theta = i * d_theta
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z = i * pitch

        # Synthetic pLDDT between 75 and 95 (stored in B-factor column)
        plddt = 85.0 + 10.0 * np.sin(i / 5.0)
        res_3 = seq3(aa).upper()

        atom_line = (
            f"ATOM  {res_num:5d}  CA  {res_3:3s} A{res_num:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{plddt:6.2f}           C"
        )
        lines.append(atom_line)

    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Generate a synthetic PAE matrix: error increases with sequence distance |i - j|
    pae_matrix = np.zeros((n_res, n_res), dtype=float)
    for i in range(n_res):
        for j in range(n_res):
            dist = abs(i - j)
            pae_matrix[i, j] = min(31.75, dist * 0.4 + 1.0)

    scores_payload = {
        "plddt": [float(85.0 + 10.0 * np.sin(i / 5.0)) for i in range(n_res)],
        "max_predicted_aligned_error": 31.75,
        "predicted_aligned_error": pae_matrix.tolist(),
    }
    scores_path.write_text(json.dumps(scores_payload, indent=2), encoding="utf-8")

    return pdb_path, scores_path


def predict_structure(
    sequence: str,
    name: str = "prediction",
    out_dir: Path | None = None,
    num_models: int = 1,
    num_recycles: int = 3,
) -> dict[str, Any]:
    """Predict 3D structure using ColabFold CLI or development stub.

    Args:
        sequence: Amino acid sequence.
        name: Protein/experiment name.
        out_dir: Optional destination directory (defaults to PREDICTIONS_DIR / cache_key).
        num_models: Number of AlphaFold models to run (default 1).
        num_recycles: Number of recycling iterations (default 3).

    Returns:
        Dictionary containing:
        - "name": Cleaned name.
        - "sequence": Validated sequence.
        - "cache_key": Unique 16-char hex key.
        - "pdb_path": Path to best-ranked .pdb structure.
        - "scores_path": Path to scores/PAE .json file.
        - "is_stub": Boolean flag indicating whether stub predictor was used.

    Raises:
        ValueError: If sequence is invalid.
        RuntimeError: If ColabFold CLI is missing without stub mode enabled.
    """
    clean_seq = validate_sequence(sequence)
    cache_key = compute_prediction_cache_key(
        clean_seq,
        num_models=num_models,
        num_recycles=num_recycles,
    )

    base_dir = Path(out_dir) if out_dir else (PREDICTIONS_DIR / cache_key)
    base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Check existing cache
    existing_pdbs = list(base_dir.glob("*rank_001*.pdb")) or list(base_dir.glob("*.pdb"))
    existing_scores = list(base_dir.glob("*scores*.json")) or list(base_dir.glob("*.json"))

    if existing_pdbs and existing_scores:
        logger.info("Found cached prediction for key %s in %s", cache_key, base_dir)
        return {
            "name": name,
            "sequence": clean_seq,
            "cache_key": cache_key,
            "pdb_path": existing_pdbs[0],
            "scores_path": existing_scores[0],
            "is_stub": "stub" in existing_pdbs[0].name.lower(),
        }

    # 2. Check stub mode
    if is_stub_mode():
        logger.warning(
            "STUB MODE ACTIVE: Generating synthetic AlphaFold prediction for %s. "
            "This is NOT real AlphaFold output.",
            name,
        )
        stub_pdb, stub_scores = _generate_stub_prediction(
            clean_seq,
            target_dir=base_dir,
            name=f"{name}_{cache_key}",
        )
        return {
            "name": name,
            "sequence": clean_seq,
            "cache_key": cache_key,
            "pdb_path": stub_pdb,
            "scores_path": stub_scores,
            "is_stub": True,
        }

    # 3. Live ColabFold execution (requires colabfold_batch CLI & GPU)
    colabfold_bin = shutil.which("colabfold_batch")
    if not colabfold_bin:
        raise RuntimeError(
            "ColabFold executable 'colabfold_batch' not found in system PATH. "
            "Live AlphaFold prediction requires Google Colab with a GPU. "
            "For local testing without a GPU, enable stub mode by setting PREDICTOR=stub."
        )

    # Write input FASTA
    fasta_path = base_dir / f"{name}.fasta"
    fasta_path.write_text(f">{name}\n{clean_seq}\n", encoding="utf-8")

    cmd = build_colabfold_command(
        fasta_path=fasta_path,
        out_dir=base_dir,
        num_models=num_models,
        num_recycles=num_recycles,
    )

    logger.info("Executing ColabFold command: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )

    if proc.returncode != 0:
        error_msg = format_colabfold_error(proc.returncode, proc.stdout, proc.stderr)
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    # Locate output files with tolerant discovery
    output_pdb, output_scores = find_colabfold_outputs(base_dir, jobname=name)

    return {
        "name": name,
        "sequence": clean_seq,
        "cache_key": cache_key,
        "pdb_path": output_pdb,
        "scores_path": output_scores,
        "is_stub": False,
    }
