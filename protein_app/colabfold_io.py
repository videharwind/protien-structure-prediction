"""ColabFold I/O and execution helper utilities.

Handles discovery of ColabFold output files (PDB and PAE JSON) using tolerant
glob patterns across different ColabFold versions, and extracts friendly
diagnostic error summaries on failure.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re


logger = logging.getLogger(__name__)


PDB_GLOB_PATTERNS = [
    "*rank_001*.pdb",
    "*rank_1*.pdb",
    "*unrelaxed_rank_001*.pdb",
    "*relaxed_rank_001*.pdb",
    "*rank_*.pdb",
    "*.pdb",
]

SCORES_GLOB_PATTERNS = [
    "*scores*rank_001*.json",
    "*scores_rank_001*.json",
    "*scores*rank_1*.json",
    "*rank_001*.json",
    "*scores*.json",
    "*predicted_aligned_error*.json",
    "*.json",
]


def find_colabfold_outputs(
    output_dir: Path,
    jobname: str | None = None,
) -> tuple[Path, Path | None]:
    """Find the best-ranked PDB model and associated scores JSON in a ColabFold output folder.

    Uses tolerant matching patterns to support multiple ColabFold versions.
    If no structure file is found, lists all discovered files in the directory
    for diagnosis.

    Args:
        output_dir: Directory where ColabFold wrote its outputs.
        jobname: Optional jobname prefix to prioritize matching files.

    Returns:
        Tuple of (best_pdb_path, scores_json_path_or_none).

    Raises:
        FileNotFoundError: If output_dir does not exist or contains no valid .pdb files.
    """
    out_path = Path(output_dir)
    if not out_path.exists():
        raise FileNotFoundError(f"ColabFold output directory does not exist: {out_path}")

    all_files = list(out_path.iterdir())
    file_list_summary = [f"{f.name} ({f.stat().st_size} bytes)" for f in all_files if f.is_file()]

    # 1. Search for PDB structure
    best_pdb: Path | None = None
    for pattern in PDB_GLOB_PATTERNS:
        matches = sorted(out_path.glob(pattern))
        # Exclude auxiliary or intermediate files if any
        valid_matches = [m for m in matches if m.is_file() and not m.name.endswith(".a3m")]
        if valid_matches:
            if jobname:
                job_matches = [m for m in valid_matches if jobname in m.name]
                if job_matches:
                    best_pdb = job_matches[0]
                    break
            best_pdb = valid_matches[0]
            break

    if best_pdb is None:
        file_listing_str = ", ".join(file_list_summary) if file_list_summary else "No files found"
        raise FileNotFoundError(
            f"ColabFold completed but no .pdb structure files were found in {out_path}.\n"
            f"Directory contents ({len(file_list_summary)} files): [{file_listing_str}]"
        )

    # 2. Search for Scores / PAE JSON
    scores_json: Path | None = None
    for pattern in SCORES_GLOB_PATTERNS:
        matches = sorted(out_path.glob(pattern))
        # Exclude config or metadata json files
        valid_matches = [
            m for m in matches
            if m.is_file() and "config" not in m.name.lower() and "meta" not in m.name.lower()
        ]
        if valid_matches:
            if jobname:
                job_matches = [m for m in valid_matches if jobname in m.name]
                if job_matches:
                    scores_json = job_matches[0]
                    break
            scores_json = valid_matches[0]
            break

    logger.info("Discovered ColabFold outputs: PDB=%s, Scores=%s", best_pdb.name, scores_json.name if scores_json else "None")
    return best_pdb, scores_json


def format_colabfold_error(returncode: int, stdout: str, stderr: str) -> str:
    """Format ColabFold subprocess failure into a friendly message with actionable diagnosis.

    Never dumps the full 50-line argparse usage text. Extracts the last ~20 lines
    of relevant output and diagnoses common failure categories.

    Args:
        returncode: Subprocess exit code.
        stdout: Subprocess stdout text.
        stderr: Subprocess stderr text.

    Returns:
        Clean, informative error message string.
    """
    raw_text = (stderr.strip() or stdout.strip())
    lines = raw_text.splitlines()

    # Filter out full argparse usage boilerplate lines
    cleaned_lines: list[str] = []
    skip_usage = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("usage: colabfold_batch"):
            skip_usage = True
            continue
        if skip_usage:
            # Usage block typically ends on empty line or when an actual error is reported
            if stripped.startswith("colabfold_batch: error:") or stripped.startswith("Traceback"):
                skip_usage = False
            else:
                continue
        cleaned_lines.append(line)

    # Keep last 20 lines
    tail_lines = cleaned_lines[-20:] if len(cleaned_lines) > 20 else cleaned_lines
    tail_text = "\n".join(tail_lines).strip()

    # Diagnose common failure reasons
    lower_tail = tail_text.lower()
    diagnosis = "ColabFold process exited with an error."
    if "out of memory" in lower_tail or "cuda oom" in lower_tail or "resourceexhausted" in lower_tail:
        diagnosis = (
            "GPU Out Of Memory (OOM): The protein sequence is too long for the available GPU VRAM. "
            "Try specifying a shorter residue range (e.g. 1-150) or running with 1 model."
        )
    elif "invalid choice" in lower_tail or "unrecognized arguments" in lower_tail or "error: argument" in lower_tail:
        diagnosis = (
            "Command-line option mismatch: A flag passed to colabfold_batch was rejected by this version of ColabFold."
        )
    elif "could not connect" in lower_tail or "connection refused" in lower_tail or "mmseqs2" in lower_tail:
        diagnosis = (
            "Network / MSA server error: The public MMseqs2 server (api.colabfold.com) could not be reached or timed out. "
            "Please check your internet connection or retry in a few minutes."
        )
    elif "params" in lower_tail and ("download" in lower_tail or "hash" in lower_tail):
        diagnosis = (
            "Model parameters download failure: AlphaFold weights could not be downloaded from storage."
        )

    return (
        f"ColabFold Failed (Exit Code {returncode})\n"
        f"Diagnosis: {diagnosis}\n\n"
        f"Recent Log Output:\n{tail_text}"
    )
