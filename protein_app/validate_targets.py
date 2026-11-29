"""Benchmark target validation module.

Validates that each benchmark protein in `config/targets.csv`:
1. Has length < 500 residues.
2. Can be fetched from UniProt KB, RCSB PDB, and AlphaFold DB.
3. Has an experimental PDB chain sequence that matches its UniProt sequence
   with >= 90% sequence identity across the covered region.

Biology concepts explained:
- Residue: A single amino acid unit linked into a polypeptide chain (protein).
- Sequence Identity: The percentage of identical amino acids aligned between two sequences.
- Cutoff Date: AlphaFold 2 was trained on structures released in the PDB on or before
  April 30, 2018. Proteins released after this date are guaranteed to be outside the
  training set (`possibly_in_training_set = False`), providing an unbiased evaluation.
"""

from __future__ import annotations

import csv
import logging
import warnings
from pathlib import Path
from typing import Any

from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

from protein_app.config import CONFIG_DIR
from protein_app.fetch import fetch_alphafold_db, fetch_rcsb_pdb, fetch_uniprot_sequence

logger = logging.getLogger("protein_app.validate_targets")


def load_targets(csv_path: Path | None = None) -> list[dict[str, Any]]:
    """Load benchmark target specifications from targets.csv."""
    path = csv_path or (CONFIG_DIR / "targets.csv")
    if not path.exists():
        raise FileNotFoundError(f"Targets CSV not found at: {path}")

    targets: list[dict[str, Any]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            targets.append(
                {
                    "uniprot_id": row["uniprot_id"].strip().upper(),
                    "pdb_id": row["pdb_id"].strip().upper(),
                    "chain": row["chain"].strip(),
                    "name": row["name"].strip(),
                    "length": int(row["length"].strip()),
                    "pdb_release_date": row["pdb_release_date"].strip(),
                    "possibly_in_training_set": row["possibly_in_training_set"].strip().lower()
                    in ("true", "1", "yes"),
                    "uniprot_range": row.get("uniprot_range", "").strip(),
                }
            )
    return targets


def extract_pdb_chain_sequence(pdb_path: Path, chain_id: str) -> tuple[str, list[int]]:
    """Extract 1-letter amino acid sequence and residue numbers for a PDB chain.

    Only standard amino acid residues having a C-alpha (CA) atom are included.

    Args:
        pdb_path: Path to .pdb file.
        chain_id: Letter identifier of the chain (e.g. 'A').

    Returns:
        Tuple of (sequence_string, list_of_residue_numbers).
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    model = structure[0]

    if chain_id not in model:
        available = [c.id for c in model]
        raise ValueError(
            f"Chain '{chain_id}' not found in {pdb_path.name}. Available chains: {available}"
        )

    chain = model[chain_id]
    seq_chars: list[str] = []
    res_nums: list[int] = []

    for residue in chain:
        # Check that it is an amino acid (hetero-flag ' ' means standard residue) and has CA
        if residue.id[0] == " " and residue.has_id("CA"):
            try:
                one_letter = seq1(residue.resname)
                seq_chars.append(one_letter)
                res_nums.append(residue.id[1])
            except KeyError:
                continue

    if not seq_chars:
        raise ValueError(f"No C-alpha residues found in chain '{chain_id}' of {pdb_path.name}.")

    return "".join(seq_chars), res_nums


def compute_sequence_identity(query_seq: str, target_seq: str) -> tuple[float, int, int]:
    """Compute sequence identity of query_seq aligned against target_seq.

    Uses semi-global alignment where query_seq (the PDB chain) must be covered,
    while target_seq (the UniProt sequence, which may be a precursor or longer protein)
    allows free end gaps.

    Returns:
        Tuple of (identity_fraction, num_matches, covered_length).
    """
    aligner = PairwiseAligner()
    aligner.mode = "global"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aligner.target_end_gap_score = 0.0

    alignments = aligner.align(query_seq, target_seq)
    if not alignments:
        return 0.0, 0, 0

    best = alignments[0]
    aligned_query, aligned_target = best[0], best[1]

    matches = 0
    covered = 0
    for q, t in zip(aligned_query, aligned_target):
        if q != "-":
            covered += 1
            if q == t and t != "-":
                matches += 1

    identity = (matches / covered) if covered > 0 else 0.0
    return identity, matches, covered


def validate_target(target: dict[str, Any]) -> dict[str, Any]:
    """Validate a single target entry against biological constraints and database sources.

    Checks:
    - Length is under 500 residues.
    - UniProt sequence downloads cleanly.
    - RCSB PDB downloads and has target chain with C-alpha coordinates.
    - Sequence identity across covered region is >= 90% (0.90).
    - AlphaFold DB prediction exists and downloads.

    Raises:
        ValueError: If validation conditions fail.
    """
    uniprot_id = target["uniprot_id"]
    pdb_id = target["pdb_id"]
    chain_id = target["chain"]
    expected_length = target["length"]

    if expected_length >= 500:
        raise ValueError(
            f"Target {uniprot_id}/{pdb_id} has length {expected_length} >= 500 residues."
        )

    # 1. Fetch UniProt FASTA
    _, uniprot_seq = fetch_uniprot_sequence(uniprot_id)

    # 2. Fetch RCSB PDB
    pdb_path = fetch_rcsb_pdb(pdb_id)
    pdb_seq, res_nums = extract_pdb_chain_sequence(pdb_path, chain_id)

    # 3. Compute sequence identity over covered region
    identity, matches, covered = compute_sequence_identity(pdb_seq, uniprot_seq)
    logger.info(
        "Validated %s (PDB %s ch %s): %d/%d matches (%.1f%% identity)",
        uniprot_id,
        pdb_id,
        chain_id,
        matches,
        covered,
        identity * 100,
    )

    if identity < 0.90:
        raise ValueError(
            f"Target {uniprot_id} vs {pdb_id}:{chain_id} sequence identity {identity*100:.1f}% "
            f"is below the required 90.0% threshold (matches={matches}/{covered})."
        )

    # 4. Fetch AlphaFold DB prediction
    afdb_res = fetch_alphafold_db(uniprot_id)
    if not afdb_res["pdb_path"].exists():
        raise ValueError(f"AlphaFold DB model missing for {uniprot_id}.")

    return {
        "uniprot_id": uniprot_id,
        "pdb_id": pdb_id,
        "chain": chain_id,
        "name": target["name"],
        "pdb_length": len(pdb_seq),
        "uniprot_length": len(uniprot_seq),
        "sequence_identity": identity,
        "pdb_release_date": target["pdb_release_date"],
        "possibly_in_training_set": target["possibly_in_training_set"],
        "afdb_plddt": afdb_res["global_metric"],
    }


def validate_all_targets(csv_path: Path | None = None) -> list[dict[str, Any]]:
    """Load and validate all benchmark targets from targets.csv."""
    targets = load_targets(csv_path)
    if not (8 <= len(targets) <= 10):
        raise ValueError(
            f"Benchmark targets count ({len(targets)}) must be between 8 and 10."
        )

    results: list[dict[str, Any]] = []
    recent_count = 0
    for target in targets:
        # Check release date for recent (post-2018) entries
        if not target["possibly_in_training_set"]:
            recent_count += 1
        res = validate_target(target)
        results.append(res)

    if recent_count < 2:
        raise ValueError(
            f"Benchmark must include at least 2 recently released PDB entries "
            f"(post-training set cutoff). Found {recent_count}."
        )

    return results
