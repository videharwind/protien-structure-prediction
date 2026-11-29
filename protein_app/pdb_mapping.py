"""PDB structure mapping module.

Finds experimental structures in the Protein Data Bank (PDB) corresponding
to a given UniProt accession using the PDBe 'best_structures' API.

Biology terms explained:
- PDB ID: A 4-character identifier (e.g., 1UBQ) representing an experimentally
  determined atomic coordinate model deposited in the worldwide Protein Data Bank.
- Chain ID: In a protein complex or crystal asymmetric unit, different polypeptide
  chains are identified by single letters or codes (e.g. Chain 'A', Chain 'B').
- Resolution: A quality metric for X-ray crystallography or cryo-EM structures,
  measured in Ångströms (Å). A lower resolution number (e.g. 1.2 Å vs 3.5 Å) means
  higher detail and sharper electron density, allowing more confident atom placement.
- Sequence Coverage: The proportion of the target UniProt protein sequence that is
  present and resolved in the experimental 3D structure (1.0 = 100% of residues covered).
"""

from __future__ import annotations

import logging
from typing import Any

import requests

from protein_app.config import MAX_NETWORK_RETRIES, REQUEST_TIMEOUT_SECONDS
from protein_app.fetch import HTTP_HEADERS

logger = logging.getLogger("protein_app.pdb_mapping")


def suggest_pdb_structures(
    uniprot_id: str,
    max_results: int = 8,
) -> list[dict[str, Any]]:
    """Query PDBe best_structures API to recommend experimental PDB structures for a UniProt ID.

    Gracefully degrades to an empty list if the API is unreachable, times out,
    or returns an error, ensuring the application remains functional with manual entry.

    Args:
        uniprot_id: UniProt accession code (e.g., 'P0CG48').
        max_results: Maximum number of suggested structures to return.

    Returns:
        List of suggested structures sorted by coverage (descending) and resolution (ascending).
        Each entry has:
        - "pdb_id": 4-character uppercase PDB ID (e.g., '1UBQ')
        - "chain_id": Chain identifier (e.g., 'A')
        - "resolution": Float resolution in Ångströms (or None if NMR/unspecified)
        - "coverage": Float between 0.0 and 1.0
        - "experimental_method": String (e.g., 'X-ray diffraction')
        - "unp_start": Sequence start position in UniProt
        - "unp_end": Sequence end position in UniProt
    """
    clean_id = uniprot_id.strip().upper()
    if not clean_id:
        return []

    url = f"https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{clean_id}"
    logger.info("Querying PDBe best_structures for UniProt ID: %s", clean_id)

    try:
        response = requests.get(
            url,
            headers=HTTP_HEADERS,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if response.status_code == 404:
            logger.info("No PDB mapping found on PDBe for %s (404 Not Found)", clean_id)
            return []
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning(
            "PDBe best_structures API query failed for %s (%s). "
            "Degrading gracefully to manual PDB entry.",
            clean_id,
            exc,
        )
        return []

    # API returns a dict keyed by uniprot ID (case may be upper or lower)
    entries: list[dict[str, Any]] = []
    for key, value in data.items():
        if key.upper() == clean_id and isinstance(value, list):
            entries = value
            break

    if not entries:
        return []

    # Clean and parse entries
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for item in entries:
        pdb_id = str(item.get("pdb_id", "")).strip().upper()
        chain_id = str(item.get("chain_id", "A")).strip()
        if not pdb_id or (pdb_id, chain_id) in seen:
            continue
        seen.add((pdb_id, chain_id))

        res_val = item.get("resolution")
        resolution = float(res_val) if res_val is not None else None
        coverage = float(item.get("coverage", 0.0))
        method = str(item.get("experimental_method", "Unknown"))
        unp_start = int(item.get("unp_start", 1))
        unp_end = int(item.get("unp_end", 1))

        results.append(
            {
                "pdb_id": pdb_id,
                "chain_id": chain_id,
                "resolution": resolution,
                "coverage": coverage,
                "experimental_method": method,
                "unp_start": unp_start,
                "unp_end": unp_end,
            }
        )

    # Sort primarily by coverage descending, then resolution ascending (None resolution last)
    def _sort_key(entry: dict[str, Any]) -> tuple[float, float]:
        cov = entry["coverage"]
        res = entry["resolution"] if entry["resolution"] is not None else 999.0
        return (-cov, res)

    results.sort(key=_sort_key)
    return results[:max_results]
