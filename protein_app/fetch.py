"""Data fetching module with persistent caching and retry logic.

Fetches:
1. Protein amino acid sequences in FASTA format from UniProt KB.
2. Experimental 3D structures from the RCSB Protein Data Bank (PDB).
3. Predicted 3D structures and Predicted Aligned Error (PAE) matrices from AlphaFold DB (EMBL-EBI).

Biology concepts in simple terms:
- UniProt ID (Accession): A unique alphanumeric code identifying a specific protein sequence
  across all living organisms (e.g., P0CG48 for human Ubiquitin).
- FASTA: A standard text format for biological sequences. The first line starts with '>'
  and contains description info, followed by lines of single-letter amino acid codes.
- PDB ID: A 4-character code assigned to an experimentally determined 3D atomic structure
  (usually solved via X-ray crystallography, cryo-EM, or NMR) stored in the Protein Data Bank (e.g., 1UBQ).
- AlphaFold DB: A public database hosted by EMBL-EBI containing hundreds of millions of
  protein 3D structures predicted by DeepMind's AlphaFold model.
- PAE (Predicted Aligned Error): A 2D matrix measuring AlphaFold's confidence in the relative
  position and orientation between any two residues in the protein chain, measured in Ångströms (Å).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

from protein_app.config import (
    CACHE_DIR,
    DATA_SEED_DIR,
    MAX_NETWORK_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_FACTOR,
)

logger = logging.getLogger("protein_app.fetch")

USER_AGENT = "ProteinStructurePredictionCoursework/1.0 (academic coursework; +https://github.com)"
HTTP_HEADERS = {"User-Agent": USER_AGENT}


def _request_with_retry(
    url: str,
    method: str = "GET",
    params: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> requests.Response:
    """Execute an HTTP request with exponential backoff retries.

    Args:
        url: Target web address.
        method: HTTP method (GET).
        params: Optional query parameters.
        timeout: Timeout in seconds for each attempt.

    Returns:
        Successful requests.Response object.

    Raises:
        requests.RequestException: If all retry attempts fail.
    """
    attempt = 0
    last_exception: Exception | None = None

    while attempt < MAX_NETWORK_RETRIES:
        attempt += 1
        try:
            response = requests.request(
                method=method,
                url=url,
                params=params,
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            return response
        except (requests.RequestException, requests.Timeout) as exc:
            last_exception = exc
            logger.warning(
                "HTTP %s %s attempt %d/%d failed: %s",
                method,
                url,
                attempt,
                MAX_NETWORK_RETRIES,
                exc,
            )
            if attempt < MAX_NETWORK_RETRIES:
                sleep_duration = RETRY_BACKOFF_FACTOR**attempt
                time.sleep(sleep_duration)

    raise requests.RequestException(
        f"Failed to fetch {url} after {MAX_NETWORK_RETRIES} attempts. "
        f"Underlying error: {last_exception}"
    ) from last_exception


def fetch_uniprot_sequence(uniprot_id: str) -> tuple[str, str]:
    """Download the protein amino acid sequence for a UniProt ID.

    Checks local cache first, then data_seed, then falls back to UniProt REST API.

    Args:
        uniprot_id: UniProt accession code (e.g. 'P0CG48').

    Returns:
        Tuple of (header, clean_amino_acid_sequence).

    Raises:
        ValueError: If the UniProt ID is invalid or sequence is empty.
        requests.RequestException: If network download fails.
    """
    clean_id = uniprot_id.strip().upper()
    if not clean_id:
        raise ValueError("UniProt ID cannot be empty.")

    cache_file = CACHE_DIR / f"{clean_id}.fasta"
    seed_file = DATA_SEED_DIR / f"{clean_id}.fasta"

    # 1. Check local cache
    for candidate in [cache_file, seed_file]:
        if candidate.exists():
            logger.info("Found cached UniProt FASTA for %s at %s", clean_id, candidate)
            content = candidate.read_text(encoding="utf-8")
            return _parse_fasta(content)

    # 2. Fetch from UniProt REST API
    url = f"https://rest.uniprot.org/uniprotkb/{clean_id}.fasta"
    logger.info("Fetching UniProt FASTA from %s", url)
    response = _request_with_retry(url)
    fasta_text = response.text

    # 3. Cache result
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(fasta_text, encoding="utf-8")

    return _parse_fasta(fasta_text)


def _parse_fasta(fasta_text: str) -> tuple[str, str]:
    """Parse raw FASTA text into (header, sequence)."""
    lines = [line.strip() for line in fasta_text.strip().splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">"):
        raise ValueError("Invalid FASTA format: missing header line starting with '>'.")

    header = lines[0][1:].strip()
    seq_parts = [line for line in lines[1:] if not line.startswith(">")]
    sequence = "".join(seq_parts).upper()

    if not sequence:
        raise ValueError("Parsed FASTA contains an empty amino acid sequence.")

    return header, sequence


def fetch_rcsb_pdb(pdb_id: str) -> Path:
    """Download an experimental structure in PDB format from RCSB PDB.

    Checks local cache first, then data_seed, then queries RCSB.

    Args:
        pdb_id: 4-character PDB code (e.g., '1UBQ').

    Returns:
        Path to the cached .pdb file.

    Raises:
        ValueError: If pdb_id is not a valid 4-character code.
        requests.RequestException: If download fails.
    """
    clean_id = pdb_id.strip().upper()
    if len(clean_id) != 4 or not clean_id.isalnum():
        raise ValueError(
            f"Invalid PDB ID '{pdb_id}'. PDB IDs must be 4 alphanumeric characters (e.g. '1UBQ')."
        )

    cache_file = CACHE_DIR / f"{clean_id}.pdb"
    seed_file = DATA_SEED_DIR / f"{clean_id}.pdb"

    # Check cache / seed
    for candidate in [cache_file, seed_file]:
        if candidate.exists():
            logger.info("Found cached PDB for %s at %s", clean_id, candidate)
            return candidate

    # Download from RCSB PDB
    url = f"https://files.rcsb.org/download/{clean_id}.pdb"
    logger.info("Fetching experimental PDB from %s", url)
    response = _request_with_retry(url)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(response.text, encoding="utf-8")
    return cache_file


def fetch_alphafold_db(uniprot_id: str) -> dict[str, Any]:
    """Fetch an AlphaFold-predicted 3D structure and PAE matrix from AlphaFold DB.

    AlphaFold DB provides precomputed predictions for millions of UniProt proteins.
    This function calls the AlphaFold DB API to locate the latest model, downloads
    the predicted .pdb file and the .json PAE file, and caches both on disk.

    Args:
        uniprot_id: UniProt accession code (e.g., 'P0CG48').

    Returns:
        Dictionary containing:
        - "uniprot_id": Cleaned UniProt ID.
        - "pdb_path": Path to cached AlphaFold predicted .pdb file.
        - "pae_path": Path to cached Predicted Aligned Error .json file (or None if unavailable).
        - "global_metric": Mean pLDDT confidence (0-100) reported by AlphaFold DB.
        - "sequence": Full sequence used in prediction.
        - "metadata": Full raw dictionary returned by the API.

    Raises:
        ValueError: If no AlphaFold prediction is available for this UniProt ID.
        requests.RequestException: If network requests fail.
    """
    clean_id = uniprot_id.strip().upper()
    if not clean_id:
        raise ValueError("UniProt ID cannot be empty.")

    meta_cache = CACHE_DIR / f"afdb_{clean_id}_meta.json"
    pdb_cache = CACHE_DIR / f"afdb_{clean_id}.pdb"
    pae_cache = CACHE_DIR / f"afdb_{clean_id}_pae.json"

    # Check if files already exist in cache
    if pdb_cache.exists() and meta_cache.exists():
        logger.info("Found cached AlphaFold DB files for %s", clean_id)
        metadata = json.loads(meta_cache.read_text(encoding="utf-8"))
        return {
            "uniprot_id": clean_id,
            "pdb_path": pdb_cache,
            "pae_path": pae_cache if pae_cache.exists() else None,
            "global_metric": metadata.get("globalMetricValue", 0.0),
            "sequence": metadata.get("sequence", ""),
            "metadata": metadata,
        }

    # Query AlphaFold DB API
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{clean_id}"
    logger.info("Querying AlphaFold DB API: %s", api_url)
    response = _request_with_retry(api_url)

    data = response.json()
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"No AlphaFold prediction found in AlphaFold DB for UniProt ID '{clean_id}'.")

    # AlphaFold DB returns a list of entries; take the primary one (usually index 0)
    primary = data[0]
    pdb_url = primary.get("pdbUrl")
    pae_url = primary.get("paeDocUrl")
    global_metric = float(primary.get("globalMetricValue", 0.0))
    sequence = primary.get("sequence", "")

    if not pdb_url:
        raise ValueError(
            f"AlphaFold DB entry for '{clean_id}' did not provide a valid PDB download URL (pdbUrl)."
        )

    # Download PDB file
    logger.info("Downloading AlphaFold predicted structure from %s", pdb_url)
    pdb_resp = _request_with_retry(pdb_url)
    pdb_cache.parent.mkdir(parents=True, exist_ok=True)
    pdb_cache.write_text(pdb_resp.text, encoding="utf-8")

    # Download PAE JSON file if available
    if pae_url:
        try:
            logger.info("Downloading Predicted Aligned Error (PAE) data from %s", pae_url)
            pae_resp = _request_with_retry(pae_url)
            pae_cache.write_text(pae_resp.text, encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to download PAE JSON from %s: %s", pae_url, exc)

    # Save metadata cache
    meta_cache.write_text(json.dumps(primary, indent=2), encoding="utf-8")

    return {
        "uniprot_id": clean_id,
        "pdb_path": pdb_cache,
        "pae_path": pae_cache if pae_cache.exists() else None,
        "global_metric": global_metric,
        "sequence": sequence,
        "metadata": primary,
    }
