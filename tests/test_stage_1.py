"""Tests for Stage 1: Data Access and PDB Mapping.

Includes:
- Mocked unit tests for UniProt FASTA, RCSB PDB, AlphaFold DB, and PDBe mapping.
- Graceful degradation tests for network/API failures.
- ONE live network integration test marked with `@pytest.mark.network` using
  Ubiquitin (UniProt P0CG48, PDB 1UBQ).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from protein_app import fetch, pdb_mapping


@pytest.fixture
def mock_response():
    """Helper to generate a mock requests.Response."""
    def _make(status_code: int = 200, text: str = "", json_data: dict | list | None = None):
        resp = MagicMock(spec=requests.Response)
        resp.status_code = status_code
        resp.text = text
        if json_data is not None:
            resp.json.return_value = json_data
        if status_code >= 400:
            resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
        else:
            resp.raise_for_status.return_value = None
        return resp
    return _make


def test_parse_fasta_valid():
    """Verify FASTA parser extracts header and uppercase sequence."""
    sample = ">sp|P0CG48|UBC_HUMAN Polyubiquitin-C\nMQIFVKTLTG\nKTITLEVEPS\n"
    header, seq = fetch._parse_fasta(sample)
    assert header == "sp|P0CG48|UBC_HUMAN Polyubiquitin-C"
    assert seq == "MQIFVKTLTGKTITLEVEPS"


def test_parse_fasta_invalid():
    """Verify invalid FASTA raises ValueError."""
    with pytest.raises(ValueError, match="missing header line"):
        fetch._parse_fasta("MQIFVKTLTG")

    with pytest.raises(ValueError, match="empty amino acid sequence"):
        fetch._parse_fasta(">header_only\n\n")


def test_fetch_uniprot_sequence_mocked(tmp_path, monkeypatch, mock_response):
    """Test fetch_uniprot_sequence downloads and writes to cache."""
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(fetch, "DATA_SEED_DIR", tmp_path / "seed")

    fasta_text = ">sp|TEST|MOCK Mock protein\nACDEFGHIKLMNPQRSTVWY\n"
    mock_resp = mock_response(status_code=200, text=fasta_text)

    with patch.object(fetch, "_request_with_retry", return_value=mock_resp) as mock_req:
        header, seq = fetch.fetch_uniprot_sequence("P12345")
        assert header.startswith("sp|TEST|MOCK")
        assert seq == "ACDEFGHIKLMNPQRSTVWY"
        assert mock_req.call_count == 1
        assert (tmp_path / "P12345.fasta").exists()

        # Second call should read from cache without network request
        header2, seq2 = fetch.fetch_uniprot_sequence("P12345")
        assert header2 == header
        assert seq2 == seq
        assert mock_req.call_count == 1  # No additional network call


def test_fetch_rcsb_pdb_mocked(tmp_path, monkeypatch, mock_response):
    """Test fetch_rcsb_pdb validates ID and caches .pdb file."""
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(fetch, "DATA_SEED_DIR", tmp_path / "seed")

    with pytest.raises(ValueError, match="Invalid PDB ID"):
        fetch.fetch_rcsb_pdb("INVALID_ID_TOO_LONG")

    pdb_content = "HEADER    TEST PROTEIN\nATOM      1  CA  MET A   1       0.000   0.000   0.000  1.00 50.00           C\nEND\n"
    mock_resp = mock_response(status_code=200, text=pdb_content)

    with patch.object(fetch, "_request_with_retry", return_value=mock_resp) as mock_req:
        pdb_path = fetch.fetch_rcsb_pdb("1UBQ")
        assert pdb_path.exists()
        assert pdb_path.name == "1UBQ.pdb"
        assert mock_req.call_count == 1

        # Second call: cached
        pdb_path2 = fetch.fetch_rcsb_pdb("1UBQ")
        assert pdb_path2 == pdb_path
        assert mock_req.call_count == 1


def test_fetch_alphafold_db_mocked(tmp_path, monkeypatch, mock_response):
    """Test fetch_alphafold_db retrieves prediction metadata, PDB, and PAE."""
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(fetch, "DATA_SEED_DIR", tmp_path / "seed")

    af_metadata = [
        {
            "uniprotAccession": "P0CG48",
            "globalMetricValue": 88.5,
            "pdbUrl": "https://alphafold.ebi.ac.uk/files/AF-P0CG48-F1-model_v6.pdb",
            "paeDocUrl": "https://alphafold.ebi.ac.uk/files/AF-P0CG48-F1-predicted_aligned_error_v6.json",
            "sequence": "MQIFVKTLTG",
        }
    ]

    api_resp = mock_response(status_code=200, json_data=af_metadata)
    pdb_resp = mock_response(status_code=200, text="HEADER AF PREDICTION\nATOM 1 CA\nEND\n")
    pae_resp = mock_response(status_code=200, text='[{"predicted_aligned_error": [[0.5]]}]')

    def _mock_req(url, *args, **kwargs):
        if "api/prediction" in url:
            return api_resp
        if url.endswith(".pdb"):
            return pdb_resp
        if url.endswith(".json"):
            return pae_resp
        raise ValueError(f"Unexpected url: {url}")

    with patch.object(fetch, "_request_with_retry", side_effect=_mock_req):
        res = fetch.fetch_alphafold_db("P0CG48")
        assert res["uniprot_id"] == "P0CG48"
        assert res["global_metric"] == 88.5
        assert res["pdb_path"].exists()
        assert res["pae_path"] is not None and res["pae_path"].exists()
        assert res["sequence"] == "MQIFVKTLTG"


def test_suggest_pdb_structures_mocked(mock_response):
    """Test PDBe mapping parsing and ranking by coverage and resolution."""
    pdbe_payload = {
        "P0CG48": [
            {
                "pdb_id": "1ubq",
                "chain_id": "A",
                "resolution": 1.80,
                "coverage": 1.0,
                "experimental_method": "X-ray diffraction",
                "unp_start": 1,
                "unp_end": 76,
            },
            {
                "pdb_id": "2ubq",
                "chain_id": "A",
                "resolution": 2.50,
                "coverage": 1.0,
                "experimental_method": "X-ray diffraction",
                "unp_start": 1,
                "unp_end": 76,
            },
            {
                "pdb_id": "3ubq",
                "chain_id": "B",
                "resolution": 1.20,
                "coverage": 0.5,
                "experimental_method": "X-ray diffraction",
                "unp_start": 1,
                "unp_end": 38,
            },
        ]
    }

    with patch("requests.get", return_value=mock_response(200, json_data=pdbe_payload)):
        suggestions = pdb_mapping.suggest_pdb_structures("P0CG48")
        assert len(suggestions) == 3
        # 1UBQ has 1.0 coverage and 1.80 resolution; 2UBQ has 1.0 coverage and 2.50 resolution.
        # 1UBQ should rank first.
        assert suggestions[0]["pdb_id"] == "1UBQ"
        assert suggestions[0]["resolution"] == 1.80
        assert suggestions[1]["pdb_id"] == "2UBQ"
        # 3UBQ has lower coverage (0.5), so ranks last despite high resolution
        assert suggestions[2]["pdb_id"] == "3UBQ"


def test_suggest_pdb_structures_degradation():
    """Verify PDBe mapping returns empty list on network error without crashing."""
    with patch("requests.get", side_effect=requests.ConnectionError("Simulated failure")):
        res = pdb_mapping.suggest_pdb_structures("P0CG48")
        assert res == []


@pytest.mark.network
def test_live_network_ubiquitin():
    """Live network test fetching real Ubiquitin (P0CG48 / 1UBQ) data.

    Tests:
    1. UniProt FASTA fetch for P0CG48.
    2. RCSB experimental PDB download for 1UBQ.
    3. AlphaFold DB API lookup and download for P0CG48.
    4. PDBe mapping lookup for P0CG48.
    """
    # 1. UniProt
    header, seq = fetch.fetch_uniprot_sequence("P0CG48")
    assert "UBC" in header or "Ubiquitin" in header or "P0CG48" in header
    assert len(seq) > 50
    # First 76 residues of human ubiquitin start with MQIFVKTLTG...
    assert seq.startswith("MQIFVKTLTG")

    # 2. RCSB PDB
    pdb_file = fetch.fetch_rcsb_pdb("1UBQ")
    assert pdb_file.exists()
    content = pdb_file.read_text(encoding="utf-8")
    assert "1UBQ" in content
    assert "ATOM" in content

    # 3. AlphaFold DB
    af_res = fetch.fetch_alphafold_db("P0CG48")
    assert af_res["uniprot_id"] == "P0CG48"
    assert af_res["pdb_path"].exists()
    assert af_res["global_metric"] > 0
    assert af_res["pae_path"] is not None and af_res["pae_path"].exists()

    # 4. PDBe Mapping
    suggestions = pdb_mapping.suggest_pdb_structures("P0CG48")
    assert len(suggestions) > 0
    pdb_ids = [s["pdb_id"] for s in suggestions]
    assert any("UBQ" in pid or len(pid) == 4 for pid in pdb_ids)
