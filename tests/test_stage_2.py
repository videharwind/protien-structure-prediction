"""Tests for Stage 2: Benchmark Targets and Validator.

Verifies:
1. `config/targets.csv` contains 8 to 10 targets, all single chain, <500 residues.
2. At least 2 targets are post-AF2 training set cutoff (April 2018).
3. The four specified seeds (P0CG48/1UBQ, P00698/1LYZ, P42212/1EMA, P02185/1MBN) are present.
4. Sequence identity computation correctly fails below 90% identity.
5. All targets validate, download, and achieve >= 90% sequence identity.
"""

from __future__ import annotations

import pytest
from protein_app.validate_targets import (
    compute_sequence_identity,
    load_targets,
    validate_all_targets,
    validate_target,
)


def test_targets_csv_structure():
    """Verify targets.csv conforms to project specifications."""
    targets = load_targets()
    assert 8 <= len(targets) <= 10, f"Expected 8-10 targets, found {len(targets)}"

    # Check required seeds
    uniprot_to_pdb = {t["uniprot_id"]: t["pdb_id"] for t in targets}
    assert uniprot_to_pdb.get("P0CG48") == "1UBQ"
    assert uniprot_to_pdb.get("P00698") == "1LYZ"
    assert uniprot_to_pdb.get("P42212") == "1EMA"
    assert uniprot_to_pdb.get("P02185") == "1MBN"

    # All under 500 residues
    for t in targets:
        assert t["length"] < 500, f"{t['name']} has length >= 500"
        assert len(t["chain"]) > 0

    # At least 2 recently released (not in training set)
    recent = [t for t in targets if not t["possibly_in_training_set"]]
    assert len(recent) >= 2, f"Expected >= 2 recent targets, found {len(recent)}"


def test_sequence_identity_unit():
    """Verify compute_sequence_identity calculation."""
    # 100% identical
    ident, matches, cov = compute_sequence_identity("MQIFVKTLTG", "MQIFVKTLTG")
    assert ident == 1.0
    assert matches == 10
    assert cov == 10

    # 80% identical (2 mismatches out of 10)
    ident2, matches2, cov2 = compute_sequence_identity("MQIFVKTLTG", "MQAFVKTLAG")
    assert ident2 == 0.8
    assert matches2 == 8
    assert cov2 == 10


def test_validate_target_below_threshold():
    """Verify validator fails if sequence identity is under 90%."""
    bad_target = {
        "uniprot_id": "P00698",  # Lysozyme
        "pdb_id": "1UBQ",       # Ubiquitin (completely different sequence)
        "chain": "A",
        "name": "Mismatched test",
        "length": 129,
        "pdb_release_date": "1987-04-16",
        "possibly_in_training_set": True,
    }
    with pytest.raises(ValueError, match="is below the required 90.0% threshold"):
        validate_target(bad_target)


@pytest.mark.network
def test_validate_all_benchmark_targets():
    """Verify every target in targets.csv validates, downloads, and achieves >=90% identity."""
    results = validate_all_targets()
    assert len(results) >= 8

    for r in results:
        assert r["sequence_identity"] >= 0.90
        assert r["pdb_length"] < 500
        assert r["afdb_plddt"] > 0
