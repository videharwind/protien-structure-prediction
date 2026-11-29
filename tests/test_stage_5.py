"""Tests for Stage 5: Prediction Module and ColabFold Integration.

Verifies:
1. Sequence validation (headers, whitespace, standard 20 amino acids, length 20 to 400).
2. Point mutation helper ('L8P' substitution with wild-type check) and truncation ('1-60').
3. Deterministic SHA256 cache key calculation.
4. CLI command construction for colabfold_batch.
5. Stub predictor mode (activated strictly by PREDICTOR=stub, refused if GPU detected).
6. Missing ColabFold CLI produces clear error explaining Colab GPU requirement.
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from protein_app import config
from protein_app.parse import parse_structure_and_confidence
from protein_app.predict import (
    apply_mutation_and_truncation,
    build_colabfold_command,
    compute_prediction_cache_key,
    predict_structure,
    validate_sequence,
)


def test_validate_sequence_valid():
    """Verify sequence cleaner strips headers, whitespace, and validates 20 standard amino acids."""
    fasta_input = ">sp|TEST|MOCK Test Protein\n mqifv ktltg\nktitleveps\n"
    clean = validate_sequence(fasta_input)
    assert clean == "MQIFVKTLTGKTITLEVEPS"
    assert len(clean) == 20


def test_validate_sequence_invalid_characters():
    """Verify non-standard characters raise informative error."""
    # 'U' (Selenocysteine), 'X' (Any), '1' (digit)
    with pytest.raises(ValueError, match="invalid amino acid characters"):
        validate_sequence("MQIFVKTLTGKTITLEVEPSX")


def test_validate_sequence_length_bounds():
    """Verify min (20) and max (400) length restrictions."""
    # Too short (<20)
    with pytest.raises(ValueError, match="too short"):
        validate_sequence("MQIFVKTLTGKTIT")

    # Too long (>400)
    with pytest.raises(ValueError, match="too long"):
        validate_sequence("A" * 401)


def test_apply_mutation_and_truncation():
    """Verify point mutation with wild-type verification and truncation."""
    # Sequence: 0123456789...
    # Residue 8 (1-based) is 'L' (index 7)
    seq = "MQIFVKTLTGKTITLEVEPS"
    assert seq[7] == "L"

    # 1. Correct mutation: L8P
    mutated_seq, desc = apply_mutation_and_truncation(seq, mutation="L8P")
    assert mutated_seq[7] == "P"
    assert mutated_seq == "MQIFVKTPTGKTITLEVEPS"
    assert "Substituted L8P" in desc

    # 2. Mismatched mutation: A8P (actual residue 8 is L)
    with pytest.raises(ValueError, match="Mutation mismatch at position 8"):
        apply_mutation_and_truncation(seq, mutation="A8P")

    # 3. Truncation: 1-10
    trunc_seq, desc_t = apply_mutation_and_truncation(seq, truncation="1-10")
    assert trunc_seq == "MQIFVKTLTG"
    assert len(trunc_seq) == 10

    # 4. Out of range mutation
    with pytest.raises(ValueError, match="out of range"):
        apply_mutation_and_truncation(seq, mutation="A99P")


def test_compute_prediction_cache_key():
    """Verify cache keys are deterministic and change with settings."""
    seq1 = "MQIFVKTLTGKTITLEVEPS"
    k1 = compute_prediction_cache_key(seq1, num_models=1, num_recycles=3)
    k2 = compute_prediction_cache_key(seq1, num_models=1, num_recycles=3)
    assert k1 == k2

    # Different sequence
    k3 = compute_prediction_cache_key(seq1 + "A", num_models=1, num_recycles=3)
    assert k1 != k3

    # Different settings
    k4 = compute_prediction_cache_key(seq1, num_models=2, num_recycles=3)
    assert k1 != k4


def test_build_colabfold_command(tmp_path):
    """Verify colabfold_batch CLI arguments."""
    fasta = tmp_path / "in.fa"
    out = tmp_path / "out"
    cmd = build_colabfold_command(
        fasta_path=fasta,
        out_dir=out,
        num_models=1,
        num_recycles=3,
        msa_mode="mmseqs2_uniref_env",
    )
    assert cmd[0] == "colabfold_batch"
    assert str(fasta) in cmd
    assert str(out) in cmd
    assert "--num-models" in cmd and cmd[cmd.index("--num-models") + 1] == "1"
    assert "--num-recycle" in cmd and cmd[cmd.index("--num-recycle") + 1] == "3"
    assert "--msa-mode" in cmd and cmd[cmd.index("--msa-mode") + 1] == "mmseqs2_uniref_env"


def test_stub_predictor_execution(tmp_path, monkeypatch):
    """Verify stub mode operates correctly when PREDICTOR=stub."""
    monkeypatch.setenv("PREDICTOR", "stub")
    monkeypatch.setattr(config, "is_gpu_available", lambda: False)

    seq = "MQIFVKTLTGKTITLEVEPS"
    res = predict_structure(sequence=seq, name="test_stub", out_dir=tmp_path)

    assert res["is_stub"] is True
    assert res["pdb_path"].exists()
    assert res["scores_path"].exists()

    # Verify output can be parsed by stage 3 parser
    parsed = parse_structure_and_confidence(res["pdb_path"], pae_path=res["scores_path"])
    assert len(parsed["sequence"]) == 20
    assert parsed["coords"].shape == (20, 3)
    assert parsed["pae_matrix"].shape == (20, 20)
    assert parsed["mean_plddt"] > 70.0


def test_stub_predictor_refused_on_gpu(tmp_path, monkeypatch):
    """Verify stub mode is strictly refused if a GPU is detected (Rule 4)."""
    monkeypatch.setenv("PREDICTOR", "stub")
    monkeypatch.setattr(config, "is_gpu_available", lambda: True)

    seq = "MQIFVKTLTGKTITLEVEPS"
    with pytest.raises(RuntimeError, match="refused on GPU systems"):
        predict_structure(sequence=seq, name="test_stub", out_dir=tmp_path)


def test_missing_colabfold_raises_clear_error(tmp_path, monkeypatch):
    """Verify that without stub mode and without colabfold_batch, a clear error is raised."""
    monkeypatch.delenv("PREDICTOR", raising=False)
    monkeypatch.setattr("shutil.which", lambda bin_name: None)

    seq = "MQIFVKTLTGKTITLEVEPS"
    with pytest.raises(RuntimeError, match="colabfold_batch.*requires Google Colab with a GPU"):
        predict_structure(sequence=seq, name="test_live", out_dir=tmp_path)
