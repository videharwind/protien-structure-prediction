# Stage 1 Report: Data Access and PDB Mapping

## What Was Built
1. **`protein_app/fetch.py`**:
   - `fetch_uniprot_sequence(uniprot_id)`: Fetches FASTA sequence from UniProt REST API (`https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta`), parses header and sequence, and caches locally to disk (`DATA_DIR/cache`).
   - `fetch_rcsb_pdb(pdb_id)`: Validates 4-character PDB code, downloads coordinate file from RCSB (`https://files.rcsb.org/download/{pdb_id}.pdb`), and caches to disk.
   - `fetch_alphafold_db(uniprot_id)`: Queries AlphaFold DB REST API (`https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}`), retrieves real URLs for model PDB and Predicted Aligned Error (PAE) JSON, downloads and caches both files.
   - Robust network wrapper `_request_with_retry` with exponential backoff, configurable timeouts, custom academic User-Agent, and clear error explanations.
2. **`protein_app/pdb_mapping.py`**:
   - `suggest_pdb_structures(uniprot_id, max_results)`: Calls PDBe `best_structures` API (`https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{uniprot_id}`), parses experimental resolution, sequence coverage, chain ID, and experimental method.
   - Sorts candidates by sequence coverage (descending) and resolution (ascending).
   - Gracefully handles missing mappings or network errors by returning an empty list, allowing seamless fallback to manual PDB code input.
3. **Beginner-Friendly Biological Explanations**:
   - Module docstrings and log output explain UniProt accession, FASTA format, PDB ID, resolution in Ångströms, sequence coverage, and Predicted Aligned Error (PAE).

## Real Test Results Summary
- Command: `.\.venv\Scripts\pytest.exe -v tests/test_stage_1.py`
- Result: **8 passed in 6.58s**
  - `test_parse_fasta_valid`: PASSED (accurate header and sequence extraction)
  - `test_parse_fasta_invalid`: PASSED (graceful error on malformed FASTA)
  - `test_fetch_uniprot_sequence_mocked`: PASSED (mocked network + disk caching verification)
  - `test_fetch_rcsb_pdb_mocked`: PASSED (ID validation and file caching)
  - `test_fetch_alphafold_db_mocked`: PASSED (API metadata, PDB, and PAE downloads)
  - `test_suggest_pdb_structures_mocked`: PASSED (coverage and resolution sorting verified)
  - `test_suggest_pdb_structures_degradation`: PASSED (connection errors return empty list safely)
  - `test_live_network_ubiquitin`: PASSED (live network integration test fetching real Ubiquitin P0CG48 FASTA, 1UBQ PDB, AlphaFold DB prediction, and PDBe mappings)

## What is NOT TESTED
- Live behavior during full EMBL-EBI / UniProt / RCSB global server outages (covered via mocked unit tests).
- Colab GPU-specific execution (not applicable to this stage).

## MANUAL ACTIONS FOR USER
None
