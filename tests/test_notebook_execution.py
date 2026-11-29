"""Tests for notebook execution and module contract verification.

Ensures that every function and module referenced by code cells in
`notebook/AlphaFold_Project.ipynb` exists and returns the exact data structure
expected by the notebook, preventing runtime AttributeError or missing-key regressions.
"""

from __future__ import annotations

import sys
from pathlib import Path
import nbformat
import pytest

from protein_app import (
    app,
    benchmark,
    config,
    evaluate,
    fetch,
    parse,
    predict,
    viz,
)


def test_fetch_alphafold_db_dict_contract():
    """Verify fetch_alphafold_db returns a dictionary with 'pdb_path' pointing to a valid Path."""
    res = fetch.fetch_alphafold_db("P0CG48")
    assert isinstance(res, dict), f"Expected dict, got {type(res)}"
    assert "pdb_path" in res, "Missing 'pdb_path' key in fetch_alphafold_db result"
    assert "uniprot_id" in res
    assert "global_metric" in res

    pdb_p = Path(res["pdb_path"])
    assert pdb_p.exists(), f"Returned pdb_path does not exist: {pdb_p}"


def test_build_app_contract():
    """Verify app.build_app returns a valid Gradio Blocks instance."""
    import gradio as gr
    demo = app.build_app()
    assert isinstance(demo, gr.Blocks)


def test_notebook_cells_execution_mocked(monkeypatch):
    """Execute every code cell of AlphaFold_Project.ipynb against local cached data."""
    nb_path = Path("notebook") / "AlphaFold_Project.ipynb"
    assert nb_path.exists(), "Notebook not found"

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    # Isolated namespace for notebook execution
    ns: dict = {
        "__name__": "__main__",
        "__file__": str(nb_path.resolve()),
    }

    # Mock jax in case CUDA is not present locally
    class MockDevice:
        platform = "gpu"

    class MockJAX:
        __version__ = "0.4.30"
        @staticmethod
        def devices():
            return [MockDevice()]

    monkeypatch.setitem(sys.modules, "jax", MockJAX())

    # Mock colabfold module for local testing (rule 2: never installed locally)
    class MockColabfold:
        __file__ = "/usr/local/lib/python3.10/dist-packages/colabfold/__init__.py"

    monkeypatch.setitem(sys.modules, "colabfold", MockColabfold())

    # Mock colabfold_batch executable for local smoke test cell execution
    import shutil
    import subprocess
    real_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd: "/usr/local/bin/colabfold_batch" if cmd == "colabfold_batch" else real_which(cmd),
    )
    real_sub_run = subprocess.run
    def mock_sub_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "colabfold_batch" in str(cmd[0]):
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="colabfold_batch 1.5.5\n", stderr="")
        return real_sub_run(cmd, *args, **kwargs)
    monkeypatch.setattr(subprocess, "run", mock_sub_run)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 7

    for idx, cell in enumerate(code_cells, start=1):
        lines = cell.source.splitlines()
        clean_lines = []
        in_launch = False
        for line in lines:
            stripped = line.strip()
            # Strip IPython/Colab shell magics (!pip, !nvidia-smi, etc.) while preserving indentation
            if stripped.startswith("!") or stripped.startswith("%"):
                indent = len(line) - len(line.lstrip())
                clean_lines.append(" " * indent + "pass  # " + stripped)
            elif "demo.launch(" in line:
                in_launch = True
                indent = len(line) - len(line.lstrip())
                clean_lines.append(" " * indent + "pass  # demo.launch() mocked during test")
            elif in_launch:
                indent = len(line) - len(line.lstrip())
                clean_lines.append(" " * indent + "# " + stripped)
                if ")" in stripped:
                    in_launch = False
            else:
                clean_lines.append(line)

        cell_code = "\n".join(clean_lines)

        try:
            exec(cell_code, ns)
        except Exception as err:
            pytest.fail(f"Execution failed in notebook code cell {idx}:\nError: {err}\nCode was:\n{cell_code}")
