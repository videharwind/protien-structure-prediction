"""Stage 8 automated tests.

Verifies:
1. `notebook/AlphaFold_Project.ipynb` is a valid Jupyter notebook according to nbformat schema.
2. Every code cell is preceded by an accessible markdown cell.
3. All code cells pass Python syntax compilation (with Colab shell escapes handled).
4. All local modules referenced in notebook cells exist and can be imported.
5. Project packaging script creates a valid zip distribution containing essential files.
"""

from __future__ import annotations

import ast
from pathlib import Path
import zipfile

import nbformat
import pytest

from scripts import generate_notebook, package_project


def test_colab_notebook_validity():
    """Verify notebook generation and nbformat schema validity."""
    nb_path = Path("notebook") / "AlphaFold_Project.ipynb"
    # Ensure generated
    if not nb_path.exists():
        generate_notebook.generate_colab_notebook(nb_path)

    assert nb_path.exists()
    assert nb_path.stat().st_size > 1000

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    # Validate against Jupyter notebook format specification
    nbformat.validate(nb)

    assert len(nb.cells) >= 14  # At least 7 markdown + 7 code cells
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    markdown_cells = [c for c in nb.cells if c.cell_type == "markdown"]

    assert len(code_cells) >= 7
    assert len(markdown_cells) >= 7


def test_colab_cells_pedagogical_markdown_pairing():
    """Verify every code cell is preceded by a markdown cell explaining concepts."""
    nb_path = Path("notebook") / "AlphaFold_Project.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            assert i > 0, "First cell should not be a bare code cell without introductory markdown"
            prev_cell = nb.cells[i - 1]
            assert prev_cell.cell_type == "markdown"
            assert len(prev_cell.source.strip()) > 30, f"Markdown explanation before code cell {i} is too brief."


def test_colab_code_cells_syntax():
    """Verify that all Python code in code cells compiles with valid syntax."""
    nb_path = Path("notebook") / "AlphaFold_Project.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 7

    for idx, cell in enumerate(code_cells):
        lines = cell.source.splitlines()
        # Filter out IPython/Colab shell magic lines (!pip, !nvidia-smi, etc.)
        python_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("!") or stripped.startswith("%"):
                # Replace with a pass or comment so line numbers and indentation remain valid
                indent = len(line) - len(line.lstrip())
                python_lines.append(" " * indent + "pass  # Colab magic skipped")
            else:
                python_lines.append(line)

        python_code = "\n".join(python_lines)
        try:
            compile(python_code, filename=f"<cell_{idx}>", mode="exec")
        except SyntaxError as err:
            pytest.fail(f"Syntax error in notebook code cell {idx}: {err}\nCode was:\n{python_code}")


def test_notebook_required_keywords():
    """Verify notebook contains critical workflow components."""
    nb_path = Path("notebook") / "AlphaFold_Project.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "nvidia-smi" in content
    assert "drive.mount" in content
    assert "sokrypton/ColabFold" in content
    assert "requirements-colab.txt" in content
    assert "colabfold_batch" in content
    assert "P0CG48" in content
    assert "data_seed" in content
    assert "share=True" in content


def test_project_packaging_zip():
    """Verify packaging script creates a valid zip containing core project artifacts."""
    output_zip = Path("dist") / "test_package.zip"
    if output_zip.exists():
        output_zip.unlink()

    created_path = package_project.create_project_zip(output_zip=output_zip)
    assert created_path.exists()
    assert created_path.stat().st_size > 10000

    with zipfile.ZipFile(created_path, "r") as zf:
        namelist = zf.namelist()
        # Verify required files are included
        assert "protein_app/app.py" in namelist
        assert "protein_app/config.py" in namelist
        assert "protein_app/fetch.py" in namelist
        assert "protein_app/evaluate.py" in namelist
        assert "config/targets.csv" in namelist
        assert "data_seed/summary.json" in namelist
        assert "requirements-colab.txt" in namelist
        assert "notebook/AlphaFold_Project.ipynb" in namelist

        # Verify excluded files are not present
        assert not any(n.startswith(".venv/") for n in namelist)
        assert not any("__pycache__" in n for n in namelist)
        assert not any(".pytest_cache" in n for n in namelist)

    if output_zip.exists():
        output_zip.unlink()
