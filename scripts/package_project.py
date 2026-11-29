"""Project packaging script.

Creates a clean distribution zip archive of the protein structure prediction
project, suitable for uploading to Google Drive or distributing to students/evaluators.
Excludes virtual environments, caches, and temporary local files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile


EXCLUDE_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    ".vscode",
    "dist",
}

EXCLUDE_EXTS = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".DS_Store",
}


def create_project_zip(
    source_dir: Path | None = None,
    output_zip: Path | None = None,
) -> Path:
    """Create a clean zip archive of the project repository."""
    root = source_dir or Path(__file__).resolve().parent.parent
    if output_zip is None:
        dist_dir = root / "dist"
        dist_dir.mkdir(parents=True, exist_ok=True)
        output_zip = dist_dir / "protein_structure_prediction.zip"
    else:
        output_zip.parent.mkdir(parents=True, exist_ok=True)

    file_count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in root.rglob("*"):
            if not p.is_file():
                continue

            # Check directory exclusions
            rel_parts = p.relative_to(root).parts
            if any(part in EXCLUDE_DIRS for part in rel_parts):
                continue

            # Don't include raw local data cache if data_seed exists
            if rel_parts[0] == "data" and rel_parts[0] != "data_seed":
                continue

            if p.suffix in EXCLUDE_EXTS:
                continue

            # Don't include the destination zip itself
            if p.resolve() == output_zip.resolve():
                continue

            arcname = str(p.relative_to(root)).replace("\\", "/")
            zf.write(p, arcname)
            file_count += 1

    sha256 = hashlib.sha256(output_zip.read_bytes()).hexdigest()
    size_mb = output_zip.stat().st_size / (1024 * 1024)
    print(f"Packaged {file_count} files into {output_zip} ({size_mb:.2f} MB, SHA256: {sha256[:12]}...)")
    return output_zip


if __name__ == "__main__":
    create_project_zip()
