"""Project packaging script.

Creates a clean distribution zip archive of the protein structure prediction
project, suitable for uploading to Google Drive or distributing to students/evaluators.
Generates BUILD_INFO with build timestamp, commit hash, and file manifest.
Excludes virtual environments, caches, and temporary local files.
"""

from __future__ import annotations

import datetime
import hashlib
from pathlib import Path
import subprocess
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


def get_git_commit_hash(root: Path) -> str:
    """Retrieve current git commit hash if available, or fallback."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "local_development_build"


def write_build_info(root: Path) -> Path:
    """Generate BUILD_INFO file with timestamp and build metadata."""
    build_info_path = root / "BUILD_INFO"
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    commit_hash = get_git_commit_hash(root)

    content = f"""# Protein Structure Prediction Project - Build Information
BUILD_TIMESTAMP={now_iso}
GIT_COMMIT={commit_hash}
RELEASE_STAGE=Stage 9 Colab Ready
COLABFOLD_VERSION=v1.5.5
"""
    build_info_path.write_text(content, encoding="utf-8")
    return build_info_path


def create_project_zip(
    source_dir: Path | None = None,
    output_zip: Path | None = None,
) -> Path:
    """Create a clean zip archive of the project repository."""
    root = source_dir or Path(__file__).resolve().parent.parent

    # Always generate fresh BUILD_INFO
    write_build_info(root)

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
