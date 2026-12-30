# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""Safe server-side directory & proteomics artifact browser for ImmeDIAte Web."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import AppConfig


def inspect_directory_artifacts(directory: Path) -> Dict[str, Any]:
    """Quickly summarize RT-GPU-DIA / ImmeDIAte output artifacts inside a directory."""
    pg_files = sorted(directory.glob("*.pg_matrix.tsv"))
    pr_files = sorted(directory.glob("*.pr_matrix.tsv"))
    qc_files = sorted(directory.glob("*.qc_summary.tsv"))
    staver_files = sorted(directory.glob("*.staver_postprocessed.tsv"))

    gq_dir = directory / "gpuquant"
    gpuquant_files = sorted(gq_dir.glob("*.gpuquant")) if gq_dir.is_dir() else sorted(directory.glob("*.gpuquant"))

    csr_dir = directory / "csrbin"
    csrbin_files = sorted(csr_dir.glob("*.csrbin")) if csr_dir.is_dir() else sorted(directory.glob("*.csrbin"))

    lib_index = directory / "library_index.parquet"
    speclibs = [
        p
        for p in sorted(directory.glob("*.parquet"))
        if p.name != "library_index.parquet"
    ]

    raw_files = sorted(directory.glob("*.raw")) + sorted(directory.glob("*.RAW"))
    fasta_files = sorted(directory.glob("*.fasta")) + sorted(directory.glob("*.fa"))

    is_cohort = bool(pg_files or gpuquant_files or pr_files)
    return {
        "is_cohort_dir": is_cohort,
        "has_pg_matrix": bool(pg_files),
        "has_pr_matrix": bool(pr_files),
        "has_qc_summary": bool(qc_files),
        "has_staver": bool(staver_files),
        "has_library_index": lib_index.is_file(),
        "n_gpuquant": len(gpuquant_files),
        "n_csrbin": len(csrbin_files),
        "n_speclib": len(speclibs),
        "n_raw": len(raw_files),
        "n_fasta": len(fasta_files),
        "pg_matrix_names": [p.name for p in pg_files],
    }


def browse_directory(config: AppConfig, raw_path: Optional[str] = None) -> Dict[str, Any]:
    """List subdirectories and key proteomics files inside `raw_path`."""
    roots = config.default_browse_roots()
    if not raw_path:
        if roots:
            target = Path(roots[0]["path"])
        else:
            target = Path.home()
    else:
        target = Path(raw_path).expanduser()

    try:
        resolved = target.resolve()
    except OSError as exc:
        raise ValueError(f"Invalid path: {raw_path}") from exc

    if not config.is_path_allowed(resolved):
        raise PermissionError(f"Access outside allowed roots is disabled: {resolved}")
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"Directory not found: {resolved}")

    parent_path: Optional[str] = None
    if resolved.parent != resolved and config.is_path_allowed(resolved.parent):
        parent_path = str(resolved.parent)

    dirs: List[Dict[str, Any]] = []
    files: List[Dict[str, Any]] = []
    interesting_exts = {".tsv", ".parquet", ".gpuquant", ".csrbin", ".raw", ".fasta", ".fa"}

    try:
        entries = sorted(resolved.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError as exc:
        raise PermissionError(f"Cannot read directory: {resolved}") from exc

    for entry in entries:
        if entry.name.startswith(".") and entry.name != ".demo_cohort":
            continue
        try:
            if entry.is_dir():
                art = inspect_directory_artifacts(entry)
                dirs.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "is_cohort_dir": art["is_cohort_dir"],
                        "n_gpuquant": art["n_gpuquant"],
                        "n_csrbin": art["n_csrbin"],
                        "n_raw": art["n_raw"],
                        "has_pg_matrix": art["has_pg_matrix"],
                    }
                )
            elif entry.is_file() and entry.suffix.lower() in interesting_exts:
                st = entry.stat()
                files.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "ext": entry.suffix.lower(),
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                    }
                )
        except OSError:
            continue

    current_summary = inspect_directory_artifacts(resolved)
    return {
        "current_path": str(resolved),
        "parent_path": parent_path,
        "roots": roots,
        "current_artifacts": current_summary,
        "directories": dirs[:200],
        "files": files[:200],
    }
