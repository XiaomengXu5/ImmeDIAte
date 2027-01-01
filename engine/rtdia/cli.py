# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Unified thin CLI entry point for ImmeDIAte (`immediate` / `python -m rtdia.cli`).

Subcommands (all existing `benchmarks/` and `webapp/` scripts remain untouched):
  - `immediate search`       : Fast library-based cohort search & SEB-Huber-BTF quantification
  - `immediate predict-lib`  : Predict a whole-proteome .parquet library from a UniProt FASTA on GPU
  - `immediate build-lib`    : Distill an instrument-specific empirical library from .raw + predicted library/FASTA
  - `immediate run-libfree`  : End-to-end automated pipeline (FASTA or predicted library -> distill -> cohort search)
  - `immediate web`          : Launch ImmeDIAte Web offline explorer & XIC studio
  - `immediate app`          : Launch ImmeDIAte lightweight native desktop app (pywebview)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import List, Optional, Sequence


_SUBCOMMANDS = {
    "search": "Fast cohort search & quantification using an empirical .parquet spectral library",
    "predict-lib": "Generate a GPU-predicted .parquet spectral library from a UniProt FASTA",
    "build-lib": "Distill an instrument-specific empirical library from .raw runs + predicted library/FASTA",
    "run-libfree": "Run the end-to-end pipeline (FASTA or predicted library -> distill -> search -> quant)",
    "web": "Launch ImmeDIAte Web offline Result Explorer & XIC Studio (browser / LAN)",
    "app": "Launch ImmeDIAte lightweight native desktop app (Windows Search+Viewer / macOS Viewer)",
}


def find_repo_root() -> Path:
    """Locate the ImmeDIAte repository root containing `benchmarks/` and `webapp/`."""
    # Editable install layout: <repo>/engine/rtdia/cli.py -> parents[2] == <repo>
    cand = Path(__file__).resolve().parents[2]
    if (cand / "benchmarks").is_dir():
        return cand
    cwd = Path.cwd()
    if (cwd / "benchmarks").is_dir():
        return cwd
    raise FileNotFoundError(
        "Could not locate ImmeDIAte `benchmarks/` directory. Install in editable mode "
        "(`pip install -e engine --no-deps`) from the repository root or run from the repo directory."
    )


def _check_speclib_size_hint(args: Sequence[str]) -> None:
    """Warn kindly if a user passes a million-precursor predicted library directly to `immediate search`."""
    speclib_path: Optional[Path] = None
    for i, tok in enumerate(args):
        if tok == "--speclib" and i + 1 < len(args):
            speclib_path = Path(args[i + 1])
            break
        if tok.startswith("--speclib="):
            speclib_path = Path(tok.split("=", 1)[1])
            break
    if speclib_path is None or not speclib_path.exists():
        return
    try:
        import pyarrow.parquet as pq

        n_rows = int(pq.read_metadata(speclib_path).num_rows)
        if n_rows > 800_000:
            print(
                f"[ImmeDIAte Hint] '{speclib_path.name}' contains {n_rows:,} rows (likely a whole-proteome "
                "predicted library). `immediate search` loads the full library into VRAM at once and is tuned "
                "for empirical libraries (~20k-500k precursors).\n"
                "  For whole-proteome predicted libraries, we recommend chunked distillation first:\n"
                f"    immediate build-lib --predicted-lib \"{speclib_path}\" --raw-dir <RAW_DIR> --out-dir <OUT_DIR>\n"
                f"  Or end-to-end chunked search + quant:\n"
                f"    immediate run-libfree --predicted-lib \"{speclib_path}\" --raw-dir <RAW_DIR> --out-dir <OUT_DIR>\n",
                file=sys.stderr,
            )
    except Exception:
        pass


def _run_script(script_rel_path: str, forward_args: Sequence[str]) -> int:
    repo_root = find_repo_root()
    script_path = repo_root / script_rel_path
    if not script_path.exists():
        raise FileNotFoundError(f"Expected script not found: {script_path}")
    cmd = [sys.executable, str(script_path), *forward_args]
    return int(subprocess.call(cmd))


def _print_help() -> None:
    lines = [
        "ImmeDIAte (v2.3) — GPU-Accelerated DIA Proteomics Engine",
        "",
        "Usage:",
        "  immediate <command> [options]",
        "",
        "Recommended Workflows:",
        "  1. Fast search with an empirical library:",
        "       immediate search --speclib <lib.parquet> --raw-dir <raw_dir> --out-dir <out_dir>",
        "  2. Predict a custom library from FASTA on GPU:",
        "       immediate predict-lib --fasta <proteome.fasta> --out <predicted_lib.parquet>",
        "  3. Distill an instrument-specific empirical library from .raw runs:",
        "       immediate build-lib --predicted-lib <predicted_lib.parquet> --raw-dir <raw_dir> --out-dir <out_dir>",
        "  4. Launch offline ImmeDIAte Web Studio:",
        "       immediate web --port 8080 --demo",
        "  5. Launch lightweight native Desktop App:",
        "       immediate app",
        "",
        "Commands:",
    ]
    for name, desc in _SUBCOMMANDS.items():
        lines.append(f"  {name:<14} {desc}")
    lines.extend(
        [
            "",
            "Run `immediate <command> --help` to see all options for a specific command.",
        ]
    )
    print("\n".join(lines))


def build_dispatch_plan(argv: Sequence[str]) -> tuple[str, List[str]]:
    """Parse top-level subcommand and construct forwarded CLI arguments (pure helper for testing)."""
    if not argv or argv[0] in ("-h", "--help"):
        return ("help", [])
    if argv[0] in ("-V", "--version"):
        return ("version", [])

    subcmd = argv[0]
    rest = list(argv[1:])
    if subcmd == "desktop":
        subcmd = "app"
    if subcmd not in _SUBCOMMANDS:
        raise ValueError(f"Unknown command '{subcmd}'. Available: {', '.join(_SUBCOMMANDS)}")

    if subcmd == "build-lib":
        # `build-lib` always stops after distilling `rtdia_empirical.parquet` (unless user just asked for --help)
        if not any(tok in ("-h", "--help") for tok in rest) and "--stop-after-distill" not in rest:
            rest = [*rest, "--stop-after-distill"]
    return (subcmd, rest)


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    try:
        subcmd, rest = build_dispatch_plan(raw_args)
    except ValueError as exc:
        print(f"Error: {exc}\n", file=sys.stderr)
        _print_help()
        return 2

    if subcmd == "help":
        _print_help()
        return 0
    if subcmd == "version":
        print("ImmeDIAte 2.3.1 (rtdia)")
        return 0
    if subcmd == "predict-lib":
        from rtdia.predict_lib import main as predict_lib_main

        return int(predict_lib_main(rest))
    if subcmd == "search":
        _check_speclib_size_hint(rest)
        return _run_script("benchmarks/run_cohort_stage1.py", rest)
    if subcmd in ("build-lib", "run-libfree"):
        return _run_script("benchmarks/run_libfree_pipeline.py", rest)
    if subcmd == "web":
        return _run_script("webapp/start_immediate_web.py", rest)
    if subcmd == "app":
        return _run_script("webapp/start_immediate_desktop.py", rest)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
