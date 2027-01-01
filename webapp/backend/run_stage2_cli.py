#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Standalone Stage-2 Zero-Reread Re-Quantification CLI wrapper for ImmeDIAte Web.

Runs `rtdia.stage2_cohort.run_stage2_cohort` in an isolated subprocess over existing
`gpuquant/*.gpuquant` + `library_index.parquet` without re-reading `.raw` files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "engine"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main() -> int:
    parser = argparse.ArgumentParser(description="ImmeDIAte Stage-2 Zero-Reread Re-Quantification CLI")
    parser.add_argument("--cohort-dir", required=True, help="Existing cohort directory with gpuquant/*.gpuquant")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: same as --cohort-dir)")
    parser.add_argument("--out-prefix", default="rtdia_requant", help="Output prefix for matrices")
    parser.add_argument(
        "--quant-backend",
        default="huber_irls",
        choices=["huber_irls", "maxlfq", "directlfq"],
    )
    parser.add_argument(
        "--mbr-mode",
        default="joint_pass2",
        choices=["joint_pass2", "legacy_marginal"],
    )
    parser.add_argument("--joint-max-pep", type=float, default=0.12)
    parser.add_argument("--soft-coel-prior", dest="soft_coel_prior", action="store_true", default=True)
    parser.add_argument("--no-soft-coel-prior", dest="soft_coel_prior", action="store_false")
    parser.add_argument("--postprocess", default="none", choices=["none", "staver"])
    parser.add_argument(
        "--log-file",
        default=None,
        help="Mirror live console output to this UTF-8 log file (default: <out_dir>/<out_prefix>.stage2.log; pass 'none' to disable)",
    )
    args = parser.parse_args()

    cohort_dir = Path(args.cohort_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else cohort_dir
    from rtdia.logging_utils import resolve_log_path, tee_console_and_log

    log_path = resolve_log_path(args.log_file, out_dir / f"{args.out_prefix}.stage2.log")
    with tee_console_and_log(log_path):
        return _run_stage2_main(args, cohort_dir, out_dir)


def _run_stage2_main(args: argparse.Namespace, cohort_dir: Path, out_dir: Path) -> int:
    gq_dir = cohort_dir / "gpuquant"
    gq_files = sorted(gq_dir.glob("*.gpuquant")) if gq_dir.is_dir() else sorted(cohort_dir.glob("*.gpuquant"))
    if not gq_files:
        raise FileNotFoundError(f"No .gpuquant files found under {cohort_dir}")

    lib_idx = cohort_dir / "library_index.parquet"
    if not lib_idx.is_file():
        raise FileNotFoundError(f"library_index.parquet not found in {cohort_dir}")

    print(
        f"[Stage 2] Running Zero-Reread Re-Quant ({args.quant_backend}, mbr={args.mbr_mode}, "
        f"postprocess={args.postprocess}) across {len(gq_files)} .gpuquant files...",
        flush=True,
    )

    from rtdia.stage2_cohort import run_stage2_cohort

    res = run_stage2_cohort(
        gpuquant_paths=gq_files,
        library_index_parquet=lib_idx,
        out_dir=out_dir,
        out_prefix=args.out_prefix,
        write_pr_matrix=True,
        quant_backend=args.quant_backend,
        mbr_mode=args.mbr_mode,
        joint_max_pep=args.joint_max_pep,
        soft_coel_prior=args.soft_coel_prior,
        postprocess=args.postprocess,
    )

    print(
        f"[Stage 2 Complete in {res.timings_sec.get('total_s', 0.0):.2f} s!] "
        f"Global 1% Precursors = {res.n_global_precursors_1pct:,}, "
        f"Primary (>=2-pep) PGs = {res.n_primary_proteins_2plus_pep:,} (All nominal 1% PGs = {res.n_global_proteins_1pct:,}), "
        f"Completeness = {100.0 * res.completeness_before_mbr:.1f}% -> {100.0 * res.completeness_after_mbr:.1f}%, "
        f"Primary PG Matrix = {res.primary_pg_matrix_path}, Full PG Matrix = {res.pg_matrix_path}",
        flush=True,
    )
    if res.postprocess_pg_matrix_path:
        print(
            f"[Postprocess ({res.postprocess_backend})] Isolated companion matrix = {res.postprocess_pg_matrix_path}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
