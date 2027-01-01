#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

r"""
HYE (`PXD046444`) Scientific Ablation Suite (Priorities #3 & #4):

  Part A — Zero-Reread BTF Component Ablation (~15 s on existing 6 `.gpuquant` files):
    Freezes identical Stage-1 + Joint-Pass-2 MBR detections and compares:
      1. BTF_Full       (SEB-Huber-BTF: MS1 + Cauchy + EB + SoftCoel — frozen v2.2 default)
      2. BTF_NoMS1      (use_ms1=False)
      3. BTF_NoCauchy   (use_cauchy_polish=False -> pure Huber IRLS)
      4. BTF_NoEB       (use_eb_weights=False -> homoscedastic transition weights)
      5. BTF_NoSoftCoel (soft_coel_prior=False -> binary r>=0.70 mask)
      6. MaxLFQ         (transition-level MaxLFQ)
      7. DirectLFQ      (Apache-2.0 DirectLFQ)
    Plus optional `--diann-pg` for side-by-side Full-Matrix & Shared-Only comparison.

  Part B — Independent K0 vs K1 vs K1-NoMS1 Physical-Layer Ablation on HYE:
    Uses the exact same 6 `.raw` files and exact same spectral library (`--speclib`) to compare:
      1. K0_legacy   (old 3-scan MS1 + unweighted 3-scan MS2)
      2. K1_full     (dt-trapezoid MS2 + 7-scan Orbitrap MS1)
      3. K1_no_ms1   (same K1 .gpuquant files with use_ms1=False in BTF)
    Reports FULL_MATRIX, STRICTLY SHARED_ONLY, and Q1..Q5 low-abundance accuracy.

Usage:
  # Part A only (~15 s on existing HYE cohort):
  python benchmarks/bench_hye_ablation.py \
    --fasta ./hye_demo/HYE_reviewed.fasta \
    --cohort-dir ./hye_demo/out_search \
    --out-dir ./hye_demo/ablation

  # Part B (K0 vs K1 vs K1-NoMS1 on identical library):
  python benchmarks/bench_hye_ablation.py \
    --fasta ./hye_demo/HYE_reviewed.fasta \
    --run-k0-k1 --skip-part-a \
    --raw-dir ./hye_demo/raw \
    --speclib ./hye_demo/rtdia_empirical.parquet \
    --k1-cohort-dir ./hye_demo/out_search \
    --out-dir ./hye_demo/ablation_k0_k1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine"))
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.audit_hye_quant import (  # noqa: E402
    _flatten_summary_row,
    evaluate_hye_pg_matrix,
    load_pg_matrix_for_hye,
    load_species_accession_map,
)
from rtdia.stage2_cohort import (  # noqa: E402
    Stage2PreparedTensors,
    prepare_stage2_cohort_tensors,
    quantify_prepared_cohort,
)


def _export_pg_tsv(prep: Stage2PreparedTensors, pg_mat: np.ndarray, out_tsv: Path) -> Path:
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    cols: Dict[str, object] = {
        "Protein.Group": prep.pg_names,
        "Genes": [prep.pg_to_gene.get(pg, "") for pg in prep.pg_names],
    }
    for j, rname in enumerate(prep.run_names):
        cols[rname] = pg_mat[:, j]
    pl.DataFrame(cols).write_csv(out_tsv, separator="\t", null_value="NaN")
    return out_tsv


def _print_compact_hye_table(
    title: str,
    rows: List[Tuple[str, Dict[str, object], Optional[float]]],
) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Method':<18} | {'N_Q':>6} | {'Miss%':>5} | {'CV%':>5} | {'Slope':>6} | "
        f"{'H_MAE':>5} | {'Y_Bias':>6} | {'Y_MAE':>5} | {'Y_IQR':>5} | "
        f"{'E_Bias':>6} | {'E_MAE':>5} | {'E_IQR':>5} | {'Q1Slp':>5} | {'Q1CV%':>5} | "
        f"{'Q5Slp':>5} | {'AUROC':>6} | {'t@1FDP':>6} | {'f@1FPR':>6} | {'Time':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for lbl, r, sec in rows:
        ps = r["per_species"]
        qs = r["quintiles"]
        q1 = qs[0] if len(qs) >= 1 else {}
        q5 = qs[4] if len(qs) >= 5 else {}
        t_str = f"{sec:4.1f}s" if sec is not None else "  ref"
        print(
            f"{lbl:<18} | {r['n_quant_single_species']:6,d} | {r['missing_pct']:4.2f}% | "
            f"{r['median_cv_pct_all']:4.2f}% | {r['anchored_slope']:6.4f} | "
            f"{ps['HUMAN']['mae_centered']:5.3f} | {ps['YEAST']['bias_centered']:+6.3f} | "
            f"{ps['YEAST']['mae_centered']:5.3f} | {ps['YEAST']['iqr']:5.3f} | "
            f"{ps['ECOLI']['bias_centered']:+6.3f} | {ps['ECOLI']['mae_centered']:5.3f} | "
            f"{ps['ECOLI']['iqr']:5.3f} | {q1.get('anchored_slope', float('nan')):5.3f} | "
            f"{q1.get('median_cv_pct', float('nan')):4.1f}% | {q5.get('anchored_slope', float('nan')):5.3f} | "
            f"{r['de_abs_fc']['auroc']:6.4f} | {100*r['de_welch_t']['tpr_fdp1pct']:5.1f}% | "
            f"{100*r['de_abs_fc']['tpr_fpr1pct']:5.1f}% | {t_str}"
        )


def _print_quintile_compare(title: str, rows: List[Tuple[str, Dict[str, object], Optional[float]]]) -> None:
    print(f"\n--- {title}: Q1(Low) -> Q5(High) Slope / CV% / E.coli-Bias / Yeast-Bias ---")
    hdr = f"{'Method':<18} | {'Q1 (Slp/CV/E_b/Y_b)':<24} | {'Q2 (Slp/CV/E_b/Y_b)':<24} | {'Q3 (Slp/CV/E_b/Y_b)':<24} | {'Q5 (Slp/CV/E_b/Y_b)':<24}"
    print(hdr)
    print("-" * len(hdr))
    for lbl, r, _ in rows:
        qs = r["quintiles"]
        cells = []
        for qi in (0, 1, 2, 4):
            if qi < len(qs):
                q = qs[qi]
                cells.append(
                    f"{q['anchored_slope']:.3f}/{q['median_cv_pct']:4.1f}%/{q['ecoli_bias']:+.2f}/{q['yeast_bias']:+.2f}"
                )
            else:
                cells.append("n/a")
        print(f"{lbl:<18} | {cells[0]:<24} | {cells[1]:<24} | {cells[2]:<24} | {cells[3]:<24}")


def _evaluate_and_report_group(
    group_title: str,
    methods: List[Tuple[str, Path, Optional[float]]],
    acc_to_sp: Dict[str, str],
    cond_a_regex: str,
    cond_b_regex: str,
    tsv_out: Optional[Path] = None,
) -> None:
    full_rows: List[Tuple[str, Dict[str, object], Optional[float]]] = []
    pg_sets: List[Set[str]] = []
    summary_dicts: List[Dict[str, object]] = []

    for lbl, pth, sec in methods:
        res_f = evaluate_hye_pg_matrix(pth, acc_to_sp, cond_a_regex=cond_a_regex, cond_b_regex=cond_b_regex)
        full_rows.append((lbl, res_f, sec))
        row_d = _flatten_summary_row(lbl, "FULL_MATRIX", res_f)
        row_d["solve_s"] = round(sec, 3) if sec is not None else float("nan")
        summary_dicts.append(row_d)
        pg_names, _, _, _, _ = load_pg_matrix_for_hye(pth, cond_a_regex, cond_b_regex)
        pg_sets.append(set(pg_names))

    _print_compact_hye_table(f"{group_title} [FULL_MATRIX]", full_rows)
    _print_quintile_compare(f"{group_title} [FULL_MATRIX]", full_rows)

    if len(methods) >= 2:
        shared_pgs = set.intersection(*pg_sets)
        sh_rows: List[Tuple[str, Dict[str, object], Optional[float]]] = []
        for lbl, pth, sec in methods:
            res_s = evaluate_hye_pg_matrix(
                pth,
                acc_to_sp,
                cond_a_regex=cond_a_regex,
                cond_b_regex=cond_b_regex,
                restrict_pg_set=shared_pgs,
            )
            sh_rows.append((lbl, res_s, sec))
            row_d = _flatten_summary_row(lbl, "SHARED_ONLY", res_s)
            row_d["solve_s"] = round(sec, 3) if sec is not None else float("nan")
            summary_dicts.append(row_d)

        _print_compact_hye_table(
            f"{group_title} [STRICTLY SHARED_ONLY, n={len(shared_pgs):,} PGs]",
            sh_rows,
        )
        _print_quintile_compare(
            f"{group_title} [SHARED_ONLY]",
            sh_rows,
        )

    if tsv_out is not None:
        tsv_out.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(summary_dicts).write_csv(tsv_out, separator="\t")
        print(f"\n[Saved] Ablation summary -> {tsv_out}")


def run_part_a_btf_ablation(
    cohort_dir: Path,
    out_dir: Path,
    acc_to_sp: Dict[str, str],
    cond_a_regex: str,
    cond_b_regex: str,
    diann_pg: Optional[Path] = None,
) -> None:
    gq_dir = cohort_dir / "gpuquant"
    gq_files = sorted(gq_dir.glob("*.gpuquant"))
    lib_idx = cohort_dir / "library_index.parquet"
    if not gq_files or not lib_idx.exists():
        raise FileNotFoundError(f"Expected gpuquant/*.gpuquant and library_index.parquet under {cohort_dir}")

    print(f"\n[Part A] Preparing frozen Stage-2 Joint Pass-2 tensors across {len(gq_files)} .gpuquant files...")
    t0 = time.perf_counter()
    prep = prepare_stage2_cohort_tensors(
        gpuquant_paths=gq_files,
        library_index_parquet=lib_idx,
        global_fdr=0.01,
        mbr_fdr=0.01,
        mbr_mode="joint_pass2",
        joint_max_pep=0.12,
    )
    print(
        f"[Part A] Prepared {len(prep.pg_names):,} PGs x {len(prep.run_names)} runs in {time.perf_counter() - t0:.2f} s"
    )

    # Two-Layer Fair Solver Comparison (v2.3.1):
    #   - Layer 1 (Strict Identical Effective Input: hard ms2_trans_use + clean MS1,
    #              soft_coel_prior=False, use_precursor_bridge=False, ALL transitions)
    #   - Layer 2 (ImmeDIAte Full Pipeline Modules: soft_coel_prior=True, use_precursor_bridge=True)
    configs: List[Tuple[str, Dict[str, object]]] = [
        (
            "L1_SimpleAdditive_L2",
            dict(
                quant_backend="huber_irls",
                max_transitions=0,
                use_ms1=True,
                soft_coel_prior=False,
                use_precursor_bridge=False,
                use_huber_loss=False,
                use_cauchy_polish=False,
                use_eb_weights=False,
            ),
        ),
        (
            "L1_Huber_NoEB",
            dict(
                quant_backend="huber_irls",
                max_transitions=0,
                use_ms1=True,
                soft_coel_prior=False,
                use_precursor_bridge=False,
                use_huber_loss=True,
                use_cauchy_polish=False,
                use_eb_weights=False,
            ),
        ),
        (
            "L1_BTF_GeomEB_NoCauchy",
            dict(
                quant_backend="huber_irls",
                max_transitions=0,
                use_ms1=True,
                soft_coel_prior=False,
                use_precursor_bridge=False,
                use_huber_loss=True,
                use_cauchy_polish=False,
                use_eb_weights=True,
                eb_shrinkage_mode="geometric",
            ),
        ),
        (
            "L1_BTF_ArithEB_NoCauchy",
            dict(
                quant_backend="huber_irls",
                max_transitions=0,
                use_ms1=True,
                soft_coel_prior=False,
                use_precursor_bridge=False,
                use_huber_loss=True,
                use_cauchy_polish=False,
                use_eb_weights=True,
                eb_shrinkage_mode="arithmetic",
            ),
        ),
        (
            "L1_BTF_GeomEB_Cauchy",
            dict(
                quant_backend="huber_irls",
                max_transitions=0,
                use_ms1=True,
                soft_coel_prior=False,
                use_precursor_bridge=False,
                use_huber_loss=True,
                use_cauchy_polish=True,
                use_eb_weights=True,
                eb_shrinkage_mode="geometric",
            ),
        ),
        ("L1_MaxLFQ_AllTrans", dict(quant_backend="maxlfq", max_transitions=0)),
        ("L1_MaxLFQ_Top32", dict(quant_backend="maxlfq", max_transitions=32)),
        ("L1_DirectLFQ_Official", dict(quant_backend="directlfq", allow_directlfq_fallback=False)),
        (
            "L2_BTF_ArithEB_Full_v23",
            dict(
                quant_backend="huber_irls",
                max_transitions=0,
                use_ms1=True,
                soft_coel_prior=True,
                use_precursor_bridge=True,
                use_huber_loss=True,
                use_cauchy_polish=False,
                use_eb_weights=True,
                eb_shrinkage_mode="arithmetic",
            ),
        ),
        (
            "L2_BTF_GeomEB_Cauchy_v22",
            dict(
                quant_backend="huber_irls",
                max_transitions=0,
                use_ms1=True,
                soft_coel_prior=True,
                use_precursor_bridge=True,
                use_huber_loss=True,
                use_cauchy_polish=True,
                use_eb_weights=True,
                eb_shrinkage_mode="geometric",
            ),
        ),
    ]

    methods: List[Tuple[str, Path, Optional[float]]] = []
    part_a_dir = out_dir / "partA_btf"
    for name, kwargs in configs:
        pg_mat, solve_s, detail = quantify_prepared_cohort(prep, **kwargs)  # type: ignore[arg-type]
        tsv_p = _export_pg_tsv(prep, pg_mat, part_a_dir / f"{name}.pg_matrix.tsv")
        print(f"  [Solved] {name:<15} in {solve_s:5.2f} s ({detail})")
        methods.append((name, tsv_p, solve_s))

    if diann_pg is not None and diann_pg.exists():
        methods.append(("DIA-NN-2.2", diann_pg, None))

    _evaluate_and_report_group(
        "PART A: HYE BTF COMPONENT ABLATION",
        methods,
        acc_to_sp,
        cond_a_regex,
        cond_b_regex,
        tsv_out=part_a_dir / "hye_partA_btf_ablation.tsv",
    )


def _run_stage1_cohort_cli(
    raw_dir: Path,
    speclib: Path,
    out_dir: Path,
    out_prefix: str,
    phys_quant_mode: str,
    decoy_mode: str,
    rt_half_win: float,
    threads: int,
) -> Path:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "benchmarks" / "run_cohort_stage1.py"),
        "--raw-dir",
        str(raw_dir),
        "--speclib",
        str(speclib),
        "--out-dir",
        str(out_dir),
        "--out-prefix",
        out_prefix,
        "--phys-quant-mode",
        phys_quant_mode,
        "--decoy-mode",
        decoy_mode,
        "--rt-half-win",
        str(rt_half_win),
        "--threads",
        str(threads),
        "--skip-existing",
    ]
    print(f"\n[Part B] Running {out_prefix} ({phys_quant_mode})...")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"run_cohort_stage1.py failed for {out_prefix} (exit={proc.returncode})")
    pg_path = out_dir / f"{out_prefix}.pg_matrix.tsv"
    if not pg_path.exists():
        raise FileNotFoundError(f"Expected PG matrix not found: {pg_path}")
    return pg_path


def run_part_b_k0_k1_ablation(
    raw_dir: Path,
    speclib: Path,
    out_dir: Path,
    acc_to_sp: Dict[str, str],
    cond_a_regex: str,
    cond_b_regex: str,
    decoy_mode: str = "mutated",
    rt_half_win: float = 45.0,
    threads: int = 16,
    k1_cohort_dir: Optional[Path] = None,
    diann_pg: Optional[Path] = None,
    full_2x2: bool = False,
) -> None:
    part_b_dir = out_dir / "partB_k0_k1"
    k0_dir = part_b_dir / "k0_legacy"
    k1_dir = k1_cohort_dir if k1_cohort_dir is not None else (part_b_dir / "k1_full")

    t0 = time.perf_counter()
    k0_pg = _run_stage1_cohort_cli(
        raw_dir=raw_dir,
        speclib=speclib,
        out_dir=k0_dir,
        out_prefix="hye_k0_legacy",
        phys_quant_mode="legacy",
        decoy_mode=decoy_mode,
        rt_half_win=rt_half_win,
        threads=threads,
    )
    t_k0 = time.perf_counter() - t0

    if k1_cohort_dir is not None and (k1_dir / "gpuquant").exists() and (k1_dir / "library_index.parquet").exists():
        print(f"\n[Part B] Reusing existing K1 .gpuquant cohort from {k1_dir}")
        t_k1 = None
    else:
        t1 = time.perf_counter()
        _run_stage1_cohort_cli(
            raw_dir=raw_dir,
            speclib=speclib,
            out_dir=k1_dir,
            out_prefix="hye_k1_full",
            phys_quant_mode="trapz_hw1_ms1_7scan",
            decoy_mode=decoy_mode,
            rt_half_win=rt_half_win,
            threads=threads,
        )
        t_k1 = time.perf_counter() - t1

    # Re-solve K1_full and K1_no_ms1 directly from the exact same K1 .gpuquant files for strict pairing
    k1_gq = sorted((k1_dir / "gpuquant").glob("*.gpuquant"))
    prep_k1 = prepare_stage2_cohort_tensors(
        gpuquant_paths=k1_gq,
        library_index_parquet=k1_dir / "library_index.parquet",
        global_fdr=0.01,
        mbr_fdr=0.01,
        mbr_mode="joint_pass2",
        joint_max_pep=0.12,
    )
    pg_k1_full, s_k1_full, _ = quantify_prepared_cohort(prep_k1, quant_backend="huber_irls", use_ms1=True, soft_coel_prior=True)
    pg_k1_noms1, s_k1_noms1, _ = quantify_prepared_cohort(prep_k1, quant_backend="huber_irls", use_ms1=False, soft_coel_prior=True)

    k1_full_tsv = _export_pg_tsv(prep_k1, pg_k1_full, part_b_dir / "K1_full.pg_matrix.tsv")
    k1_noms1_tsv = _export_pg_tsv(prep_k1, pg_k1_noms1, part_b_dir / "K1_no_ms1.pg_matrix.tsv")

    # Also compute K0_no_ms1 for complete 2x2 physical decomposition!
    k0_gq = sorted((k0_dir / "gpuquant").glob("*.gpuquant"))
    prep_k0 = prepare_stage2_cohort_tensors(
        gpuquant_paths=k0_gq,
        library_index_parquet=k0_dir / "library_index.parquet",
        global_fdr=0.01,
        mbr_fdr=0.01,
        mbr_mode="joint_pass2",
        joint_max_pep=0.12,
    )
    pg_k0_noms1, s_k0_noms1, _ = quantify_prepared_cohort(prep_k0, quant_backend="huber_irls", use_ms1=False, soft_coel_prior=True)
    k0_noms1_tsv = _export_pg_tsv(prep_k0, pg_k0_noms1, part_b_dir / "K0_no_ms1.pg_matrix.tsv")

    methods: List[Tuple[str, Path, Optional[float]]] = [
        ("K0_legacy", k0_pg, t_k0),
        ("K0_no_ms1", k0_noms1_tsv, s_k0_noms1),
    ]
    if full_2x2:
        t_m2 = time.perf_counter()
        m2_pg = _run_stage1_cohort_cli(
            raw_dir=raw_dir,
            speclib=speclib,
            out_dir=part_b_dir / "k1_ms2_only",
            out_prefix="hye_ms2_trapz_only",
            phys_quant_mode="ms2_trapz_only",
            decoy_mode=decoy_mode,
            rt_half_win=rt_half_win,
            threads=threads,
        )
        methods.append(("K1_ms2_dt_3ms1", m2_pg, time.perf_counter() - t_m2))
        t_m1 = time.perf_counter()
        m1_pg = _run_stage1_cohort_cli(
            raw_dir=raw_dir,
            speclib=speclib,
            out_dir=part_b_dir / "k1_ms1_only",
            out_prefix="hye_ms1_7scan_only",
            phys_quant_mode="ms1_7scan_only",
            decoy_mode=decoy_mode,
            rt_half_win=rt_half_win,
            threads=threads,
        )
        methods.append(("K1_7ms1_legms2", m1_pg, time.perf_counter() - t_m1))
    methods.extend([
        ("K1_full", k1_full_tsv, t_k1 if t_k1 is not None else s_k1_full),
        ("K1_no_ms1", k1_noms1_tsv, s_k1_noms1),
    ])
    if diann_pg is not None and diann_pg.exists():
        methods.append(("DIA-NN-2.2", diann_pg, None))

    _evaluate_and_report_group(
        "PART B: HYE PHYSICAL LAYER ABLATION (K0 vs K1 vs K1-NoMS1)",
        methods,
        acc_to_sp,
        cond_a_regex,
        cond_b_regex,
        tsv_out=part_b_dir / "hye_partB_k0_k1_ablation.tsv",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="HYE PXD046444 BTF + K0/K1 Scientific Ablation Runner")
    parser.add_argument("--fasta", required=True, help="Combined reviewed HYE UniProt FASTA")
    parser.add_argument("--cohort-dir", default=None, help="Existing Stage-1/Pass-2 cohort dir for Part A BTF ablation")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to <cohort-dir>/ablation_hye)")
    parser.add_argument("--diann-pg", default=None, help="Optional DIA-NN 2.2.0 report.pg_matrix.tsv reference")
    parser.add_argument("--cond-a-regex", default="E10H50Y40")
    parser.add_argument("--cond-b-regex", default="E40H50Y10")
    parser.add_argument("--skip-part-a", action="store_true")
    parser.add_argument("--run-k0-k1", action="store_true", help="Run Part B K0 vs K1 vs K1-NoMS1 physical ablation")
    parser.add_argument("--raw-dir", default=None, help="HYE .raw directory (required for --run-k0-k1)")
    parser.add_argument("--speclib", default=None, help="Spectral library .parquet (required for --run-k0-k1)")
    parser.add_argument(
        "--k1-cohort-dir",
        default=None,
        help="Optional existing K1 cohort dir on the same --speclib to skip re-running K1 Stage 1",
    )
    parser.add_argument("--decoy-mode", default="mutated", choices=["mutated", "pseudo_reverse"])
    parser.add_argument("--rt-half-win", type=float, default=45.0)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--full-2x2", action="store_true", help="Also run separate ms2_trapz_only and ms1_7scan_only arms")
    args = parser.parse_args()

    acc_to_sp = load_species_accession_map(combined_fasta=Path(args.fasta))
    diann_p = Path(args.diann_pg) if args.diann_pg else None

    if not args.skip_part_a:
        if not args.cohort_dir:
            raise ValueError("--cohort-dir is required unless --skip-part-a is set.")
        c_dir = Path(args.cohort_dir)
        out_dir = Path(args.out_dir) if args.out_dir else (c_dir / "ablation_hye")
        run_part_a_btf_ablation(
            cohort_dir=c_dir,
            out_dir=out_dir,
            acc_to_sp=acc_to_sp,
            cond_a_regex=args.cond_a_regex,
            cond_b_regex=args.cond_b_regex,
            diann_pg=diann_p,
        )

    if args.run_k0_k1:
        if not args.raw_dir or not args.speclib:
            raise ValueError("--raw-dir and --speclib are required for --run-k0-k1.")
        out_dir = Path(args.out_dir) if args.out_dir else (Path(args.raw_dir).parent / "ablation_k0_k1")
        run_part_b_k0_k1_ablation(
            raw_dir=Path(args.raw_dir),
            speclib=Path(args.speclib),
            out_dir=out_dir,
            acc_to_sp=acc_to_sp,
            cond_a_regex=args.cond_a_regex,
            cond_b_regex=args.cond_b_regex,
            decoy_mode=args.decoy_mode,
            rt_half_win=args.rt_half_win,
            threads=args.threads,
            k1_cohort_dir=Path(args.k1_cohort_dir) if args.k1_cohort_dir else None,
            diann_pg=diann_p,
            full_2x2=args.full_2x2,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
