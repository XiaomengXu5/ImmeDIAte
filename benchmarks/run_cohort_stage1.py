#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Step 5: Full Multi-Run Pipelined Stage 1 + Stage 2 Cohort Runner (`v2.1`).

Overlaps `.NET 8 Raw2Csr` CPU decoding of Run `i+1` (ping-pong 2 temp `.csrbin` slots,
capping temporary disk usage at ~3 GB regardless of cohort size!) with RTX GPU Stage 1
independent 1% FDR search + `.gpuquant` export of Run `i`, then runs Stage 2 Zero-Reread
Global Top-3 MBR + Global Picked-Protein 1% FDR + Cross-Run MaxLFQ!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import polars as pl
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine"))
sys.path.insert(0, str(REPO_ROOT))

from qc_plugin.causal_qc import SafetyCircuitBreaker, diagnose_run_causal_qc  # noqa: E402
from rtdia.gpuquant import read_gpuquant_metadata  # noqa: E402
from rtdia.protocol import CsrRunView  # noqa: E402
from rtdia.search_stage1 import run_stage1_search  # noqa: E402
from rtdia.speclib import build_1to1_target_decoy_library, load_spectral_library  # noqa: E402
from rtdia.logging_utils import resolve_log_path, tee_console_and_log  # noqa: E402
from rtdia.stage2_cohort import run_stage2_cohort  # noqa: E402


def decode_raw_to_csrbin(
    raw_path: Path,
    out_csrbin: Path,
    decoder_dll: Path,
    threads: int = 16,
) -> float:
    if not decoder_dll.is_file():
        raise FileNotFoundError(
            f"Compiled Raw2Csr.dll not found at: {decoder_dll}\n"
            "Fetch Thermo RawFileReader NuGet packages and build the .NET 8 RAW decoder first:\n"
            "  Windows: powershell -ExecutionPolicy Bypass -File scripts\\windows_bootstrap.ps1\n"
            "  Linux  : bash scripts/cloud_bootstrap.sh\n"
            "(Or pass --decoder-dll <path/to/Raw2Csr.dll> if compiled elsewhere.)"
        )
    t0 = time.perf_counter()
    cmd = [
        "dotnet",
        str(decoder_dll),
        "--input",
        str(raw_path),
        "--output",
        str(out_csrbin),
        "--threads",
        str(threads),
        "--accept-thermo-license",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Raw2Csr failed on {raw_path.name} (code {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description="ImmeDIAte GPU Stage 1 + Zero-Reread Stage 2 cohort runner")
    parser.add_argument("--raw-dir", required=True, help="Directory containing Thermo .raw files")
    parser.add_argument("--raw-glob", default="*.raw", help="Glob pattern to select .raw files (e.g. 'Exp390*.raw')")
    parser.add_argument("--speclib", required=True, help="Path to spectral library .parquet (e.g. report-lib.parquet)")
    parser.add_argument("--out-dir", required=True, help="Output directory for .gpuquant files and Stage 2 matrices")
    parser.add_argument(
        "--decoder-dll",
        default=str(REPO_ROOT / "decoder" / "bin" / "Release" / "net8.0" / "Raw2Csr.dll"),
        help="Path to compiled Raw2Csr.dll",
    )
    parser.add_argument("--threads", type=int, default=16, help="Raw2Csr decoding threads (default 16)")
    parser.add_argument("--rt-half-win", type=float, default=20.0, help="Calibrated RT search half-window (s)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip Stage 1 for runs with existing .gpuquant")
    parser.add_argument("--max-runs", type=int, default=None, help="Optional limit on number of runs (for smoke tests)")
    parser.add_argument("--out-prefix", default="immediate_cohort", help="Prefix for Stage 2 output matrices")
    parser.add_argument(
        "--quant-backend",
        default="huber_irls",
        choices=["maxlfq", "huber_irls", "directlfq"],
        help="Stage 2 protein quantification solver (default: huber_irls SEB-Huber-BTF)",
    )
    parser.add_argument(
        "--phys-quant-mode",
        default="trapz_hw1_ms1_7scan",
        choices=["legacy", "trapz_hw1_ms1_7scan", "trapz_hw2_ms1_7scan", "ms2_trapz_only", "ms1_7scan_only"],
        help="Stage 1 Triton physical peak integration mode (default: trapz_hw1_ms1_7scan)",
    )
    parser.add_argument(
        "--mbr-mode",
        default="joint_pass2",
        choices=["legacy_marginal", "joint_pass2"],
        help="Stage 2 MBR mode (default: joint_pass2)",
    )
    parser.add_argument(
        "--joint-max-pep",
        type=float,
        default=0.12,
        help="Local PEP ceiling for joint_pass2 MBR (default: 0.12)",
    )
    parser.add_argument(
        "--decoy-mode",
        default="pseudo_reverse",
        choices=["pseudo_reverse", "mutated"],
        help="MS2 decoy generation mode (default: pseudo_reverse)",
    )
    parser.add_argument(
        "--soft-coel-prior",
        dest="soft_coel_prior",
        action="store_true",
        default=True,
        help="Enable continuous co-elution soft prior in SEB-Huber-BTF (default: enabled)",
    )
    parser.add_argument(
        "--no-soft-coel-prior",
        dest="soft_coel_prior",
        action="store_false",
        help="Disable continuous co-elution soft prior in SEB-Huber-BTF",
    )
    parser.add_argument(
        "--postprocess",
        default="none",
        choices=["none", "staver"],
        help="Optional strictly isolated downstream clinical/multi-batch postprocess hook (default: none)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Mirror live console output to this UTF-8 log file (default: <out_dir>/<out_prefix>.log; pass 'none' to disable)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = resolve_log_path(args.log_file, out_dir / f"{args.out_prefix}.log")
    with tee_console_and_log(log_path, append=bool(args.skip_existing)):
        return _run_cohort_main(args)


def _run_cohort_main(args: argparse.Namespace) -> int:
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    gq_dir = out_dir / "gpuquant"
    gq_dir.mkdir(parents=True, exist_ok=True)
    decoder_dll = Path(args.decoder_dll)

    raw_files = sorted(raw_dir.glob(args.raw_glob))
    if args.max_runs is not None:
        raw_files = raw_files[: args.max_runs]
    if not raw_files:
        raise FileNotFoundError(f"No files matching '{args.raw_glob}' found in {raw_dir}")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== RT-GPU-DIA Cohort Pipeline ({len(raw_files)} runs) on {gpu_name} ===")

    t_wall0 = time.perf_counter()
    tmp_slots = [out_dir / "_tmp_slot0.csrbin", out_dir / "_tmp_slot1.csrbin"]
    lib_index_path = out_dir / "library_index.parquet"

    # Determine which runs still need Stage 1
    pending: List[Path] = []
    all_gpuquant_paths: List[Path] = []
    for rf in raw_files:
        gq_p = gq_dir / f"{rf.stem}.gpuquant"
        all_gpuquant_paths.append(gq_p)
        if not (args.skip_existing and gq_p.exists() and gq_p.stat().st_size > 1024):
            pending.append(rf)

    print(f"[Init] Found {len(raw_files)} .raw files ({len(pending)} pending Stage 1, {len(raw_files) - len(pending)} cached)")

    qc_rows: List[Dict[str, object]] = []
    if pending:
        # Decode first pending run to get dynamic bucket bounds for 1:1 library prep
        print(f"[Init] Decoding first run ({pending[0].name}) to initialize dynamic buckets & 1:1 Target/Decoy library...")
        t_dec0 = decode_raw_to_csrbin(pending[0], tmp_slots[0], decoder_dll, threads=args.threads)
        with CsrRunView(tmp_slots[0]) as r0:
            bbounds = r0.bucket_bounds.copy()

        t_l0 = time.perf_counter()
        raw_lib = load_spectral_library(args.speclib, bbounds)
        td_lib = build_1to1_target_decoy_library(raw_lib, decoy_mode=args.decoy_mode)
        t_lib_prep = time.perf_counter() - t_l0
        print(
            f"[Init] Library + 1:1 {args.decoy_mode} Decoys ready in {t_lib_prep:.2f} s "
            f"({len(td_lib.prec_mz):,} precursors, RAM-resident for all runs)"
        )

        # Persist compact library_index.parquet for Stage 2 Zero-Reread Cohort Engine
        pl.DataFrame(
            {
                "precursor_id": td_lib.precursor_id,
                "Precursor.Id": td_lib.precursor_str_ids.tolist(),
                "Stripped.Sequence": (
                    td_lib.stripped_seq.tolist()
                    if td_lib.stripped_seq is not None
                    else td_lib.precursor_str_ids.tolist()
                ),
                "is_decoy": td_lib.is_decoy,
                "Protein.Group": td_lib.protein_group.tolist(),
                "Genes": td_lib.genes.tolist(),
                "Proteotypic": td_lib.proteotypic,
                "lib_pred_rt": td_lib.pred_rt,
                "lib_w0": td_lib.frag_int[:, 0],
                "lib_w1": td_lib.frag_int[:, 1],
                "lib_w2": td_lib.frag_int[:, 2],
            }
        ).write_parquet(lib_index_path)

        # Pipelined execution: overlap CPU decoding of Run i+1 with GPU Stage 1 of Run i
        cb = SafetyCircuitBreaker(max_reinject_per_vial=1, consecutive_missed_limit=2)
        rolling_pg: List[int] = []
        rolling_bg: List[float] = []
        rolling_grad: List[float] = []
        fallback_cal = None

        with ThreadPoolExecutor(max_workers=1) as pool:
            next_dec_future = None
            cur_dec_s = t_dec0

            for idx_p, rf in enumerate(pending):
                slot_cur = tmp_slots[idx_p % 2]
                slot_nxt = tmp_slots[(idx_p + 1) % 2]

                # Wait for current run decode if launched asynchronously on previous iteration
                if next_dec_future is not None:
                    cur_dec_s = next_dec_future.result()
                    next_dec_future = None

                # Immediately launch CPU decoding of NEXT run in parallel with GPU Stage 1 of THIS run!
                if idx_p + 1 < len(pending):
                    next_dec_future = pool.submit(
                        decode_raw_to_csrbin, pending[idx_p + 1], slot_nxt, decoder_dll, args.threads
                    )

                gq_out = gq_dir / f"{rf.stem}.gpuquant"
                res = run_stage1_search(
                    slot_cur,
                    td_lib,
                    rt_half_win_sec=args.rt_half_win,
                    out_gpuquant=gq_out,
                    fallback_cal=fallback_cal,
                    use_dt_trapz_ms2=(args.phys_quant_mode in ("trapz_hw1_ms1_7scan", "trapz_hw2_ms1_7scan", "ms2_trapz_only")),
                    use_apex_7scan_ms1=(args.phys_quant_mode in ("trapz_hw1_ms1_7scan", "trapz_hw2_ms1_7scan", "ms1_7scan_only")),
                    min_int_half_scans=(2 if args.phys_quant_mode == "trapz_hw2_ms1_7scan" else 1),
                )
                if not res.calibration.is_short_circuit:
                    fallback_cal = res.calibration

                # Live FAIMS-safe Causal QC diagnosis
                meta = read_gpuquant_metadata(gq_out)
                tel = meta.get("telemetry", {})
                bg_tic = float(tel.get("pre_grad_bg_tic_mean", 1.0))
                grad_tic = float(tel.get("grad_tic_mean", 1.0))
                pct_max_iit = float(tel.get("pct_ms1_at_max_iit", 0.0))
                peg_score = float(tel.get("peg_comb_score", 0.0))
                n_pg = res.fdr.n_proteins_1pct

                ref_pg = float(np.median(rolling_pg)) if rolling_pg else max(float(n_pg), 1000.0)
                ref_bg = float(np.median(rolling_bg)) if rolling_bg else max(bg_tic, 1.0)
                ref_grad = float(np.median(rolling_grad)) if rolling_grad else max(grad_tic, 1.0)

                diag = diagnose_run_causal_qc(
                    run_name=rf.stem,
                    vial_position=f"Run-{idx_p+1:02d}",
                    is_blank_sample=("blank" in rf.stem.lower()),
                    n_proteins_1pct=n_pg,
                    baseline_expected_proteins=ref_pg,
                    pre_grad_bg_tic=bg_tic,
                    rolling_ref_pre_grad_bg_tic=ref_bg,
                    grad_tic_mean=grad_tic,
                    rolling_ref_grad_tic_mean=ref_grad,
                    pct_ms1_at_max_iit=pct_max_iit,
                    peg_comb_score=peg_score,
                    circuit_breaker=cb,
                )
                if diag.fault.value == "HEALTHY":
                    rolling_pg.append(n_pg)
                    rolling_bg.append(bg_tic)
                    rolling_grad.append(grad_tic)

                tm = res.timings_ms
                cal = res.calibration
                print(
                    f"  [{idx_p+1:02d}/{len(pending):02d}] {rf.stem[:34]:<34} | "
                    f"dec={cur_dec_s:4.1f}s gpu_s1={tm['total_ms']/1000:4.1f}s "
                    f"(ms2={tm['ms2_kernel_ms']:4.0f}ms mlp={tm['mlp_fdr_ms']/1000:3.1f}s) | "
                    f"Precs={res.fdr.n_precursors_1pct:7,d} PGs={n_pg:5,d} | "
                    f"RT_MAD={cal.rt_mad_sec:4.2f}s PEG={peg_score:.3f} | {diag.fault.value}"
                )
                qc_rows.append(
                    {
                        "run_stem": rf.stem,
                        "decode_s": round(cur_dec_s, 2),
                        "stage1_total_s": round(tm["total_ms"] / 1000.0, 2),
                        "ms2_kernel_ms": round(tm["ms2_kernel_ms"], 1),
                        "ms1_detail_ms": round(tm["ms1_detail_feat_ms"], 1),
                        "mlp_fdr_ms": round(tm["mlp_fdr_ms"], 1),
                        "n_precursors_1pct": res.fdr.n_precursors_1pct,
                        "n_proteins_1pct": n_pg,
                        "rt_mad_sec": round(cal.rt_mad_sec, 3),
                        "ms2_ppm_bias": round(cal.ms2_ppm_bias, 3),
                        "ms1_ppm_bias": round(cal.ms1_ppm_bias, 3),
                        "peg_comb_score": round(peg_score, 4),
                        "gpuquant_mb": round(res.gpuquant_mb, 1),
                        "qc_fault": diag.fault.value,
                        "qc_action": diag.action.value,
                    }
                )

        # Clean up temporary ping-pong .csrbin slots
        for sp in tmp_slots:
            if sp.exists():
                try:
                    sp.unlink()
                except OSError:
                    pass

        if qc_rows:
            pl.DataFrame(qc_rows).write_csv(out_dir / f"{args.out_prefix}.qc_summary.tsv", separator="\t")

    t_stage1_done = time.perf_counter() - t_wall0
    print(f"\n[Stage 1 Complete] {len(raw_files)} runs processed in {t_stage1_done/60.0:.2f} min ({t_stage1_done:.1f} s)")

    # ------------------------------------------------------------------
    # Stage 2: Zero-Reread Global Picked-Protein FDR + Top-3 MBR + MaxLFQ
    # ------------------------------------------------------------------
    print(
        f"[Stage 2] Running Zero-Reread Global Top-3 MBR + Picked-Protein FDR + {args.quant_backend} "
        f"across {len(all_gpuquant_paths)} .gpuquant files..."
    )
    s2 = run_stage2_cohort(
        all_gpuquant_paths,
        lib_index_path,
        out_dir=out_dir,
        out_prefix=args.out_prefix,
        write_pr_matrix=True,
        quant_backend=args.quant_backend,
        mbr_mode=args.mbr_mode,
        joint_max_pep=args.joint_max_pep,
        soft_coel_prior=args.soft_coel_prior,
        postprocess=args.postprocess,
    )
    t_all = time.perf_counter() - t_wall0
    print(
        f"[Stage 2 Complete in {s2.timings_sec['total_s']:.2f} s!] "
        f"(PassA_GlobalFDR={s2.timings_sec['pass_a_global_fdr_s']:.1f}s, "
        f"PassB_MBR={s2.timings_sec['pass_b_mbr_quant_s']:.1f}s, "
        f"QuantSolve({args.quant_backend})={s2.timings_sec['quant_solve_s']:.1f}s)\n"
        f"  Global 1% Precursors     = {s2.n_global_precursors_1pct:,}\n"
        f"  Primary (>=2-pep) PGs    = {s2.n_primary_proteins_2plus_pep:,} (All nominal 1% PGs = {s2.n_global_proteins_1pct:,})\n"
        f"  Zero-Reread Top-3 MBR    = +{s2.n_mbr_rescued_entries:,} rescued entries "
        f"(completeness {100.0*s2.completeness_before_mbr:.1f}% -> {100.0*s2.completeness_after_mbr:.1f}%)\n"
        f"  Primary PG Matrix (>=2p) = {s2.primary_pg_matrix_path}\n"
        f"  Full PG Matrix (All)     = {s2.pg_matrix_path}\n"
        f"=== TOTAL END-TO-END COHORT WALL TIME: {t_all/60.0:.2f} min ({t_all:.1f} s) ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
