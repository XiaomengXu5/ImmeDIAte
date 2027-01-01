#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Phase 2 End-to-End 100% DIA-NN-Free Library-Free GPU Pipeline (`v2.1`):
  Step 1: `FASTA -> AlphaPeptDeep GPU -> predicted_lib.parquet` (~1-2 min on RTX 3060)
  Step 2: `Chunked VRAM-Safe Pass-1 GPU Search` across 1, K stratified, or ALL `.raw` runs
          -> auto-distills `rtdia_empirical.parquet` (empirical iRT + clean empirical MS2)
  Step 3: Full Pipelined Stage 1 + Stage 2 Zero-Reread Cohort Engine using `rtdia_empirical.parquet`
          -> exports `pg_matrix.tsv`, `pr_matrix.tsv`, and `qc_summary.tsv` with ZERO DIA-NN!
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
from rtdia.predict_lib import predict_fasta_spectral_library  # noqa: E402
from rtdia.protocol import CsrRunView, fnv1a_64  # noqa: E402
from rtdia.search_libfree import (  # noqa: E402
    LibFreePass1Result,
    distill_empirical_library,
    load_pass1_result_npz,
    run_libfree_pass1_single,
    save_pass1_result_npz,
)
from rtdia.search_stage1 import run_stage1_search  # noqa: E402
from rtdia.speclib import (  # noqa: E402
    build_1to1_target_decoy_library,
    load_rtdia_parquet_library,
    load_spectral_library,
    precompute_library_decoy_frag_mz,
)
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


def select_stratified_pass1_runs(raw_files: List[Path], max_runs: Optional[int]) -> List[Path]:
    if max_runs is None or max_runs <= 0 or max_runs >= len(raw_files):
        return list(raw_files)
    idx = np.linspace(0, len(raw_files) - 1, max_runs, dtype=int)
    return [raw_files[int(i)] for i in idx]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RT-GPU-DIA Phase 2: 100% DIA-NN-Free FASTA -> AlphaPeptDeep -> GPU Library-Free -> Empirical Cohort"
    )
    parser.add_argument(
        "--fasta",
        default=None,
        help="Input UniProt FASTA path (optional if an existing --predicted-lib .parquet is supplied)",
    )
    parser.add_argument("--raw-dir", required=True, help="Directory containing Thermo .raw files")
    parser.add_argument("--raw-glob", default="*.raw", help="Glob pattern for .raw files (default '*.raw')")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument(
        "--predicted-lib",
        default=None,
        help="Optional pre-generated AlphaPeptDeep predicted .parquet path (default <out_dir>/predicted_lib.parquet)",
    )
    parser.add_argument(
        "--empirical-lib",
        default=None,
        help="Output distilled empirical .parquet path (default <out_dir>/rtdia_empirical.parquet)",
    )
    parser.add_argument(
        "--peptdeep-home",
        default=None,
        help="AlphaPeptDeep pretrained model cache dir (default <out_dir>/_peptdeep_models)",
    )
    parser.add_argument(
        "--decoder-dll",
        default=str(REPO_ROOT / "decoder" / "bin" / "Release" / "net8.0" / "Raw2Csr.dll"),
        help="Path to compiled Raw2Csr.dll",
    )
    # Digestion & AlphaPeptDeep prediction options
    parser.add_argument("--nce", type=float, default=27.0, help="HCD NCE for Orbitrap Astral (default 27.0)")
    parser.add_argument("--instrument", default="Lumos", help="AlphaPeptDeep instrument embedding (default Lumos)")
    parser.add_argument("--predict-batch-size", type=int, default=50000)
    parser.add_argument("--missed-cleavages", type=int, default=1)
    parser.add_argument("--ox-m", action="store_true", help="Include variable Oxidation@M")
    parser.add_argument("--nterm-acetyl", action="store_true", help="Include variable Acetyl@Protein N-term")
    parser.add_argument("--charges", default="2,3,4")
    parser.add_argument("--min-prec-mz", type=float, default=380.0)
    parser.add_argument("--max-prec-mz", type=float, default=980.0)
    # Pass-1 chunked GPU search options
    parser.add_argument("--threads", type=int, default=16, help="Raw2Csr decoding threads (default 16)")
    parser.add_argument("--chunk-targets", type=int, default=128000, help="Targets per GPU chunk (default 128000 -> 256k T+D)")
    parser.add_argument(
        "--pass1-max-runs",
        type=int,
        default=None,
        help="Optional cap on number of stratified runs used in Pass-1 distillation (default: all matched runs)",
    )
    parser.add_argument(
        "--pass1-rt-half-win",
        type=float,
        default=None,
        help="Optional override for Pass-1 RT half-window in seconds (default: adaptive 5.0 * RT_MAD)",
    )
    parser.add_argument("--distill-fdr", type=float, default=0.01, help="Global FDR cutoff for empirical library (default 0.01)")
    parser.add_argument(
        "--decoy-mode",
        choices=("pseudo_reverse", "mutated"),
        default="mutated",
        help="MS2 decoy generation mode: 'mutated' (default: 2-AA terminal-mutated natural tryptic decoys) or 'pseudo_reverse'",
    )
    parser.add_argument(
        "--no-fragment-competition",
        action="store_true",
        help="Disable symmetric Pass-1 co-eluting clean-fragment competition",
    )
    # Unified v2.2 physical integration, Pass-2 MBR, and SEB-Huber-BTF quant options
    parser.add_argument(
        "--phys-quant-mode",
        default="trapz_hw1_ms1_7scan",
        choices=["legacy", "trapz_hw1_ms1_7scan", "trapz_hw2_ms1_7scan"],
        help="Triton physical peak integration mode for Pass-1 & Pass-2 (default: trapz_hw1_ms1_7scan)",
    )
    parser.add_argument(
        "--quant-backend",
        default="huber_irls",
        choices=["maxlfq", "huber_irls", "directlfq"],
        help="Stage 2 protein quantification solver (default: huber_irls SEB-Huber-BTF)",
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
    # Pass-2 empirical Stage 1 + Stage 2 options
    parser.add_argument("--max-runs", type=int, default=None, help="Optional limit on total matched .raw files")
    parser.add_argument("--pass2-rt-half-win", type=float, default=20.0, help="Empirical Pass-2 RT half-window (s)")
    parser.add_argument("--out-prefix", default="rtdia_libfree", help="Output prefix for matrices & QC summary")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse cached predicted_lib / empirical_lib / .gpuquant")
    parser.add_argument(
        "--stop-after-distill",
        action="store_true",
        help="Stop after generating rtdia_empirical.parquet (skip Pass-2 cohort Stage 1 + Stage 2)",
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
        return _run_libfree_main(args)


def _run_libfree_main(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_lib_path = Path(args.predicted_lib) if args.predicted_lib else (out_dir / "predicted_lib.parquet")
    emp_lib_path = Path(args.empirical_lib) if args.empirical_lib else (out_dir / "rtdia_empirical.parquet")
    decoder_dll = Path(args.decoder_dll)

    raw_files = sorted(Path(args.raw_dir).glob(args.raw_glob))
    if args.max_runs is not None:
        raw_files = raw_files[: args.max_runs]
    if not raw_files:
        raise FileNotFoundError(f"No files matching '{args.raw_glob}' found in {args.raw_dir}")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== RT-GPU-DIA Phase 2 Library-Free Pipeline ({len(raw_files)} runs) on {gpu_name} ===")
    t_wall0 = time.perf_counter()

    def _parquet_has_rows(path: Path) -> bool:
        if not path.exists() or path.stat().st_size < 4096:
            return False
        try:
            import pyarrow.parquet as pq

            return pq.read_metadata(path).num_rows > 0
        except Exception:
            return False

    # ------------------------------------------------------------------
    # STEP 1: FASTA -> AlphaPeptDeep GPU Predicted Spectral Library
    # ------------------------------------------------------------------
    reuse_pred = _parquet_has_rows(pred_lib_path) and (args.predicted_lib is not None or args.skip_existing)
    if reuse_pred:
        print(f"[Step 1] Reusing existing predicted library: {pred_lib_path} ({pred_lib_path.stat().st_size/(1024**2):.1f} MB)")
    else:
        if not args.fasta:
            parser.error(
                "Provide either an existing --predicted-lib <.parquet> or --fasta <proteome.fasta>."
            )
        charges = tuple(int(x.strip()) for x in args.charges.split(",") if x.strip())
        predict_fasta_spectral_library(
            fasta_path=args.fasta,
            out_parquet=pred_lib_path,
            peptdeep_home=args.peptdeep_home,
            device="gpu",
            nce=args.nce,
            instrument=args.instrument,
            batch_size=args.predict_batch_size,
            max_missed_cleavages=args.missed_cleavages,
            var_ox_m=args.ox_m,
            var_nterm_acetyl=args.nterm_acetyl,
            charges=charges,
            min_prec_mz=args.min_prec_mz,
            max_prec_mz=args.max_prec_mz,
        )

    # ------------------------------------------------------------------
    # STEP 2: Pass-1 Chunked VRAM-Safe GPU Search + Empirical Distillation
    # ------------------------------------------------------------------
    tmp_slots = [out_dir / "_tmp_lf_slot0.csrbin", out_dir / "_tmp_lf_slot1.csrbin"]
    if args.skip_existing and _parquet_has_rows(emp_lib_path):
        print(f"[Step 2] Reusing existing empirical library: {emp_lib_path} ({emp_lib_path.stat().st_size/(1024**2):.1f} MB)")
    else:
        t_l0 = time.perf_counter()
        pred_lib = load_rtdia_parquet_library(pred_lib_path, bucket_bounds=None)
        print(
            f"[Step 2] Loaded {len(pred_lib.prec_mz):,} predicted targets from {pred_lib_path.name} "
            f"in {time.perf_counter() - t_l0:.2f} s"
        )
        pass1_files = select_stratified_pass1_runs(raw_files, args.pass1_max_runs)
        p1_cache_dir = out_dir / "pass1_cache"
        p1_cache_dir.mkdir(parents=True, exist_ok=True)
        pending_p1 = [
            rf for rf in pass1_files if not (args.skip_existing and (p1_cache_dir / f"{rf.stem}.npz").exists())
        ]
        print(
            f"[Step 2] Running Chunked Pass-1 Library-Free GPU Search across {len(pass1_files)}/{len(raw_files)} runs "
            f"({len(pending_p1)} pending, {len(pass1_files)-len(pending_p1)} cached; chunk={args.chunk_targets:,} targets)..."
        )

        pass1_results: List[LibFreePass1Result] = []
        fallback_cal = None
        p1_summary_rows: List[Dict[str, object]] = []

        if pending_p1:
            t_d0 = time.perf_counter()
            precompute_library_decoy_frag_mz(pred_lib, decoy_mode=args.decoy_mode)
            seq_src = pred_lib.stripped_seq if pred_lib.stripped_seq is not None else pred_lib.precursor_str_ids
            uniq_seqs, inv_seq = np.unique(seq_src.astype(str), return_inverse=True)
            uniq_folds = np.fromiter((fnv1a_64(k) % 3 for k in uniq_seqs), dtype=np.int32, count=len(uniq_seqs))
            precomputed_target_folds = uniq_folds[inv_seq]
            print(
                f"[Step 2] Precomputed 1:1 {args.decoy_mode} decoy m/z + 3-fold sequence keys ONCE in {time.perf_counter() - t_d0:.2f} s"
            )
            t_dec0 = decode_raw_to_csrbin(pending_p1[0], tmp_slots[0], decoder_dll, threads=args.threads)
            with ThreadPoolExecutor(max_workers=1) as pool:
                next_dec_future = None
                cur_dec_s = t_dec0

                for idx_p, rf in enumerate(pending_p1):
                    slot_cur = tmp_slots[idx_p % 2]
                    slot_nxt = tmp_slots[(idx_p + 1) % 2]

                    if next_dec_future is not None:
                        cur_dec_s = next_dec_future.result()
                        next_dec_future = None
                    if idx_p + 1 < len(pending_p1):
                        next_dec_future = pool.submit(
                            decode_raw_to_csrbin, pending_p1[idx_p + 1], slot_nxt, decoder_dll, args.threads
                        )

                    res = run_libfree_pass1_single(
                        slot_cur,
                        pred_lib,
                        chunk_targets=args.chunk_targets,
                        rt_half_win_sec=args.pass1_rt_half_win,
                        fallback_cal=fallback_cal,
                        precomputed_target_folds=precomputed_target_folds,
                        decoy_mode=args.decoy_mode,
                        run_stem=rf.stem,
                        fragment_competition=not args.no_fragment_competition,
                        use_dt_trapz_ms2=(args.phys_quant_mode != "legacy"),
                        use_apex_7scan_ms1=(args.phys_quant_mode != "legacy"),
                        min_int_half_scans=(2 if args.phys_quant_mode == "trapz_hw2_ms1_7scan" else 1),
                    )
                    if not res.calibration.is_short_circuit:
                        fallback_cal = res.calibration
                    save_pass1_result_npz(res, p1_cache_dir / f"{rf.stem}.npz")

                    tm = res.timings_ms
                    cal = res.calibration
                    print(
                        f"  [Pass1 {idx_p+1:02d}/{len(pending_p1):02d}] {rf.stem[:32]:<32} | "
                        f"dec={cur_dec_s:4.1f}s gpu={tm['total_ms']/1000:5.1f}s "
                        f"(cal={tm['calibration_ms']:4.0f}ms prep={tm['chunk_prep_ms']/1000:3.1f}s "
                        f"ms2={tm['ms2_kernel_ms']/1000:3.1f}s ms1={tm['ms1_detail_feat_ms']/1000:3.1f}s "
                        f"mlp={tm['mlp_fdr_ms']/1000:3.1f}s comp={tm.get('frag_comp_ms',0.0)/1000:3.1f}s) | "
                        f"Precs={res.n_precursors_1pct:7,d} PGs={res.n_proteins_1pct:5,d} | "
                        f"RT_MAD={cal.rt_mad_sec:4.1f}s hw=±{res.rt_half_win_sec:4.1f}s VRAM={res.peak_vram_gb:.2f}GB"
                    )
                    p1_summary_rows.append(
                        {
                            "run_stem": rf.stem,
                            "decode_s": round(cur_dec_s, 2),
                            "pass1_total_s": round(tm["total_ms"] / 1000.0, 2),
                            "calibration_ms": round(tm["calibration_ms"], 1),
                            "ms2_kernel_ms": round(tm["ms2_kernel_ms"], 1),
                            "ms1_detail_ms": round(tm["ms1_detail_feat_ms"], 1),
                            "mlp_fdr_ms": round(tm["mlp_fdr_ms"], 1),
                            "n_precursors_1pct": res.n_precursors_1pct,
                            "n_proteins_1pct": res.n_proteins_1pct,
                            "rt_mad_sec": round(cal.rt_mad_sec, 3),
                            "rt_half_win_sec": round(res.rt_half_win_sec, 2),
                            "n_cal_anchors": cal.n_confident_anchors,
                            "peak_vram_gb": res.peak_vram_gb,
                        }
                    )

            for sp in tmp_slots:
                if sp.exists():
                    try:
                        sp.unlink()
                    except OSError:
                        pass

            if p1_summary_rows:
                pl.DataFrame(p1_summary_rows).write_csv(out_dir / f"{args.out_prefix}.pass1_summary.tsv", separator="\t")

        for rf in pass1_files:
            pass1_results.append(load_pass1_result_npz(p1_cache_dir / f"{rf.stem}.npz"))

        distill_empirical_library(
            pred_lib,
            pass1_results,
            out_parquet=emp_lib_path,
            distill_fdr=args.distill_fdr,
        )
        del pred_lib, pass1_results

    if args.stop_after_distill:
        t_all = time.perf_counter() - t_wall0
        print(f"=== Stopped after empirical distillation in {t_all/60.0:.2f} min ({t_all:.1f} s) ===")
        return 0

    # ------------------------------------------------------------------
    # STEP 3: Pass-2 Empirical Stage 1 + Stage 2 Zero-Reread Cohort Engine
    # ------------------------------------------------------------------
    print(f"\n[Step 3] Running Pass-2 Empirical Stage 1 + Stage 2 Cohort Engine using {emp_lib_path.name}...")
    gq_dir = out_dir / "gpuquant"
    gq_dir.mkdir(parents=True, exist_ok=True)
    lib_index_path = out_dir / "library_index.parquet"

    pending: List[Path] = []
    all_gpuquant_paths: List[Path] = []
    for rf in raw_files:
        gq_p = gq_dir / f"{rf.stem}.gpuquant"
        all_gpuquant_paths.append(gq_p)
        if not (args.skip_existing and gq_p.exists() and gq_p.stat().st_size > 1024):
            pending.append(rf)

    qc_rows: List[Dict[str, object]] = []
    if pending:
        t_dec0 = decode_raw_to_csrbin(pending[0], tmp_slots[0], decoder_dll, threads=args.threads)
        with CsrRunView(tmp_slots[0]) as r0:
            bbounds = r0.bucket_bounds.copy()

        t_l0 = time.perf_counter()
        raw_emp = load_spectral_library(emp_lib_path, bbounds)
        td_lib = build_1to1_target_decoy_library(raw_emp, decoy_mode=args.decoy_mode)
        print(
            f"[Step 3] Empirical Library + 1:1 {args.decoy_mode} Decoys ready in {time.perf_counter()-t_l0:.2f} s "
            f"({len(td_lib.prec_mz):,} precursors)"
        )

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

                if next_dec_future is not None:
                    cur_dec_s = next_dec_future.result()
                    next_dec_future = None
                if idx_p + 1 < len(pending):
                    next_dec_future = pool.submit(
                        decode_raw_to_csrbin, pending[idx_p + 1], slot_nxt, decoder_dll, args.threads
                    )

                gq_out = gq_dir / f"{rf.stem}.gpuquant"
                res = run_stage1_search(
                    slot_cur,
                    td_lib,
                    rt_half_win_sec=args.pass2_rt_half_win,
                    out_gpuquant=gq_out,
                    fallback_cal=fallback_cal,
                    use_dt_trapz_ms2=(args.phys_quant_mode != "legacy"),
                    use_apex_7scan_ms1=(args.phys_quant_mode != "legacy"),
                    min_int_half_scans=(2 if args.phys_quant_mode == "trapz_hw2_ms1_7scan" else 1),
                )
                if not res.calibration.is_short_circuit:
                    fallback_cal = res.calibration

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
                    f"  [Pass2 {idx_p+1:02d}/{len(pending):02d}] {rf.stem[:32]:<32} | "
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

        for sp in tmp_slots:
            if sp.exists():
                try:
                    sp.unlink()
                except OSError:
                    pass

        if qc_rows:
            pl.DataFrame(qc_rows).write_csv(out_dir / f"{args.out_prefix}.qc_summary.tsv", separator="\t")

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
        f"\n[100% DIA-NN-FREE COHORT COMPLETE in {t_all/60.0:.2f} min ({t_all:.1f} s)!]\n"
        f"  Global 1% Precursors     = {s2.n_global_precursors_1pct:,}\n"
        f"  Primary (>=2-pep) PGs    = {s2.n_primary_proteins_2plus_pep:,} (All nominal 1% PGs = {s2.n_global_proteins_1pct:,})\n"
        f"  Zero-Reread Top-3 MBR    = +{s2.n_mbr_rescued_entries:,} rescued entries "
        f"(completeness {100.0*s2.completeness_before_mbr:.1f}% -> {100.0*s2.completeness_after_mbr:.1f}%)\n"
        f"  Empirical Library        = {emp_lib_path}\n"
        f"  Primary PG Matrix (>=2p) = {s2.primary_pg_matrix_path}\n"
        f"  Full PG Matrix (All)     = {s2.pg_matrix_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
