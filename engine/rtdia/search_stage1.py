# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
End-to-End Stage 1 Real-Time GPU DIA Search Engine (`v2.1`).

Executes the complete real-time per-run pipeline on a decoded `.csrbin`:
  1. 500-anchor 2D RANSAC `(RT, MS2 ppm, MS1 ppm, FWHM)` dynamic calibration
  2. Single-launch 300-bucket Triton `[16x16]` MS2 Two-Pass Zero-Spill Kernel (1:1 Target+Decoy)
  3. Companion Triton GPU MS1 (`M-1/M0/M+1/M+2`) + MS2-Detail Kernel -> frozen 32 features
  4. Sequence-Grouped 3-Fold GPU MLP (`< 0.6 s`) -> independent 1% Precursor & 1% Picked-Protein FDR
  5. FAIMS-safe Physical Causal QC & optional `.gpuquant` v2.1 ZSTD Parquet export
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Any, Dict, Optional, Union

import numpy as np
import torch

from .calibration import Calibration2DModel, fit_anchors_2d_ransac
from .golden_pytorch import Top3SketchOutput
from .gpuquant import write_gpuquant_parquet
from .protocol import CsrRunView
from .scoring import Stage1FdrResult, score_3fold_gpu_mlp_fdr
from .speclib import FlatSpectralLibrary, build_single_launch_grid
from .triton_kernels import (
    build_32_features_gpu,
    launch_triton_ms1_ms2_detail,
    launch_triton_twopass_sketch,
)


@dataclass
class Stage1RunOutput:
    run_stem: str
    calibration: Calibration2DModel
    fdr: Stage1FdrResult
    precursor_str_ids: np.ndarray     # [N_valid]
    precursor_id: np.ndarray          # uint32 [N_valid]
    is_decoy: np.ndarray              # bool [N_valid]
    protein_group: np.ndarray         # [N_valid]
    genes: np.ndarray                 # [N_valid]
    proteotypic: np.ndarray           # bool [N_valid]
    prec_mz: np.ndarray               # float32 [N_valid]
    best_rt_sec: np.ndarray           # float32 [N_valid]
    best_quant_top3: np.ndarray       # float32 [N_valid]
    best_ms1_area: np.ndarray         # float32 [N_valid]
    timings_ms: Dict[str, float]
    gpu_stats: Dict[str, Any]
    gpuquant_path: Optional[Path] = None
    gpuquant_mb: float = 0.0


def run_stage1_search(
    csrbin_path: Union[str, Path],
    td_lib: FlatSpectralLibrary,
    rt_half_win_sec: float = 20.0,
    out_gpuquant: Optional[Union[str, Path]] = None,
    fallback_cal: Optional[Calibration2DModel] = None,
    device: str = "cuda",
    use_dt_trapz_ms2: bool = True,
    use_apex_7scan_ms1: bool = True,
    min_int_half_scans: int = 1,
) -> Stage1RunOutput:
    """
    Run full independent Stage 1 GPU search on one `.csrbin` using a pre-built
    symmetric 1:1 Target/Decoy spectral library (`build_1to1_target_decoy_library`).
    """
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Stage 1 Triton search.")

    timings: Dict[str, float] = {}
    t_total0 = time.perf_counter()

    # 1. Zero-copy mmap .csrbin
    t0 = time.perf_counter()
    with CsrRunView(csrbin_path) as run:
        timings["mmap_ms"] = (time.perf_counter() - t0) * 1000.0
        h = run.header
        tel = run.telemetry

        # 2. 500-anchor 2D RANSAC calibration (RT + MS2 ppm + MS1 ppm + empirical FWHM)
        t0 = time.perf_counter()
        tgt_idx = np.flatnonzero((~td_lib.is_decoy) & (td_lib.bucket_id >= 0) & (td_lib.n_frags >= 6))
        rt_sorted = tgt_idx[np.argsort(td_lib.pred_rt[tgt_idx])]
        lo_i = int(0.02 * len(rt_sorted))
        hi_i = max(lo_i + 1, int(0.98 * len(rt_sorted)) - 1)
        anchor_sel = rt_sorted[np.linspace(lo_i, hi_i, min(500, hi_i - lo_i + 1), dtype=int)]
        anchors = FlatSpectralLibrary(
            **{
                k: (getattr(td_lib, k)[anchor_sel] if getattr(td_lib, k) is not None else None)
                for k in td_lib.__dataclass_fields__
            }
        )
        cal = fit_anchors_2d_ransac(run, anchors, fallback_model=fallback_cal)
        timings["calibration_ms"] = (time.perf_counter() - t0) * 1000.0

        # 3. Build calibrated single-launch 300-bucket [16x16] grid across Target + Decoy
        t0 = time.perf_counter()
        lib_cal = replace(td_lib, pred_rt=cal.predict_rt_sec(td_lib.pred_rt))
        tiled_lib, grid_meta = build_single_launch_grid(
            lib_cal, run.bucket_scan_off, run.ms2_rt, rt_half_win_sec=rt_half_win_sec
        )
        timings["grid_prep_ms"] = (time.perf_counter() - t0) * 1000.0

        # 4. Transfer run + tiled library to GPU VRAM
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gpu_t = run.to_torch(device=device, pin_host=True)
        d_fmz = torch.from_numpy(tiled_lib.frag_mz).to(device)
        d_fint = torch.from_numpy(tiled_lib.frag_int).to(device)
        d_rt = torch.from_numpy(tiled_lib.pred_rt).to(device)
        d_pmz = torch.from_numpy(tiled_lib.prec_mz).to(device)
        d_chg = torch.from_numpy(tiled_lib.charge).to(device)
        d_plen = torch.from_numpy(tiled_lib.pep_len).to(device)
        d_ent = torch.from_numpy(tiled_lib.lib_entropy).to(device)
        d_nf = torch.from_numpy(tiled_lib.n_frags).to(device)
        d_bkt = torch.from_numpy(tiled_lib.bucket_id).to(device)
        d_b2b = torch.from_numpy(grid_meta["block_to_bucket"]).to(device)
        d_slo = torch.from_numpy(grid_meta["block_scan_lo"]).to(device)
        d_shi = torch.from_numpy(grid_meta["block_scan_hi"]).to(device)
        d_is_dec = torch.from_numpy(tiled_lib.is_decoy).to(device)
        # Apply exact peptide-mass-defect-preserving ±CH2/z (±14.01565 Da / charge) MS1 query
        # offset strictly for Decoys: zero collision with paired Target M-1..M+2 AND identical
        # random Orbitrap MS1 background hit rate (unlike ±0.17 Da mass-defect valley!).
        ch2_step = 14.01565 / torch.clamp(d_chg.float(), min=1.0)
        alt_sign = torch.where((torch.arange(d_pmz.shape[0], device=device) & 1) == 0, 1.0, -1.0)
        dec_sign = torch.where(d_pmz < 395.0, 1.0, torch.where(d_pmz > 965.0, -1.0, alt_sign))
        d_pmz_ms1 = torch.where(d_is_dec, d_pmz + dec_sign * ch2_step, d_pmz)
        torch.cuda.synchronize()
        timings["h2d_dma_ms"] = (time.perf_counter() - t0) * 1000.0

        telemetry_meta = {
            "faims_cv_volt": float(tel.faims_cv_volt),
            "ms1_max_iit_ms": float(tel.ms1_max_iit_ms),
            "pct_ms1_at_max_iit": float(tel.pct_ms1_at_max_iit),
            "pre_grad_bg_tic_mean": float(tel.pre_grad_bg_tic_mean),
            "grad_tic_mean": float(tel.grad_tic_mean),
            "peg_comb_score": float(tel.peg_comb_score),
            "n_buckets": int(h.n_buckets),
            "n_ms1_scans": int(h.n_ms1_scans),
            "n_ms2_scans": int(h.n_ms2_scans),
            "n_ms2_peaks": int(h.n_ms2_peaks),
        }

    # 5. Kernel 1: Single-launch Triton [16x16] MS2 Two-Pass Zero-Spill Extraction
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    triton_out, ms2_stats = launch_triton_twopass_sketch(
        gpu_t,
        d_fmz,
        d_fint,
        d_rt,
        d_b2b,
        d_slo,
        d_shi,
        ppm_tol=cal.ms2_ppm_tol,
        ppm_bias=cal.ms2_ppm_bias,
        rt_half_win_sec=rt_half_win_sec,
        int_half_scans=max(int(cal.auto_half_scans), int(min_int_half_scans)),
        use_dt_trapz=use_dt_trapz_ms2,
    )
    ev1.record()
    torch.cuda.synchronize()
    timings["ms2_kernel_ms"] = float(ev0.elapsed_time(ev1))

    # 6. Kernel 2: Companion Orbitrap MS1 + MS2-Detail GPU Kernel
    ev0.record()
    detail_out, ms1_stats = launch_triton_ms1_ms2_detail(
        gpu_t,
        d_pmz_ms1,
        d_chg,
        d_bkt,
        d_fmz,
        triton_out,
        ms1_ppm_tol=cal.ms1_ppm_tol,
        ms1_ppm_bias=cal.ms1_ppm_bias,
        ms2_ppm_tol=cal.ms2_ppm_tol,
        ms2_ppm_bias=cal.ms2_ppm_bias,
        use_apex_7scan_ms1=use_apex_7scan_ms1,
    )
    # Assemble frozen [N_tiled, 3, 32] feature matrix + Top-3 LOO compensated quantities on GPU
    feats_f16, comp_quant_top3 = build_32_features_gpu(
        triton_out,
        detail_out,
        d_fint,
        d_rt,
        d_pmz,
        d_chg,
        d_plen,
        d_ent,
        d_nf,
        d_bkt,
        gpu_t["bucket_bounds"],
        quant_top_k=3,
    )
    ev1.record()
    torch.cuda.synchronize()
    timings["ms1_detail_feat_ms"] = float(ev0.elapsed_time(ev1))

    # Strip padding rows (keep all real Target + Decoy entries)
    valid_rows = grid_meta["valid_mask"]
    valid_t = torch.from_numpy(valid_rows).to(device)
    feats_v = feats_f16[valid_t]
    valid_apex_v = triton_out["top3_rt_sec"][valid_t] > 0.0
    comp_q_v = comp_quant_top3[valid_t].cpu().numpy()
    top3_rt_v = triton_out["top3_rt_sec"][valid_t].cpu().numpy()
    top3_ms1_v = detail_out["ms1_m0_area"][valid_t].cpu().numpy()

    is_decoy_v = tiled_lib.is_decoy[valid_rows]
    group_keys_v = (
        tiled_lib.stripped_seq[valid_rows]
        if tiled_lib.stripped_seq is not None
        else tiled_lib.precursor_str_ids[valid_rows]
    )
    pg_v = (
        tiled_lib.protein_group[valid_rows]
        if tiled_lib.protein_group is not None
        else np.full((int(valid_rows.sum()),), "", dtype=object)
    )
    genes_v = (
        tiled_lib.genes[valid_rows]
        if tiled_lib.genes is not None
        else np.full((int(valid_rows.sum()),), "", dtype=object)
    )
    proto_v = (
        tiled_lib.proteotypic[valid_rows]
        if tiled_lib.proteotypic is not None
        else np.ones((int(valid_rows.sum()),), dtype=bool)
    )

    # 7. Sequence-Grouped 3-Fold GPU MLP + 1% Precursor & 1% Picked-Protein FDR
    t0 = time.perf_counter()
    fdr = score_3fold_gpu_mlp_fdr(
        feats_v,
        valid_apex_v,
        is_decoy_v,
        group_keys_v,
        pg_v,
        proto_v,
    )
    torch.cuda.synchronize()
    timings["mlp_fdr_ms"] = (time.perf_counter() - t0) * 1000.0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    n_v = len(is_decoy_v)
    ar = np.arange(n_v)
    best_r = fdr.best_rank
    best_rt_sec = top3_rt_v[ar, best_r].astype(np.float32)
    best_quant_top3 = comp_q_v[ar, best_r].astype(np.float32)
    best_ms1_area = top3_ms1_v[ar, best_r].astype(np.float32)

    # 8. Optional `.gpuquant` v2.1 ZSTD Parquet export
    gpuquant_p: Optional[Path] = None
    gpuquant_mb = 0.0
    if out_gpuquant is not None:
        t0 = time.perf_counter()
        # Inverse-map observed apex RTs into standardized library iRT scale
        rt_cal_top3 = np.where(
            top3_rt_v > 0.0,
            np.interp(top3_rt_v, cal.rt_knots_obs_sec, cal.rt_knots_lib),
            0.0,
        ).astype(np.float32)
        sketch = Top3SketchOutput(
            precursor_id=tiled_lib.precursor_id[valid_rows],
            is_decoy=is_decoy_v,
            top3_rt_sec=top3_rt_v,
            top3_features=feats_v.cpu().numpy(),
            top3_frag_areas=triton_out["top3_frag_areas"][valid_t].cpu().numpy(),
            top3_frag_corr=triton_out["top3_frag_corr"][valid_t].cpu().numpy(),
            top3_ms1_area=top3_ms1_v,
            stage1_quant=best_quant_top3,
        )
        run_meta = {
            "run_stem": Path(csrbin_path).stem,
            "calibration": cal.to_metadata_dict(),
            "telemetry": telemetry_meta,
            "stage1_summary": {
                "n_precursors_1pct": fdr.n_precursors_1pct,
                "n_decoys_1pct": fdr.n_decoys_1pct,
                "n_proteins_1pct": fdr.n_proteins_1pct,
                "n_decoy_proteins_1pct": fdr.n_decoy_proteins_1pct,
            },
        }
        gpuquant_p = write_gpuquant_parquet(
            out_gpuquant,
            sketch,
            rt_cal_top3,
            fdr.stage1_qval_top3,
            run_meta,
            stage1_score=fdr.scores_top3,
        )
        gpuquant_mb = gpuquant_p.stat().st_size / (1024**2)
        timings["gpuquant_write_ms"] = (time.perf_counter() - t0) * 1000.0

    timings["total_ms"] = (time.perf_counter() - t_total0) * 1000.0
    gpu_stats = {
        "ms2_n_regs": ms2_stats["n_regs"],
        "ms2_n_spills": ms2_stats["n_spills"],
        "ms2_n_blocks": ms2_stats["n_blocks"],
        "ms1_n_regs": ms1_stats["n_regs"],
        "ms1_n_spills": ms1_stats["n_spills"],
        "peak_vram_gb": round(peak_vram_gb, 3),
    }

    return Stage1RunOutput(
        run_stem=Path(csrbin_path).stem,
        calibration=cal,
        fdr=fdr,
        precursor_str_ids=tiled_lib.precursor_str_ids[valid_rows],
        precursor_id=tiled_lib.precursor_id[valid_rows],
        is_decoy=is_decoy_v,
        protein_group=pg_v,
        genes=genes_v,
        proteotypic=proto_v,
        prec_mz=tiled_lib.prec_mz[valid_rows],
        best_rt_sec=best_rt_sec,
        best_quant_top3=best_quant_top3,
        best_ms1_area=best_ms1_area,
        timings_ms=timings,
        gpu_stats=gpu_stats,
        gpuquant_path=gpuquant_p,
        gpuquant_mb=gpuquant_mb,
    )
