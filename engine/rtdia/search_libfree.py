# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Chunked VRAM-Safe GPU Library-Free Pass-1 Search & Empirical Library Distillation (`v2.1`).

Enables a 100% DIA-NN-free closed loop on a single consumer GPU (RTX 3060 12 GB):
  1. Keeps the `.csrbin` run VRAM-resident (`~1.7 GB`) across all library chunks.
  2. Runs GPU wide-window 2D RANSAC calibration (`~0.25 s`) over 65,536 stratified
     proteotypic predicted targets -> adaptive Pass-1 RT half-window & ppm tightening.
  3. Streams 1.5–2.5M predicted targets (`+ 1:1` KR-preserved pseudo-reversed decoys
     = 3–5M total precursors) in VRAM-safe chunks (`chunk_targets = 128,000`, peak VRAM
     `~2.8–3.4 GB`) through our zero-spill Triton `[16x16]` MS2 + MS1 companion kernels.
  4. Runs streaming Sequence-Grouped 3-Fold GPU MLP across all 3–5M precursors jointly
     for strict 1% Precursor & 1% Picked-Protein FDR.
  5. Auto-distills empirical calibrated `iRT` & clean empirical fragment spectra into a
     compact `rtdia_empirical.parquet` library for ultra-fast Stage 1 + Stage 2 cohort runs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .calibration import Calibration2DModel, fit_anchors_gpu_wide_window
from .protocol import CsrRunView, FeatureIdx
from .scoring import compute_picked_protein_fdr, compute_tdc_qvalues, score_3fold_gpu_mlp_fdr
from .speclib import (
    MAX_FRAGS,
    FlatSpectralLibrary,
    assign_nearest_buckets,
    build_1to1_target_decoy_library,
    build_single_launch_grid,
    compute_decoy_frag_mz,
    compute_spectral_entropy,
    save_rtdia_parquet_library,
)


@dataclass
class LibFreePass1Result:
    """Compact per-run Pass-1 library-free result (~25 MB RAM even for 2M predicted library)."""

    run_stem: str
    calibration: Calibration2DModel
    rt_half_win_sec: float
    n_lib_total: int
    n_active_targets: int
    n_precursors_1pct: int
    n_decoys_1pct: int
    n_proteins_1pct: int
    n_decoy_proteins_1pct: int
    # Exact aligned scores across the full `pred_lib` target index space (`-1e9` if unseen/OOB)
    target_scores: np.ndarray     # float32 [n_lib_total]
    decoy_scores: np.ndarray      # float32 [n_lib_total]
    target_seen: np.ndarray       # bool    [n_lib_total]
    decoy_seen: np.ndarray        # bool    [n_lib_total]
    # Compact empirical evidence strictly for promising detected Targets (qval <= keep_qval_thresh)
    det_lib_idx: np.ndarray       # int32   [K_det]
    det_qval: np.ndarray          # float32 [K_det]
    det_score: np.ndarray         # float32 [K_det]
    det_cal_irt: np.ndarray       # float32 [K_det]
    det_obs_rt_sec: np.ndarray    # float32 [K_det]
    det_area_sum: np.ndarray      # float32 [K_det]
    det_rel_u16: np.ndarray       # uint16  [K_det, 12]
    det_clean_bits: np.ndarray    # uint16  [K_det]
    timings_ms: Dict[str, float]
    peak_vram_gb: float


@dataclass
class EmpiricalDistillResult:
    library_path: Path
    n_runs_used: int
    n_precursors_distilled: int
    n_proteins_1pct: int
    n_decoy_proteins_1pct: int
    median_clean_emp_frags: float
    file_mb: float
    distill_s: float


def save_pass1_result_npz(res: LibFreePass1Result, out_path: Union[str, Path]) -> Path:
    """Persist compact Pass-1 result (~25 MB) for instant resume & re-distillation."""
    import json

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_stem": res.run_stem,
        "calibration": res.calibration.to_metadata_dict(),
        "rt_half_win_sec": float(res.rt_half_win_sec),
        "n_lib_total": int(res.n_lib_total),
        "n_active_targets": int(res.n_active_targets),
        "n_precursors_1pct": int(res.n_precursors_1pct),
        "n_decoys_1pct": int(res.n_decoys_1pct),
        "n_proteins_1pct": int(res.n_proteins_1pct),
        "n_decoy_proteins_1pct": int(res.n_decoy_proteins_1pct),
        "timings_ms": res.timings_ms,
        "peak_vram_gb": float(res.peak_vram_gb),
    }
    np.savez(
        out_p,
        meta_json=np.array(json.dumps(meta)),
        target_scores=res.target_scores.astype(np.float32),
        decoy_scores=res.decoy_scores.astype(np.float32),
        target_seen=res.target_seen.astype(bool),
        decoy_seen=res.decoy_seen.astype(bool),
        det_lib_idx=res.det_lib_idx.astype(np.int32),
        det_qval=res.det_qval.astype(np.float32),
        det_score=res.det_score.astype(np.float32),
        det_cal_irt=res.det_cal_irt.astype(np.float32),
        det_obs_rt_sec=res.det_obs_rt_sec.astype(np.float32),
        det_area_sum=res.det_area_sum.astype(np.float32),
        det_rel_u16=res.det_rel_u16.astype(np.uint16),
        det_clean_bits=res.det_clean_bits.astype(np.uint16),
    )
    return out_p


def load_pass1_result_npz(path: Union[str, Path]) -> LibFreePass1Result:
    """Reload a cached Pass-1 result from `.npz` in < 50 ms."""
    import json

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item()))
        cm = meta["calibration"]
        cal = Calibration2DModel(
            is_short_circuit=bool(cm["is_short_circuit"]),
            n_confident_anchors=int(cm["n_confident_anchors"]),
            rt_knots_lib=np.asarray(cm["rt_knots_lib"], dtype=np.float32),
            rt_knots_obs_sec=np.asarray(cm["rt_knots_obs_sec"], dtype=np.float32),
            ms2_ppm_bias=float(cm["ms2_ppm_bias"]),
            ms2_ppm_tol=float(cm["ms2_ppm_tol"]),
            ms1_ppm_bias=float(cm["ms1_ppm_bias"]),
            ms1_ppm_tol=float(cm["ms1_ppm_tol"]),
            rt_mad_sec=float(cm["rt_mad_sec"]),
            median_fwhm_scans=float(cm.get("median_fwhm_scans", 2.0)),
            auto_half_scans=int(cm.get("auto_half_scans", 1)),
        )
        return LibFreePass1Result(
            run_stem=str(meta["run_stem"]),
            calibration=cal,
            rt_half_win_sec=float(meta["rt_half_win_sec"]),
            n_lib_total=int(meta["n_lib_total"]),
            n_active_targets=int(meta["n_active_targets"]),
            n_precursors_1pct=int(meta["n_precursors_1pct"]),
            n_decoys_1pct=int(meta["n_decoys_1pct"]),
            n_proteins_1pct=int(meta["n_proteins_1pct"]),
            n_decoy_proteins_1pct=int(meta["n_decoy_proteins_1pct"]),
            target_scores=z["target_scores"].copy(),
            decoy_scores=z["decoy_scores"].copy(),
            target_seen=z["target_seen"].copy(),
            decoy_seen=z["decoy_seen"].copy(),
            det_lib_idx=z["det_lib_idx"].copy(),
            det_qval=z["det_qval"].copy(),
            det_score=z["det_score"].copy(),
            det_cal_irt=z["det_cal_irt"].copy(),
            det_obs_rt_sec=z["det_obs_rt_sec"].copy(),
            det_area_sum=z["det_area_sum"].copy(),
            det_rel_u16=z["det_rel_u16"].copy(),
            det_clean_bits=z["det_clean_bits"].copy(),
            timings_ms=dict(meta.get("timings_ms", {})),
            peak_vram_gb=float(meta.get("peak_vram_gb", 0.0)),
        )


def apply_symmetric_clean_fragment_competition(
    best_score: np.ndarray,
    valid_any: np.ndarray,
    is_decoy: np.ndarray,
    obs_rt_sec: np.ndarray,
    prec_mz_t: np.ndarray,
    frag_mz_t: np.ndarray,
    frag_mz_d: Optional[np.ndarray],
    clean_bits: np.ndarray,
    stripped_seq_t: np.ndarray,
    min_shared_clean: int = 3,
    min_unique_clean: int = 4,
    rt_tol_sec: float = 4.0,
    mz_tol_da: float = 0.015,
    ppm_tol: float = 15.0,
    eval_qval: float = 0.08,
    owner_qval: float = 0.02,
    decoy_fallback_fn=None,
    ms1_mz_all: Optional[np.ndarray] = None,
    cos_raw_all: Optional[np.ndarray] = None,
    ms1_isomer_ppm: float = 10.0,
    ms1_isomer_min_clean: int = 5,
    ms1_isomer_min_cos: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast 2D-Hashed Symmetric Co-Eluting MS2-Fragment & MS1-Isomer Competition
    (100% blind to `is_decoy` inside the loop; `< 1.5 s` even on 5.5M-target libraries).

    Suppresses two classes of chimeric stolen-peak shadows symmetrically across T & D:
      1. **MS2 Stolen-Fragment Shadows**: shares `>= min_shared_clean` clean co-eluting MS2
         fragments (`max(mz_tol_da, ppm_tol)`) with a higher-scoring co-eluting owner
         (`|ΔRT| <= rt_tol_sec`, same/adjacent 2 Th bucket, different sequence) while
         retaining `< min_unique_clean` independent clean fragments of its own.
      2. **MS1 Precursor-Isomer Shadows**: queries the exact same MS1 precursor envelope
         (`|Δms1_mz| <= max(0.005 Da, ms1_isomer_ppm)`) at `|ΔRT| <= rt_tol_sec` as a
         higher-scoring co-eluting owner of a different sequence, unless it stands on strong
         independent MS2 evidence (`n_clean >= ms1_isomer_min_clean` & `cos_raw >= ms1_isomer_min_cos`).

    Targets sit at `[0..M-1]` and paired Decoys at `[M..2M-1]`.
    Returns `(new_best_score, new_valid_any, suppressed_mask)`.
    """
    n_tot = len(best_score)
    m = n_tot // 2
    out_score = best_score.copy()
    out_valid = valid_any.copy()
    suppressed = np.zeros((n_tot,), dtype=bool)
    if m == 0 or not np.any(valid_any):
        return out_score, out_valid, suppressed

    q_prelim = compute_tdc_qvalues(best_score, is_decoy, valid_any)
    eval_mask = valid_any & (q_prelim <= eval_qval)
    if not np.any(eval_mask):
        return out_score, out_valid, suppressed

    # Monotonic score thresholds (strictly score-based -> 100% Target-Decoy symmetric!)
    score_eval_cut = float(np.min(best_score[eval_mask]))
    owner_mask = valid_any & (q_prelim <= owner_qval)
    score_owner_cut = float(np.min(best_score[owner_mask])) if np.any(owner_mask) else score_eval_cut

    eval_rows = np.flatnonzero(valid_any & (best_score >= score_eval_cut))
    if len(eval_rows) == 0:
        return out_score, out_valid, suppressed

    # If decoy_frag_mz was not precomputed, compute ONLY for the tiny eval decoy subset (< 5 ms)
    dec_eval_map: Dict[int, np.ndarray] = {}
    if frag_mz_d is None and decoy_fallback_fn is not None:
        dec_eval_rows = eval_rows[eval_rows >= m]
        if len(dec_eval_rows) > 0:
            t_idx_sub = dec_eval_rows - m
            dmz_sub = decoy_fallback_fn(t_idx_sub)
            for row_id, fmz_row in zip(dec_eval_rows.tolist(), dmz_sub):
                dec_eval_map[row_id] = fmz_row

    # Sort jointly descending by best_score (ties conservatively put decoys ahead)
    order = np.lexsort(((-is_decoy[eval_rows].astype(np.int32)), -best_score[eval_rows]))
    sorted_rows = eval_rows[order]

    shifts = np.arange(MAX_FRAGS, dtype=np.uint16)
    ppm_scale = float(ppm_tol) * 1e-6
    ms1_ppm_scale = float(ms1_isomer_ppm) * 1e-6
    inv_rt_bin = 1.0 / max(rt_tol_sec, 0.5)
    use_ms1 = (ms1_mz_all is not None) and (cos_raw_all is not None)

    # 2D spatial hashes: (2Th_bucket, rt_bin) for MS2 & (0.1Da_ms1_bin, rt_bin) for MS1
    ms2_grid: Dict[Tuple[int, int], List[Tuple[float, np.ndarray, str]]] = {}
    ms1_grid: Dict[Tuple[int, int], List[Tuple[float, float, str]]] = {}

    for row in sorted_rows.tolist():
        t_i = row - m if row >= m else row
        rt = float(obs_rt_sec[row])
        if rt <= 0.0:
            continue
        rb = int(rt * inv_rt_bin)
        seq_i = str(stripped_seq_t[t_i])

        cb = int(clean_bits[row])
        if cb != 0:
            if row < m:
                raw_fmz = frag_mz_t[t_i]
            elif frag_mz_d is not None:
                raw_fmz = frag_mz_d[t_i]
            else:
                raw_fmz = dec_eval_map.get(row)
            if raw_fmz is not None:
                cm = (raw_fmz > 0.0) & (((cb >> shifts) & 1) != 0)
                fi = raw_fmz[cm]
            else:
                fi = np.empty((0,), dtype=np.float32)
        else:
            fi = np.empty((0,), dtype=np.float32)
        nc = len(fi)

        hit = False

        # (1) Symmetric MS1 Precursor-Isomer Competition (blocks exact-isomer MS1 envelope stealing)
        cur_ms1 = 0.0
        mb = 0
        if use_ms1:
            cur_ms1 = float(ms1_mz_all[row])
            mb = int(cur_ms1 * 10.0)
            ms1_tol = max(0.005, cur_ms1 * ms1_ppm_scale)
            cos_v = float(cos_raw_all[row])
            if (nc < ms1_isomer_min_clean) or (cos_v < ms1_isomer_min_cos):
                for mbb in (mb - 1, mb, mb + 1):
                    for rbb in (rb - 1, rb, rb + 1):
                        m_owners = ms1_grid.get((mbb, rbb))
                        if not m_owners:
                            continue
                        for o_rt, o_ms1, o_seq in m_owners:
                            if abs(o_rt - rt) <= rt_tol_sec and abs(o_ms1 - cur_ms1) <= ms1_tol and o_seq != seq_i:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        break

        # (2) Symmetric MS2 Co-Eluting Clean-Fragment Competition
        b = int(float(prec_mz_t[t_i]) // 2.0)
        if (not hit) and (nc >= min_shared_clean):
            tol = np.maximum(mz_tol_da, fi * ppm_scale)
            for bb in (b - 1, b, b + 1):
                for rbb in (rb - 1, rb, rb + 1):
                    owners = ms2_grid.get((bb, rbb))
                    if not owners:
                        continue
                    for o_rt, o_f, o_seq in owners:
                        if abs(o_rt - rt) <= rt_tol_sec and o_seq != seq_i:
                            sh = int(np.any(np.abs(fi[:, None] - o_f[None, :]) <= tol[:, None], axis=1).sum())
                            if sh >= min_shared_clean and (nc - sh) < min_unique_clean:
                                hit = True
                                break
                    if hit:
                        break
                if hit:
                    break

        if hit:
            suppressed[row] = True
        elif float(best_score[row]) >= score_owner_cut:
            if nc >= min_shared_clean:
                ms2_grid.setdefault((b, rb), []).append((rt, fi, seq_i))
            if use_ms1 and cur_ms1 > 0.0:
                ms1_grid.setdefault((mb, rb), []).append((rt, cur_ms1, seq_i))

    out_score[suppressed] = -1e9
    out_valid[suppressed] = False
    return out_score, out_valid, suppressed


def run_libfree_pass1_single(
    csrbin_path: Union[str, Path],
    pred_lib: FlatSpectralLibrary,
    chunk_targets: int = 128000,
    rt_half_win_sec: Optional[float] = None,
    keep_qval_thresh: float = 0.15,
    clean_corr_thresh: float = 0.70,
    fallback_cal: Optional[Calibration2DModel] = None,
    device: str = "cuda",
    precomputed_target_folds: Optional[np.ndarray] = None,
    decoy_mode: str = "mutated",
    run_stem: Optional[str] = None,
    fragment_competition: bool = True,
    min_shared_clean: int = 3,
    min_unique_clean: int = 4,
    use_dt_trapz_ms2: bool = True,
    use_apex_7scan_ms1: bool = True,
    min_int_half_scans: int = 1,
) -> LibFreePass1Result:
    """
    Execute chunked VRAM-safe Pass-1 Library-Free GPU search of `pred_lib` (1.5–2.5M
    predicted targets + 1:1 decoys) on one `.csrbin` run.
    """
    import torch
    from .triton_kernels import (
        build_32_features_gpu,
        compute_inv_median_dt,
        launch_triton_ms1_ms2_detail,
        launch_triton_twopass_sketch,
    )

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for chunked Triton library-free search.")

    t_total0 = time.perf_counter()
    timings: Dict[str, float] = {}
    n_lib_total = len(pred_lib.prec_mz)
    run_stem = run_stem if run_stem else Path(csrbin_path).stem

    # 1. Zero-copy mmap .csrbin & upload once to VRAM (kept resident across all chunks!)
    t0 = time.perf_counter()
    with CsrRunView(csrbin_path) as run:
        timings["mmap_ms"] = (time.perf_counter() - t0) * 1000.0
        bbounds = run.bucket_bounds.copy()
        run_rt_min = float(run.ms2_rt.min()) if len(run.ms2_rt) > 0 else 0.0
        run_rt_max = float(run.ms2_rt.max()) if len(run.ms2_rt) > 0 else 480.0
        run_span = max(60.0, run_rt_max - run_rt_min)

        t0 = time.perf_counter()
        bucket_ids = assign_nearest_buckets(pred_lib.prec_mz, bbounds)
        active_mask = (~pred_lib.is_decoy) & (bucket_ids >= 0) & (pred_lib.n_frags >= 4)
        active_orig_idx = np.flatnonzero(active_mask)
        n_active = len(active_orig_idx)
        if n_active == 0:
            raise ValueError(f"No predicted library precursors fall inside {run_stem} isolation buckets.")

        active_lib = replace(pred_lib.slice(active_orig_idx), bucket_id=bucket_ids[active_orig_idx])
        timings["bucket_assign_ms"] = (time.perf_counter() - t0) * 1000.0

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gpu_t = run.to_torch(device=device, pin_host=True)
        torch.cuda.synchronize()
        timings["run_h2d_ms"] = (time.perf_counter() - t0) * 1000.0
        inv_med_ms2_dt = (
            compute_inv_median_dt(gpu_t["ms2_rt"], min_dt=0.05, max_dt=30.0) if use_dt_trapz_ms2 else 1.0
        )
        inv_med_ms1_dt = (
            compute_inv_median_dt(gpu_t["ms1_rt"], min_dt=0.01, max_dt=30.0) if use_apex_7scan_ms1 else 1.0
        )

        # 2. GPU Wide-Window 2D RANSAC Calibration (~0.25 s on RTX 3060)
        t0 = time.perf_counter()
        cal = fit_anchors_gpu_wide_window(
            run,
            gpu_t,
            active_lib,
            fallback_model=fallback_cal,
            device=device,
        )
        torch.cuda.synchronize()
        timings["calibration_ms"] = (time.perf_counter() - t0) * 1000.0

        if rt_half_win_sec is None:
            eff_rt_hw = float(np.clip(5.5 * cal.rt_mad_sec, 12.0, max(60.0, 0.20 * run_span)))
        else:
            eff_rt_hw = float(rt_half_win_sec)

        cal_pred_rt = cal.predict_rt_sec(active_lib.pred_rt)

        # 3. Pre-allocate compact Host RAM buffers (~1 GB for 2M targets + 2M decoys)
        feats_cpu = np.zeros((2 * n_active, 3, 32), dtype=np.float16)
        valid_cpu = np.zeros((2 * n_active, 3), dtype=bool)
        top3_rt_cpu = np.zeros((2 * n_active, 3), dtype=np.float32)

        tgt_rel_u16 = np.zeros((n_active, 3, MAX_FRAGS), dtype=np.uint16)
        tgt_area_sum = np.zeros((n_active, 3), dtype=np.float32)
        all_clean_bits = np.zeros((2 * n_active, 3), dtype=np.uint16)

        bit_weights = (1 << np.arange(MAX_FRAGS, dtype=np.uint16)).reshape(1, 1, MAX_FRAGS)

        ms2_ms_acc = 0.0
        ms1_ms_acc = 0.0
        prep_ms_acc = 0.0
        d2h_ms_acc = 0.0
        n_chunks = (n_active + chunk_targets - 1) // chunk_targets
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)

        # 4. Chunked VRAM-Safe GPU Search (keeps .csrbin resident across all chunks!)
        for c_i in range(n_chunks):
            c_start = c_i * chunk_targets
            c_end = min(n_active, c_start + chunk_targets)
            n_sub = c_end - c_start

            t_p0 = time.perf_counter()
            sub_tgt = replace(
                active_lib.slice(slice(c_start, c_end)),
                pred_rt=cal_pred_rt[c_start:c_end],
            )
            td_chunk = build_1to1_target_decoy_library(sub_tgt, decoy_mode=decoy_mode)
            tiled_lib, grid_meta = build_single_launch_grid(
                td_chunk,
                run.bucket_scan_off,
                run.ms2_rt,
                rt_half_win_sec=eff_rt_hw,
            )
            prep_ms_acc += (time.perf_counter() - t_p0) * 1000.0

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
            # Exact peptide-mass-defect-preserving ±CH2/z (±14.01565 Da / charge) MS1 decoy shift
            # keyed deterministically by global target index (matches MS1-isomer competition bit-for-bit!)
            ch2_step = 14.01565 / torch.clamp(d_chg.float(), min=1.0)
            g_tid_np = np.where(
                tiled_lib.is_decoy,
                c_start + (tiled_lib.precursor_id.astype(np.int64) - n_sub),
                c_start + tiled_lib.precursor_id.astype(np.int64),
            )
            alt_sign = torch.from_numpy(np.where((g_tid_np & 1) == 0, 1.0, -1.0).astype(np.float32)).to(device)
            dec_sign = torch.where(d_pmz < 395.0, 1.0, torch.where(d_pmz > 965.0, -1.0, alt_sign))
            d_pmz_ms1 = torch.where(d_is_dec, d_pmz + dec_sign * ch2_step, d_pmz)

            ev0.record()
            triton_out, _ = launch_triton_twopass_sketch(
                gpu_t,
                d_fmz,
                d_fint,
                d_rt,
                d_b2b,
                d_slo,
                d_shi,
                ppm_tol=cal.ms2_ppm_tol,
                ppm_bias=cal.ms2_ppm_bias,
                rt_half_win_sec=eff_rt_hw,
                int_half_scans=max(int(cal.auto_half_scans), int(min_int_half_scans)),
                use_dt_trapz=use_dt_trapz_ms2,
                inv_median_ms2_dt=inv_med_ms2_dt,
            )
            ev1.record()
            torch.cuda.synchronize()
            ms2_ms_acc += float(ev0.elapsed_time(ev1))

            ev0.record()
            detail_out, _ = launch_triton_ms1_ms2_detail(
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
                inv_median_ms1_dt=inv_med_ms1_dt,
            )
            feats_f16, _ = build_32_features_gpu(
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
                clean_corr_thresh=clean_corr_thresh,
                quant_top_k=3,
            )
            ev1.record()
            torch.cuda.synchronize()
            ms1_ms_acc += float(ev0.elapsed_time(ev1))

            # Scatter valid rows back into deterministic global [0..M-1]=Target, [M..2M-1]=Decoy slots
            t_d0 = time.perf_counter()
            valid_rows = grid_meta["valid_mask"]
            valid_t = torch.from_numpy(valid_rows).to(device)
            loc_pid = tiled_lib.precursor_id[valid_rows].astype(np.int64)
            is_dec_v = tiled_lib.is_decoy[valid_rows]
            g_slot = np.where(is_dec_v, n_active + c_start + (loc_pid - n_sub), c_start + loc_pid)

            rt_v = triton_out["top3_rt_sec"][valid_t].cpu().numpy()
            feats_cpu[g_slot] = feats_f16[valid_t].cpu().numpy()
            top3_rt_cpu[g_slot] = rt_v
            valid_cpu[g_slot] = rt_v > 0.0

            # Symmetric clean-fragment bitmask for BOTH Targets & Decoys (enables symmetric peak competition!)
            v_areas = triton_out["top3_frag_areas"][valid_t]
            v_corrs = triton_out["top3_frag_corr"][valid_t]
            v_clean = ((v_areas > 0.0) & (v_corrs.float() >= clean_corr_thresh)).cpu().numpy()
            all_clean_bits[g_slot] = (v_clean.astype(np.uint16) * bit_weights).sum(axis=2, dtype=np.uint16)
            del v_areas, v_corrs, v_clean

            # Compact empirical Target fragment spectra (uint16 L1-normalized)
            tgt_valid_rows = valid_rows & (~tiled_lib.is_decoy)
            if np.any(tgt_valid_rows):
                tgt_t = torch.from_numpy(tgt_valid_rows).to(device)
                t_loc_pid = tiled_lib.precursor_id[tgt_valid_rows].astype(np.int64)
                t_slot = c_start + t_loc_pid
                t_areas = triton_out["top3_frag_areas"][tgt_t]  # [n_sub, 3, 12] f32
                asum = t_areas.sum(dim=2)                       # [n_sub, 3]
                rel = torch.where(asum[:, :, None] > 0.0, t_areas / torch.clamp(asum[:, :, None], min=1e-12), 0.0)
                rel_u16_np = torch.clamp(torch.round(rel * 65535.0), 0.0, 65535.0).to(torch.int32).cpu().numpy().astype(np.uint16)

                tgt_rel_u16[t_slot] = rel_u16_np
                tgt_area_sum[t_slot] = asum.cpu().numpy()
                del tgt_t, t_areas, asum, rel

            d2h_ms_acc += (time.perf_counter() - t_d0) * 1000.0

            del (
                d_fmz,
                d_fint,
                d_rt,
                d_pmz,
                d_chg,
                d_plen,
                d_ent,
                d_nf,
                d_bkt,
                d_b2b,
                d_slo,
                d_shi,
                d_is_dec,
                d_pmz_ms1,
                triton_out,
                detail_out,
                feats_f16,
                valid_t,
            )

        timings["chunk_prep_ms"] = prep_ms_acc
        timings["ms2_kernel_ms"] = ms2_ms_acc
        timings["ms1_detail_feat_ms"] = ms1_ms_acc
        timings["d2h_pack_ms"] = d2h_ms_acc

        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        del gpu_t
        torch.cuda.empty_cache()

    # 5. Streaming Sequence-Grouped 3-Fold GPU MLP across ALL 2 * n_active precursors jointly
    t0 = time.perf_counter()
    is_decoy_all = np.concatenate([np.zeros((n_active,), dtype=bool), np.ones((n_active,), dtype=bool)])
    seq_t = active_lib.stripped_seq if active_lib.stripped_seq is not None else active_lib.precursor_str_ids
    group_keys_all = np.concatenate([seq_t, seq_t])
    pg_t = active_lib.protein_group if active_lib.protein_group is not None else np.full((n_active,), "", dtype=object)
    pg_d = np.array([f"DECOY_{p}" if p else "" for p in pg_t], dtype=object)
    pg_all = np.concatenate([pg_t, pg_d])
    proto_t = active_lib.proteotypic if active_lib.proteotypic is not None else np.ones((n_active,), dtype=bool)
    proto_all = np.concatenate([proto_t, proto_t])

    fold_ids_all = None
    if precomputed_target_folds is not None and len(precomputed_target_folds) == n_lib_total:
        f_act = precomputed_target_folds[active_orig_idx]
        fold_ids_all = np.concatenate([f_act, f_act])

    fdr = score_3fold_gpu_mlp_fdr(
        feats_cpu,
        valid_cpu,
        is_decoy_all,
        group_keys_all,
        pg_all,
        proto_all,
        bootstrap_rt_tol_sec=max(6.0, 2.5 * cal.rt_mad_sec),
        device=device,
        precomputed_fold_ids=fold_ids_all,
        compute_pg_fdr=not fragment_competition,
    )
    torch.cuda.synchronize()
    timings["mlp_fdr_ms"] = (time.perf_counter() - t0) * 1000.0
    peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated() / (1024**3))

    # 5b. Symmetric Co-Eluting Clean-Fragment Competition (kills stolen-fragment chimeric shadows!)
    all_valid_any = valid_cpu.any(axis=1)
    best_score_all = fdr.best_score
    best_rank_all = fdr.best_rank
    prec_qval_all = fdr.precursor_qval
    n_precs_1pct = fdr.n_precursors_1pct
    n_decs_1pct = fdr.n_decoys_1pct
    n_prots_1pct = fdr.n_proteins_1pct
    n_dprots_1pct = fdr.n_decoy_proteins_1pct

    if fragment_competition:
        t_c0 = time.perf_counter()
        row_arange_all = np.arange(2 * n_active, dtype=np.int64)
        best_rt_all = top3_rt_cpu[row_arange_all, best_rank_all]
        best_cbits_all = all_clean_bits[row_arange_all, best_rank_all]
        best_cos_all = feats_cpu[row_arange_all, best_rank_all, int(FeatureIdx.COSINE_RAW)].astype(np.float32)

        # Deterministic actual MS1 query m/z for both Targets & paired ±CH2/z Decoys
        t_pmz = active_lib.prec_mz.astype(np.float32, copy=False)
        t_ch2 = 14.01565 / np.maximum(active_lib.charge.astype(np.float32), 1.0)
        t_alt = np.where((np.arange(n_active, dtype=np.int64) & 1) == 0, 1.0, -1.0).astype(np.float32)
        t_sgn = np.where(t_pmz < 395.0, 1.0, np.where(t_pmz > 965.0, -1.0, t_alt)).astype(np.float32)
        d_pmz_actual = (t_pmz + t_sgn * t_ch2).astype(np.float32)
        ms1_mz_all = np.concatenate([t_pmz, d_pmz_actual])

        def _dec_fb(t_idx_sub: np.ndarray) -> np.ndarray:
            has_meta = (
                (active_lib.frag_type is not None)
                and (active_lib.frag_num is not None)
                and (active_lib.frag_chg is not None)
            )
            return compute_decoy_frag_mz(
                active_lib.frag_mz[t_idx_sub],
                active_lib.n_frags[t_idx_sub],
                seq_t[t_idx_sub],
                frag_type=active_lib.frag_type[t_idx_sub] if has_meta else None,
                frag_num=active_lib.frag_num[t_idx_sub] if has_meta else None,
                frag_chg=active_lib.frag_chg[t_idx_sub] if has_meta else None,
                decoy_mode=decoy_mode,
            )

        best_score_all, all_valid_any, sup_mask = apply_symmetric_clean_fragment_competition(
            best_score_all,
            all_valid_any,
            is_decoy_all,
            best_rt_all,
            active_lib.prec_mz,
            active_lib.frag_mz,
            active_lib.decoy_frag_mz,
            best_cbits_all,
            seq_t,
            min_shared_clean=min_shared_clean,
            min_unique_clean=min_unique_clean,
            decoy_fallback_fn=_dec_fb,
            ms1_mz_all=ms1_mz_all,
            cos_raw_all=best_cos_all,
        )
        if np.any(sup_mask):
            prec_qval_all = compute_tdc_qvalues(best_score_all, is_decoy_all, all_valid_any)
            n_precs_1pct = int(np.sum((~is_decoy_all) & all_valid_any & (prec_qval_all <= 0.01)))
            n_decs_1pct = int(np.sum(is_decoy_all & all_valid_any & (prec_qval_all <= 0.01)))
        _, n_prots_1pct, n_dprots_1pct = compute_picked_protein_fdr(
            best_score_all,
            is_decoy_all,
            all_valid_any,
            pg_all,
            proto_all,
            stripped_seq=group_keys_all,
        )
        timings["frag_comp_ms"] = (time.perf_counter() - t_c0) * 1000.0
        timings["frag_comp_suppressed"] = float(np.sum(sup_mask))

    # 6. Pack compact Pass-1 result (keep full target/decoy scores + promising Target empirical evidence)
    t_valid_any = all_valid_any[:n_active]
    d_valid_any = all_valid_any[n_active:]

    target_scores = np.full((n_lib_total,), -1e9, dtype=np.float32)
    decoy_scores = np.full((n_lib_total,), -1e9, dtype=np.float32)
    target_seen = np.zeros((n_lib_total,), dtype=bool)
    decoy_seen = np.zeros((n_lib_total,), dtype=bool)

    target_scores[active_orig_idx] = best_score_all[:n_active]
    decoy_scores[active_orig_idx] = best_score_all[n_active:]
    target_seen[active_orig_idx] = t_valid_any
    decoy_seen[active_orig_idx] = d_valid_any

    t_qval = prec_qval_all[:n_active]
    t_best_r = best_rank_all[:n_active]
    t_best_s = best_score_all[:n_active]

    keep_det = t_valid_any & (t_qval <= keep_qval_thresh)
    det_loc = np.flatnonzero(keep_det)
    det_r = t_best_r[det_loc]

    det_obs_rt = top3_rt_cpu[det_loc, det_r].astype(np.float32)
    det_cal_irt = np.where(
        det_obs_rt > 0.0,
        np.interp(det_obs_rt, cal.rt_knots_obs_sec, cal.rt_knots_lib),
        active_lib.pred_rt[det_loc],
    ).astype(np.float32)

    tgt_clean_bits = all_clean_bits[:n_active]

    timings["total_ms"] = (time.perf_counter() - t_total0) * 1000.0

    return LibFreePass1Result(
        run_stem=run_stem,
        calibration=cal,
        rt_half_win_sec=eff_rt_hw,
        n_lib_total=n_lib_total,
        n_active_targets=n_active,
        n_precursors_1pct=n_precs_1pct,
        n_decoys_1pct=n_decs_1pct,
        n_proteins_1pct=n_prots_1pct,
        n_decoy_proteins_1pct=n_dprots_1pct,
        target_scores=target_scores,
        decoy_scores=decoy_scores,
        target_seen=target_seen,
        decoy_seen=decoy_seen,
        det_lib_idx=active_orig_idx[det_loc].astype(np.int32),
        det_qval=t_qval[det_loc].astype(np.float32),
        det_score=t_best_s[det_loc].astype(np.float32),
        det_cal_irt=det_cal_irt,
        det_obs_rt_sec=det_obs_rt,
        det_area_sum=tgt_area_sum[det_loc, det_r].astype(np.float32),
        det_rel_u16=tgt_rel_u16[det_loc, det_r, :],
        det_clean_bits=tgt_clean_bits[det_loc, det_r],
        timings_ms=timings,
        peak_vram_gb=round(peak_vram_gb, 3),
    )


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(weights[order], 1e-6)
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1], side="left"))
    return float(v[min(idx, len(v) - 1)])


def distill_empirical_library(
    pred_lib: FlatSpectralLibrary,
    pass1_results: Sequence[LibFreePass1Result],
    out_parquet: Union[str, Path],
    distill_fdr: float = 0.01,
    require_pg_fdr: bool = True,
    stratify_pg_fdr: bool = True,
    min_clean_emp_frags_pure: int = 4,
    apply_parsimony: bool = True,
) -> EmpiricalDistillResult:
    """
    Distill 1 or K Pass-1 library-free GPU search results into a compact, run-calibrated
    empirical spectral library (`rtdia_empirical.parquet`) with ZERO DIA-NN dependency:
      1. Exact Global 1% Precursor FDR & 1% Picked-Protein FDR across all K Pass-1 runs
         (reduces cleanly to exact single-run 1% FDR when `K == 1`).
      2. Intensity-weighted median calibrated `iRT` across confident detections.
      3. Clean-fragment-masked empirical relative intensities (rejecting chimeric spikes
         with `r < 0.70`), smooth fallback blending when `< 4` clean ions, and descending
         re-sorting of all 12 transition columns (`frag_mz, frag_int, frag_type, frag_num, frag_chg`)
         so Stage 1/2 Top-3 LOO quant always targets the strongest empirical ions!
      4. Occam's Razor parsimony on shared peptides while preserving conservative `Proteotypic`.
    """
    t0 = time.perf_counter()
    n_runs = len(pass1_results)
    if n_runs == 0:
        raise ValueError("No Pass-1 results supplied to distill_empirical_library.")

    n_lib = len(pred_lib.prec_mz)
    for res in pass1_results:
        if res.n_lib_total != n_lib:
            raise ValueError(f"Library length mismatch: pred_lib={n_lib}, run {res.run_stem}={res.n_lib_total}")

    # 1. Symmetric Global Best-Run Target-Decoy Evidence across K Pass-1 runs
    # CRITICAL: Use exact Best-Run (`max_r score_{p,r}`), NEVER summing correlated replicates!
    # Summing across K identical-proteome runs multiplies systematic chimeric-mimic decoys by Kx,
    # whereas `max_r score_{p,r}` stays strictly calibrated on the unified q99.5 decoy-tail scale!
    t_max = np.full((n_lib,), -1e9, dtype=np.float32)
    d_max = np.full((n_lib,), -1e9, dtype=np.float32)
    t_seen = np.zeros((n_lib,), dtype=bool)
    d_seen = np.zeros((n_lib,), dtype=bool)

    for res in pass1_results:
        ts = res.target_seen
        ds = res.decoy_seen
        t_seen |= ts
        d_seen |= ds
        t_max = np.where(ts, np.maximum(t_max, res.target_scores), t_max)
        d_max = np.where(ds, np.maximum(d_max, res.decoy_scores), d_max)

    t_global = np.where(t_seen, t_max, -1e9).astype(np.float32)
    d_global = np.where(d_seen, d_max, -1e9).astype(np.float32)

    all_scores = np.concatenate([t_global, d_global])
    all_decoy = np.concatenate([np.zeros((n_lib,), dtype=bool), np.ones((n_lib,), dtype=bool)])
    all_seen = np.concatenate([t_seen, d_seen])

    pg_t = pred_lib.protein_group if pred_lib.protein_group is not None else np.full((n_lib,), "", dtype=object)
    pg_d = np.array([f"DECOY_{p}" if p else "" for p in pg_t], dtype=object)
    proto_t = pred_lib.proteotypic if pred_lib.proteotypic is not None else np.ones((n_lib,), dtype=bool)
    seq_t = pred_lib.stripped_seq if pred_lib.stripped_seq is not None else pred_lib.precursor_str_ids

    global_qval = compute_tdc_qvalues(all_scores, all_decoy, all_seen)
    pg_qval_map, n_pg_1pct, n_dpg_1pct = compute_picked_protein_fdr(
        all_scores,
        all_decoy,
        all_seen,
        np.concatenate([pg_t, pg_d]),
        np.concatenate([proto_t, proto_t]),
        stripped_seq=np.concatenate([seq_t, seq_t]),
        stratify_by_peptide_count=bool(stratify_pg_fdr),
    )

    tgt_qval = global_qval[:n_lib]
    prec_pass = t_seen & (tgt_qval <= distill_fdr)
    if require_pg_fdr and pg_qval_map:
        # Strict Pass-1 1% Protein-Group Gate: prevents unverified single-hit false-positive
        # proteins from getting baked into `rtdia_empirical.parquet` and double-dipped in Pass 2!
        pass_pgs = {pg for pg, q in pg_qval_map.items() if q <= distill_fdr}
        pg_ok = np.zeros((n_lib,), dtype=bool)
        for i in np.flatnonzero(prec_pass):
            pg_str = str(pg_t[i])
            if not pg_str:
                continue
            if proto_t[i]:
                pg_ok[i] = pg_str in pass_pgs
            else:
                # Shared peptides allowed only if at least one member protein passed 1% PG FDR
                pg_ok[i] = any(p in pass_pgs for p in pg_str.split(";"))
        selected_idx = np.flatnonzero(prec_pass & pg_ok)
    else:
        selected_idx = np.flatnonzero(prec_pass)
    n_sel = len(selected_idx)
    if n_sel == 0:
        raise RuntimeError(
            f"Empirical distillation found 0 precursors passing global {100*distill_fdr:.1f}% FDR across {n_runs} runs."
        )

    # Map global pred_lib index -> compact selected index [0..n_sel-1]
    lib_to_sel = np.full((n_lib,), -1, dtype=np.int32)
    lib_to_sel[selected_idx] = np.arange(n_sel, dtype=np.int32)

    # 2. Gather per-run empirical detections for selected precursors
    obs_irts: List[List[float]] = [[] for _ in range(n_sel)]
    obs_wts: List[List[float]] = [[] for _ in range(n_sel)]
    obs_rels: List[List[np.ndarray]] = [[] for _ in range(n_sel)]
    obs_bits: List[List[int]] = [[] for _ in range(n_sel)]

    for res in pass1_results:
        sel_rows = lib_to_sel[res.det_lib_idx]
        hit = np.flatnonzero(sel_rows >= 0)
        for pos in hit:
            sr = int(sel_rows[pos])
            wt = float(np.log2(1.0 + max(0.0, float(res.det_area_sum[pos]))))
            if wt <= 0.0:
                wt = 1.0
            # Upweight strictly <= 1% single-run confident detections over 1-5% borderline hits
            if float(res.det_qval[pos]) <= distill_fdr:
                wt *= 2.0
            obs_irts[sr].append(float(res.det_cal_irt[pos]))
            obs_wts[sr].append(wt)
            obs_rels[sr].append(res.det_rel_u16[pos].astype(np.float32) * (1.0 / 65535.0))
            obs_bits[sr].append(int(res.det_clean_bits[pos]))

    # 3. Distill empirical iRT & clean empirical fragment intensities (re-sorted descending!)
    emp_lib = pred_lib.slice(selected_idx)
    emp_rt = emp_lib.pred_rt.copy()
    emp_fmz = emp_lib.frag_mz.copy()
    emp_fint = emp_lib.frag_int.copy()
    emp_ft = (
        emp_lib.frag_type.copy()
        if emp_lib.frag_type is not None
        else np.zeros((n_sel, MAX_FRAGS), dtype=np.int8)
    )
    emp_fn = (
        emp_lib.frag_num.copy()
        if emp_lib.frag_num is not None
        else np.zeros((n_sel, MAX_FRAGS), dtype=np.int16)
    )
    emp_fc = (
        emp_lib.frag_chg.copy()
        if emp_lib.frag_chg is not None
        else np.ones((n_sel, MAX_FRAGS), dtype=np.int8)
    )
    emp_nf = emp_lib.n_frags.copy()

    clean_frag_counts = np.zeros((n_sel,), dtype=np.int32)

    for sr in range(n_sel):
        if not obs_irts[sr]:
            continue
        w_arr = np.asarray(obs_wts[sr], dtype=np.float64)
        rt_arr = np.asarray(obs_irts[sr], dtype=np.float64)
        emp_rt[sr] = np.float32(_weighted_median(rt_arr, w_arr))

        rel_mat = np.vstack(obs_rels[sr])  # [K_obs, 12]
        bits_arr = np.asarray(obs_bits[sr], dtype=np.uint16)  # [K_obs]
        pred_w = emp_lib.frag_int[sr].astype(np.float64)
        pred_m = emp_lib.frag_mz[sr]

        new_w = np.zeros((MAX_FRAGS,), dtype=np.float64)
        n_clean_emp = 0
        for f in range(MAX_FRAGS):
            if pred_m[f] <= 0.0:
                continue
            col_r = rel_mat[:, f]
            clean_m = ((bits_arr >> f) & 1).astype(bool) & (col_r > 0.0)
            if np.any(clean_m):
                new_w[f] = _weighted_median(col_r[clean_m], w_arr[clean_m])
                n_clean_emp += 1
            else:
                pos_m = col_r > 0.0
                if np.any(pos_m):
                    new_w[f] = 0.25 * _weighted_median(col_r[pos_m], w_arr[pos_m])

        clean_frag_counts[sr] = n_clean_emp
        s_new = float(new_w.sum())
        if s_new > 0.0:
            new_norm = new_w / s_new
            if n_clean_emp >= min_clean_emp_frags_pure:
                final_w = new_norm
            else:
                # Smooth empirical-predicted shrinkage for sparse low-abundance ions
                final_w = 0.5 * new_norm + 0.5 * pred_w
                s_f = float(final_w.sum())
                if s_f > 0.0:
                    final_w /= s_f
        else:
            final_w = pred_w

        # Re-sort fragments descending by empirical weight so frag_00..02 are always the Top-3!
        active_f = (pred_m > 0.0) & (final_w > 0.0)
        order = np.argsort(np.where(active_f, final_w, -1.0))[::-1]
        k_keep = int(active_f.sum())
        emp_nf[sr] = k_keep
        emp_fmz[sr] = np.where(np.arange(MAX_FRAGS) < k_keep, emp_fmz[sr][order], 0.0)
        w_ord = np.where(np.arange(MAX_FRAGS) < k_keep, final_w[order], 0.0)
        s_ord = float(w_ord.sum())
        emp_fint[sr] = (w_ord / s_ord if s_ord > 0.0 else w_ord).astype(np.float32)
        emp_ft[sr] = np.where(np.arange(MAX_FRAGS) < k_keep, emp_ft[sr][order], 0).astype(np.int8)
        emp_fn[sr] = np.where(np.arange(MAX_FRAGS) < k_keep, emp_fn[sr][order], 0).astype(np.int16)
        emp_fc[sr] = np.where(np.arange(MAX_FRAGS) < k_keep, emp_fc[sr][order], 1).astype(np.int8)

    # 4. Occam's Razor parsimony on shared peptides (strictly preserves conservative Proteotypic!)
    emp_pg = emp_lib.protein_group.copy() if emp_lib.protein_group is not None else np.full((n_sel,), "", dtype=object)
    emp_proto = emp_lib.proteotypic.copy() if emp_lib.proteotypic is not None else np.ones((n_sel,), dtype=bool)
    if apply_parsimony:
        evidenced_prots = {str(emp_pg[i]) for i in range(n_sel) if emp_proto[i] and str(emp_pg[i])}
        for i in range(n_sel):
            if not emp_proto[i]:
                parts = [p for p in str(emp_pg[i]).split(";") if p]
                ev_sub = [p for p in parts if p in evidenced_prots]
                if ev_sub:
                    emp_pg[i] = ";".join(sorted(ev_sub))

    distilled_lib = FlatSpectralLibrary(
        precursor_str_ids=emp_lib.precursor_str_ids,
        precursor_id=np.arange(n_sel, dtype=np.uint32),
        is_decoy=np.zeros((n_sel,), dtype=bool),
        prec_mz=emp_lib.prec_mz,
        charge=emp_lib.charge,
        pep_len=emp_lib.pep_len,
        pred_rt=emp_rt,
        frag_mz=emp_fmz,
        frag_int=emp_fint,
        n_frags=emp_nf,
        lib_entropy=compute_spectral_entropy(emp_fint),
        bucket_id=np.zeros((n_sel,), dtype=np.int32),
        protein_group=emp_pg,
        genes=emp_lib.genes,
        proteotypic=emp_proto,
        stripped_seq=emp_lib.stripped_seq,
        frag_type=emp_ft,
        frag_num=emp_fn,
        frag_chg=emp_fc,
    )

    extra_meta = {
        "source": "RT-GPU-DIA-Empirical-Distilled",
        "n_pass1_runs": n_runs,
        "distill_fdr": float(distill_fdr),
        "n_precursors": n_sel,
        "n_proteins_1pct": n_pg_1pct,
        "pass1_run_stems": [r.run_stem for r in pass1_results[:20]],
    }
    out_p = save_rtdia_parquet_library(distilled_lib, out_parquet, extra_metadata=extra_meta)
    size_mb = out_p.stat().st_size / (1024**2)
    dt = time.perf_counter() - t0
    med_clean = float(np.median(clean_frag_counts)) if len(clean_frag_counts) else 0.0

    print(
        f"[Empirical Distill Complete in {dt:.2f} s] {n_sel:,} empirical precursors / "
        f"{n_pg_1pct:,} 1% PGs (median {med_clean:.1f} clean emp frags/prec) -> {out_p} ({size_mb:.1f} MB ZSTD)"
    )
    return EmpiricalDistillResult(
        library_path=out_p,
        n_runs_used=n_runs,
        n_precursors_distilled=n_sel,
        n_proteins_1pct=n_pg_1pct,
        n_decoy_proteins_1pct=n_dpg_1pct,
        median_clean_emp_frags=med_clean,
        file_mb=round(size_mb, 2),
        distill_s=round(dt, 2),
    )
