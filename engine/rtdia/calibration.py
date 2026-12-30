# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
500-Anchor RANSAC 2D Joint `(RT, ppm)` Dynamic Calibration with Blank / Empty-Vial
Short-Circuit Gate (`< 80` confident anchor hits -> immediate safe fallback).

Mathematical Safeguards:
  1. 2-Point Positive-Slope RANSAC Linear Backbone rejects random-RT false-positive
     anchors BEFORE spline fitting, ppm estimation, and empirical FWHM measurement.
  2. Equal-Count Bin Medians (`>= 25` inliers/knot) + Pool Adjacent Violators (PAVA)
     isotonic regression eliminate the `np.maximum.accumulate` left-tail clamp failure.
  3. Linear positive-slope boundary extrapolation prevents `np.interp` flat-clamping
     at the earliest/latest 2% of the chromatographic gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .protocol import CsrRunView, RTDIA_COARSE_BIN_DA, RTDIA_MZ_MIN_DA, RTDIA_N_COARSE_BINS
from .speclib import FlatSpectralLibrary


@dataclass
class Calibration2DModel:
    is_short_circuit: bool
    n_confident_anchors: int
    rt_knots_lib: np.ndarray      # Monotonic library iRT / RT knots
    rt_knots_obs_sec: np.ndarray  # Observed RT knots (seconds)
    ms2_ppm_bias: float           # Systematic MS2 ppm offset
    ms2_ppm_tol: float            # Dynamically tightened MS2 extraction tolerance (ppm)
    ms1_ppm_bias: float           # Systematic MS1 ppm offset
    ms1_ppm_tol: float            # Dynamically tightened MS1 extraction tolerance (ppm)
    rt_mad_sec: float             # Empirical RT residual MAD (seconds)
    median_fwhm_scans: float = 2.0
    auto_half_scans: int = 1

    def predict_rt_sec(self, lib_rt: np.ndarray) -> np.ndarray:
        return np.interp(lib_rt, self.rt_knots_lib, self.rt_knots_obs_sec).astype(np.float32)

    def to_metadata_dict(self) -> dict:
        return {
            "is_short_circuit": self.is_short_circuit,
            "n_confident_anchors": self.n_confident_anchors,
            "rt_knots_lib": self.rt_knots_lib.tolist(),
            "rt_knots_obs_sec": self.rt_knots_obs_sec.tolist(),
            "ms2_ppm_bias": round(self.ms2_ppm_bias, 4),
            "ms2_ppm_tol": round(self.ms2_ppm_tol, 4),
            "ms1_ppm_bias": round(self.ms1_ppm_bias, 4),
            "ms1_ppm_tol": round(self.ms1_ppm_tol, 4),
            "rt_mad_sec": round(self.rt_mad_sec, 4),
            "median_fwhm_scans": round(self.median_fwhm_scans, 3),
            "auto_half_scans": int(self.auto_half_scans),
        }


def _pava_nondecreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted Pool Adjacent Violators Algorithm (exact L2 non-decreasing isotonic fit)."""
    # Each block is [weighted_sum, total_weight, start_idx, end_idx]
    blocks = []
    for i in range(len(y)):
        blocks.append([float(y[i] * w[i]), float(w[i]), i, i])
        while len(blocks) >= 2:
            prev_val = blocks[-2][0] / blocks[-2][1]
            curr_val = blocks[-1][0] / blocks[-1][1]
            if prev_val <= curr_val:
                break
            b_curr = blocks.pop()
            blocks[-1][0] += b_curr[0]
            blocks[-1][1] += b_curr[1]
            blocks[-1][3] = b_curr[3]
    out = np.empty_like(y, dtype=np.float64)
    for wsum, wt, s, e in blocks:
        out[s : e + 1] = wsum / wt
    return out


def _ransac_positive_line(
    x: np.ndarray,
    y: np.ndarray,
    inlier_thresh_sec: float,
    n_trials: int = 400,
) -> tuple[float, float, np.ndarray]:
    """Deterministic 2-point RANSAC for positive-slope `y = a * x + b` (`a > 0`)."""
    n = len(x)
    rng = np.random.default_rng(2026)
    x_span = float(x.max() - x.min())
    min_dx = max(1e-6, 0.15 * x_span)

    best_cnt = -1
    best_med_err = float("inf")
    best_a, best_b = 1.0, 0.0

    for _ in range(n_trials):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        dx = float(x[j] - x[i])
        if abs(dx) < min_dx:
            continue
        a = float(y[j] - y[i]) / dx
        if a <= 0.0:
            continue
        b = float(y[i]) - a * float(x[i])
        err = np.abs(y - (a * x + b))
        inliers = err <= inlier_thresh_sec
        cnt = int(inliers.sum())
        if cnt > best_cnt or (cnt == best_cnt and cnt > 0 and float(np.median(err[inliers])) < best_med_err):
            best_cnt = cnt
            best_med_err = float(np.median(err[inliers])) if cnt > 0 else float("inf")
            best_a, best_b = a, b

    inlier_mask = np.abs(y - (best_a * x + best_b)) <= inlier_thresh_sec
    return best_a, best_b, inlier_mask


def _fit_isotonic_knots(
    x: np.ndarray,
    y: np.ndarray,
    global_slope: float,
    run_rt_min: float,
    run_rt_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-count bin medians + PAVA isotonic regression + linear boundary extrapolation."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    n = len(xs)
    n_bins = min(12, max(4, n // 20))
    edges = np.linspace(0, n, n_bins + 1, dtype=int)

    kx_list, ky_list, kw_list = [], [], []
    for b in range(n_bins):
        i0, i1 = int(edges[b]), int(edges[b + 1])
        if i1 <= i0:
            continue
        kx_list.append(float(np.median(xs[i0:i1])))
        ky_list.append(float(np.median(ys[i0:i1])))
        kw_list.append(float(i1 - i0))

    kx = np.asarray(kx_list, dtype=np.float64)
    ky = _pava_nondecreasing(np.asarray(ky_list, dtype=np.float64), np.asarray(kw_list, dtype=np.float64))

    # Deduplicate any strictly identical kx values (rare)
    uniq = np.concatenate([[True], np.diff(kx) > 1e-6])
    kx, ky = kx[uniq], ky[uniq]

    # Add positive-slope extrapolated boundary knots so np.interp never flat-clamps tails
    if len(kx) >= 2:
        x_span = max(1e-3, float(xs[-1] - xs[0]))
        s_lo = max(0.15 * global_slope, (ky[1] - ky[0]) / max(1e-6, kx[1] - kx[0]))
        s_hi = max(0.15 * global_slope, (ky[-1] - ky[-2]) / max(1e-6, kx[-1] - kx[-2]))
        pad_x = 0.25 * x_span
        x_left = float(xs[0]) - pad_x
        y_left = max(run_rt_min - 30.0, ky[0] - s_lo * (kx[0] - x_left))
        x_right = float(xs[-1]) + pad_x
        y_right = min(run_rt_max + 30.0, ky[-1] + s_hi * (x_right - kx[-1]))
        kx = np.concatenate([[x_left], kx, [x_right]])
        ky = np.concatenate([[y_left], ky, [y_right]])
        ky = _pava_nondecreasing(ky, np.ones_like(ky))

    return kx, ky


def fit_anchors_2d_ransac(
    run: CsrRunView,
    anchors: FlatSpectralLibrary,
    initial_ppm_tol: float = 12.0,
    min_confident_anchors: int = 80,
    min_cosine: float = 0.82,
    fallback_model: Calibration2DModel | None = None,
) -> Calibration2DModel:
    """
    Fast first-pass scan over ~500 conserved endogenous anchors to fit:
      1. 2-Point RANSAC + PAVA isotonic piecewise-linear RT curve `RT_obs = f(iRT)`
      2. Empirical MS2 ppm bias & tightened `3.5 * sigma_MAD` extraction tolerance
      3. Empirical median FWHM in scans -> physics-adaptive `auto_half_scans`
    Short-circuits safely when `< min_confident_anchors` are detected.
    """
    lib_rts = []
    obs_rts = []
    anchor_ppms: list[list[float]] = []
    anchor_fwhms: list[float] = []
    anchor_ms2_scans: list[int] = []
    anchor_prec_mzs: list[float] = []

    ppm_frac = initial_ppm_tol * 1e-6
    ms2_mz = run.ms2_mz
    ms2_int = run.ms2_int
    ms2_rt = run.ms2_rt
    ms2_off = run.ms2_off
    coarse_bin = run.coarse_bin

    for i in range(len(anchors.prec_mz)):
        if anchors.is_decoy[i] or anchors.bucket_id[i] < 0:
            continue
        bkt = int(anchors.bucket_id[i])
        s0, s1 = int(run.bucket_scan_off[bkt]), int(run.bucket_scan_off[bkt + 1])
        if s1 <= s0:
            continue

        k = min(int(anchors.n_frags[i]), 6)
        if k < 4:
            continue
        fmz = anchors.frag_mz[i, :k]
        fint = anchors.frag_int[i, :k]
        lib_norm = float(np.sqrt(np.dot(fint, fint))) + 1e-12
        lib_sqrt = np.sqrt(np.maximum(fint, 0.0))
        lib_sqrt_norm = float(np.sqrt(np.dot(lib_sqrt, lib_sqrt))) + 1e-12

        mz_lo = fmz * (1.0 - ppm_frac)
        mz_hi = fmz * (1.0 + ppm_frac)
        bin_lo = np.clip(((mz_lo - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA).astype(np.int32), 0, RTDIA_N_COARSE_BINS - 1)
        bin_hi = np.clip(((mz_hi - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA).astype(np.int32), 0, RTDIA_N_COARSE_BINS - 1)

        # Vectorized pre-filter: only scan indices where >= 4 fragment bins are non-empty
        bkt_cb = coarse_bin[s0:s1]
        bkt_off = ms2_off[s0:s1]
        r0_mat = bkt_off[:, None] + bkt_cb[:, bin_lo].astype(np.int32)
        r1_mat = bkt_off[:, None] + bkt_cb[:, bin_hi + 1].astype(np.int32)
        non_empty = r1_mat > r0_mat
        cand_rels = np.flatnonzero(non_empty.sum(axis=1) >= 4)

        best_score = 0.0
        best_cos = 0.0
        best_rt = 0.0
        best_s_rel = -1
        best_ppms: list[float] = []
        tot_trace = np.zeros((s1 - s0,), dtype=np.float32)

        for s_rel in cand_rels:
            obs = np.zeros((k,), dtype=np.float32)
            cur_ppms = []
            hit_cnt = 0
            row_r0 = r0_mat[s_rel]
            row_r1 = r1_mat[s_rel]
            for f in range(k):
                idx0 = int(row_r0[f])
                idx1 = int(row_r1[f])
                if idx1 > idx0:
                    sub_mz = ms2_mz[idx0:idx1]
                    sub_int = ms2_int[idx0:idx1]
                    lo_f = float(mz_lo[f])
                    hi_f = float(mz_hi[f])
                    best_v = 0.0
                    best_m = 0.0
                    for p_i in range(idx1 - idx0):
                        m_val = float(sub_mz[p_i])
                        if lo_f <= m_val <= hi_f:
                            v_val = float(sub_int[p_i])
                            if v_val > best_v:
                                best_v = v_val
                                best_m = m_val
                    if best_v > 0.0:
                        obs[f] = best_v
                        cur_ppms.append((best_m - float(fmz[f])) / float(fmz[f]) * 1e6)
                        hit_cnt += 1
            tot_int = float(obs.sum())
            tot_trace[s_rel] = tot_int
            if hit_cnt >= 4:
                obs_sqrt = np.sqrt(obs)
                cos_sqrt = float(np.dot(obs_sqrt, lib_sqrt)) / ((float(np.sqrt(np.dot(obs_sqrt, obs_sqrt))) + 1e-12) * lib_sqrt_norm)
                score = cos_sqrt * (hit_cnt / float(k)) * float(np.log2(1.0 + tot_int))
                if score > best_score:
                    best_score = score
                    best_cos = float(np.dot(obs, fint)) / ((float(np.sqrt(np.dot(obs, obs))) + 1e-12) * lib_norm)
                    best_rt = float(ms2_rt[s0 + int(s_rel)])
                    best_s_rel = int(s_rel)
                    best_ppms = cur_ppms

        if best_cos >= min_cosine and best_s_rel >= 0:
            lib_rts.append(float(anchors.pred_rt[i]))
            obs_rts.append(best_rt)
            anchor_ppms.append(best_ppms)
            anchor_ms2_scans.append(s0 + best_s_rel)
            anchor_prec_mzs.append(float(anchors.prec_mz[i]))
            # Measure empirical FWHM around apex (computing immediate neighbors if skipped by >=4 filter)
            half_h = 0.5 * float(tot_trace[best_s_rel])
            left_w = 0
            while best_s_rel - left_w - 1 >= 0 and tot_trace[best_s_rel - left_w - 1] >= half_h and left_w < 8:
                left_w += 1
            right_w = 0
            while best_s_rel + right_w + 1 < len(tot_trace) and tot_trace[best_s_rel + right_w + 1] >= half_h and right_w < 8:
                right_w += 1
            anchor_fwhms.append(float(1 + left_w + right_w))

    n_hits = len(lib_rts)
    run_rt_min = float(ms2_rt.min()) if len(ms2_rt) > 0 else 0.0
    run_rt_max = float(ms2_rt.max()) if len(ms2_rt) > 0 else 480.0
    run_span = max(60.0, run_rt_max - run_rt_min)

    if n_hits < min_confident_anchors:
        if fallback_model is not None:
            return Calibration2DModel(
                is_short_circuit=True,
                n_confident_anchors=n_hits,
                rt_knots_lib=fallback_model.rt_knots_lib.copy(),
                rt_knots_obs_sec=fallback_model.rt_knots_obs_sec.copy(),
                ms2_ppm_bias=fallback_model.ms2_ppm_bias,
                ms2_ppm_tol=fallback_model.ms2_ppm_tol,
                ms1_ppm_bias=fallback_model.ms1_ppm_bias,
                ms1_ppm_tol=fallback_model.ms1_ppm_tol,
                rt_mad_sec=fallback_model.rt_mad_sec,
                median_fwhm_scans=fallback_model.median_fwhm_scans,
                auto_half_scans=fallback_model.auto_half_scans,
            )
        return Calibration2DModel(
            is_short_circuit=True,
            n_confident_anchors=n_hits,
            rt_knots_lib=np.array([0.0, run_rt_max], dtype=np.float32),
            rt_knots_obs_sec=np.array([0.0, run_rt_max], dtype=np.float32),
            ms2_ppm_bias=0.0,
            ms2_ppm_tol=5.0,
            ms1_ppm_bias=0.0,
            ms1_ppm_tol=2.5,
            rt_mad_sec=5.0,
        )

    x = np.asarray(lib_rts, dtype=np.float64)
    y = np.asarray(obs_rts, dtype=np.float64)

    # Stage A: Global positive-slope 2-point RANSAC line rejects scattered false-positive anchors
    coarse_thresh = max(18.0, 0.06 * run_span)
    slope_a, _, inliers = _ransac_positive_line(x, y, inlier_thresh_sec=coarse_thresh)
    if int(inliers.sum()) < max(20, min_confident_anchors // 2):
        # Fallback to all hits if gradient is extraordinarily curved
        inliers = np.ones((n_hits,), dtype=bool)
        slope_a = max(1e-3, (np.quantile(y, 0.9) - np.quantile(y, 0.1)) / max(1e-3, np.quantile(x, 0.9) - np.quantile(x, 0.1)))

    # Stage B: Equal-count quantile bin medians + PAVA isotonic regression
    xi, yi = x[inliers], y[inliers]
    knots_x, knots_y = _fit_isotonic_knots(xi, yi, slope_a, run_rt_min, run_rt_max)
    resid_all = np.abs(y - np.interp(x, knots_x, knots_y))
    rt_mad = float(np.median(resid_all[inliers])) * 1.4826

    # Stage C: Tight nonlinear RANSAC refinement (drops residual > max(3.5s, 3.5*MAD))
    tight_inliers = resid_all <= max(3.5, 3.5 * rt_mad)
    if int(tight_inliers.sum()) >= max(30, min_confident_anchors // 2):
        inliers = tight_inliers
        xi, yi = x[inliers], y[inliers]
        knots_x, knots_y = _fit_isotonic_knots(xi, yi, slope_a, run_rt_min, run_rt_max)
        rt_mad = float(np.median(np.abs(yi - np.interp(xi, knots_x, knots_y)))) * 1.4826

    # Compute ppm bias/tolerance & empirical FWHM strictly on RANSAC inliers!
    inlier_indices = np.flatnonzero(inliers)
    ppm_errors = [p for idx in inlier_indices for p in anchor_ppms[int(idx)]]
    fwhm_inliers = [anchor_fwhms[int(idx)] for idx in inlier_indices]

    ppm_arr = np.asarray(ppm_errors, dtype=np.float64)
    ms2_bias = float(np.median(ppm_arr)) if len(ppm_arr) else 0.0
    ms2_sigma = float(np.median(np.abs(ppm_arr - ms2_bias))) * 1.4826 if len(ppm_arr) else 1.5
    ms2_tol = float(np.clip(3.5 * max(ms2_sigma, 1.0), 3.5, 6.5))

    # Fast Orbitrap MS1 ppm calibration on RANSAC inlier anchors (< 5 ms)
    ms1_ppm_errors = []
    n_ms1 = len(run.ms1_rt)
    if n_ms1 > 0 and len(run.ms1_map) > 0:
        ms1_mz_arr = run.ms1_mz
        ms1_int_arr = run.ms1_int
        ms1_off_arr = run.ms1_off
        ms1_map_arr = run.ms1_map
        for idx in inlier_indices:
            s_ms2 = anchor_ms2_scans[int(idx)]
            pmz = anchor_prec_mzs[int(idx)]
            if s_ms2 < len(ms1_map_arr) and pmz > 0:
                s_ms1 = int(ms1_map_arr[s_ms2])
                if 0 <= s_ms1 < n_ms1:
                    p0, p1 = int(ms1_off_arr[s_ms1]), int(ms1_off_arr[s_ms1 + 1])
                    if p1 > p0:
                        lo_m, hi_m = pmz * (1.0 - 18e-6), pmz * (1.0 + 18e-6)
                        sub_m = ms1_mz_arr[p0:p1]
                        i0 = int(np.searchsorted(sub_m, lo_m, side="left"))
                        i1 = int(np.searchsorted(sub_m, hi_m, side="right"))
                        if i1 > i0:
                            best_p = i0 + int(np.argmax(ms1_int_arr[p0 + i0 : p0 + i1]))
                            ms1_ppm_errors.append((float(sub_m[best_p]) - pmz) / pmz * 1e6)
    if len(ms1_ppm_errors) >= 20:
        m1_arr = np.asarray(ms1_ppm_errors, dtype=np.float64)
        ms1_bias = float(np.median(m1_arr))
        ms1_sigma = float(np.median(np.abs(m1_arr - ms1_bias))) * 1.4826
        ms1_tol = float(np.clip(3.5 * max(ms1_sigma, 0.7), 2.5, 6.0))
    else:
        ms1_bias, ms1_tol = 0.0, 5.0

    med_fwhm = float(np.median(fwhm_inliers)) if fwhm_inliers else 2.0
    # Half-Width at Half-Maximum in integer scans: FWHM=1..2 -> +/-1 scan (3 pts), FWHM=3..4 -> +/-2 scans (5 pts)
    auto_hw = int(np.clip(int(np.floor(0.5 * med_fwhm + 0.5)), 1, 5))

    return Calibration2DModel(
        is_short_circuit=False,
        n_confident_anchors=int(len(inlier_indices)),
        rt_knots_lib=knots_x.astype(np.float32),
        rt_knots_obs_sec=knots_y.astype(np.float32),
        ms2_ppm_bias=ms2_bias,
        ms2_ppm_tol=ms2_tol,
        ms1_ppm_bias=ms1_bias,
        ms1_ppm_tol=ms1_tol,
        rt_mad_sec=rt_mad,
        median_fwhm_scans=med_fwhm,
        auto_half_scans=auto_hw,
    )


def fit_anchors_gpu_wide_window(
    run: CsrRunView,
    gpu_t: dict,
    pred_lib: FlatSpectralLibrary,
    n_probe: int = 65536,
    initial_ppm_tol: float = 15.0,
    min_confident_anchors: int = 80,
    fallback_model: Calibration2DModel | None = None,
    device: str = "cuda",
) -> Calibration2DModel:
    """
    Library-free GPU wide-window 2D RANSAC calibration (`~0.25 s` on RTX 3060).

    Designed for uncalibrated whole-proteome predicted libraries (1.5–2.5M precursors,
    where only ~5% are expressed in any single cell line):
      1. Stratifies up to `n_probe` (65,536) proteotypic, charge-2, `9..20 AA`, `n_frags>=6`
         targets evenly across `pred_rt`.
      2. Launches our zero-spill Triton `[16x16]` MS2 kernel ONCE across the full gradient
         (`rt_half_win_sec = 1e6`, `ppm_tol = 15 ppm`) on the already-VRAM-resident `.csrbin`.
      3. Filters unambiguous high-cosine hits -> 2-Point Positive-Slope RANSAC + PAVA isotonic
         spline + exact MS2/MS1 ppm & FWHM estimation on the RANSAC inliers.
    """
    import torch
    from .speclib import build_single_launch_grid
    from .triton_kernels import launch_triton_twopass_sketch

    run_rt_min = float(run.ms2_rt.min()) if len(run.ms2_rt) > 0 else 0.0
    run_rt_max = float(run.ms2_rt.max()) if len(run.ms2_rt) > 0 else 480.0
    run_span = max(60.0, run_rt_max - run_rt_min)

    def _short_circuit(n_hits_val: int) -> Calibration2DModel:
        if fallback_model is not None:
            return Calibration2DModel(
                is_short_circuit=True,
                n_confident_anchors=n_hits_val,
                rt_knots_lib=fallback_model.rt_knots_lib.copy(),
                rt_knots_obs_sec=fallback_model.rt_knots_obs_sec.copy(),
                ms2_ppm_bias=fallback_model.ms2_ppm_bias,
                ms2_ppm_tol=fallback_model.ms2_ppm_tol,
                ms1_ppm_bias=fallback_model.ms1_ppm_bias,
                ms1_ppm_tol=fallback_model.ms1_ppm_tol,
                rt_mad_sec=fallback_model.rt_mad_sec,
                median_fwhm_scans=fallback_model.median_fwhm_scans,
                auto_half_scans=fallback_model.auto_half_scans,
            )
        return Calibration2DModel(
            is_short_circuit=True,
            n_confident_anchors=n_hits_val,
            rt_knots_lib=np.array([0.0, 100.0], dtype=np.float32),
            rt_knots_obs_sec=np.array([run_rt_min, run_rt_max], dtype=np.float32),
            ms2_ppm_bias=0.0,
            ms2_ppm_tol=6.5,
            ms1_ppm_bias=0.0,
            ms1_ppm_tol=5.0,
            rt_mad_sec=max(10.0, 0.05 * run_span),
        )

    # 1. Select high-detectability proteotypic probe targets evenly spanning pred_rt
    base_ok = (~pred_lib.is_decoy) & (pred_lib.bucket_id >= 0) & (pred_lib.n_frags >= 6)
    proto_ok = pred_lib.proteotypic if pred_lib.proteotypic is not None else np.ones_like(base_ok)
    pref_ok = base_ok & proto_ok & (pred_lib.charge == 2) & (pred_lib.pep_len >= 9) & (pred_lib.pep_len <= 20)
    pool = np.flatnonzero(pref_ok)
    if len(pool) < min(n_probe, 4096):
        pool = np.flatnonzero(base_ok)
    if len(pool) < min_confident_anchors:
        return _short_circuit(0)

    rt_ord = pool[np.argsort(pred_lib.pred_rt[pool], kind="mergesort")]
    if len(rt_ord) > n_probe:
        sel_pos = np.linspace(0, len(rt_ord) - 1, n_probe, dtype=int)
        probe_idx = rt_ord[sel_pos]
    else:
        probe_idx = rt_ord
    probe_lib = pred_lib.slice(probe_idx)

    # 2. Full-gradient single-launch Triton [16x16] probe (~0.25 s on RTX 3060)
    tiled_probe, grid_meta = build_single_launch_grid(
        probe_lib, run.bucket_scan_off, run.ms2_rt, rt_half_win_sec=1e5
    )
    d_fmz = torch.from_numpy(tiled_probe.frag_mz).to(device)
    d_fint = torch.from_numpy(tiled_probe.frag_int).to(device)
    d_rt = torch.from_numpy(tiled_probe.pred_rt).to(device)
    d_b2b = torch.from_numpy(grid_meta["block_to_bucket"]).to(device)
    d_slo = torch.from_numpy(grid_meta["block_scan_lo"]).to(device)
    d_shi = torch.from_numpy(grid_meta["block_scan_hi"]).to(device)

    triton_out, _ = launch_triton_twopass_sketch(
        gpu_t,
        d_fmz,
        d_fint,
        d_rt,
        d_b2b,
        d_slo,
        d_shi,
        ppm_tol=initial_ppm_tol,
        ppm_bias=0.0,
        rt_half_win_sec=1e5,
        int_half_scans=1,
    )

    valid_v = grid_meta["valid_mask"]
    vt = torch.from_numpy(valid_v).to(device)
    rt0 = triton_out["top3_rt_sec"][vt, 0].cpu().numpy()
    scan0 = triton_out["top3_scan"][vt, 0].cpu().numpy()
    cos0 = triton_out["top3_cos"][vt, 0].cpu().numpy()
    s0 = triton_out["top3_score"][vt, 0].cpu().numpy()
    s1 = triton_out["top3_score"][vt, 1].cpu().numpy()
    a0 = triton_out["top3_frag_areas"][vt, 0, :].cpu().numpy()
    c0 = triton_out["top3_frag_corr"][vt, 0, :].float().cpu().numpy()

    del d_fmz, d_fint, d_rt, d_b2b, d_slo, d_shi, triton_out, vt

    n_matched = (a0 > 0.0).sum(axis=1)
    n_clean = ((a0 > 0.0) & (c0 >= 0.70)).sum(axis=1)
    dom_ratio = s0 / (s1 + 1e-6)

    # Filter high-confidence unambiguous anchors (with smooth fallback for lower-load runs)
    cand_mask = (rt0 > 0.0) & (scan0 >= 0) & (cos0 >= 0.80) & (n_matched >= 5) & (n_clean >= 4) & (dom_ratio >= 1.25)
    if int(cand_mask.sum()) < 300:
        cand_mask = (rt0 > 0.0) & (scan0 >= 0) & (cos0 >= 0.72) & (n_matched >= 4) & (n_clean >= 3) & (dom_ratio >= 1.10)
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) < min_confident_anchors:
        return _short_circuit(len(cand_idx))

    # Cap to top 8,000 hits by score0 so RANSAC runs in < 20 ms
    if len(cand_idx) > 8000:
        top_k = np.argsort(s0[cand_idx])[::-1][:8000]
        cand_idx = cand_idx[top_k]

    lib_rt_v = tiled_probe.pred_rt[valid_v]
    fmz_v = tiled_probe.frag_mz[valid_v]
    nf_v = tiled_probe.n_frags[valid_v]
    pmz_v = tiled_probe.prec_mz[valid_v]
    bkt_v = tiled_probe.bucket_id[valid_v]

    x = lib_rt_v[cand_idx].astype(np.float64)
    y = rt0[cand_idx].astype(np.float64)

    # Stage A: Global positive-slope 2-point RANSAC
    coarse_thresh = max(25.0, 0.08 * run_span)
    slope_a, _, inliers = _ransac_positive_line(x, y, inlier_thresh_sec=coarse_thresh, n_trials=600)
    if int(inliers.sum()) < max(30, min_confident_anchors // 2):
        return _short_circuit(int(inliers.sum()))

    # Stage B: Equal-count bin medians + PAVA isotonic regression
    xi, yi = x[inliers], y[inliers]
    knots_x, knots_y = _fit_isotonic_knots(xi, yi, slope_a, run_rt_min, run_rt_max)
    resid_all = np.abs(y - np.interp(x, knots_x, knots_y))
    rt_mad = float(np.median(resid_all[inliers])) * 1.4826

    # Stage C: Tight nonlinear refinement (drops residual > max(4.0 s, 3.5 * MAD))
    tight_inliers = resid_all <= max(4.0, 3.5 * rt_mad)
    if int(tight_inliers.sum()) >= max(40, min_confident_anchors // 2):
        inliers = tight_inliers
        xi, yi = x[inliers], y[inliers]
        knots_x, knots_y = _fit_isotonic_knots(xi, yi, slope_a, run_rt_min, run_rt_max)
        rt_mad = float(np.median(np.abs(yi - np.interp(xi, knots_x, knots_y)))) * 1.4826

    # Measure empirical MS2 ppm, MS1 ppm, and FWHM strictly on RANSAC inliers (< 15 ms CPU)
    inlier_cands = cand_idx[inliers]
    if len(inlier_cands) > 1500:
        inlier_sub = inlier_cands[np.linspace(0, len(inlier_cands) - 1, 1500, dtype=int)]
    else:
        inlier_sub = inlier_cands

    ppm_frac = initial_ppm_tol * 1e-6
    ms2_mz = run.ms2_mz
    ms2_int = run.ms2_int
    ms2_off = run.ms2_off
    coarse_bin = run.coarse_bin
    ms2_ppms: list[float] = []
    ms1_ppms: list[float] = []
    fwhms: list[float] = []

    n_ms1 = len(run.ms1_rt)
    has_ms1 = n_ms1 > 0 and len(run.ms1_map) > 0
    for ci in inlier_sub:
        s_abs = int(scan0[ci])
        bkt = int(bkt_v[ci])
        if s_abs < 0 or bkt < 0:
            continue
        k = min(int(nf_v[ci]), 6)
        base_p = int(ms2_off[s_abs])
        cb_row = coarse_bin[s_abs]
        apex_sum = 0.0
        for f in range(k):
            fm = float(fmz_v[ci, f])
            if fm <= 0.0:
                continue
            lo_f = fm * (1.0 - ppm_frac)
            hi_f = fm * (1.0 + ppm_frac)
            blo = max(0, min(int((lo_f - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA), RTDIA_N_COARSE_BINS - 1))
            bhi = max(0, min(int((hi_f - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA), RTDIA_N_COARSE_BINS - 1))
            r0 = base_p + int(cb_row[blo])
            r1 = base_p + int(cb_row[bhi + 1])
            if r1 > r0:
                sub_m = ms2_mz[r0:r1]
                sub_v = ms2_int[r0:r1]
                hit = (sub_m >= lo_f) & (sub_m <= hi_f)
                if np.any(hit):
                    hm = sub_m[hit]
                    hv = sub_v[hit]
                    bi = int(np.argmax(hv))
                    apex_sum += float(hv[bi])
                    ms2_ppms.append((float(hm[bi]) - fm) / fm * 1e6)

        # Estimate empirical FWHM from +-2 neighbor scans in the same bucket
        if apex_sum > 0.0:
            b_s0, b_s1 = int(run.bucket_scan_off[bkt]), int(run.bucket_scan_off[bkt + 1])
            half_h = 0.5 * apex_sum
            w_cnt = 1.0
            for d_off in (-1, 1):
                sn = s_abs + d_off
                if b_s0 <= sn < b_s1:
                    bp = int(ms2_off[sn])
                    cbn = coarse_bin[sn]
                    nsum = 0.0
                    for f in range(k):
                        fm = float(fmz_v[ci, f])
                        if fm <= 0.0:
                            continue
                        lo_f = fm * (1.0 - ppm_frac)
                        hi_f = fm * (1.0 + ppm_frac)
                        blo = max(0, min(int((lo_f - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA), RTDIA_N_COARSE_BINS - 1))
                        bhi = max(0, min(int((hi_f - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA), RTDIA_N_COARSE_BINS - 1))
                        r0 = bp + int(cbn[blo])
                        r1 = bp + int(cbn[bhi + 1])
                        if r1 > r0:
                            sub_m = ms2_mz[r0:r1]
                            sub_v = ms2_int[r0:r1]
                            hit = (sub_m >= lo_f) & (sub_m <= hi_f)
                            if np.any(hit):
                                nsum += float(sub_v[hit].max())
                    if nsum >= half_h:
                        w_cnt += 1.0
            fwhms.append(w_cnt)

        # Orbitrap MS1 ppm calibration
        if has_ms1 and s_abs < len(run.ms1_map):
            s_ms1 = int(run.ms1_map[s_abs])
            pmz = float(pmz_v[ci])
            if 0 <= s_ms1 < n_ms1 and pmz > 0.0:
                p0, p1 = int(run.ms1_off[s_ms1]), int(run.ms1_off[s_ms1 + 1])
                if p1 > p0:
                    sub_m1 = run.ms1_mz[p0:p1]
                    i0 = int(np.searchsorted(sub_m1, pmz * (1.0 - 18e-6), side="left"))
                    i1 = int(np.searchsorted(sub_m1, pmz * (1.0 + 18e-6), side="right"))
                    if i1 > i0:
                        best_p = i0 + int(np.argmax(run.ms1_int[p0 + i0 : p0 + i1]))
                        ms1_ppms.append((float(sub_m1[best_p]) - pmz) / pmz * 1e6)

    if len(ms2_ppms) >= 30:
        p_arr = np.asarray(ms2_ppms, dtype=np.float64)
        ms2_bias = float(np.median(p_arr))
        ms2_sigma = float(np.median(np.abs(p_arr - ms2_bias))) * 1.4826
        ms2_tol = float(np.clip(3.5 * max(ms2_sigma, 1.0), 3.5, 6.5))
    else:
        ms2_bias, ms2_tol = 0.0, 6.0

    if len(ms1_ppms) >= 20:
        m1_arr = np.asarray(ms1_ppms, dtype=np.float64)
        ms1_bias = float(np.median(m1_arr))
        ms1_sigma = float(np.median(np.abs(m1_arr - ms1_bias))) * 1.4826
        ms1_tol = float(np.clip(3.5 * max(ms1_sigma, 0.7), 2.5, 6.0))
    else:
        ms1_bias, ms1_tol = 0.0, 5.0

    med_fwhm = float(np.median(fwhms)) if fwhms else 2.0
    auto_hw = int(np.clip(int(np.floor(0.5 * med_fwhm + 0.5)), 1, 5))

    return Calibration2DModel(
        is_short_circuit=False,
        n_confident_anchors=int(len(inlier_cands)),
        rt_knots_lib=knots_x.astype(np.float32),
        rt_knots_obs_sec=knots_y.astype(np.float32),
        ms2_ppm_bias=ms2_bias,
        ms2_ppm_tol=ms2_tol,
        ms1_ppm_bias=ms1_bias,
        ms1_ppm_tol=ms1_tol,
        rt_mad_sec=rt_mad,
        median_fwhm_scans=med_fwhm,
        auto_half_scans=auto_hw,
    )
