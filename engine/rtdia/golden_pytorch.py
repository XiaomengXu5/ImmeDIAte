# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Single-Bucket Pure PyTorch / NumPy Golden Reference (`R > 0.99` Gate vs DIA-NN).

Implements exact v2.1 narrow-peak mass-spec physics:
  1. 87-column (`86 + 1` sentinel) 16-Da coarse lookup `[bin_lo, bin_hi + 1)` (zero boundary drop)
  2. `[0.25, 0.5, 0.25]` lightweight smoothing ONLY for locating `Top-3` local maxima `(a0, a1, a2)`
  3. Unsmoothed raw intensity integration over `|s - a_k| <= 2`
  4. Library-ratio compensated Stage 1 quantification (`sum(I_clean) / sum(L_clean)`)
  5. Orbitrap MS1 `M-1 (-1.00335 Da)` chimeric check & `M0/M+1/M+2` envelope verification
  6. On-demand single-precursor raw XIC inspector (`< 2 ms`, MCP guideline visual audit)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .protocol import (
    CsrRunView,
    FeatureIdx,
    RTDIA_COARSE_BIN_DA,
    RTDIA_MZ_MIN_DA,
    RTDIA_N_COARSE_BINS,
)
from .speclib import FlatSpectralLibrary, MAX_FRAGS

NEUTRON_DIFF_DA = 1.00335483


@dataclass
class Top3SketchOutput:
    """Output matching `.gpuquant` v2.1 flat column layout."""

    precursor_id: np.ndarray     # uint32 [N]
    is_decoy: np.ndarray         # bool [N]
    top3_rt_sec: np.ndarray      # float32 [N, 3]
    top3_features: np.ndarray    # float16 [N, 3, 32]
    top3_frag_areas: np.ndarray  # float32 [N, 3, 12] (zeroed for Decoys in .gpuquant)
    top3_frag_corr: np.ndarray   # float16 [N, 3, 12]
    top3_ms1_area: np.ndarray    # float32 [N, 3]
    stage1_quant: np.ndarray     # float32 [N] (library-compensated rank-0 quant)


def _averagine_envelope_3(neutral_mass: float) -> np.ndarray:
    """Fast Poisson approximation of theoretical (M0, M+1, M+2) peptide isotope ratios."""
    lam = max(0.05, 0.000594 * neutral_mass)
    env = np.array([1.0, lam, 0.5 * lam * lam], dtype=np.float32)
    return env / float(np.linalg.norm(env) + 1e-12)


def _query_ms1_isotopes(
    run: CsrRunView,
    ms1_center_idx: int,
    prec_mz: float,
    charge: int,
    ppm_bias: float = 0.0,
    ppm_tol: float = 2.5,
) -> Tuple[float, float, float, float, np.ndarray]:
    """
    Query `±1` MS1 scans around `ms1_center_idx` for `M-1, M0, M+1, M+2`.
    Returns `(iso_cosine, minus1_ratio, m0_ppm_err, m0_area, m0_trace_3)`.
    """
    n_ms1 = len(run.ms1_rt)
    if n_ms1 == 0 or charge <= 0 or prec_mz <= 0:
        return 0.0, 0.0, 0.0, 0.0, np.zeros((3,), dtype=np.float32)

    step = NEUTRON_DIFF_DA / float(charge)
    targets = np.array(
        [prec_mz - step, prec_mz, prec_mz + step, prec_mz + 2.0 * step], dtype=np.float64
    ) * (1.0 + ppm_bias * 1e-6)
    tol_frac = ppm_tol * 1e-6

    sums = np.zeros((4,), dtype=np.float32)
    m0_trace = np.zeros((3,), dtype=np.float32)
    m0_ppm_err = 0.0
    m0_best_int = -1.0

    for dt_i, dt in enumerate((-1, 0, 1)):
        s = ms1_center_idx + dt
        if s < 0 or s >= n_ms1:
            continue
        p0, p1 = int(run.ms1_off[s]), int(run.ms1_off[s + 1])
        if p1 <= p0:
            continue
        smz = run.ms1_mz[p0:p1]
        sint = run.ms1_int[p0:p1]

        for iso_k in range(4):
            t = targets[iso_k]
            lo, hi = t * (1.0 - tol_frac), t * (1.0 + tol_frac)
            i0 = int(np.searchsorted(smz, lo, side="left"))
            i1 = int(np.searchsorted(smz, hi, side="right"))
            if i1 > i0:
                sub_int = sint[i0:i1]
                best_rel = int(np.argmax(sub_int))
                val = float(sub_int[best_rel])
                sums[iso_k] += val
                if iso_k == 1:
                    m0_trace[dt_i] = val
                    if val > m0_best_int:
                        m0_best_int = val
                        obs_mz = float(smz[i0 + best_rel])
                        m0_ppm_err = (obs_mz - float(targets[1])) / float(targets[1]) * 1e6

    neutral_mass = (prec_mz - 1.00727647) * charge
    theo_env = _averagine_envelope_3(neutral_mass)
    obs_env = sums[1:4]
    obs_norm = float(np.linalg.norm(obs_env))
    iso_cos = float(np.dot(obs_env, theo_env)) / (obs_norm + 1e-12) if obs_norm > 0 else 0.0
    minus1_ratio = float(sums[0]) / (float(sums[1]) + 1.0) if sums[1] > 0 else (1.0 if sums[0] > 0 else 0.0)
    return iso_cos, minus1_ratio, m0_ppm_err, float(sums[1]), m0_trace


def extract_bucket_golden_pytorch(
    run: CsrRunView,
    bucket_lib: FlatSpectralLibrary,
    bucket_idx: int,
    calibrated_pred_rt_sec: np.ndarray,
    rt_half_win_sec: float = 15.0,
    ms2_ppm_bias: float = 0.0,
    ms2_ppm_tol: float = 5.0,
    ms1_ppm_bias: float = 0.0,
    ms1_ppm_tol: float = 2.5,
    clean_corr_thresh: float = 0.70,
    integration_half_scans: int = 2,
) -> Top3SketchOutput:
    """
    Reference single-bucket extractor implementing the exact two-pass logic that
    the Triton `[16x16]` kernel executes on GPU.
    """
    n_prec = len(bucket_lib.prec_mz)
    top3_rt = np.zeros((n_prec, 3), dtype=np.float32)
    top3_feat = np.zeros((n_prec, 3, 32), dtype=np.float16)
    top3_farea = np.zeros((n_prec, 3, MAX_FRAGS), dtype=np.float32)
    top3_fcorr = np.zeros((n_prec, 3, MAX_FRAGS), dtype=np.float16)
    top3_ms1 = np.zeros((n_prec, 3), dtype=np.float32)
    stage1_quant = np.zeros((n_prec,), dtype=np.float32)

    s_bkt0 = int(run.bucket_scan_off[bucket_idx])
    s_bkt1 = int(run.bucket_scan_off[bucket_idx + 1])
    if s_bkt1 <= s_bkt0 or n_prec == 0:
        return Top3SketchOutput(
            precursor_id=bucket_lib.precursor_id,
            is_decoy=bucket_lib.is_decoy,
            top3_rt_sec=top3_rt,
            top3_features=top3_feat,
            top3_frag_areas=top3_farea,
            top3_frag_corr=top3_fcorr,
            top3_ms1_area=top3_ms1,
            stage1_quant=stage1_quant,
        )

    bkt_rts = run.ms2_rt[s_bkt0:s_bkt1]
    iso_lo, iso_hi = float(run.bucket_bounds[bucket_idx, 0]), float(run.bucket_bounds[bucket_idx, 1])
    tol_frac = ms2_ppm_tol * 1e-6

    for p in range(n_prec):
        k_frags = int(bucket_lib.n_frags[p])
        if k_frags == 0:
            continue

        pred_rt = float(calibrated_pred_rt_sec[p])
        w_lo = int(np.searchsorted(bkt_rts, pred_rt - rt_half_win_sec, side="left"))
        w_hi = int(np.searchsorted(bkt_rts, pred_rt + rt_half_win_sec, side="right"))
        n_win = w_hi - w_lo
        if n_win <= 0:
            continue

        fmz = bucket_lib.frag_mz[p, :k_frags] * (1.0 + ms2_ppm_bias * 1e-6)
        lib_w = bucket_lib.frag_int[p, :k_frags]
        lib_norm = float(np.linalg.norm(lib_w)) + 1e-12
        lib_sqrt = np.sqrt(lib_w)
        lib_sqrt_norm = float(np.linalg.norm(lib_sqrt)) + 1e-12

        mz_lo = fmz * (1.0 - tol_frac)
        mz_hi = fmz * (1.0 + tol_frac)
        bin_lo = np.clip(((mz_lo - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA).astype(np.int32), 0, RTDIA_N_COARSE_BINS - 1)
        bin_hi = np.clip(((mz_hi - RTDIA_MZ_MIN_DA) // RTDIA_COARSE_BIN_DA).astype(np.int32), 0, RTDIA_N_COARSE_BINS - 1)

        # Extract raw unsmoothed XIC in [w_lo, w_hi) using 87-col sentinel [bin_lo, bin_hi + 1)
        raw_xic = np.zeros((n_win, k_frags), dtype=np.float32)
        ppm_mat = np.full((n_win, k_frags), np.nan, dtype=np.float32)

        for t in range(n_win):
            s_abs = s_bkt0 + w_lo + t
            p_base = int(run.ms2_off[s_abs])
            cb = run.coarse_bin[s_abs]
            for f in range(k_frags):
                i0 = p_base + int(cb[bin_lo[f]])
                i1 = p_base + int(cb[bin_hi[f] + 1])
                if i1 > i0:
                    sub_mz = run.ms2_mz[i0:i1]
                    sub_int = run.ms2_int[i0:i1]
                    m = (sub_mz >= mz_lo[f]) & (sub_mz <= mz_hi[f])
                    if np.any(m):
                        best_rel = int(np.argmax(np.where(m, sub_int, -1.0)))
                        raw_xic[t, f] = sub_int[best_rel]
                        ppm_mat[t, f] = (float(sub_mz[best_rel]) - float(fmz[f])) / float(fmz[f]) * 1e6

        # PASS 1: Chimera-resistant apex score (sqrt-intensity cosine * fragment coverage)
        #         with lightweight [0.25, 0.5, 0.25] smoothing ONLY for peak finding
        matched_cnt = (raw_xic > 0).sum(axis=1)
        sqrt_xic = np.sqrt(np.maximum(raw_xic, 0.0))
        sqrt_norms = np.linalg.norm(sqrt_xic, axis=1) + 1e-12
        cos_sqrt_trace = (sqrt_xic @ lib_sqrt) / (sqrt_norms * lib_sqrt_norm)
        frag_cov = matched_cnt.astype(np.float32) / float(max(1, k_frags))
        raw_score = np.where(
            matched_cnt >= 2,
            cos_sqrt_trace * frag_cov * np.log2(1.0 + raw_xic.sum(axis=1)),
            0.0,
        ).astype(np.float32)

        if n_win >= 3:
            smooth_score = np.empty_like(raw_score)
            smooth_score[0] = 0.75 * raw_score[0] + 0.25 * raw_score[1]
            smooth_score[1:-1] = 0.25 * raw_score[:-2] + 0.50 * raw_score[1:-1] + 0.25 * raw_score[2:]
            smooth_score[-1] = 0.25 * raw_score[-2] + 0.75 * raw_score[-1]
        else:
            smooth_score = raw_score.copy()

        # Pick Top-3 distinct local maxima separated by >= 2 scans
        cand_indices = []
        for t in range(n_win):
            if smooth_score[t] <= 0:
                continue
            left_ok = t == 0 or smooth_score[t] >= smooth_score[t - 1]
            right_ok = t == n_win - 1 or smooth_score[t] > smooth_score[t + 1]
            if left_ok and right_ok:
                cand_indices.append(t)
        cand_indices.sort(key=lambda idx: float(smooth_score[idx]), reverse=True)

        chosen = []
        for idx in cand_indices:
            if all(abs(idx - prev) >= 2 for prev in chosen):
                chosen.append(idx)
                if len(chosen) == 3:
                    break

        if not chosen:
            continue

        baseline_med = float(np.median(raw_xic.sum(axis=1))) + 1.0
        dist_edge = max(0.0, min(float(bucket_lib.prec_mz[p]) - iso_lo, iso_hi - float(bucket_lib.prec_mz[p])))
        second_score = float(smooth_score[chosen[1]]) if len(chosen) > 1 else 0.0
        top1_lib_idx = int(np.argmax(lib_w))

        # PASS 2: Unsmoothed raw narrow-window integration around each Top-3 apex
        for rank, a_t in enumerate(chosen):
            i_lo = max(0, a_t - integration_half_scans)
            i_hi = min(n_win, a_t + integration_half_scans + 1)
            foot = raw_xic[i_lo:i_hi]  # STRICTLY UNSMOOTHED RAW INTENSITIES!
            areas = foot.sum(axis=0)   # [k_frags]

            # Parabolic sub-scan RT interpolation around apex
            s_abs = s_bkt0 + w_lo + a_t
            rt_apex = float(run.ms2_rt[s_abs])
            if 0 < a_t < n_win - 1:
                y0, y1, y2 = float(smooth_score[a_t - 1]), float(smooth_score[a_t]), float(smooth_score[a_t + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-6:
                    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    dt_sec = 0.5 * (float(run.ms2_rt[s_abs + 1]) - float(run.ms2_rt[s_abs - 1]))
                    rt_apex += delta * dt_sec

            # Leave-One-Out Unit-Norm Co-elution Pearson r (immune to dominant-fragment chimeric hijacking!)
            f_corrs = np.zeros((k_frags,), dtype=np.float32)
            if foot.shape[0] >= 3:
                centered = foot - foot.mean(axis=0, keepdims=True)
                norms = np.linalg.norm(centered, axis=0)
                valid_shape = (areas > 0) & (norms > 1e-6)
                n_valid_shapes = int(valid_shape.sum())
                if n_valid_shapes >= 2:
                    unit_traces = np.zeros_like(foot)
                    unit_traces[:, valid_shape] = centered[:, valid_shape] / norms[None, valid_shape]
                    s_vec = unit_traces.sum(axis=1)  # [T]
                    s_norm2 = float(np.dot(s_vec, s_vec))
                    dots = unit_traces.T @ s_vec     # [k_frags]
                    for f in range(k_frags):
                        if valid_shape[f]:
                            loo_norm = float(np.sqrt(max(0.0, s_norm2 - 2.0 * float(dots[f]) + 1.0)))
                            if loo_norm > 1e-6:
                                f_corrs[f] = float(np.clip((float(dots[f]) - 1.0) / loo_norm, -1.0, 1.0))
                else:
                    f_corrs[:] = np.where(areas > 0, 1.0, 0.0)
            else:
                f_corrs[:] = np.where(areas > 0, 1.0, 0.0)

            # Cosine & spectral angle on raw integrated fragment areas
            area_norm = float(np.linalg.norm(areas)) + 1e-12
            cos_raw = float(np.dot(areas, lib_w)) / (area_norm * lib_norm)
            spec_angle = 1.0 - (2.0 * float(np.arccos(np.clip(cos_raw, -1.0, 1.0))) / np.pi)
            area_sqrt = np.sqrt(np.maximum(areas, 0.0))
            cos_sqrt = float(np.dot(area_sqrt, lib_sqrt)) / ((float(np.linalg.norm(area_sqrt)) + 1e-12) * lib_sqrt_norm)

            # Stage 1 Iron Rule A: Library-ratio compensated quantification after r < 0.7 filtering
            clean_mask = (areas > 0) & (f_corrs >= clean_corr_thresh)
            if not np.any(clean_mask):
                clean_mask = areas > 0
            clean_lib_frac = float(lib_w[clean_mask].sum())
            raw_sum = float(areas.sum())
            comp_quant = float(areas[clean_mask].sum()) / clean_lib_frac if clean_lib_frac > 1e-6 else raw_sum

            # Apex mass error median & MAD
            apex_ppms = ppm_mat[a_t][~np.isnan(ppm_mat[a_t])]
            ppm_med = float(np.median(apex_ppms)) if len(apex_ppms) else 0.0
            ppm_mad = float(np.median(np.abs(apex_ppms - ppm_med))) if len(apex_ppms) else ms2_ppm_tol

            # Companion MS1 verification at nearest Orbitrap MS1 scan
            ms1_idx = int(run.ms1_map[s_abs])
            iso_cos, minus1_ratio, ms1_ppm_err, ms1_m0_area, m0_trace3 = _query_ms1_isotopes(
                run, ms1_idx, float(bucket_lib.prec_mz[p]), int(bucket_lib.charge[p]), ms1_ppm_bias, ms1_ppm_tol
            )

            # 3-point MS1 vs MS2 apex co-elution correlation
            ms2_trace3 = np.array(
                [
                    raw_xic[max(0, a_t - 1)].sum(),
                    raw_xic[a_t].sum(),
                    raw_xic[min(n_win - 1, a_t + 1)].sum(),
                ],
                dtype=np.float32,
            )
            ms1_ms2_r = 0.0
            if np.linalg.norm(m0_trace3 - m0_trace3.mean()) > 1e-6 and np.linalg.norm(ms2_trace3 - ms2_trace3.mean()) > 1e-6:
                m1c = m0_trace3 - m0_trace3.mean()
                m2c = ms2_trace3 - ms2_trace3.mean()
                ms1_ms2_r = float(np.dot(m1c, m2c) / (np.linalg.norm(m1c) * np.linalg.norm(m2c)))

            win_total_sig = float(raw_xic.sum()) + 1e-6
            chimeric_bg = max(0.0, (win_total_sig - raw_sum) / win_total_sig)
            obs_top1_frac = float(areas[top1_lib_idx]) / (raw_sum + 1e-6)
            top1_err = abs(obs_top1_frac - float(lib_w[top1_lib_idx]))

            feat = np.zeros((32,), dtype=np.float32)
            feat[FeatureIdx.COSINE_RAW] = cos_raw
            feat[FeatureIdx.SPECTRAL_ANGLE] = spec_angle
            feat[FeatureIdx.COSINE_SQRT] = cos_sqrt
            feat[FeatureIdx.COELUTION_MEAN_R] = float(f_corrs[areas > 0].mean()) if np.any(areas > 0) else 0.0
            feat[FeatureIdx.COELUTION_MAX_R] = float(np.sort(f_corrs)[-min(3, k_frags) :].mean())
            feat[FeatureIdx.N_MATCHED_FRAGS] = float((areas > 0).sum())
            feat[FeatureIdx.N_CLEAN_FRAGS] = float(clean_mask.sum())
            feat[FeatureIdx.CLEAN_LIB_FRACTION] = clean_lib_frac
            feat[FeatureIdx.LOG2_RAW_AREA_SUM] = float(np.log2(1.0 + raw_sum))
            feat[FeatureIdx.LOG2_COMPENSATED_QUANT] = float(np.log2(1.0 + comp_quant))
            feat[FeatureIdx.APEX_SNR] = float(raw_xic[a_t].sum()) / baseline_med
            feat[FeatureIdx.APEX_FWHM_SCANS] = float((foot.sum(axis=1) >= 0.5 * max(1e-6, raw_xic[a_t].sum())).sum())
            feat[FeatureIdx.APEX_ASYMMETRY] = 1.0
            feat[FeatureIdx.DELTA_RT_SEC] = rt_apex - pred_rt
            feat[FeatureIdx.ABS_DELTA_RT_SEC] = abs(rt_apex - pred_rt)
            feat[FeatureIdx.MS2_PPM_MEDIAN] = ppm_med
            feat[FeatureIdx.MS2_PPM_ABS_MAD] = ppm_mad
            feat[FeatureIdx.TOP1_FRAG_FRAC_ERR] = top1_err
            feat[FeatureIdx.CHIMERIC_BG_RATIO] = chimeric_bg
            feat[FeatureIdx.SECOND_APEX_RATIO] = (
                second_score / (float(smooth_score[a_t]) + 1e-6) if rank == 0 else 1.0
            )
            feat[FeatureIdx.DIST_TO_WINDOW_EDGE_TH] = dist_edge
            feat[FeatureIdx.MS1_ISO_COSINE] = iso_cos
            feat[FeatureIdx.MS1_MINUS1_RATIO] = min(10.0, minus1_ratio)
            feat[FeatureIdx.MS1_PPM_ERR] = ms1_ppm_err
            feat[FeatureIdx.MS1_MS2_COELUTION_R] = ms1_ms2_r
            feat[FeatureIdx.LOG2_MS1_M0_AREA] = float(np.log2(1.0 + ms1_m0_area))
            feat[FeatureIdx.MS1_TO_MS2_LOG_RATIO] = float(np.log2((ms1_m0_area + 1.0) / (comp_quant + 1.0)))
            feat[FeatureIdx.PRECURSOR_CHARGE] = float(bucket_lib.charge[p])
            feat[FeatureIdx.PRECURSOR_MZ_NORM] = (float(bucket_lib.prec_mz[p]) - 380.0) / 600.0
            feat[FeatureIdx.PEPTIDE_LEN_NORM] = float(bucket_lib.pep_len[p]) / 30.0
            feat[FeatureIdx.LIB_ENTROPY] = float(bucket_lib.lib_entropy[p])
            feat[FeatureIdx.N_LIB_FRAGS] = float(k_frags)

            top3_rt[p, rank] = rt_apex
            top3_feat[p, rank, :] = np.clip(feat, -65000.0, 65000.0).astype(np.float16)
            if not bucket_lib.is_decoy[p]:
                top3_farea[p, rank, :k_frags] = areas
                top3_fcorr[p, rank, :k_frags] = f_corrs.astype(np.float16)
                top3_ms1[p, rank] = ms1_m0_area
            if rank == 0:
                stage1_quant[p] = 0.0 if bucket_lib.is_decoy[p] else comp_quant

    return Top3SketchOutput(
        precursor_id=bucket_lib.precursor_id,
        is_decoy=bucket_lib.is_decoy,
        top3_rt_sec=top3_rt,
        top3_features=top3_feat,
        top3_frag_areas=top3_farea,
        top3_frag_corr=top3_fcorr,
        top3_ms1_area=top3_ms1,
        stage1_quant=stage1_quant,
    )


def inspect_precursor_xic(
    run: CsrRunView,
    bucket_idx: int,
    prec_mz: float,
    charge: int,
    frag_mz: np.ndarray,
    center_rt_sec: float,
    half_win_sec: float = 15.0,
    ms2_ppm_tol: float = 5.0,
) -> Dict[str, np.ndarray]:
    """
    On-demand `< 2 ms` single-precursor raw MS1 + MS2 XIC inspector for visual
    chromatographic verification and Skyline / dashboard evidence rendering (MCP requirement).
    """
    s0, s1 = int(run.bucket_scan_off[bucket_idx]), int(run.bucket_scan_off[bucket_idx + 1])
    rts = run.ms2_rt[s0:s1]
    w0 = int(np.searchsorted(rts, center_rt_sec - half_win_sec, side="left"))
    w1 = int(np.searchsorted(rts, center_rt_sec + half_win_sec, side="right"))

    valid_frags = frag_mz[frag_mz > 0]
    k = len(valid_frags)
    tol = ms2_ppm_tol * 1e-6
    ms2_traces = np.zeros(( max(0, w1 - w0), k), dtype=np.float32)
    ms1_m0_trace = np.zeros((max(0, w1 - w0),), dtype=np.float32)

    for t, s_rel in enumerate(range(w0, w1)):
        s_abs = s0 + s_rel
        p0, p1 = int(run.ms2_off[s_abs]), int(run.ms2_off[s_abs + 1])
        smz, sint = run.ms2_mz[p0:p1], run.ms2_int[p0:p1]
        for f in range(k):
            lo, hi = valid_frags[f] * (1.0 - tol), valid_frags[f] * (1.0 + tol)
            i0 = int(np.searchsorted(smz, lo, side="left"))
            i1 = int(np.searchsorted(smz, hi, side="right"))
            if i1 > i0:
                ms2_traces[t, f] = float(np.max(sint[i0:i1]))

        m1_s = int(run.ms1_map[s_abs])
        if 0 <= m1_s < len(run.ms1_rt):
            mp0, mp1 = int(run.ms1_off[m1_s]), int(run.ms1_off[m1_s + 1])
            mmz, mint = run.ms1_mz[mp0:mp1], run.ms1_int[mp0:mp1]
            lo, hi = prec_mz * (1.0 - 3e-6), prec_mz * (1.0 + 3e-6)
            mi0 = int(np.searchsorted(mmz, lo, side="left"))
            mi1 = int(np.searchsorted(mmz, hi, side="right"))
            if mi1 > mi0:
                ms1_m0_trace[t] = float(np.max(mint[mi0:mi1]))

    return {
        "rt_sec": rts[w0:w1].copy(),
        "frag_mz": valid_frags.copy(),
        "ms2_xic": ms2_traces,
        "ms1_m0_xic": ms1_m0_trace,
    }
