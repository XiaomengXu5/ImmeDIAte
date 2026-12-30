# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Triton `[BLOCK_P=16 x BLOCK_F=16]` Single-Launch Two-Pass Zero-Spill GPU Kernel (`v2.1`).

Key micro-architectural properties:
  1. Single kernel launch across all dynamic isolation buckets via `block_to_bucket[bid]`.
  2. `[16 precursors x 16 fragment lanes]` = 256 threads (8 full warps); `f_offs < 12`
     keeps all 12 fragments inside one half-warp for single-round `tl.sum(..., axis=1)`.
  3. Cross-boundary safe 87-column `uint16` lookup `[bin_lo, bin_hi + 1)`.
  4. Two-pass streaming over L1/SRAM-hot `[s_lo, s_hi)` (~25 scans):
       - Pass 1 uses ONLY 3 sliding registers (`prev, curr, next`) to locate `Top-3`
         local maxima indices `(a0, a1, a2)` with zero register-array dynamic indexing.
       - Pass 2 accumulates unsmoothed raw fragment areas & co-elution Pearson r moments
         via pure predicated `tl.where(|s - a_k| <= 2, ...)`, guaranteeing `n_spills == 0`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def dia_16x16_twopass_sketch_kernel(
        # --- Global concatenated MS2 CSR + 87-col uint16 coarse index ---
        ms2_mz_ptr,
        ms2_int_ptr,
        ms2_off_ptr,
        ms2_rt_ptr,
        coarse_bin_i16_ptr,   # int16/uint16 bitcast; recovered via `& 0xFFFF`
        bucket_scan_off_ptr,  # int32 [n_buckets + 1]
        # --- Single-launch block scheduling metadata ---
        block_to_bucket_ptr,  # int32 [N_blocks]
        block_scan_lo_ptr,    # int32 [N_blocks]
        block_scan_hi_ptr,    # int32 [N_blocks]
        # --- Tiled & RT-sorted spectral library (padded to multiples of 16) ---
        lib_frag_mz_ptr,      # float32 [N_tiled_prec, 12]
        lib_frag_int_ptr,     # float32 [N_tiled_prec, 12]
        lib_pred_rt_ptr,      # float32 [N_tiled_prec]
        # --- Compact Top-3 Apex Sketch outputs ---
        out_top3_rt_ptr,      # float32 [N_tiled_prec, 3]
        out_top3_cos_ptr,     # float32 [N_tiled_prec, 3]
        out_top3_farea_ptr,   # float32 [N_tiled_prec, 3, 12]
        out_top3_fcorr_ptr,   # float16 [N_tiled_prec, 3, 12]
        out_top3_scan_ptr,    # int32   [N_tiled_prec, 3]
        out_top3_score_ptr,   # float32 [N_tiled_prec, 3]
        ppm_tol,
        ppm_bias,
        rt_half_win_sec,
        int_half_scans,
        inv_median_ms2_dt,
        N_PRECS_TOTAL: int,
        COARSE_STRIDE: tl.constexpr = 651,
        BLOCK_P: tl.constexpr = 16,
        BLOCK_F: tl.constexpr = 16,
        USE_DT_TRAPZ: tl.constexpr = False,
    ):
        bid = tl.program_id(0)
        bkt = tl.load(block_to_bucket_ptr + bid)
        bkt_base = tl.load(bucket_scan_off_ptr + bkt)
        bkt_end = tl.load(bucket_scan_off_ptr + bkt + 1)
        s_lo = bkt_base + tl.load(block_scan_lo_ptr + bid)
        s_hi = bkt_base + tl.load(block_scan_hi_ptr + bid)

        p_offs = bid * BLOCK_P + tl.arange(0, BLOCK_P)  # [16]
        f_offs = tl.arange(0, BLOCK_F)                  # [16]
        p_valid = p_offs < N_PRECS_TOTAL
        pf_mask = p_valid[:, None] & (f_offs[None, :] < 12)
        pred_rt = tl.load(lib_pred_rt_ptr + p_offs, mask=p_valid, other=-1e6)  # [16]

        lib_offset = p_offs[:, None] * 12 + tl.minimum(f_offs[None, :], 11)
        tgt_mz = tl.load(lib_frag_mz_ptr + lib_offset, mask=pf_mask, other=0.0)
        tgt_w = tl.load(lib_frag_int_ptr + lib_offset, mask=pf_mask, other=0.0)
        lib_norm = tl.sqrt(tl.sum(tgt_w * tgt_w, axis=1)) + 1e-12  # [16]
        tgt_sqrt_w = tl.sqrt(tl.maximum(tgt_w, 0.0))
        lib_sqrt_norm = tl.sqrt(tl.sum(tgt_sqrt_w * tgt_sqrt_w, axis=1)) + 1e-12

        active_frag = tgt_mz > 0.0
        n_lib_f = tl.maximum(tl.sum(active_frag.to(tl.float32), axis=1), 1.0)
        tgt_mz_cal = tgt_mz * (1.0 + ppm_bias)
        mz_lo = tgt_mz_cal * (1.0 - ppm_tol)
        mz_hi = tgt_mz_cal * (1.0 + ppm_tol)
        bin_lo = tl.minimum(tl.maximum(((mz_lo - 200.0) * 0.5).to(tl.int32), 0), 649)
        bin_hi = tl.minimum(tl.maximum(((mz_hi - 200.0) * 0.5).to(tl.int32), 0), 649)

        # ======================================================================
        # PASS 1: 3-register sliding window for Top-3 local maxima (ZERO SPILL)
        # ======================================================================
        prev_sm = tl.zeros([BLOCK_P], dtype=tl.float32)
        curr_sm = tl.zeros([BLOCK_P], dtype=tl.float32)
        raw_m2 = tl.zeros([BLOCK_P], dtype=tl.float32)
        raw_m1 = tl.zeros([BLOCK_P], dtype=tl.float32)

        v0 = tl.zeros([BLOCK_P], dtype=tl.float32)
        v1 = tl.zeros([BLOCK_P], dtype=tl.float32)
        v2 = tl.zeros([BLOCK_P], dtype=tl.float32)
        a0 = tl.full([BLOCK_P], -10, dtype=tl.int32)
        a1 = tl.full([BLOCK_P], -10, dtype=tl.int32)
        a2 = tl.full([BLOCK_P], -10, dtype=tl.int32)

        n_win = s_hi - s_lo
        for step in range(0, n_win + 2):
            in_bounds = step < n_win
            s_cur = tl.minimum(s_lo + step, tl.maximum(s_lo, s_hi - 1))
            cur_rt = tl.load(ms2_rt_ptr + s_cur, mask=in_bounds, other=-1e6)
            in_rt = in_bounds & (tl.abs(cur_rt - pred_rt) <= rt_half_win_sec)
            scan_peak_base = tl.load(ms2_off_ptr + s_cur, mask=in_bounds, other=0)
            cb_row = s_cur * COARSE_STRIDE

            rel_lo = tl.load(coarse_bin_i16_ptr + cb_row + bin_lo, mask=in_bounds & active_frag, other=0).to(tl.int32) & 0xFFFF
            rel_hi = tl.load(coarse_bin_i16_ptr + cb_row + bin_hi + 1, mask=in_bounds & active_frag, other=0).to(tl.int32) & 0xFFFF

            max_span = tl.max(tl.where(in_bounds & active_frag, rel_hi - rel_lo, 0))
            obs_int = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
            for k in range(0, max_span):
                cur_rel = rel_lo + k
                valid_pk = in_bounds & active_frag & (cur_rel < rel_hi)
                pk_idx = scan_peak_base + cur_rel
                pk_mz = tl.load(ms2_mz_ptr + pk_idx, mask=valid_pk, other=0.0)
                in_ppm = valid_pk & (pk_mz >= mz_lo) & (pk_mz <= mz_hi)
                pk_int = tl.load(ms2_int_ptr + pk_idx, mask=in_ppm, other=0.0)
                obs_int = tl.maximum(obs_int, pk_int)

            n_hit = tl.sum((obs_int > 0.0).to(tl.int32), axis=1)
            obs_sqrt = tl.sqrt(tl.maximum(obs_int, 0.0))
            obs_sqrt_norm = tl.sqrt(tl.sum(obs_sqrt * obs_sqrt, axis=1)) + 1e-12
            cos_sqrt_s = tl.sum(obs_sqrt * tgt_sqrt_w, axis=1) / (obs_sqrt_norm * lib_sqrt_norm)
            frag_cov = n_hit.to(tl.float32) / n_lib_f
            tot_s = tl.sum(obs_int, axis=1)
            raw_cur = tl.where(in_rt & (n_hit >= 2), cos_sqrt_s * frag_cov * tl.log2(1.0 + tot_s), 0.0)

            # 3-point [0.25, 0.5, 0.25] smoothed score centered at (step - 1)
            sm_center = tl.where(
                step == 1,
                0.75 * raw_m1 + 0.25 * raw_cur,
                tl.where(
                    step == n_win,
                    0.25 * raw_m2 + 0.75 * raw_m1,
                    0.25 * raw_m2 + 0.50 * raw_m1 + 0.25 * raw_cur,
                ),
            )
            sm_center = tl.where((step >= 1) & (step <= n_win), sm_center, 0.0)

            # Evaluate whether scan `cand_s = s_lo + step - 2` (holding `curr_sm`) is a local maximum
            cand_s = s_lo + step - 2
            is_local_max = (
                (step >= 2)
                & (curr_sm > 0.0)
                & (curr_sm >= prev_sm)
                & (curr_sm > sm_center)
            )

            # Update Top-3 distinct maxima (enforcing >= 2-scan separation from higher peaks)
            beat0 = is_local_max & (curr_sm > v0)
            far_from_0 = tl.abs(cand_s - a0) >= 2
            # If beating v0 and adjacent (< 2 scans) to old a0, replace a0 in-place; else cascade down
            v2 = tl.where(beat0 & far_from_0, v1, v2)
            a2 = tl.where(beat0 & far_from_0, a1, a2)
            v1 = tl.where(beat0 & far_from_0, v0, v1)
            a1 = tl.where(beat0 & far_from_0, a0, a1)
            v0 = tl.where(beat0, curr_sm, v0)
            a0 = tl.where(beat0, cand_s, a0)

            elig1 = is_local_max & (~beat0) & far_from_0
            beat1 = elig1 & (curr_sm > v1)
            far_from_1 = tl.abs(cand_s - a1) >= 2
            v2 = tl.where(beat1 & far_from_1, v1, v2)
            a2 = tl.where(beat1 & far_from_1, a1, a2)
            v1 = tl.where(beat1, curr_sm, v1)
            a1 = tl.where(beat1, cand_s, a1)

            elig2 = elig1 & (~beat1) & far_from_1 & (tl.abs(cand_s - a2) >= 2)
            beat2 = elig2 & (curr_sm > v2)
            v2 = tl.where(beat2, curr_sm, v2)
            a2 = tl.where(beat2, cand_s, a2)

            prev_sm = curr_sm
            curr_sm = sm_center
            raw_m2 = raw_m1
            raw_m1 = raw_cur

        # ======================================================================
        # PASS 2: L1/SRAM-hot predicated narrow-window raw integration (`|s-a_k|<=2`)
        #         with 5 static scalar footprint registers for Leave-One-Out r0
        # ======================================================================
        area0 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
        area1 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
        area2 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)

        x_m2 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
        x_m1 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
        x_00 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
        x_p1 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
        x_p2 = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
        m_m2 = tl.zeros([BLOCK_P], dtype=tl.float32)
        m_m1 = tl.zeros([BLOCK_P], dtype=tl.float32)
        m_00 = tl.zeros([BLOCK_P], dtype=tl.float32)
        m_p1 = tl.zeros([BLOCK_P], dtype=tl.float32)
        m_p2 = tl.zeros([BLOCK_P], dtype=tl.float32)

        for step in range(0, n_win):
            s_cur = s_lo + step
            d0 = s_cur - a0
            w0_shape = (a0 >= 0) & (tl.abs(d0) <= 2)
            w0_int = (a0 >= 0) & (tl.abs(d0) <= int_half_scans)
            w1_int = (a1 >= 0) & (tl.abs(s_cur - a1) <= int_half_scans)
            w2_int = (a2 >= 0) & (tl.abs(s_cur - a2) <= int_half_scans)

            if tl.max((w0_shape | w0_int | w1_int | w2_int).to(tl.int32)) > 0:
                scan_peak_base = tl.load(ms2_off_ptr + s_cur)
                cb_row = s_cur * COARSE_STRIDE
                rel_lo = tl.load(coarse_bin_i16_ptr + cb_row + bin_lo, mask=active_frag, other=0).to(tl.int32) & 0xFFFF
                rel_hi = tl.load(coarse_bin_i16_ptr + cb_row + bin_hi + 1, mask=active_frag, other=0).to(tl.int32) & 0xFFFF
                max_span = tl.max(tl.where(active_frag, rel_hi - rel_lo, 0))

                obs_int = tl.zeros([BLOCK_P, BLOCK_F], dtype=tl.float32)
                for k in range(0, max_span):
                    cur_rel = rel_lo + k
                    valid_pk = active_frag & (cur_rel < rel_hi)
                    pk_idx = scan_peak_base + cur_rel
                    pk_mz = tl.load(ms2_mz_ptr + pk_idx, mask=valid_pk, other=0.0)
                    in_ppm = valid_pk & (pk_mz >= mz_lo) & (pk_mz <= mz_hi)
                    pk_int = tl.load(ms2_int_ptr + pk_idx, mask=in_ppm, other=0.0)
                    obs_int = tl.maximum(obs_int, pk_int)

                if USE_DT_TRAPZ:
                    # Centered scan-interval-weighted (Voronoi / midpoint) quadrature over the
                    # integration support `|s - a_k| <= hw`, normalized by run median MS2 dt
                    # (`inv_median_ms2_dt`). Each scan receives its full local Voronoi width
                    # `0.5 * (t_{s+1} - t_{s-1})` (equivalently a zero-padded trapezoid over
                    # `[a_k - hw - 1, a_k + hw + 1]`), NOT endpoint-halved closed trapezoid on
                    # `[a_k - hw, a_k + hw]`; bucket edges clamp to one-sided span.
                    s_prev = tl.maximum(s_cur - 1, bkt_base)
                    s_next = tl.minimum(s_cur + 1, tl.maximum(bkt_base, bkt_end - 1))
                    rt_prev = tl.load(ms2_rt_ptr + s_prev)
                    rt_next = tl.load(ms2_rt_ptr + s_next)
                    is_edge = (s_cur == bkt_base) | (s_cur == bkt_end - 1)
                    dt_w = tl.maximum(tl.where(is_edge, rt_next - rt_prev, 0.5 * (rt_next - rt_prev)), 0.05)
                    obs_q = obs_int * (dt_w * inv_median_ms2_dt)
                else:
                    obs_q = obs_int

                area0 += tl.where(w0_int[:, None], obs_q, 0.0)
                area1 += tl.where(w1_int[:, None], obs_q, 0.0)
                area2 += tl.where(w2_int[:, None], obs_q, 0.0)

                x_m2 = tl.where((w0_shape & (d0 == -2))[:, None], obs_int, x_m2)
                x_m1 = tl.where((w0_shape & (d0 == -1))[:, None], obs_int, x_m1)
                x_00 = tl.where((w0_shape & (d0 == 0))[:, None], obs_int, x_00)
                x_p1 = tl.where((w0_shape & (d0 == 1))[:, None], obs_int, x_p1)
                x_p2 = tl.where((w0_shape & (d0 == 2))[:, None], obs_int, x_p2)
                m_m2 = tl.where(w0_shape & (d0 == -2), 1.0, m_m2)
                m_m1 = tl.where(w0_shape & (d0 == -1), 1.0, m_m1)
                m_00 = tl.where(w0_shape & (d0 == 0), 1.0, m_00)
                m_p1 = tl.where(w0_shape & (d0 == 1), 1.0, m_p1)
                m_p2 = tl.where(w0_shape & (d0 == 2), 1.0, m_p2)

        # Store Top-3 RTs, cosine scores, raw unsmoothed areas, and Leave-One-Out rank-0 co-elution r
        rt0 = tl.load(ms2_rt_ptr + tl.maximum(a0, 0), mask=p_valid & (a0 >= 0), other=0.0)
        rt1 = tl.load(ms2_rt_ptr + tl.maximum(a1, 0), mask=p_valid & (a1 >= 0), other=0.0)
        rt2 = tl.load(ms2_rt_ptr + tl.maximum(a2, 0), mask=p_valid & (a2 >= 0), other=0.0)

        tl.store(out_top3_rt_ptr + p_offs * 3 + 0, rt0, mask=p_valid)
        tl.store(out_top3_rt_ptr + p_offs * 3 + 1, rt1, mask=p_valid)
        tl.store(out_top3_rt_ptr + p_offs * 3 + 2, rt2, mask=p_valid)

        tl.store(out_top3_scan_ptr + p_offs * 3 + 0, tl.where(a0 >= 0, a0, -1), mask=p_valid)
        tl.store(out_top3_scan_ptr + p_offs * 3 + 1, tl.where(a1 >= 0, a1, -1), mask=p_valid)
        tl.store(out_top3_scan_ptr + p_offs * 3 + 2, tl.where(a2 >= 0, a2, -1), mask=p_valid)

        tl.store(out_top3_score_ptr + p_offs * 3 + 0, tl.where(a0 >= 0, v0, 0.0), mask=p_valid)
        tl.store(out_top3_score_ptr + p_offs * 3 + 1, tl.where(a1 >= 0, v1, 0.0), mask=p_valid)
        tl.store(out_top3_score_ptr + p_offs * 3 + 2, tl.where(a2 >= 0, v2, 0.0), mask=p_valid)

        cos0 = tl.sum(area0 * tgt_w, axis=1) / ((tl.sqrt(tl.sum(area0 * area0, axis=1)) + 1e-12) * lib_norm)
        cos1 = tl.sum(area1 * tgt_w, axis=1) / ((tl.sqrt(tl.sum(area1 * area1, axis=1)) + 1e-12) * lib_norm)
        cos2 = tl.sum(area2 * tgt_w, axis=1) / ((tl.sqrt(tl.sum(area2 * area2, axis=1)) + 1e-12) * lib_norm)

        tl.store(out_top3_cos_ptr + p_offs * 3 + 0, tl.where(a0 >= 0, cos0, 0.0), mask=p_valid)
        tl.store(out_top3_cos_ptr + p_offs * 3 + 1, tl.where(a1 >= 0, cos1, 0.0), mask=p_valid)
        tl.store(out_top3_cos_ptr + p_offs * 3 + 2, tl.where(a2 >= 0, cos2, 0.0), mask=p_valid)

        f_store_mask = pf_mask
        base_f0 = (p_offs[:, None] * 3 + 0) * 12 + f_offs[None, :]
        base_f1 = (p_offs[:, None] * 3 + 1) * 12 + f_offs[None, :]
        base_f2 = (p_offs[:, None] * 3 + 2) * 12 + f_offs[None, :]

        tl.store(out_top3_farea_ptr + base_f0, area0, mask=f_store_mask)
        tl.store(out_top3_farea_ptr + base_f1, area1, mask=f_store_mask)
        tl.store(out_top3_farea_ptr + base_f2, area2, mask=f_store_mask)

        # Closed-form Leave-One-Out Unit-Norm Co-elution Pearson r across 5 static registers
        sum_shape = x_m2 + x_m1 + x_00 + x_p1 + x_p2
        n_pts = tl.maximum(m_m2 + m_m1 + m_00 + m_p1 + m_p2, 1.0)[:, None]
        mean_x = sum_shape / n_pts
        c_m2 = (x_m2 - mean_x) * m_m2[:, None]
        c_m1 = (x_m1 - mean_x) * m_m1[:, None]
        c_00 = (x_00 - mean_x) * m_00[:, None]
        c_p1 = (x_p1 - mean_x) * m_p1[:, None]
        c_p2 = (x_p2 - mean_x) * m_p2[:, None]
        norm_x = tl.sqrt(c_m2 * c_m2 + c_m1 * c_m1 + c_00 * c_00 + c_p1 * c_p1 + c_p2 * c_p2)
        valid_sh = active_frag & (sum_shape > 0.0) & (norm_x > 1e-6)
        inv_nx = tl.where(valid_sh, 1.0 / (norm_x + 1e-12), 0.0)
        u_m2, u_m1, u_00, u_p1, u_p2 = c_m2 * inv_nx, c_m1 * inv_nx, c_00 * inv_nx, c_p1 * inv_nx, c_p2 * inv_nx

        s_m2 = tl.sum(u_m2, axis=1)
        s_m1 = tl.sum(u_m1, axis=1)
        s_00 = tl.sum(u_00, axis=1)
        s_p1 = tl.sum(u_p1, axis=1)
        s_p2 = tl.sum(u_p2, axis=1)
        s_norm2 = (s_m2 * s_m2 + s_m1 * s_m1 + s_00 * s_00 + s_p1 * s_p1 + s_p2 * s_p2)[:, None]
        dot_us = (
            u_m2 * s_m2[:, None]
            + u_m1 * s_m1[:, None]
            + u_00 * s_00[:, None]
            + u_p1 * s_p1[:, None]
            + u_p2 * s_p2[:, None]
        )
        loo_norm = tl.sqrt(tl.maximum(s_norm2 - 2.0 * dot_us + 1.0, 0.0))
        r0 = tl.where(valid_sh & (loo_norm > 1e-6), (dot_us - 1.0) / (loo_norm + 1e-12), 0.0)
        r0 = tl.minimum(tl.maximum(r0, -1.0), 1.0).to(tl.float16)
        tl.store(out_top3_fcorr_ptr + base_f0, r0, mask=f_store_mask)


    @triton.jit
    def ms1_ms2_detail_companion_kernel(
        # --- MS1 CSR ---
        ms1_mz_ptr,
        ms1_int_ptr,
        ms1_off_ptr,
        ms1_rt_ptr,
        ms1_map_ptr,
        # --- MS2 CSR + 651-col uint16 coarse index ---
        ms2_mz_ptr,
        ms2_int_ptr,
        ms2_off_ptr,
        coarse_bin_i16_ptr,
        bucket_scan_off_ptr,
        # --- Library per-precursor metadata ---
        lib_prec_mz_ptr,      # float32 [N_prec]
        lib_charge_ptr,       # int32   [N_prec]
        lib_bucket_ptr,       # int32   [N_prec]
        lib_frag_mz_ptr,      # float32 [N_prec, 12]
        # --- Candidate apex indices from Kernel 1 ---
        top3_scan_ptr,        # int32   [N_prec * 3]
        # --- Outputs (per candidate cid = p*3 + rank) ---
        out_ms1_iso_cos_ptr,  # float32 [N_cands]
        out_ms1_m1_rat_ptr,   # float32 [N_cands]
        out_ms1_ppm_ptr,      # float32 [N_cands]
        out_ms1_m0_area_ptr,  # float32 [N_cands]
        out_ms1_ms2_r_ptr,    # float32 [N_cands]
        out_ms2_ppm_med_ptr,  # float32 [N_cands]
        out_ms2_ppm_mad_ptr,  # float32 [N_cands]
        out_apex_snr_ptr,     # float32 [N_cands]
        out_apex_fwhm_ptr,    # float32 [N_cands]
        out_apex_asym_ptr,    # float32 [N_cands]
        out_chimeric_bg_ptr,  # float32 [N_cands]
        out_top3_fcorr_ptr,   # float16 [N_cands, 12] (updates rank > 0)
        ms1_ppm_tol,
        ms1_ppm_bias,
        ms2_ppm_tol,
        ms2_ppm_bias,
        inv_median_ms1_dt,
        N_MS1_SCANS: int,
        N_CANDS: int,
        COARSE_STRIDE: tl.constexpr = 651,
        BLOCK_C: tl.constexpr = 128,
        USE_APEX_7SCAN_MS1: tl.constexpr = False,
    ):
        cid = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
        c_valid = cid < N_CANDS
        p = cid // 3
        rank = cid % 3

        a_scan = tl.load(top3_scan_ptr + cid, mask=c_valid, other=-1)
        active = c_valid & (a_scan >= 0)

        # ==================================================================
        # PART A: Orbitrap MS1 M-1 / M0 / M+1 / M+2 across +/-1 MS1 scans
        # ==================================================================
        ms1_c = tl.load(ms1_map_ptr + tl.maximum(a_scan, 0), mask=active, other=-1)
        prec_mz = tl.load(lib_prec_mz_ptr + p, mask=active, other=0.0)
        chg = tl.maximum(tl.load(lib_charge_ptr + p, mask=active, other=2), 1).to(tl.float32)
        step_da = 1.00335483 / chg
        m0_cal = prec_mz * (1.0 + ms1_ppm_bias)

        s_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s_m0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s_p1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s_p2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m0_t0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m0_t1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m0_t2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m0_best_v = tl.zeros([BLOCK_C], dtype=tl.float32)
        m0_best_ppm = tl.zeros([BLOCK_C], dtype=tl.float32)

        if USE_APEX_7SCAN_MS1:
            # Pass A1: Locate true Orbitrap MS1 apex within ms1_c +/- 2 scans (~+/-1.1 s)
            # and capture (m0_t0, m0_t1, m0_t2) at ms1_c + (-1, 0, +1) for ms1_ms2_r.
            s1_ap = ms1_c
            ap_m0_max = tl.full([BLOCK_C], -1.0, dtype=tl.float32)
            q_lo0 = m0_cal * (1.0 - ms1_ppm_tol)
            q_hi0 = m0_cal * (1.0 + ms1_ppm_tol)

            for off_i in range(5):
                s1 = ms1_c + (off_i - 2)
                s1_ok = active & (s1 >= 0) & (s1 < N_MS1_SCANS) & (prec_mz > 0.0)
                s1_safe = tl.maximum(tl.minimum(s1, N_MS1_SCANS - 1), 0)
                p0 = tl.load(ms1_off_ptr + s1_safe, mask=s1_ok, other=0)
                p1 = tl.load(ms1_off_ptr + s1_safe + 1, mask=s1_ok, other=0)
                has_ms1 = s1_ok & (p1 > p0)

                lo = p0
                hi = p1
                for _ in range(13):
                    mid = (lo + hi) >> 1
                    m_mz = tl.load(ms1_mz_ptr + mid, mask=has_ms1 & (mid < p1), other=1e9)
                    go_r = m_mz < q_lo0
                    lo = tl.where(go_r, mid + 1, lo)
                    hi = tl.where(go_r, hi, mid)

                best_v = tl.zeros([BLOCK_C], dtype=tl.float32)
                best_m = tl.zeros([BLOCK_C], dtype=tl.float32)
                for d in range(3):
                    idx = lo + d
                    ok = has_ms1 & (idx < p1)
                    pmz = tl.load(ms1_mz_ptr + idx, mask=ok, other=0.0)
                    in_w = ok & (pmz >= q_lo0) & (pmz <= q_hi0)
                    pint = tl.load(ms1_int_ptr + idx, mask=in_w, other=0.0)
                    bet = pint > best_v
                    best_v = tl.where(bet, pint, best_v)
                    best_m = tl.where(bet, pmz, best_m)

                better_ap = s1_ok & (best_v > ap_m0_max)
                ap_m0_max = tl.where(better_ap, best_v, ap_m0_max)
                s1_ap = tl.where(better_ap, s1, s1_ap)

                if off_i == 1:
                    m0_t0 = best_v
                elif off_i == 2:
                    m0_t1 = best_v
                elif off_i == 3:
                    m0_t2 = best_v

                # Evaluate Averagine (M-1, M0, M+1, M+2) strictly on fixed ms1_c +/- 1 (zero decoy argmax bias!)
                if off_i >= 1 and off_i <= 3:
                    s_m0 += best_v
                    upd_ppm = best_v > m0_best_v
                    m0_best_v = tl.where(upd_ppm, best_v, m0_best_v)
                    m0_best_ppm = tl.where(upd_ppm, (best_m - m0_cal) / (m0_cal + 1e-12) * 1e6, m0_best_ppm)
                    for iso_k in range(3):
                        iso_off = -1.0 if iso_k == 0 else (1.0 if iso_k == 1 else 2.0)
                        tgt = m0_cal + iso_off * step_da
                        q_lo = tgt * (1.0 - ms1_ppm_tol)
                        q_hi = tgt * (1.0 + ms1_ppm_tol)
                        lo2 = p0
                        hi2 = p1
                        for _ in range(13):
                            mid = (lo2 + hi2) >> 1
                            m_mz = tl.load(ms1_mz_ptr + mid, mask=has_ms1 & (mid < p1), other=1e9)
                            go_r = m_mz < q_lo
                            lo2 = tl.where(go_r, mid + 1, lo2)
                            hi2 = tl.where(go_r, hi2, mid)
                        bv2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                        for d in range(3):
                            idx = lo2 + d
                            ok = has_ms1 & (idx < p1)
                            pmz = tl.load(ms1_mz_ptr + idx, mask=ok, other=0.0)
                            in_w = ok & (pmz >= q_lo) & (pmz <= q_hi)
                            pint = tl.load(ms1_int_ptr + idx, mask=in_w, other=0.0)
                            bv2 = tl.maximum(bv2, pint)
                        if iso_k == 0:
                            s_m1 += bv2
                        elif iso_k == 1:
                            s_p1 += bv2
                        else:
                            s_p2 += bv2

            # Pass A2: Exact 7-scan apex-centered non-uniform dt trapezoidal integral of M0 around s1_ap
            s_m0_trapz = tl.zeros([BLOCK_C], dtype=tl.float32)
            prev_t = tl.zeros([BLOCK_C], dtype=tl.float32)
            prev_y = tl.zeros([BLOCK_C], dtype=tl.float32)
            has_prev = tl.zeros([BLOCK_C], dtype=tl.int32)

            for j_i in range(7):
                s1 = s1_ap + (j_i - 3)
                s1_ok = active & (s1 >= 0) & (s1 < N_MS1_SCANS) & (prec_mz > 0.0)
                s1_safe = tl.maximum(tl.minimum(s1, N_MS1_SCANS - 1), 0)
                t_cur = tl.load(ms1_rt_ptr + s1_safe, mask=s1_ok, other=0.0)
                p0 = tl.load(ms1_off_ptr + s1_safe, mask=s1_ok, other=0)
                p1 = tl.load(ms1_off_ptr + s1_safe + 1, mask=s1_ok, other=0)
                has_ms1 = s1_ok & (p1 > p0)

                lo = p0
                hi = p1
                for _ in range(13):
                    mid = (lo + hi) >> 1
                    m_mz = tl.load(ms1_mz_ptr + mid, mask=has_ms1 & (mid < p1), other=1e9)
                    go_r = m_mz < q_lo0
                    lo = tl.where(go_r, mid + 1, lo)
                    hi = tl.where(go_r, hi, mid)

                y_cur = tl.zeros([BLOCK_C], dtype=tl.float32)
                for d in range(3):
                    idx = lo + d
                    ok = has_ms1 & (idx < p1)
                    pmz = tl.load(ms1_mz_ptr + idx, mask=ok, other=0.0)
                    in_w = ok & (pmz >= q_lo0) & (pmz <= q_hi0)
                    pint = tl.load(ms1_int_ptr + idx, mask=in_w, other=0.0)
                    y_cur = tl.maximum(y_cur, pint)

                dt_seg = tl.maximum(t_cur - prev_t, 0.0) * inv_median_ms1_dt
                s_m0_trapz += tl.where(s1_ok & (has_prev != 0), 0.5 * (prev_y + y_cur) * dt_seg, 0.0)
                prev_t = tl.where(s1_ok, t_cur, prev_t)
                prev_y = tl.where(s1_ok, y_cur, prev_y)
                has_prev = tl.where(s1_ok, 1, has_prev)

            s_m0_out = s_m0_trapz
        else:
            for dt_i in range(3):
                s1 = ms1_c + (dt_i - 1)
                s1_ok = active & (s1 >= 0) & (s1 < N_MS1_SCANS) & (prec_mz > 0.0)
                p0 = tl.load(ms1_off_ptr + tl.maximum(s1, 0), mask=s1_ok, other=0)
                p1 = tl.load(ms1_off_ptr + tl.maximum(s1, 0) + 1, mask=s1_ok, other=0)
                has_ms1 = s1_ok & (p1 > p0)

                for iso_i in range(4):
                    tgt = m0_cal + (iso_i - 1) * step_da
                    q_lo = tgt * (1.0 - ms1_ppm_tol)
                    q_hi = tgt * (1.0 + ms1_ppm_tol)

                    lo = p0
                    hi = p1
                    for _ in range(13):
                        mid = (lo + hi) >> 1
                        m_mz = tl.load(ms1_mz_ptr + mid, mask=has_ms1 & (mid < p1), other=1e9)
                        go_r = m_mz < q_lo
                        lo = tl.where(go_r, mid + 1, lo)
                        hi = tl.where(go_r, hi, mid)

                    best_v = tl.zeros([BLOCK_C], dtype=tl.float32)
                    best_m = tl.zeros([BLOCK_C], dtype=tl.float32)
                    for d in range(3):
                        idx = lo + d
                        ok = has_ms1 & (idx < p1)
                        pmz = tl.load(ms1_mz_ptr + idx, mask=ok, other=0.0)
                        in_w = ok & (pmz >= q_lo) & (pmz <= q_hi)
                        pint = tl.load(ms1_int_ptr + idx, mask=in_w, other=0.0)
                        better = pint > best_v
                        best_v = tl.where(better, pint, best_v)
                        best_m = tl.where(better, pmz, best_m)

                    if iso_i == 0:
                        s_m1 += best_v
                    elif iso_i == 1:
                        s_m0 += best_v
                        if dt_i == 0:
                            m0_t0 = best_v
                        elif dt_i == 1:
                            m0_t1 = best_v
                        else:
                            m0_t2 = best_v
                        upd_ppm = best_v > m0_best_v
                        m0_best_v = tl.where(upd_ppm, best_v, m0_best_v)
                        m0_best_ppm = tl.where(upd_ppm, (best_m - tgt) / (tgt + 1e-12) * 1e6, m0_best_ppm)
                    elif iso_i == 2:
                        s_p1 += best_v
                    else:
                        s_p2 += best_v

            s_m0_out = s_m0

        # Averagine theoretical (M0, M+1, M+2) envelope cosine
        neutral_mass = tl.maximum((prec_mz - 1.00727647) * chg, 100.0)
        lam = tl.maximum(0.05, 0.000594 * neutral_mass)
        th0 = 1.0
        th1 = lam
        th2 = 0.5 * lam * lam
        th_norm = tl.sqrt(th0 * th0 + th1 * th1 + th2 * th2) + 1e-12
        obs_norm = tl.sqrt(s_m0 * s_m0 + s_p1 * s_p1 + s_p2 * s_p2)
        ms1_iso_cos = tl.where(obs_norm > 0.0, (s_m0 * th0 + s_p1 * th1 + s_p2 * th2) / (obs_norm * th_norm + 1e-12), 0.0)
        ms1_m1_rat = tl.where(s_m0 > 0.0, s_m1 / (s_m0 + 1.0), tl.where(s_m1 > 0.0, 1.0, 0.0))

        # ==================================================================
        # PART B: MS2 Apex ppm error, 5-scan shape, flanks & rank>0 coelution
        # ==================================================================
        bkt = tl.load(lib_bucket_ptr + p, mask=active, other=0)
        bkt_s0 = tl.load(bucket_scan_off_ptr + tl.maximum(bkt, 0), mask=active, other=0)
        bkt_s1 = tl.load(bucket_scan_off_ptr + tl.maximum(bkt, 0) + 1, mask=active, other=0)

        tr_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        tr_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        tr_00 = tl.zeros([BLOCK_C], dtype=tl.float32)
        tr_p1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        tr_p2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        fl_l = tl.zeros([BLOCK_C], dtype=tl.float32)
        fl_r = tl.zeros([BLOCK_C], dtype=tl.float32)

        ppm_wsum = tl.zeros([BLOCK_C], dtype=tl.float32)
        ppm_abssum = tl.zeros([BLOCK_C], dtype=tl.float32)
        ppm_w = tl.zeros([BLOCK_C], dtype=tl.float32)

        for f in range(6):
            fmz = tl.load(lib_frag_mz_ptr + p * 12 + f, mask=active, other=0.0)
            f_ok = active & (fmz > 0.0)
            fmz_cal = fmz * (1.0 + ms2_ppm_bias)
            flo = fmz_cal * (1.0 - ms2_ppm_tol)
            fhi = fmz_cal * (1.0 + ms2_ppm_tol)
            blo = tl.minimum(tl.maximum(((flo - 200.0) * 0.5).to(tl.int32), 0), 649)
            bhi = tl.minimum(tl.maximum(((fhi - 200.0) * 0.5).to(tl.int32), 0), 649)

            for d_i in range(7):
                # Map d_i = 0..6 -> offset (-4, -2, -1, 0, +1, +2, +4)
                off = -4 if d_i == 0 else (4 if d_i == 6 else d_i - 3)
                s_q = a_scan + off
                sq_ok = f_ok & (s_q >= bkt_s0) & (s_q < bkt_s1)
                s_safe = tl.maximum(s_q, 0)
                base_p = tl.load(ms2_off_ptr + s_safe, mask=sq_ok, other=0)
                cb_row = s_safe * COARSE_STRIDE
                rlo = tl.load(coarse_bin_i16_ptr + cb_row + blo, mask=sq_ok, other=0).to(tl.int32) & 0xFFFF
                rhi = tl.load(coarse_bin_i16_ptr + cb_row + bhi + 1, mask=sq_ok, other=0).to(tl.int32) & 0xFFFF
                span = tl.minimum(tl.max(tl.where(sq_ok, rhi - rlo, 0)), 48)

                bv = tl.zeros([BLOCK_C], dtype=tl.float32)
                bm = tl.zeros([BLOCK_C], dtype=tl.float32)
                for k in range(0, span):
                    cr = rlo + k
                    vpk = sq_ok & (cr < rhi)
                    pk_i = base_p + cr
                    pmz = tl.load(ms2_mz_ptr + pk_i, mask=vpk, other=0.0)
                    in_p = vpk & (pmz >= flo) & (pmz <= fhi)
                    pint = tl.load(ms2_int_ptr + pk_i, mask=in_p, other=0.0)
                    bet = pint > bv
                    bv = tl.where(bet, pint, bv)
                    bm = tl.where(bet, pmz, bm)

                if d_i == 0:
                    fl_l += bv
                elif d_i == 1:
                    tr_m2 += bv
                elif d_i == 2:
                    tr_m1 += bv
                elif d_i == 3:
                    tr_00 += bv
                    hit_a = bv > 0.0
                    perr = tl.where(hit_a, (bm - fmz_cal) / (fmz_cal + 1e-12) * 1e6, 0.0)
                    ppm_wsum += bv * perr
                    ppm_abssum += bv * tl.abs(perr)
                    ppm_w += bv
                elif d_i == 4:
                    tr_p1 += bv
                elif d_i == 5:
                    tr_p2 += bv
                else:
                    fl_r += bv

        # Populate rank > 0 fragment co-elution Pearson r against 5-point consensus trace
        need_r = active & (rank > 0)
        if tl.max(need_r.to(tl.int32)) > 0:
            cm = (tr_m2 + tr_m1 + tr_00 + tr_p1 + tr_p2) * 0.2
            cm2, cm1, c00, cp1, cp2 = tr_m2 - cm, tr_m1 - cm, tr_00 - cm, tr_p1 - cm, tr_p2 - cm
            cnorm = tl.sqrt(cm2 * cm2 + cm1 * cm1 + c00 * c00 + cp1 * cp1 + cp2 * cp2)
            for f in range(12):
                fmz = tl.load(lib_frag_mz_ptr + p * 12 + f, mask=need_r, other=0.0)
                f_ok = need_r & (fmz > 0.0) & (cnorm > 1e-6)
                fmz_cal = fmz * (1.0 + ms2_ppm_bias)
                flo = fmz_cal * (1.0 - ms2_ppm_tol)
                fhi = fmz_cal * (1.0 + ms2_ppm_tol)
                blo = tl.minimum(tl.maximum(((flo - 200.0) * 0.5).to(tl.int32), 0), 649)
                bhi = tl.minimum(tl.maximum(((fhi - 200.0) * 0.5).to(tl.int32), 0), 649)

                xm2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                xm1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                x00 = tl.zeros([BLOCK_C], dtype=tl.float32)
                xp1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                xp2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                for d_i in range(5):
                    s_q = a_scan + (d_i - 2)
                    sq_ok = f_ok & (s_q >= bkt_s0) & (s_q < bkt_s1)
                    s_safe = tl.maximum(s_q, 0)
                    base_p = tl.load(ms2_off_ptr + s_safe, mask=sq_ok, other=0)
                    cb_row = s_safe * COARSE_STRIDE
                    rlo = tl.load(coarse_bin_i16_ptr + cb_row + blo, mask=sq_ok, other=0).to(tl.int32) & 0xFFFF
                    rhi = tl.load(coarse_bin_i16_ptr + cb_row + bhi + 1, mask=sq_ok, other=0).to(tl.int32) & 0xFFFF
                    span = tl.minimum(tl.max(tl.where(sq_ok, rhi - rlo, 0)), 48)
                    bv = tl.zeros([BLOCK_C], dtype=tl.float32)
                    for k in range(0, span):
                        cr = rlo + k
                        vpk = sq_ok & (cr < rhi)
                        pk_i = base_p + cr
                        pmz = tl.load(ms2_mz_ptr + pk_i, mask=vpk, other=0.0)
                        in_p = vpk & (pmz >= flo) & (pmz <= fhi)
                        pint = tl.load(ms2_int_ptr + pk_i, mask=in_p, other=0.0)
                        bv = tl.maximum(bv, pint)
                    if d_i == 0:
                        xm2 = bv
                    elif d_i == 1:
                        xm1 = bv
                    elif d_i == 2:
                        x00 = bv
                    elif d_i == 3:
                        xp1 = bv
                    else:
                        xp2 = bv

                xm = (xm2 + xm1 + x00 + xp1 + xp2) * 0.2
                dxm2, dxm1, dx00, dxp1, dxp2 = xm2 - xm, xm1 - xm, x00 - xm, xp1 - xm, xp2 - xm
                xnorm = tl.sqrt(dxm2 * dxm2 + dxm1 * dxm1 + dx00 * dx00 + dxp1 * dxp1 + dxp2 * dxp2)
                dot_xc = dxm2 * cm2 + dxm1 * cm1 + dx00 * c00 + dxp1 * cp1 + dxp2 * cp2
                rf = tl.where(f_ok & (xnorm > 1e-6), dot_xc / (xnorm * cnorm + 1e-12), 0.0)
                rf = tl.minimum(tl.maximum(rf, -1.0), 1.0).to(tl.float16)
                tl.store(out_top3_fcorr_ptr + cid * 12 + f, rf, mask=need_r)

        # Final derived MS2 apex physics & MS1-MS2 3-point co-elution r
        ms2_ppm_med = tl.where(ppm_w > 0.0, ppm_wsum / (ppm_w + 1e-12), 0.0)
        ms2_ppm_mad = tl.where(ppm_w > 0.0, ppm_abssum / (ppm_w + 1e-12), 0.0)
        flank_avg = 0.5 * (fl_l + fl_r)
        apex_snr = tl.log2((tr_00 + 1.0) / (flank_avg + 1.0))
        chimeric_bg = flank_avg / (tr_00 + flank_avg + 1.0)
        half_h = 0.5 * tr_00
        lw = (tr_m1 >= half_h).to(tl.float32) + ((tr_m1 >= half_h) & (tr_m2 >= half_h)).to(tl.float32)
        rw = (tr_p1 >= half_h).to(tl.float32) + ((tr_p1 >= half_h) & (tr_p2 >= half_h)).to(tl.float32)
        apex_fwhm = tl.where(tr_00 > 0.0, 1.0 + lw + rw, 0.0)
        apex_asym = (rw + 1.0) / (lw + 1.0)

        # 3-point MS1 M0 vs MS2 trace Pearson r
        am = (m0_t0 + m0_t1 + m0_t2) / 3.0
        bm = (tr_m1 + tr_00 + tr_p1) / 3.0
        a0c, a1c, a2c = m0_t0 - am, m0_t1 - am, m0_t2 - am
        b0c, b1c, b2c = tr_m1 - bm, tr_00 - bm, tr_p1 - bm
        na = tl.sqrt(a0c * a0c + a1c * a1c + a2c * a2c)
        nb = tl.sqrt(b0c * b0c + b1c * b1c + b2c * b2c)
        ms1_ms2_r = tl.where((na > 1e-6) & (nb > 1e-6), (a0c * b0c + a1c * b1c + a2c * b2c) / (na * nb + 1e-12), 0.0)
        ms1_ms2_r = tl.minimum(tl.maximum(ms1_ms2_r, -1.0), 1.0)

        tl.store(out_ms1_iso_cos_ptr + cid, tl.where(active, ms1_iso_cos, 0.0), mask=c_valid)
        tl.store(out_ms1_m1_rat_ptr + cid, tl.where(active, ms1_m1_rat, 0.0), mask=c_valid)
        tl.store(out_ms1_ppm_ptr + cid, tl.where(active, m0_best_ppm, 0.0), mask=c_valid)
        tl.store(out_ms1_m0_area_ptr + cid, tl.where(active, s_m0_out, 0.0), mask=c_valid)
        tl.store(out_ms1_ms2_r_ptr + cid, tl.where(active, ms1_ms2_r, 0.0), mask=c_valid)
        tl.store(out_ms2_ppm_med_ptr + cid, tl.where(active, ms2_ppm_med, 0.0), mask=c_valid)
        tl.store(out_ms2_ppm_mad_ptr + cid, tl.where(active, ms2_ppm_mad, 0.0), mask=c_valid)
        tl.store(out_apex_snr_ptr + cid, tl.where(active, apex_snr, 0.0), mask=c_valid)
        tl.store(out_apex_fwhm_ptr + cid, tl.where(active, apex_fwhm, 0.0), mask=c_valid)
        tl.store(out_apex_asym_ptr + cid, tl.where(active, apex_asym, 1.0), mask=c_valid)
        tl.store(out_chimeric_bg_ptr + cid, tl.where(active, chimeric_bg, 0.0), mask=c_valid)


def audit_kernel_zero_spill(compiled_kernel) -> Tuple[int, int]:
    """
    Container-safe register spill check (`n_regs`, `n_spills`) that reads PTX/SASS
    metadata directly without requiring root `ncu` hardware performance counters!
    """
    n_regs = getattr(compiled_kernel, "n_regs", -1)
    n_spills = getattr(compiled_kernel, "n_spills", 0)
    if n_spills != 0:
        raise RuntimeError(
            f"[PERF GATE FAILED] Triton kernel spilled {n_spills} bytes to Local Memory! "
            f"(n_regs={n_regs})"
        )
    return int(n_regs), int(n_spills)


def compute_inv_median_dt(
    rt_tensor: "torch.Tensor",
    min_dt: float = 0.05,
    max_dt: float = 30.0,
) -> float:
    """
    Compute `1.0 / median(dt)` across valid intra-bucket positive scan intervals (`< 0.1 ms`).
    Used to make `dt`-weighted quadrature dimensionless (`dt_w / run_median_dt`):
    centered Voronoi quadrature on MS2 and 7-scan non-uniform trapezoidal integration on MS1,
    eliminating within-run AGC cycle jitter WITHOUT introducing run-to-run cycle-time scale drift.
    """
    if rt_tensor.numel() < 2:
        return 1.0
    diffs = rt_tensor[1:] - rt_tensor[:-1]
    valid = diffs[(diffs > min_dt) & (diffs < max_dt)]
    if valid.numel() == 0:
        return 1.0
    med_dt = float(valid.median().item())
    if not np.isfinite(med_dt) or med_dt <= 1e-4:
        return 1.0
    return 1.0 / med_dt


def launch_triton_twopass_sketch(
    gpu_tensors: Dict[str, "torch.Tensor"],
    tiled_frag_mz: "torch.Tensor",
    tiled_frag_int: "torch.Tensor",
    tiled_pred_rt: "torch.Tensor",
    block_to_bucket: "torch.Tensor",
    block_scan_lo: "torch.Tensor",
    block_scan_hi: "torch.Tensor",
    ppm_tol: float = 5.0,
    ppm_bias: float = 0.0,
    rt_half_win_sec: float = 15.0,
    int_half_scans: int = 2,
    use_dt_trapz: bool = False,
    inv_median_ms2_dt: Optional[float] = None,
) -> Tuple[Dict[str, "torch.Tensor"], Dict[str, int]]:
    """Launch single-grid `[16x16]` Triton kernel across all dynamic buckets."""
    if not HAS_TRITON:
        raise RuntimeError("OpenAI Triton is required on Linux CUDA GPUs.")

    n_precs = tiled_frag_mz.shape[0]
    n_blocks = block_to_bucket.shape[0]
    dev = tiled_frag_mz.device

    out_rt = torch.zeros((n_precs, 3), dtype=torch.float32, device=dev)
    out_cos = torch.zeros((n_precs, 3), dtype=torch.float32, device=dev)
    out_farea = torch.zeros((n_precs, 3, 12), dtype=torch.float32, device=dev)
    out_fcorr = torch.zeros((n_precs, 3, 12), dtype=torch.float16, device=dev)
    out_scan = torch.full((n_precs, 3), -1, dtype=torch.int32, device=dev)
    out_score = torch.zeros((n_precs, 3), dtype=torch.float32, device=dev)

    if use_dt_trapz:
        inv_med_dt = (
            float(inv_median_ms2_dt)
            if inv_median_ms2_dt is not None
            else compute_inv_median_dt(gpu_tensors["ms2_rt"], min_dt=0.05, max_dt=30.0)
        )
    else:
        inv_med_dt = 1.0

    compiled = dia_16x16_twopass_sketch_kernel[(n_blocks,)](
        gpu_tensors["ms2_mz"],
        gpu_tensors["ms2_int"],
        gpu_tensors["ms2_off"],
        gpu_tensors["ms2_rt"],
        gpu_tensors["coarse_bin"],
        gpu_tensors["bucket_scan_off"],
        block_to_bucket,
        block_scan_lo,
        block_scan_hi,
        tiled_frag_mz,
        tiled_frag_int,
        tiled_pred_rt,
        out_rt,
        out_cos,
        out_farea,
        out_fcorr,
        out_scan,
        out_score,
        float(ppm_tol * 1e-6),
        float(ppm_bias * 1e-6),
        float(rt_half_win_sec),
        int(int_half_scans),
        float(inv_med_dt),
        N_PRECS_TOTAL=n_precs,
        USE_DT_TRAPZ=bool(use_dt_trapz),
        num_warps=8,
    )
    n_regs, n_spills = audit_kernel_zero_spill(compiled)
    outputs = {
        "top3_rt_sec": out_rt,
        "top3_cos": out_cos,
        "top3_frag_areas": out_farea,
        "top3_frag_corr": out_fcorr,
        "top3_scan": out_scan,
        "top3_score": out_score,
    }
    return outputs, {"n_regs": n_regs, "n_spills": n_spills, "n_blocks": int(n_blocks)}


def launch_triton_ms1_ms2_detail(
    gpu_tensors: Dict[str, "torch.Tensor"],
    tiled_prec_mz: "torch.Tensor",
    tiled_charge: "torch.Tensor",
    tiled_bucket: "torch.Tensor",
    tiled_frag_mz: "torch.Tensor",
    triton_out: Dict[str, "torch.Tensor"],
    ms1_ppm_tol: float = 5.0,
    ms1_ppm_bias: float = 0.0,
    ms2_ppm_tol: float = 6.5,
    ms2_ppm_bias: float = 0.0,
    use_apex_7scan_ms1: bool = False,
    inv_median_ms1_dt: Optional[float] = None,
) -> Tuple[Dict[str, "torch.Tensor"], Dict[str, int]]:
    """Launch companion GPU kernel for Orbitrap MS1 isotopes + MS2 apex physics (~5-15 ms)."""
    if not HAS_TRITON:
        raise RuntimeError("OpenAI Triton is required on CUDA GPUs.")

    n_precs = tiled_prec_mz.shape[0]
    n_cands = n_precs * 3
    dev = tiled_prec_mz.device
    n_ms1_scans = int(gpu_tensors["ms1_off"].shape[0]) - 1

    out_ms1_iso_cos = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_ms1_m1_rat = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_ms1_ppm = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_ms1_m0_area = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_ms1_ms2_r = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_ms2_ppm_med = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_ms2_ppm_mad = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_apex_snr = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_apex_fwhm = torch.zeros((n_cands,), dtype=torch.float32, device=dev)
    out_apex_asym = torch.ones((n_cands,), dtype=torch.float32, device=dev)
    out_chimeric_bg = torch.zeros((n_cands,), dtype=torch.float32, device=dev)

    if use_apex_7scan_ms1:
        inv_med_ms1 = (
            float(inv_median_ms1_dt)
            if inv_median_ms1_dt is not None
            else compute_inv_median_dt(gpu_tensors["ms1_rt"], min_dt=0.01, max_dt=30.0)
        )
    else:
        inv_med_ms1 = 1.0

    block_c = 128
    grid = ((n_cands + block_c - 1) // block_c,)
    compiled = ms1_ms2_detail_companion_kernel[grid](
        gpu_tensors["ms1_mz"],
        gpu_tensors["ms1_int"],
        gpu_tensors["ms1_off"],
        gpu_tensors["ms1_rt"],
        gpu_tensors["ms1_map"],
        gpu_tensors["ms2_mz"],
        gpu_tensors["ms2_int"],
        gpu_tensors["ms2_off"],
        gpu_tensors["coarse_bin"],
        gpu_tensors["bucket_scan_off"],
        tiled_prec_mz,
        tiled_charge,
        tiled_bucket,
        tiled_frag_mz,
        triton_out["top3_scan"].view(-1),
        out_ms1_iso_cos,
        out_ms1_m1_rat,
        out_ms1_ppm,
        out_ms1_m0_area,
        out_ms1_ms2_r,
        out_ms2_ppm_med,
        out_ms2_ppm_mad,
        out_apex_snr,
        out_apex_fwhm,
        out_apex_asym,
        out_chimeric_bg,
        triton_out["top3_frag_corr"].view(-1, 12),
        float(ms1_ppm_tol * 1e-6),
        float(ms1_ppm_bias * 1e-6),
        float(ms2_ppm_tol * 1e-6),
        float(ms2_ppm_bias * 1e-6),
        float(inv_med_ms1),
        N_MS1_SCANS=n_ms1_scans,
        N_CANDS=n_cands,
        BLOCK_C=block_c,
        USE_APEX_7SCAN_MS1=bool(use_apex_7scan_ms1),
        num_warps=4,
    )
    n_regs = getattr(compiled, "n_regs", -1)
    n_spills = getattr(compiled, "n_spills", 0)
    detail = {
        "ms1_iso_cos": out_ms1_iso_cos.view(n_precs, 3),
        "ms1_minus1_ratio": out_ms1_m1_rat.view(n_precs, 3),
        "ms1_ppm_err": out_ms1_ppm.view(n_precs, 3),
        "ms1_m0_area": out_ms1_m0_area.view(n_precs, 3),
        "ms1_ms2_coel_r": out_ms1_ms2_r.view(n_precs, 3),
        "ms2_ppm_med": out_ms2_ppm_med.view(n_precs, 3),
        "ms2_ppm_mad": out_ms2_ppm_mad.view(n_precs, 3),
        "apex_snr": out_apex_snr.view(n_precs, 3),
        "apex_fwhm": out_apex_fwhm.view(n_precs, 3),
        "apex_asym": out_apex_asym.view(n_precs, 3),
        "chimeric_bg": out_chimeric_bg.view(n_precs, 3),
    }
    return detail, {"n_regs": int(n_regs), "n_spills": int(n_spills)}


def build_32_features_gpu(
    triton_out: Dict[str, "torch.Tensor"],
    detail_out: Dict[str, "torch.Tensor"],
    tiled_frag_int: "torch.Tensor",
    tiled_pred_rt: "torch.Tensor",
    tiled_prec_mz: "torch.Tensor",
    tiled_charge: "torch.Tensor",
    tiled_pep_len: "torch.Tensor",
    tiled_lib_entropy: "torch.Tensor",
    tiled_n_frags: "torch.Tensor",
    tiled_bucket: "torch.Tensor",
    bucket_bounds: "torch.Tensor",
    clean_corr_thresh: float = 0.70,
    quant_top_k: int = 3,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Vectorized GPU assembly of the frozen 32-dimension `FeatureIdx` matrix `[N, 3, 32]` (float16)
    and Stage 1 LOO interference-compensated precursor quantities `[N, 3]` (float32).
    """
    n_precs = tiled_frag_int.shape[0]
    dev = tiled_frag_int.device
    feats = torch.zeros((n_precs, 3, 32), dtype=torch.float32, device=dev)

    areas = triton_out["top3_frag_areas"]          # [N, 3, 12]
    corrs = triton_out["top3_frag_corr"].float()   # [N, 3, 12]
    rt_obs = triton_out["top3_rt_sec"]             # [N, 3]
    scores = triton_out["top3_score"]              # [N, 3]
    valid = rt_obs > 0.0                           # [N, 3]

    w = tiled_frag_int[:, None, :]                 # [N, 1, 12]
    w_norm = torch.sqrt((w * w).sum(dim=2)) + 1e-12
    w_sqrt = torch.sqrt(torch.clamp(w, min=0.0))
    w_sqrt_norm = torch.sqrt((w_sqrt * w_sqrt).sum(dim=2)) + 1e-12

    a_norm = torch.sqrt((areas * areas).sum(dim=2)) + 1e-12
    cos_raw = torch.clamp((areas * w).sum(dim=2) / (a_norm * w_norm), 0.0, 1.0)
    spec_angle = 1.0 - (2.0 / float(np.pi)) * torch.acos(torch.clamp(cos_raw, -1.0, 1.0))

    a_sqrt = torch.sqrt(torch.clamp(areas, min=0.0))
    a_sqrt_norm = torch.sqrt((a_sqrt * a_sqrt).sum(dim=2)) + 1e-12
    cos_sqrt = torch.clamp((a_sqrt * w_sqrt).sum(dim=2) / (a_sqrt_norm * w_sqrt_norm), 0.0, 1.0)

    matched = areas > 0.0
    n_matched = matched.sum(dim=2).float()
    clean = matched & (corrs >= clean_corr_thresh)
    n_clean = clean.sum(dim=2).float()
    clean_lib_frac = (w * clean.float()).sum(dim=2)

    mean_r = torch.where(n_matched > 0, (corrs * matched.float()).sum(dim=2) / torch.clamp(n_matched, min=1.0), 0.0)
    top3_r = torch.topk(torch.where(matched, corrs, torch.full_like(corrs, -1.0)), k=3, dim=2).values
    top3_r_mean = torch.clamp(top3_r, min=0.0).mean(dim=2)

    raw_sum = areas.sum(dim=2)
    # Stage 1 LOO interference-compensated Top-K quantification
    ak = areas[:, :, :quant_top_k]
    ck = corrs[:, :, :quant_top_k]
    wk = w[:, :, :quant_top_k]
    clean_k = (ak > 0.0) & (ck >= clean_corr_thresh)
    use_k = torch.where(clean_k.any(dim=2, keepdim=True), clean_k, ak > 0.0)
    wk_tot = wk.sum(dim=2)
    wk_sum = (wk * use_k.float()).sum(dim=2)
    comp_quant = torch.where(wk_sum > 1e-6, (ak * use_k.float()).sum(dim=2) * (wk_tot / wk_sum), ak.sum(dim=2))

    # Top-1 fragment fraction error
    obs_top1_frac = areas[:, :, 0] / (raw_sum + 1e-6)
    top1_frac_err = torch.abs(obs_top1_frac - w[:, :, 0])

    # Second-best apex score ratio (rank 0 compares against rank 1; rank 1/2 compare against rank 0)
    s0 = scores[:, 0:1]
    s1 = scores[:, 1:2]
    sec_ratio = torch.cat(
        [
            s1 / (s0 + 1e-6),
            s0 / (scores[:, 1:2] + 1e-6),
            s0 / (scores[:, 2:3] + 1e-6),
        ],
        dim=1,
    )
    sec_ratio = torch.clamp(sec_ratio, 0.0, 5.0)

    # Distance to dynamic isolation window edge
    safe_bkt = torch.clamp(tiled_bucket, min=0)
    iso_lo = bucket_bounds[safe_bkt, 0]
    iso_hi = bucket_bounds[safe_bkt, 1]
    dist_edge = torch.clamp(torch.minimum(tiled_prec_mz - iso_lo, iso_hi - tiled_prec_mz), min=0.0)

    delta_rt = rt_obs - tiled_pred_rt[:, None]
    ms1_m0 = detail_out["ms1_m0_area"]

    feats[:, :, 0] = cos_raw
    feats[:, :, 1] = spec_angle
    feats[:, :, 2] = cos_sqrt
    feats[:, :, 3] = mean_r
    feats[:, :, 4] = top3_r_mean
    feats[:, :, 5] = n_matched
    feats[:, :, 6] = n_clean
    feats[:, :, 7] = clean_lib_frac
    feats[:, :, 8] = torch.log2(1.0 + torch.clamp(raw_sum, min=0.0))
    feats[:, :, 9] = torch.log2(1.0 + torch.clamp(comp_quant, min=0.0))
    feats[:, :, 10] = detail_out["apex_snr"]
    feats[:, :, 11] = detail_out["apex_fwhm"]
    feats[:, :, 12] = detail_out["apex_asym"]
    feats[:, :, 13] = delta_rt
    feats[:, :, 14] = torch.abs(delta_rt)
    feats[:, :, 15] = detail_out["ms2_ppm_med"]
    feats[:, :, 16] = detail_out["ms2_ppm_mad"]
    feats[:, :, 17] = top1_frac_err
    feats[:, :, 18] = detail_out["chimeric_bg"]
    feats[:, :, 19] = sec_ratio
    feats[:, :, 20] = dist_edge[:, None]
    feats[:, :, 21] = detail_out["ms1_iso_cos"]
    feats[:, :, 22] = torch.clamp(detail_out["ms1_minus1_ratio"], 0.0, 5.0)
    feats[:, :, 23] = torch.clamp(detail_out["ms1_ppm_err"], -15.0, 15.0)
    feats[:, :, 24] = detail_out["ms1_ms2_coel_r"]
    feats[:, :, 25] = torch.log2(1.0 + torch.clamp(ms1_m0, min=0.0))
    feats[:, :, 26] = torch.log2((torch.clamp(ms1_m0, min=0.0) + 1.0) / (torch.clamp(comp_quant, min=0.0) + 1.0))
    feats[:, :, 27] = tiled_charge.float()[:, None]
    feats[:, :, 28] = ((tiled_prec_mz - 380.0) / 600.0)[:, None]
    feats[:, :, 29] = (tiled_pep_len.float() / 30.0)[:, None]
    feats[:, :, 30] = tiled_lib_entropy[:, None]
    feats[:, :, 31] = tiled_n_frags.float()[:, None]

    # Zero out invalid apex slots cleanly & cast to float16
    feats = torch.where(valid[:, :, None], feats, torch.zeros_like(feats))
    feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.to(torch.float16), torch.where(valid, comp_quant, torch.zeros_like(comp_quant))
