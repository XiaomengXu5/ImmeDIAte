# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Step 2 Symmetric Joint Pass-2 Consensus-iRT GPU Rescoring & Match-Between-Runs (`v2.2`).

Solves the four bottlenecks that limited legacy marginal tail-only MBR (`~91.9%` completeness):
  1. 24-Knot Monotonic Run-to-Consensus Fine RT Alignment in Pass A (zero extra disk I/O,
     100% scan-time coordinate transform applied identically to Targets & Decoys, tightening
     cross-run `iRT_MAD` to sub-scan accuracy).
  2. Strict 1:1 Paired Leave-One-Out Reference `iRT` (`ref_irt[pid, r]` excludes run `r`,
     and un-hit 1:1 paired decoys query the exact window-offset coordinate of their paired
     Global-1% target so boundary geometry and local peptide density match 100% under H0).
  3. 19-Feature Pure Local Within-Run Representation + 2-Round Percolator 3-Fold Sequence-Pair
     GPU MLP (eliminates `stage1_score >= 3.4` covariate shift and forbids cross-run detection-
     frequency prior leakage).
  4. Exact Dual FDR Control: Combined Cohort Run-Precursor `joint_qval <= 1%` + Monotonic
     Sliding-Window Local `PEP <= max_local_pep` + Multi-Transition Quantitative Integrity Gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .protocol import fnv1a_64
from .scoring import (
    _calibrate_fold_decoy_tail,
    compute_picked_protein_fdr,
    compute_tdc_qvalues,
    extract_canonical_stripped_seqs,
)


@dataclass
class JointPass2ScoredState:
    """
    Holds Pass-A Global 1% FDR + Stage-1 On-RT tensors + Pass-2 MLP-scored MBR candidates,
    allowing instant (< 0.2 s) materialization of `Stage2PreparedTensors` at one or multiple
    FDR / PEP operating points for rigorous single-variable Pareto ablation.
    """

    run_names: List[str]
    pg_names: List[str]
    pg_to_rows: Dict[str, List[int]]
    pg_to_gene: Dict[str, str]
    target_global_ids: np.ndarray
    target_prec_ids_str: np.ndarray
    target_pgs: np.ndarray
    target_genes: np.ndarray
    tgt_w3: np.ndarray
    n_global_precursors_1pct: int
    base_frag_areas: np.ndarray       # float32 [N_t, R, 6]
    base_frag_clean: np.ndarray       # bool    [N_t, R, 6]
    base_ms1_clean: np.ndarray        # float32 [N_t, R]
    base_present: np.ndarray          # bool    [N_t, R]
    n_s1_targets_on_rt: int
    n_s1_paired_decoys_on_rt: int
    null_scale_missing: float
    irt_span: float
    raw_irt_mad: float
    aligned_irt_mad: float
    irt_gate: float
    # Scored Pass-2 missing-slot candidates (Targets + 1:1 Paired Decoys)
    cand_scores: np.ndarray           # float32 [M]
    cand_is_decoy: np.ndarray         # bool    [M]
    cand_trow: np.ndarray             # int32   [M] (-1 for decoys)
    cand_run: np.ndarray              # int32   [M]
    cand_farea: np.ndarray            # float32 [M, 6]
    cand_fclean: np.ndarray           # bool    [M, 6]
    cand_fclean_soft: np.ndarray      # bool    [M, 6] (r >= 0.70 for quant gate)
    cand_ms1: np.ndarray              # float32 [M]
    marginal_qvals: np.ndarray        # float32 [M]
    joint_qvals: np.ndarray           # float32 [M]
    local_pep: np.ndarray             # float32 [M]
    timings_sec: Dict[str, float]
    base_frag_corr: Optional[np.ndarray] = None  # float16 [N_t, R, 6]
    cand_fcorr: Optional[np.ndarray] = None      # float16 [M, 6]
    pg_qval_map: Optional[Dict[str, float]] = None
    pg_n_distinct_peps: Optional[Dict[str, int]] = None
    pg_fdr_details: Optional[Dict[str, object]] = None
    target_stripped_seqs: Optional[np.ndarray] = None


def _estimate_monotonic_local_pep(
    is_decoy_ord: np.ndarray,
    null_scale: float,
    window: int = 4000,
) -> np.ndarray:
    """
    Estimate monotonic non-decreasing Local Posterior Error Probability (`PEP`) along
    score-sorted candidates using symmetric sliding-window decoy/target density + PAVA/cummax
    monotone lower envelope.
    """
    n = len(is_decoy_ord)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    d_f = is_decoy_ord.astype(np.float64)
    t_f = 1.0 - d_f
    cs_d = np.concatenate([[0.0], np.cumsum(d_f)])
    cs_t = np.concatenate([[0.0], np.cumsum(t_f)])

    half_w = max(100, min(window // 2, max(100, n // 10)))
    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, idx - half_w)
    hi = np.minimum(n, idx + half_w)

    win_d = cs_d[hi] - cs_d[lo]
    win_t = cs_t[hi] - cs_t[lo]
    raw_pep = (float(null_scale) * (win_d + 0.5)) / np.maximum(win_t, 1.0)
    raw_pep = np.clip(raw_pep, 0.0, 1.0)

    # Enforce monotone non-decreasing PEP as score decreases (isotonic PAVA via block-averaging)
    # Pool-Adjacent-Violators Algorithm (O(N)) for exact isotonic regression of local PEP!
    vals = raw_pep.copy()
    wts = np.maximum(win_t, 1.0)
    b_val = np.empty((n,), dtype=np.float64)
    b_wt = np.empty((n,), dtype=np.float64)
    b_len = np.empty((n,), dtype=np.int64)
    top = 0
    for i in range(n):
        v = vals[i]
        w = wts[i]
        ln = 1
        while top > 0 and b_val[top - 1] > v:
            top -= 1
            w_tot = b_wt[top] + w
            v = (b_val[top] * b_wt[top] + v * w) / w_tot
            w = w_tot
            ln += int(b_len[top])
        b_val[top] = v
        b_wt[top] = w
        b_len[top] = ln
        top += 1

    iso_pep = np.empty((n,), dtype=np.float32)
    pos = 0
    for k in range(top):
        ln_k = int(b_len[k])
        iso_pep[pos : pos + ln_k] = np.float32(min(1.0, max(0.0, b_val[k])))
        pos += ln_k
    return iso_pep


def score_joint_pass2_cohort(
    gpuquant_paths: Sequence[Union[str, Path]],
    library_index_parquet: Union[str, Path],
    global_fdr: float = 0.01,
    use_stripped_seq_pg_fdr: bool = True,
    stratify_pg_fdr: bool = True,
    cv_fold_mode: str = "sequence",
) -> JointPass2ScoredState:
    """
    Execute Pass A (Global 1% Precursor & Picked-Protein FDR + 24-Knot Run-to-Consensus Fine
    iRT Alignment) and Pass B (19-Feature 2-Round Percolator 3-Fold GPU Pass-2 Rescoring).

    Parameters
    ----------
    use_stripped_seq_pg_fdr:
        When True (default), passes canonical stripped sequences into `compute_picked_protein_fdr` so
        Stage-2 activates proteome-scale multi-peptide Log-PEP + protein-length correction.
    stratify_pg_fdr:
        When True (default), performs Picked-then-Stratified 1% TDC independently across `>=2`-peptide
        and `<=1`-peptide protein-group winners (implies `use_stripped_seq_pg_fdr=True`).
    cv_fold_mode:
        - `"sequence"` (default): `fnv1a_64(canonical_stripped_seq) % 3` (groups all charge states and
          paired decoys of the same stripped sequence into the identical CV fold).
        - `"precursor_id"` (legacy v2.2 ablation mode): `(pid % n_half) % 3`.
    """
    import pyarrow.parquet as pq

    timings: Dict[str, float] = {}
    paths = [Path(p) for p in gpuquant_paths]
    n_runs = len(paths)
    if n_runs == 0:
        raise ValueError("No .gpuquant files provided to Stage 2.")
    run_names = [p.stem for p in paths]

    # ------------------------------------------------------------------
    # Load library index via PyArrow (zero dependency on Polars inside core engine)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    lib_tbl = pq.read_table(library_index_parquet)
    pid_raw = lib_tbl["precursor_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    ord_lib = np.argsort(pid_raw)
    n_lib = len(pid_raw)
    prec_str = lib_tbl["Precursor.Id"].to_numpy(zero_copy_only=False)[ord_lib]
    raw_stripped_col = (
        lib_tbl["Stripped.Sequence"].to_numpy(zero_copy_only=False)[ord_lib]
        if "Stripped.Sequence" in lib_tbl.column_names
        else None
    )
    stripped_seq_all = extract_canonical_stripped_seqs(prec_str, raw_stripped_col)
    is_decoy = lib_tbl["is_decoy"].to_numpy(zero_copy_only=False)[ord_lib].astype(bool)
    pg_arr = lib_tbl["Protein.Group"].to_numpy(zero_copy_only=False)[ord_lib]
    genes_arr = lib_tbl["Genes"].to_numpy(zero_copy_only=False)[ord_lib]
    proto_arr = lib_tbl["Proteotypic"].to_numpy(zero_copy_only=False)[ord_lib].astype(bool)
    lib_w0 = lib_tbl["lib_w0"].to_numpy(zero_copy_only=False)[ord_lib].astype(np.float32)
    lib_w1 = lib_tbl["lib_w1"].to_numpy(zero_copy_only=False)[ord_lib].astype(np.float32)
    lib_w2 = lib_tbl["lib_w2"].to_numpy(zero_copy_only=False)[ord_lib].astype(np.float32)
    lib_pred_rt = (
        lib_tbl["lib_pred_rt"].to_numpy(zero_copy_only=False)[ord_lib].astype(np.float32)
        if "lib_pred_rt" in lib_tbl.column_names
        else np.full((n_lib,), np.nan, dtype=np.float32)
    )
    timings["load_lib_index_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # PASS A: Global 1% FDR + 24-Knot Run-to-Consensus Fine iRT Alignment
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    global_max_score = np.full((n_lib,), -1e9, dtype=np.float32)
    global_excess_sum = np.zeros((n_lib,), dtype=np.float32)
    global_seen = np.zeros((n_lib,), dtype=bool)
    conf_irt_mat = np.full((n_lib, n_runs), np.nan, dtype=np.float32)

    pass_a_cols = ["precursor_id", "rt_calibrated", "stage1_qval", "stage1_score"]
    for r_i, p in enumerate(paths):
        tbl = pq.read_table(p, columns=pass_a_cols)
        pids = tbl["precursor_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        irts = tbl["rt_calibrated"].to_numpy(zero_copy_only=False).astype(np.float32)
        qvals = tbl["stage1_qval"].to_numpy(zero_copy_only=False).astype(np.float32)
        scores = tbl["stage1_score"].to_numpy(zero_copy_only=False).astype(np.float32)

        ord_s = np.argsort(scores, kind="mergesort")
        pids_s = pids[ord_s]
        run_best_s = np.full((n_lib,), -1e9, dtype=np.float32)
        run_best_q = np.ones((n_lib,), dtype=np.float32)
        run_best_irt = np.full((n_lib,), np.nan, dtype=np.float32)
        run_best_s[pids_s] = scores[ord_s]
        run_best_q[pids_s] = qvals[ord_s]
        run_best_irt[pids_s] = irts[ord_s]

        seen_r = run_best_s > -1e8
        global_seen |= seen_r
        global_max_score = np.maximum(global_max_score, run_best_s)
        global_excess_sum += np.where(seen_r, np.maximum(0.0, run_best_s - 2.0), 0.0)

        conf_r = seen_r & (run_best_q <= global_fdr)
        conf_irt_mat[conf_r, r_i] = run_best_irt[conf_r]

    global_cohort_score = np.where(
        global_seen,
        global_max_score + 0.5 * global_excess_sum,
        -1e9,
    ).astype(np.float32)

    global_prec_qval = compute_tdc_qvalues(global_cohort_score, is_decoy, global_seen)
    eff_use_seq_pg = bool(use_stripped_seq_pg_fdr or stratify_pg_fdr)
    global_pg_qval_map, _, _, pg_fdr_details = compute_picked_protein_fdr(
        global_cohort_score,
        is_decoy,
        global_seen,
        pg_arr,
        proto_arr,
        stripped_seq=(stripped_seq_all if eff_use_seq_pg else None),
        stratify_by_peptide_count=bool(stratify_pg_fdr),
        return_details=True,
    )
    n_global_prec_1pct = int(np.sum((~is_decoy) & global_seen & (global_prec_qval <= global_fdr)))

    # Raw cross-run iRT dispersion before fine run-to-consensus spline alignment
    has_conf_any = np.any(np.isfinite(conf_irt_mat), axis=1)
    raw_cons = np.full((n_lib,), np.nan, dtype=np.float32)
    if np.any(has_conf_any):
        raw_cons[has_conf_any] = np.nanmedian(conf_irt_mat[has_conf_any], axis=1)
    irt_finite0 = raw_cons[np.isfinite(raw_cons)]
    irt_span = float(np.percentile(irt_finite0, 95) - np.percentile(irt_finite0, 5)) if len(irt_finite0) >= 50 else 100.0
    irt_span = max(irt_span, 1.0)
    raw_diffs = np.abs(conf_irt_mat[has_conf_any] - raw_cons[has_conf_any, None])
    v_raw = raw_diffs[np.isfinite(raw_diffs) & (raw_diffs > 0.0)]
    raw_irt_mad = float(np.median(v_raw)) * 1.4826 if len(v_raw) >= 50 else 0.005 * irt_span

    # 24-Knot Run-to-Consensus Fine RT Alignment (pure scan-time coordinate curve, 0% TD leakage!)
    raw_cnt = np.isfinite(conf_irt_mat).sum(axis=1).astype(np.int32)
    raw_sum = np.nansum(conf_irt_mat, axis=1).astype(np.float64)
    n_knots = 24
    run_knot_x: List[Optional[np.ndarray]] = [None] * n_runs
    run_knot_bias: List[Optional[np.ndarray]] = [None] * n_runs

    if n_runs >= 3:
        for r_i in range(n_runs):
            col_r = conf_irt_mat[:, r_i]
            anc = np.isfinite(col_r) & (raw_cnt >= 3)
            n_anc = int(anc.sum())
            if n_anc >= 240:
                x_a = col_r[anc].astype(np.float64)
                loo_a = (raw_sum[anc] - x_a) / (raw_cnt[anc] - 1)
                res_a = x_a - loo_a
                ord_x = np.argsort(x_a)
                x_s = x_a[ord_x]
                res_s = res_a[ord_x]
                edges = np.linspace(0, n_anc, n_knots + 1, dtype=np.int64)
                kx = np.empty((n_knots,), dtype=np.float64)
                kb = np.empty((n_knots,), dtype=np.float64)
                for k in range(n_knots):
                    e0, e1 = int(edges[k]), int(edges[k + 1])
                    kx[k] = float(np.median(x_s[e0:e1]))
                    kb[k] = float(np.median(res_s[e0:e1]))
                run_knot_x[r_i] = kx
                run_knot_bias[r_i] = kb
                fin_r = np.isfinite(col_r)
                conf_irt_mat[fin_r, r_i] = (
                    col_r[fin_r].astype(np.float64) - np.interp(col_r[fin_r], kx, kb)
                ).astype(np.float32)

    # Recompute aligned leave-one-out consensus statistics & empirical aligned iRT MAD
    conf_cnt_per_prec = np.isfinite(conf_irt_mat).sum(axis=1).astype(np.int32)
    conf_sum_per_prec = np.nansum(conf_irt_mat, axis=1).astype(np.float64)
    multi3 = conf_cnt_per_prec >= 3
    if np.any(multi3):
        c_m = conf_irt_mat[multi3]
        cnt_m = conf_cnt_per_prec[multi3][:, None]
        sum_m = conf_sum_per_prec[multi3][:, None]
        loo_m = (sum_m - c_m) / np.maximum(cnt_m - 1, 1)
        adiffs = np.abs(c_m - loo_m)
        va_d = adiffs[np.isfinite(adiffs)]
        # Convert LOO difference SD (sqrt(N/(N-1)) ~ 1) via 1.4826 MAD
        aligned_irt_mad = float(np.median(va_d)) * 1.4826 if len(va_d) >= 50 else raw_irt_mad
    else:
        aligned_irt_mad = raw_irt_mad
    aligned_irt_mad = max(aligned_irt_mad, 1e-4 * irt_span)

    # Wide candidate collection gate (+/- ~2.5-5.0 s equivalent) so 1-scan MS2 jitter is never hard-clipped;
    # the 2-round GPU MLP learns smooth sub-second weighting from continuous |Delta_iRT| / aligned_irt_mad.
    irt_gate = float(np.clip(4.5 * aligned_irt_mad, 0.0055 * irt_span, 0.016 * irt_span))
    s1_rt_guard = float(np.clip(4.5 * aligned_irt_mad, 0.004 * irt_span, 0.018 * irt_span)) * 1.35
    timings["pass_a_global_fdr_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # PASS B: Strict 1:1 Paired Leave-One-Out Joint Pass-2 Candidate Extraction
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    n_half = n_lib // 2
    is_paired_1to1 = (
        (n_lib == 2 * n_half)
        and (n_half > 0)
        and bool(np.all(~is_decoy[:n_half]))
        and bool(np.all(is_decoy[n_half:]))
    )

    tgt_glob_1pct = (~is_decoy) & global_seen & (global_prec_qval <= global_fdr)
    target_global_ids = np.flatnonzero(tgt_glob_1pct)
    n_tgt_global = len(target_global_ids)
    t_id_to_row = np.full((n_lib,), -1, dtype=np.int32)
    t_id_to_row[target_global_ids] = np.arange(n_tgt_global, dtype=np.int32)

    if is_paired_1to1:
        elig_dec = np.zeros((n_lib,), dtype=bool)
        # Exact 1:1 paired decoy partner for every Global-1% Target (+ any Global-1% Decoy)
        elig_dec[n_half:] = tgt_glob_1pct[:n_half] | (
            is_decoy[n_half:] & global_seen[n_half:] & (global_prec_qval[n_half:] <= global_fdr)
        )
    else:
        elig_dec = is_decoy & np.isfinite(lib_pred_rt)

    elig_joint = tgt_glob_1pct | elig_dec

    base_frag_areas = np.zeros((n_tgt_global, n_runs, 6), dtype=np.float32)
    base_frag_clean = np.zeros((n_tgt_global, n_runs, 6), dtype=bool)
    base_frag_corr = np.zeros((n_tgt_global, n_runs, 6), dtype=np.float16)
    base_ms1_clean = np.zeros((n_tgt_global, n_runs), dtype=np.float32)
    base_present = np.zeros((n_tgt_global, n_runs), dtype=bool)

    n_s1_targets_on_rt = 0
    n_s1_paired_decoys_on_rt = 0
    total_missing_target_slots = 0
    total_elig_decoy_slots = 0

    mbr_cand_feat_list: List[np.ndarray] = []
    mbr_cand_pid_list: List[np.ndarray] = []
    mbr_cand_isdec_list: List[np.ndarray] = []
    mbr_cand_trow_list: List[np.ndarray] = []
    mbr_cand_run_list: List[np.ndarray] = []
    mbr_cand_farea_list: List[np.ndarray] = []
    mbr_cand_fclean_list: List[np.ndarray] = []
    mbr_cand_fclean_soft_list: List[np.ndarray] = []
    mbr_cand_fcorr_list: List[np.ndarray] = []
    mbr_cand_ms1_list: List[np.ndarray] = []

    pos_train_feat_list: List[np.ndarray] = []
    pos_train_pid_list: List[np.ndarray] = []
    s1_neg_train_feat_list: List[np.ndarray] = []
    s1_neg_train_pid_list: List[np.ndarray] = []

    pass_b_cols = [
        "precursor_id",
        "rt_calibrated",
        "stage1_qval",
        "stage1_score",
        "ms1_area_m0",
        "feat_00",
        "feat_02",
        "feat_03",
        "feat_04",
        "feat_05",
        "feat_06",
        "feat_07",
        "feat_08",
        "feat_10",
        "feat_16",
        "feat_18",
        "feat_19",
        "feat_21",
        "feat_22",
        "feat_24",
        "frag_area_00",
        "frag_area_01",
        "frag_area_02",
        "frag_area_03",
        "frag_area_04",
        "frag_area_05",
        "frag_corr_00",
        "frag_corr_01",
        "frag_corr_02",
        "frag_corr_03",
        "frag_corr_04",
        "frag_corr_05",
    ]

    for r_i, p in enumerate(paths):
        # Strictly Leave-One-Out reference iRT for run r_i (excludes run r_i completely!)
        in_r = np.isfinite(conf_irt_mat[:, r_i])
        loo_cnt = conf_cnt_per_prec - in_r.astype(np.int32)
        loo_sum = conf_sum_per_prec - np.where(in_r, conf_irt_mat[:, r_i], 0.0)
        has_loo = loo_cnt >= 1
        loo_emp = np.where(has_loo, loo_sum / np.maximum(loo_cnt, 1), np.nan).astype(np.float32)

        ref_irt_run = np.where(has_loo, loo_emp, lib_pred_rt).astype(np.float32)
        if is_paired_1to1:
            # Paired decoys with zero own detections inherit their paired target's LOO query coordinate
            # so window-edge geometry & local scan peptide density match 100% under H0!
            dec_no_loo = ~has_loo[n_half:]
            ref_irt_run[n_half:] = np.where(dec_no_loo, ref_irt_run[:n_half], loo_emp[n_half:])

        valid_ref_run = np.isfinite(ref_irt_run) & elig_joint

        tbl = pq.read_table(p, columns=pass_b_cols)
        pids = tbl["precursor_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        irts = tbl["rt_calibrated"].to_numpy(zero_copy_only=False).astype(np.float32)
        kx, kb = run_knot_x[r_i], run_knot_bias[r_i]
        if kx is not None and kb is not None:
            irts = (irts.astype(np.float64) - np.interp(irts, kx, kb)).astype(np.float32)

        qvals = tbl["stage1_qval"].to_numpy(zero_copy_only=False).astype(np.float32)
        scores = tbl["stage1_score"].to_numpy(zero_copy_only=False).astype(np.float32)
        ms1_m0 = tbl["ms1_area_m0"].to_numpy(zero_copy_only=False).astype(np.float32)
        f00_cos = tbl["feat_00"].to_numpy(zero_copy_only=False).astype(np.float32)
        f02_csq = tbl["feat_02"].to_numpy(zero_copy_only=False).astype(np.float32)
        f03_mr = tbl["feat_03"].to_numpy(zero_copy_only=False).astype(np.float32)
        f04_top3r = tbl["feat_04"].to_numpy(zero_copy_only=False).astype(np.float32)
        f05_nm = tbl["feat_05"].to_numpy(zero_copy_only=False).astype(np.float32)
        f06_nc = tbl["feat_06"].to_numpy(zero_copy_only=False).astype(np.float32)
        f07_clf = tbl["feat_07"].to_numpy(zero_copy_only=False).astype(np.float32)
        f08_la = tbl["feat_08"].to_numpy(zero_copy_only=False).astype(np.float32)
        f10_snr = tbl["feat_10"].to_numpy(zero_copy_only=False).astype(np.float32)
        f16_ppm = tbl["feat_16"].to_numpy(zero_copy_only=False).astype(np.float32)
        f18_cbg = tbl["feat_18"].to_numpy(zero_copy_only=False).astype(np.float32)
        f19_sec = tbl["feat_19"].to_numpy(zero_copy_only=False).astype(np.float32)
        f21_iso = tbl["feat_21"].to_numpy(zero_copy_only=False).astype(np.float32)
        f22_m1r = tbl["feat_22"].to_numpy(zero_copy_only=False).astype(np.float32)
        f24_m12r = tbl["feat_24"].to_numpy(zero_copy_only=False).astype(np.float32)

        fa6 = np.column_stack(
            [tbl[f"frag_area_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.float32) for j in range(6)]
        )
        fc6 = np.column_stack(
            [tbl[f"frag_corr_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.float32) for j in range(6)]
        )
        ms1_ok_val = np.where((ms1_m0 > 0.0) & (f21_iso >= 0.92) & (f22_m1r <= 0.10), ms1_m0, 0.0).astype(
            np.float32
        )

        def _pack_19feat(idx_arr: np.ndarray, signed_dirt: np.ndarray) -> np.ndarray:
            z_rt = signed_dirt / aligned_irt_mad
            az_rt = np.abs(z_rt)
            return np.column_stack(
                [
                    scores[idx_arr],
                    az_rt,
                    np.log1p(az_rt),
                    z_rt,
                    f00_cos[idx_arr],
                    f02_csq[idx_arr],
                    f03_mr[idx_arr],
                    f04_top3r[idx_arr],
                    f05_nm[idx_arr],
                    f06_nc[idx_arr],
                    f07_clf[idx_arr],
                    f08_la[idx_arr],
                    f10_snr[idx_arr],
                    f16_ppm[idx_arr],
                    f18_cbg[idx_arr],
                    f19_sec[idx_arr],
                    f21_iso[idx_arr],
                    f22_m1r[idx_arr],
                    f24_m12r[idx_arr],
                ]
            ).astype(np.float16)

        signed_diff_all = irts - ref_irt_run[pids]
        abs_diff_all = np.abs(signed_diff_all)
        in_s1_guard = (abs_diff_all <= s1_rt_guard) if n_runs >= 2 else np.ones_like(abs_diff_all, dtype=bool)

        # 1. Stage-1 confident Target hits verified by fine-aligned LOO consensus-iRT
        s1_mask = (qvals <= global_fdr) & (t_id_to_row[pids] >= 0) & in_s1_guard
        passed_s1_on_rt = np.zeros((n_lib,), dtype=bool)
        if np.any(s1_mask):
            idx_s1 = np.flatnonzero(s1_mask)
            idx_s1 = idx_s1[np.argsort(scores[idx_s1], kind="mergesort")]
            sp = pids[idx_s1]
            s_rows = t_id_to_row[sp]
            fa = fa6[idx_s1]
            fc = fc6[idx_s1]
            pos_q = fa.sum(axis=1) > 0.0
            s_rows_p = s_rows[pos_q]
            base_frag_areas[s_rows_p, r_i, :] = fa[pos_q]
            base_frag_clean[s_rows_p, r_i, :] = (fa[pos_q] > 0.0) & (fc[pos_q] >= 0.75)
            base_frag_corr[s_rows_p, r_i, :] = fc[pos_q].astype(np.float16)
            base_ms1_clean[s_rows_p, r_i] = ms1_ok_val[idx_s1][pos_q]
            base_present[s_rows_p, r_i] = True
            passed_s1_on_rt[sp[pos_q]] = True

            # Sample ~3,000 LOO positive training examples per run (only prec seen in >=2 other runs)
            idx_pos_ok = idx_s1[pos_q]
            sp_ok = sp[pos_q]
            loo_ok = loo_cnt[sp_ok] >= 2
            if np.any(loo_ok):
                idx_l = idx_pos_ok[loo_ok]
                sp_l = sp_ok[loo_ok]
                # Deduplicate to best apex per precursor before subsampling
                _, u_rev = np.unique(sp_l[::-1], return_index=True)
                u_keep = len(sp_l) - 1 - u_rev
                idx_l = idx_l[u_keep]
                sp_l = sp_l[u_keep]
                in_l = abs_diff_all[idx_l] <= irt_gate
                if np.any(in_l):
                    idx_l = idx_l[in_l]
                    sp_l = sp_l[in_l]
                    step_sub = max(1, len(idx_l) // 3000)
                    idx_l = idx_l[::step_sub]
                    sp_l = sp_l[::step_sub]
                    pos_train_feat_list.append(_pack_19feat(idx_l, signed_diff_all[idx_l]))
                    pos_train_pid_list.append(sp_l.astype(np.int32))

        n_s1_targets_on_rt = int(base_present.sum())

        # Symmetrically track Paired Decoys passing Stage-1 on-RT AND keep them for MLP negative training
        # so tr_neg spans high stage1_score >= 3.4 without covariate-shift truncation!
        s1_dec_mask = (qvals <= global_fdr) & elig_dec[pids] & in_s1_guard & (f08_la > 0.0)
        if np.any(s1_dec_mask):
            idx_sd = np.flatnonzero(s1_dec_mask)
            idx_sd = idx_sd[np.argsort(scores[idx_sd], kind="mergesort")]
            spd = pids[idx_sd]
            _, ud_rev = np.unique(spd[::-1], return_index=True)
            ud_keep = len(spd) - 1 - ud_rev
            idx_sd_u = idx_sd[ud_keep]
            spd_u = spd[ud_keep]
            passed_s1_on_rt[spd_u] = True
            n_s1_paired_decoys_on_rt += len(spd_u)

            in_g_d = abs_diff_all[idx_sd_u] <= irt_gate
            if np.any(in_g_d):
                ii_d = idx_sd_u[in_g_d]
                s1_neg_train_feat_list.append(_pack_19feat(ii_d, signed_diff_all[ii_d]))
                s1_neg_train_pid_list.append(spd_u[in_g_d].astype(np.int32))

        # 2. Symmetric Missing-Slot Top-3 Pass-2 Candidates within +/- irt_gate (requires >= 2 runs)
        # Symmetric physical co-elution pre-gate (uses only frozen 32-feature columns populated identically
        # for Targets & Decoys!): >=2 matched fragments AND (>=1 r>=0.70 clean fragment OR clean Orbitrap MS1)
        if n_runs >= 2:
            elig_this_run = valid_ref_run & (~passed_s1_on_rt)
            total_missing_target_slots += int(np.sum(elig_this_run & (~is_decoy)))
            total_elig_decoy_slots += int(np.sum(elig_this_run & is_decoy))

            sym_phys_ok = (f05_nm >= 2.0) & ((f06_nc >= 1.0) | ((f21_iso >= 0.90) & (f22_m1r <= 0.12)))
            need_mbr = elig_this_run[pids] & (abs_diff_all <= irt_gate) & sym_phys_ok
            if np.any(need_mbr):
                idx_m = np.flatnonzero(need_mbr)
                mp = pids[idx_m]
                sdirt = signed_diff_all[idx_m]
                adirt = abs_diff_all[idx_m]

                # Scale-invariant RT + MS1/coelution-aware Top-3 apex selection per (precursor, run)
                # (100% blind to is_decoy; invariant across Z-score & -log10(p_decoy) stage1_score scales)
                s_cand = scores[idx_m]
                s_med = float(np.median(s_cand))
                s_mad = max(0.25, float(np.median(np.abs(s_cand - s_med))) * 1.4826)
                s_z = (s_cand - s_med) / s_mad
                pre_sc = (
                    s_z
                    - 1.15 * (adirt / aligned_irt_mad)
                    + 0.50 * np.nan_to_num(f24_m12r[idx_m], nan=0.0)
                    + 0.40 * np.nan_to_num(f21_iso[idx_m], nan=0.0)
                )
                ord_m = np.argsort(pre_sc, kind="mergesort")
                idx_m = idx_m[ord_m]
                mp = mp[ord_m]
                sdirt = sdirt[ord_m]
                _, rev_first = np.unique(mp[::-1], return_index=True)
                keep_u = len(mp) - 1 - rev_first
                idx_u = idx_m[keep_u]
                mp_u = mp[keep_u]
                sdirt_u = sdirt[keep_u]

                fa_u = fa6[idx_u]
                fc_raw_u = fc6[idx_u]
                fc_u = (fa_u > 0.0) & (fc_raw_u >= 0.75)
                fc_soft_u = (fa_u > 0.0) & (fc_raw_u >= 0.70)

                mbr_cand_feat_list.append(_pack_19feat(idx_u, sdirt_u))
                mbr_cand_pid_list.append(mp_u.astype(np.int32))
                mbr_cand_isdec_list.append(is_decoy[mp_u])
                mbr_cand_trow_list.append(t_id_to_row[mp_u])
                mbr_cand_run_list.append(np.full((len(idx_u),), r_i, dtype=np.int32))
                mbr_cand_farea_list.append(fa_u)
                mbr_cand_fclean_list.append(fc_u)
                mbr_cand_fclean_soft_list.append(fc_soft_u)
                mbr_cand_fcorr_list.append(fc_raw_u.astype(np.float16))
                mbr_cand_ms1_list.append(ms1_ok_val[idx_u])

    timings["pass_b_stream_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # PASS C: 2-Round Percolator 3-Fold Sequence-Pair GPU MLP Rescoring
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    null_scale = float(total_missing_target_slots) / max(1.0, float(total_elig_decoy_slots))

    tgt_pgs = pg_arr[target_global_ids]
    tgt_genes = genes_arr[target_global_ids]
    tgt_proto = proto_arr[target_global_ids]
    tgt_stripped = stripped_seq_all[target_global_ids]
    pg_to_rows: Dict[str, List[int]] = {}
    pg_to_gene: Dict[str, str] = {}
    pg_to_seq_set: Dict[str, set] = {}
    for row_i in range(n_tgt_global):
        if not tgt_proto[row_i]:
            continue
        pg = str(tgt_pgs[row_i])
        if not pg or global_pg_qval_map.get(pg, 1.0) > global_fdr:
            continue
        pg_to_rows.setdefault(pg, []).append(row_i)
        pg_to_seq_set.setdefault(pg, set()).add(str(tgt_stripped[row_i]))
        if pg not in pg_to_gene:
            pg_to_gene[pg] = str(tgt_genes[row_i])
    pg_n_distinct_peps: Dict[str, int] = {pg: len(sset) for pg, sset in pg_to_seq_set.items()}
    pg_qvals_passing: Dict[str, float] = {pg: float(global_pg_qval_map.get(pg, 1.0)) for pg in pg_to_rows}

    tgt_w3 = np.stack(
        [lib_w0[target_global_ids], lib_w1[target_global_ids], lib_w2[target_global_ids]], axis=1
    ).astype(np.float64)

    if not mbr_cand_feat_list:
        timings["pass_c_mlp_fdr_s"] = 0.0
        timings["pass_b_mbr_quant_s"] = timings["pass_b_stream_s"]
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_b = np.zeros((0,), dtype=bool)
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_fa = np.zeros((0, 6), dtype=np.float32)
        empty_fc = np.zeros((0, 6), dtype=bool)
        return JointPass2ScoredState(
            run_names=run_names,
            pg_names=sorted(pg_to_rows.keys()),
            pg_to_rows=pg_to_rows,
            pg_to_gene=pg_to_gene,
            target_global_ids=target_global_ids,
            target_prec_ids_str=prec_str[target_global_ids],
            target_pgs=tgt_pgs,
            target_genes=tgt_genes,
            tgt_w3=tgt_w3,
            n_global_precursors_1pct=n_global_prec_1pct,
            base_frag_areas=base_frag_areas,
            base_frag_clean=base_frag_clean,
            base_ms1_clean=base_ms1_clean,
            base_present=base_present,
            n_s1_targets_on_rt=n_s1_targets_on_rt,
            n_s1_paired_decoys_on_rt=n_s1_paired_decoys_on_rt,
            null_scale_missing=null_scale,
            irt_span=irt_span,
            raw_irt_mad=raw_irt_mad,
            aligned_irt_mad=aligned_irt_mad,
            irt_gate=irt_gate,
            cand_scores=empty_f,
            cand_is_decoy=empty_b,
            cand_trow=empty_i,
            cand_run=empty_i,
            cand_farea=empty_fa,
            cand_fclean=empty_fc,
            cand_fclean_soft=empty_fc,
            cand_ms1=empty_f,
            marginal_qvals=empty_f,
            joint_qvals=empty_f,
            local_pep=empty_f,
            timings_sec=timings,
            base_frag_corr=base_frag_corr,
            cand_fcorr=np.zeros((0, 6), dtype=np.float16),
            pg_qval_map=pg_qvals_passing,
            pg_n_distinct_peps=pg_n_distinct_peps,
            pg_fdr_details=pg_fdr_details,
            target_stripped_seqs=tgt_stripped,
        )

    all_mfeat = np.concatenate(mbr_cand_feat_list, axis=0)
    all_mpid = np.concatenate(mbr_cand_pid_list)
    all_mdec = np.concatenate(mbr_cand_isdec_list)
    all_mtrow = np.concatenate(mbr_cand_trow_list)
    all_mrun = np.concatenate(mbr_cand_run_list)
    all_mfa = np.concatenate(mbr_cand_farea_list, axis=0)
    all_mfc = np.concatenate(mbr_cand_fclean_list, axis=0)
    all_mfc_soft = np.concatenate(mbr_cand_fclean_soft_list, axis=0)
    all_mfcorr = np.concatenate(mbr_cand_fcorr_list, axis=0)
    all_mms1 = np.concatenate(mbr_cand_ms1_list)

    cfm = cv_fold_mode.strip().lower()
    if cfm not in ("precursor_id", "sequence"):
        raise ValueError(f"Unsupported cv_fold_mode={cv_fold_mode!r}; choose 'precursor_id' or 'sequence'")
    if cfm == "sequence":
        lib_fold_lut = np.fromiter(
            (int(fnv1a_64(str(sq)) % 3) for sq in stripped_seq_all.tolist()),
            dtype=np.int32,
            count=n_lib,
        )
        all_mfold = lib_fold_lut[all_mpid]
        pos_s1_fold = (
            lib_fold_lut[np.concatenate(pos_train_pid_list)]
            if pos_train_pid_list
            else np.zeros((0,), dtype=np.int32)
        )
        s1_neg_fold = (
            lib_fold_lut[np.concatenate(s1_neg_train_pid_list)]
            if s1_neg_train_pid_list
            else np.zeros((0,), dtype=np.int32)
        )
    else:
        fold_mod = max(1, n_half)
        all_mfold = (all_mpid % fold_mod) % 3
        pos_s1_fold = (
            (np.concatenate(pos_train_pid_list) % fold_mod) % 3
            if pos_train_pid_list
            else np.zeros((0,), dtype=np.int32)
        )
        s1_neg_fold = (
            (np.concatenate(s1_neg_train_pid_list) % fold_mod) % 3
            if s1_neg_train_pid_list
            else np.zeros((0,), dtype=np.int32)
        )
    pos_s1_feat = (
        np.concatenate(pos_train_feat_list, axis=0)
        if pos_train_feat_list
        else np.zeros((0, 19), dtype=np.float16)
    )
    s1_neg_feat = (
        np.concatenate(s1_neg_train_feat_list, axis=0)
        if s1_neg_train_feat_list
        else np.zeros((0, 19), dtype=np.float16)
    )

    # Scale-invariant analytical Round-0 seed score (zero stage1_score cliff & scale-invariant!)
    f_s1 = np.nan_to_num(all_mfeat[:, 0].astype(np.float32), nan=0.0)
    f_s1_med = float(np.median(f_s1))
    f_s1_mad = max(0.25, float(np.median(np.abs(f_s1 - f_s1_med))) * 1.4826)
    f_s1_z = (f_s1 - f_s1_med) / f_s1_mad
    f_az = np.nan_to_num(all_mfeat[:, 1].astype(np.float32), nan=5.0)
    f_clf = np.nan_to_num(all_mfeat[:, 10].astype(np.float32), nan=0.0)
    f_iso = np.nan_to_num(all_mfeat[:, 16].astype(np.float32), nan=0.0)
    f_m12 = np.nan_to_num(all_mfeat[:, 18].astype(np.float32), nan=0.0)
    seed_sc_all = f_s1_z - 1.35 * f_az + 0.65 * f_clf + 0.75 * f_iso + 0.85 * f_m12

    def _subset_marginal_q(scores_sub: np.ndarray, is_dec_sub: np.ndarray) -> np.ndarray:
        d_i = is_dec_sub.astype(np.int32)
        ord_i = np.lexsort((-d_i, -scores_sub))
        d_o = d_i[ord_i]
        t_o = 1 - d_o
        fdr_o = (null_scale * (np.cumsum(d_o, dtype=np.float64) + 1.0)) / np.maximum(
            np.cumsum(t_o, dtype=np.float64), 1.0
        )
        q_o = np.minimum(1.0, np.minimum.accumulate(fdr_o[::-1])[::-1])
        out_q = np.ones((len(scores_sub),), dtype=np.float32)
        out_q[ord_i] = q_o.astype(np.float32)
        return out_q

    all_msc = seed_sc_all.copy()
    try:
        import torch
        import torch.nn as nn

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_feat = all_mfeat.shape[1]

        for fk in range(3):
            va_m = all_mfold == fk
            tr_m = ~va_m
            if not np.any(va_m) or not np.any(tr_m):
                continue

            tr_idx = np.flatnonzero(tr_m)
            tr_dec_mask = all_mdec[tr_idx]
            tr_neg_missing_idx = tr_idx[tr_dec_mask]
            if len(tr_neg_missing_idx) < 200:
                continue

            # Subsample up to 220,000 missing-slot decoys + all training-fold high-score Stage-1 decoys
            step_n = max(1, len(tr_neg_missing_idx) // 220000)
            neg_miss_feat = all_mfeat[tr_neg_missing_idx[::step_n]]
            s1_neg_fk = s1_neg_feat[s1_neg_fold != fk]
            tr_neg_np = (
                np.concatenate([neg_miss_feat, s1_neg_fk], axis=0)
                if len(s1_neg_fk) > 0
                else neg_miss_feat
            )

            # Seed Round-1 training positives: Stage-1 LOO positives + Round-0 q<=0.005 missing-slot positives!
            tr_q0 = _subset_marginal_q(seed_sc_all[tr_idx], tr_dec_mask)
            r0_pos_idx = tr_idx[(~tr_dec_mask) & (tr_q0 <= 0.005)]
            s1_pos_fk = pos_s1_feat[pos_s1_fold != fk]

            def _build_balanced_pos(s1_p: np.ndarray, mbr_p: np.ndarray) -> np.ndarray:
                if len(mbr_p) == 0:
                    return s1_p
                if len(s1_p) == 0:
                    return mbr_p
                # Cap each source to <= 120,000 so low-score MBR positives have ~50% voice (zero covariate shift!)
                st_s1 = max(1, len(s1_p) // 120000)
                st_mb = max(1, len(mbr_p) // 120000)
                return np.concatenate([s1_p[::st_s1], mbr_p[::st_mb]], axis=0)

            tr_pos_r1 = _build_balanced_pos(s1_pos_fk, all_mfeat[r0_pos_idx])
            if len(tr_pos_r1) < 100:
                continue

            def _train_and_eval_mlp(
                pos_np: np.ndarray,
                neg_np: np.ndarray,
                eval_indices: np.ndarray,
                seed_val: int,
                n_epochs: int = 9,
            ) -> np.ndarray:
                xp = torch.nan_to_num(
                    torch.from_numpy(pos_np.astype(np.float32)).to(dev), nan=0.0, posinf=0.0, neginf=0.0
                )
                xn = torch.nan_to_num(
                    torch.from_numpy(neg_np.astype(np.float32)).to(dev), nan=0.0, posinf=0.0, neginf=0.0
                )
                x_tr = torch.cat([xp, xn], dim=0)
                y_tr = torch.cat(
                    [torch.ones((xp.shape[0],), device=dev), torch.zeros((xn.shape[0],), device=dev)],
                    dim=0,
                )
                mu = x_tr.mean(dim=0, keepdim=True)
                sd = torch.clamp(x_tr.std(dim=0, keepdim=True), min=1e-4)
                x_tr = torch.clamp((x_tr - mu) / sd, -8.0, 8.0)

                torch.manual_seed(seed_val)

                class _JointMbrMlp(nn.Module):
                    def __init__(self, in_dim: int):
                        super().__init__()
                        self.skip = nn.Linear(in_dim, 1)
                        self.net = nn.Sequential(
                            nn.Linear(in_dim, 48),
                            nn.LayerNorm(48),
                            nn.SiLU(),
                            nn.Linear(48, 24),
                            nn.SiLU(),
                            nn.Linear(24, 1),
                        )

                    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                        return (self.net(x) + self.skip(x)).squeeze(-1)

                mlp = _JointMbrMlp(n_feat).to(dev)
                opt = torch.optim.AdamW(mlp.parameters(), lr=4e-3, weight_decay=2e-3)
                pw = torch.tensor([float(xn.shape[0]) / max(1.0, float(xp.shape[0]))], device=dev)
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
                bs = 32768
                n_tr = x_tr.shape[0]
                mlp.train()
                for _ in range(n_epochs):
                    perm = torch.randperm(n_tr, device=dev)
                    for st in range(0, n_tr, bs):
                        ii = perm[st : st + bs]
                        opt.zero_grad(set_to_none=True)
                        loss_fn(mlp(x_tr[ii]), y_tr[ii]).backward()
                        opt.step()

                mlp.eval()
                preds = np.empty((len(eval_indices),), dtype=np.float32)
                with torch.no_grad():
                    for st in range(0, len(eval_indices), 262144):
                        sl = eval_indices[st : st + 262144]
                        xv = torch.from_numpy(all_mfeat[sl].astype(np.float32)).to(dev)
                        xv = torch.clamp(
                            (torch.nan_to_num(xv, nan=0.0, posinf=0.0, neginf=0.0) - mu) / sd, -8.0, 8.0
                        )
                        preds[st : st + len(sl)] = mlp(xv).cpu().numpy()
                return preds

            # Percolator Round 1 (strictly on training folds != fk) -> refine <3.4 MBR positive seeds
            tr_preds_r1 = _train_and_eval_mlp(
                tr_pos_r1, tr_neg_np, tr_idx, seed_val=2026 + fk, n_epochs=7
            )
            tr_q1 = _subset_marginal_q(tr_preds_r1, tr_dec_mask)
            r1_pos_idx = tr_idx[(~tr_dec_mask) & (tr_q1 <= 0.005)]
            tr_pos_r2 = _build_balanced_pos(s1_pos_fk, all_mfeat[r1_pos_idx])

            # Percolator Round 2 -> predict held-out validation fold fk
            va_idx = np.flatnonzero(va_m)
            out_va = _train_and_eval_mlp(
                tr_pos_r2, tr_neg_np, va_idx, seed_val=2126 + fk, n_epochs=9
            )
            va_dec = all_mdec[va_idx]
            out_va = _calibrate_fold_decoy_tail(
                out_va[:, None],
                np.ones((len(va_idx), 1), dtype=bool),
                va_dec,
            )[:, 0]
            all_msc[va_idx] = out_va
    except ImportError:
        pass

    # Compute exact Marginal Q-value, Exact Combined Cohort Joint Run-Level Q-value, & Monotonic Local PEP
    d_int = all_mdec.astype(np.int32)
    order = np.lexsort((-d_int, -all_msc))
    d_ord = d_int[order]
    t_ord = 1 - d_ord
    cum_d = np.cumsum(d_ord, dtype=np.float64)
    cum_t = np.cumsum(t_ord, dtype=np.float64)

    marg_fdr_ord = (null_scale * (cum_d + 1.0)) / np.maximum(cum_t, 1.0)
    marg_q_ord = np.minimum(1.0, np.minimum.accumulate(marg_fdr_ord[::-1])[::-1])

    # Combined Stage-1 On-RT + Pass-2 Rescued Cohort Run-Level FDR (conservative unscaled D_s1 + pi0*D_mbr)
    joint_fdr_ord = (float(n_s1_paired_decoys_on_rt) + null_scale * (cum_d + 1.0)) / np.maximum(
        float(n_s1_targets_on_rt) + cum_t, 1.0
    )
    joint_q_ord = np.minimum(1.0, np.minimum.accumulate(joint_fdr_ord[::-1])[::-1])

    pep_ord = _estimate_monotonic_local_pep(d_ord, null_scale=null_scale, window=4000)

    marginal_qvals = np.ones((len(all_msc),), dtype=np.float32)
    joint_qvals = np.ones((len(all_msc),), dtype=np.float32)
    local_pep = np.ones((len(all_msc),), dtype=np.float32)
    marginal_qvals[order] = marg_q_ord.astype(np.float32)
    joint_qvals[order] = joint_q_ord.astype(np.float32)
    local_pep[order] = pep_ord

    timings["pass_c_mlp_fdr_s"] = time.perf_counter() - t0
    timings["pass_b_mbr_quant_s"] = timings["pass_b_stream_s"] + timings["pass_c_mlp_fdr_s"]

    return JointPass2ScoredState(
        run_names=run_names,
        pg_names=sorted(pg_to_rows.keys()),
        pg_to_rows=pg_to_rows,
        pg_to_gene=pg_to_gene,
        target_global_ids=target_global_ids,
        target_prec_ids_str=prec_str[target_global_ids],
        target_pgs=tgt_pgs,
        target_genes=tgt_genes,
        tgt_w3=tgt_w3,
        n_global_precursors_1pct=n_global_prec_1pct,
        base_frag_areas=base_frag_areas,
        base_frag_clean=base_frag_clean,
        base_ms1_clean=base_ms1_clean,
        base_present=base_present,
        n_s1_targets_on_rt=n_s1_targets_on_rt,
        n_s1_paired_decoys_on_rt=n_s1_paired_decoys_on_rt,
        null_scale_missing=null_scale,
        irt_span=irt_span,
        raw_irt_mad=raw_irt_mad,
        aligned_irt_mad=aligned_irt_mad,
        irt_gate=irt_gate,
        cand_scores=all_msc,
        cand_is_decoy=all_mdec,
        cand_trow=all_mtrow,
        cand_run=all_mrun,
        cand_farea=all_mfa,
        cand_fclean=all_mfc,
        cand_fclean_soft=all_mfc_soft,
        cand_ms1=all_mms1,
        marginal_qvals=marginal_qvals,
        joint_qvals=joint_qvals,
        local_pep=local_pep,
        timings_sec=timings,
        base_frag_corr=base_frag_corr,
        cand_fcorr=all_mfcorr,
        pg_qval_map=pg_qvals_passing,
        pg_n_distinct_peps=pg_n_distinct_peps,
        pg_fdr_details=pg_fdr_details,
        target_stripped_seqs=tgt_stripped,
    )


def materialize_joint_pass2_tensors(
    state: JointPass2ScoredState,
    mbr_fdr: float = 0.01,
    max_local_pep: float = 0.12,
    use_joint_run_fdr: bool = True,
    require_clean_quant_signal: bool = True,
    new_pg_cell_gate: str = "marginal",
    verbose: bool = True,
):
    """
    Materialize `Stage2PreparedTensors` from a pre-scored `JointPass2ScoredState` in < 0.3 s!

    Parameters
    ----------
    new_pg_cell_gate:
        Controls MBR acceptance specifically for transfers that fill a previously absent
        `(Protein.Group, run)` cell (0 Stage-1 proteotypic precursors in that run):
          - `"marginal"`     : require `marginal_q <= mbr_fdr` (default; 1% marginal FDR on rescued set)
          - `"joint"`        : legacy v2.2 gate identical to existing-PG precursor reinforcement
          - `"marginal_pep"` : require `(marginal_q <= mbr_fdr) & (local_pep <= max_local_pep)`
          - `"block"`        : disallow creating brand-new PG x run cells via MBR alone
    """
    from .stage2_cohort import Stage2PreparedTensors

    npg_gate = new_pg_cell_gate.strip().lower()
    if npg_gate not in ("joint", "marginal", "marginal_pep", "block"):
        raise ValueError(
            f"Unsupported new_pg_cell_gate={new_pg_cell_gate!r}; "
            "choose 'joint', 'marginal', 'marginal_pep', or 'block'"
        )

    t0 = time.perf_counter()
    s1_frag_areas = state.base_frag_areas.copy()
    s1_frag_clean = state.base_frag_clean.copy()
    s1_frag_corr = state.base_frag_corr.copy() if state.base_frag_corr is not None else None
    s1_ms1_clean = state.base_ms1_clean.copy()
    s1_present = state.base_present.copy()
    s1_obs_pep = np.zeros((len(state.target_global_ids), len(state.run_names)), dtype=np.float16)

    n_runs = len(state.run_names)
    n_tgt_global = len(state.target_global_ids)
    n_pgs = len(state.pg_names)
    n_mbr_rescued = 0
    n_mbr_existing_pg_precs = 0
    n_mbr_new_pg_precs = 0

    # Pre-MBR PG x run presence matrix & fast target-row -> PG-index lookup
    base_pg_present = np.zeros((n_pgs, n_runs), dtype=bool)
    trow_to_pg_idx = np.full((n_tgt_global,), -1, dtype=np.int32)
    for k_pg, pg in enumerate(state.pg_names):
        rows = state.pg_to_rows.get(pg, ())
        if rows:
            r_arr = np.asarray(rows, dtype=np.int64)
            trow_to_pg_idx[r_arr] = k_pg
            base_pg_present[k_pg] = state.base_present[r_arr, :].any(axis=0)

    if len(state.cand_scores) > 0:
        if use_joint_run_fdr:
            fdr_pass = (state.joint_qvals <= mbr_fdr) & (state.local_pep <= max_local_pep)
        else:
            fdr_pass = state.marginal_qvals <= mbr_fdr

        if require_clean_quant_signal:
            # Require >= 2 positive fragments AND (>= 1 co-eluting fragment r>=0.70 OR clean Orbitrap MS1)
            quant_ok = ((state.cand_farea > 0.0).sum(axis=1) >= 2) & (
                state.cand_fclean_soft.any(axis=1) | (state.cand_ms1 > 0.0)
            )
        else:
            quant_ok = state.cand_farea.sum(axis=1) > 0.0

        # Distinguish existing-PG precursor reinforcement vs brand-new PG x run cell creation
        cand_is_tgt = (~state.cand_is_decoy) & (state.cand_trow >= 0)
        cand_pg_idx = np.where(cand_is_tgt, trow_to_pg_idx[np.maximum(state.cand_trow, 0)], -1)
        has_pg = cand_pg_idx >= 0
        is_new_pg_cell = np.zeros((len(state.cand_scores),), dtype=bool)
        if np.any(has_pg):
            h_pos = np.flatnonzero(has_pg)
            is_new_pg_cell[h_pos] = ~base_pg_present[cand_pg_idx[h_pos], state.cand_run[h_pos]]

        if npg_gate == "joint":
            eff_fdr_pass = fdr_pass
        elif npg_gate == "marginal":
            eff_fdr_pass = np.where(is_new_pg_cell, state.marginal_qvals <= mbr_fdr, fdr_pass)
        elif npg_gate == "marginal_pep":
            eff_fdr_pass = np.where(
                is_new_pg_cell,
                (state.marginal_qvals <= mbr_fdr) & (state.local_pep <= max_local_pep),
                fdr_pass,
            )
        else:  # block
            eff_fdr_pass = np.where(is_new_pg_cell, False, fdr_pass)

        accept = cand_is_tgt & eff_fdr_pass & quant_ok
        n_mbr_existing_pg_precs = int(np.sum(accept & (~is_new_pg_cell)))
        n_mbr_new_pg_precs = int(np.sum(accept & is_new_pg_cell))
        if verbose:
            mode_tag = f"JointQ<={mbr_fdr:.3f}+PEP<={max_local_pep:.2f}" if use_joint_run_fdr else f"MargQ<={mbr_fdr:.3f}"
            gate_tag = f",newPG={npg_gate}" if npg_gate != "joint" else ""
            print(
                f"  [Stage 2 Joint Pass-2 MBR ({mode_tag}{gate_tag})] "
                f"irt_mad: {state.raw_irt_mad:.4f} -> {state.aligned_irt_mad:.4f} (gate ±{state.irt_gate:.3f}) | "
                f"S1_onRT: T={state.n_s1_targets_on_rt:,}, D={state.n_s1_paired_decoys_on_rt:,} "
                f"(S1_FDP={100.0*state.n_s1_paired_decoys_on_rt/max(1,state.n_s1_targets_on_rt):.2f}%) | "
                f"cands: T={int((~state.cand_is_decoy).sum()):,}, D={int(state.cand_is_decoy.sum()):,}, "
                f"pi0={state.null_scale_missing:.3f} -> rescued=+{int(accept.sum()):,} "
                f"(existingPG=+{n_mbr_existing_pg_precs:,}, newPG_precs=+{n_mbr_new_pg_precs:,})"
            )
        if np.any(accept):
            ar_t = state.cand_trow[accept]
            ar_r = state.cand_run[accept]
            s1_frag_areas[ar_t, ar_r, :] = state.cand_farea[accept]
            # For rescued low-SNR peaks, accept soft r>=0.70 clean fragments subject to cohort locked_mask6!
            s1_frag_clean[ar_t, ar_r, :] = state.cand_fclean_soft[accept]
            if s1_frag_corr is not None and state.cand_fcorr is not None:
                s1_frag_corr[ar_t, ar_r, :] = state.cand_fcorr[accept]
            s1_ms1_clean[ar_t, ar_r] = state.cand_ms1[accept]
            s1_present[ar_t, ar_r] = True
            s1_obs_pep[ar_t, ar_r] = np.maximum(state.local_pep[accept], 1e-3).astype(np.float16)
            n_mbr_rescued = int(accept.sum())

    # Post-MBR PG x run presence -> exact mask of brand-new PG x run cells filled solely by MBR
    post_pg_present = np.zeros((n_pgs, n_runs), dtype=bool)
    for k_pg, pg in enumerate(state.pg_names):
        rows = state.pg_to_rows.get(pg, ())
        if rows:
            post_pg_present[k_pg] = s1_present[np.asarray(rows, dtype=np.int64), :].any(axis=0)
    pg_cell_mbr_only = post_pg_present & (~base_pg_present)
    n_mbr_new_pg_cells = int(pg_cell_mbr_only.sum())

    # Iron Rule B: Cohort-Locked Clean Fragment Subset across Stage-1-confident runs (or all present runs)
    # Use Stage-1 base_present to define each precursor's reliable clean fragment subset so rescued cells
    # strictly inherit the high-confidence fragment lock!
    n_base_det = np.maximum(state.base_present.sum(axis=1, keepdims=True), 1)
    clean_rate6 = state.base_frag_clean.sum(axis=1) / n_base_det
    has_reliable6 = (clean_rate6 >= 0.70).sum(axis=1, keepdims=True) >= 2
    locked_mask6 = np.where(has_reliable6, clean_rate6 >= 0.50, True)

    ms2_trans_ok = s1_present[:, :, None] & s1_frag_clean & locked_mask6[:, None, :] & (s1_frag_areas > 0.0)
    any_clean_cell = ms2_trans_ok.any(axis=2, keepdims=True)
    ms2_trans_use = np.where(
        any_clean_cell,
        ms2_trans_ok,
        s1_present[:, :, None] & locked_mask6[:, None, :] & (s1_frag_areas > 0.0),
    )

    use3 = ms2_trans_use[:, :, :3]
    has3 = use3.any(axis=2, keepdims=True)
    use3 = np.where(has3, use3, s1_present[:, :, None] & (s1_frag_areas[:, :, :3] > 0.0))
    w_tot3 = state.tgt_w3.sum(axis=1, keepdims=True)
    w_sum3 = (state.tgt_w3[:, None, :] * use3).sum(axis=2)
    raw_sum3 = (s1_frag_areas[:, :, :3].astype(np.float64) * use3).sum(axis=2)
    safe_ws = np.where(w_sum3 > 1e-6, w_sum3, 1.0)
    comp_factor = np.minimum(w_tot3 / safe_ws, 2.5)
    comp_mat = np.where(w_sum3 > 1e-6, raw_sum3 * comp_factor, s1_frag_areas[:, :, :3].sum(axis=2))
    pr_quant_final = np.where(s1_present & (comp_mat > 0.0), comp_mat, np.nan).astype(np.float32)

    total_cells = max(1, n_tgt_global * n_runs)
    comp_before = float(state.n_s1_targets_on_rt) / float(total_cells)
    comp_after = float(np.isfinite(pr_quant_final).sum()) / float(total_cells)

    tm = dict(state.timings_sec)
    tm["materialize_s"] = time.perf_counter() - t0
    return Stage2PreparedTensors(
        run_names=state.run_names,
        pg_names=state.pg_names,
        pg_to_rows=state.pg_to_rows,
        pg_to_gene=state.pg_to_gene,
        target_prec_ids_str=state.target_prec_ids_str,
        target_pgs=state.target_pgs,
        target_genes=state.target_genes,
        ms2_trans_use=ms2_trans_use,
        s1_frag_areas=s1_frag_areas,
        s1_present=s1_present,
        s1_ms1_clean=s1_ms1_clean,
        pr_quant_final=pr_quant_final,
        n_global_precursors_1pct=state.n_global_precursors_1pct,
        n_stage1_entries=state.n_s1_targets_on_rt,
        n_mbr_rescued_entries=n_mbr_rescued,
        completeness_before_mbr=comp_before,
        completeness_after_mbr=comp_after,
        timings_sec=tm,
        s1_frag_corr=s1_frag_corr,
        s1_obs_pep=s1_obs_pep,
        pg_qval_map=state.pg_qval_map,
        pg_n_distinct_peps=state.pg_n_distinct_peps,
        n_mbr_new_pg_cells=n_mbr_new_pg_cells,
        n_mbr_existing_pg_precs=n_mbr_existing_pg_precs,
        n_mbr_new_pg_precs=n_mbr_new_pg_precs,
        pg_cell_mbr_only=pg_cell_mbr_only,
    )
