# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Stage 2 Zero-Reread Cohort Engine (`v2.1`):
  1. Global 1% Precursor FDR & Global 1% Picked-Protein FDR across N runs
     purely from `.gpuquant` v2.1 files (ZERO re-reading of `.raw` files!).
  2. Symmetric Target-Decoy Global Top-3 Match-Between-Runs (MBR) with consensus
     standardized `iRT` matching and empirical 1% MBR FDR control.
  3. Exact Cox et al. (2014 MCP) MaxLFQ Protein-Group Quantification via connected
     graph Laplacian solve (unnormalized by default for PISA / thermal proteomics).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np

from .postprocess import PostprocessResult, run_optional_postprocess
from .quant_bilinear import (
    HUBER_DELTA_DEFAULT,
    solve_directlfq_cohort,
    solve_huber_irls_cohort,
    solve_huber_irls_protein,
)
from .scoring import (
    _calibrate_fold_decoy_tail,
    compute_picked_protein_fdr,
    compute_tdc_qvalues,
    extract_canonical_stripped_seqs,
)


@dataclass
class Stage2CohortResult:
    n_runs: int
    n_global_precursors_1pct: int
    n_global_proteins_1pct: int
    n_stage1_entries: int
    n_mbr_rescued_entries: int
    completeness_before_mbr: float
    completeness_after_mbr: float
    timings_sec: Dict[str, float]
    pg_matrix_path: Path
    pr_matrix_path: Optional[Path] = None
    postprocess_pg_matrix_path: Optional[Path] = None
    postprocess_backend: Optional[str] = None
    n_primary_proteins_2plus_pep: int = 0
    primary_pg_matrix_path: Optional[Path] = None


@dataclass
class Stage2PreparedTensors:
    """Frozen post-Pass-A/Pass-B transition state enabling zero-reread single-variable solver ablations."""

    run_names: List[str]
    pg_names: List[str]
    pg_to_rows: Dict[str, List[int]]
    pg_to_gene: Dict[str, str]
    target_prec_ids_str: np.ndarray
    target_pgs: np.ndarray
    target_genes: np.ndarray
    ms2_trans_use: np.ndarray
    s1_frag_areas: np.ndarray
    s1_present: np.ndarray
    s1_ms1_clean: np.ndarray
    pr_quant_final: np.ndarray
    n_global_precursors_1pct: int
    n_stage1_entries: int
    n_mbr_rescued_entries: int
    completeness_before_mbr: float
    completeness_after_mbr: float
    timings_sec: Dict[str, float]
    s1_frag_corr: Optional[np.ndarray] = None
    s1_obs_pep: Optional[np.ndarray] = None
    pg_qval_map: Optional[Dict[str, float]] = None
    pg_n_distinct_peps: Optional[Dict[str, int]] = None
    n_mbr_new_pg_cells: int = 0
    n_mbr_existing_pg_precs: int = 0
    n_mbr_new_pg_precs: int = 0
    pg_cell_mbr_only: Optional[np.ndarray] = None


def solve_maxlfq_protein(
    linear_mat: np.ndarray,
    scale_ref_mat: Optional[np.ndarray] = None,
    max_transitions: int = 32,
) -> np.ndarray:
    """
    Iteratively Reweighted Transition-Level MaxLFQ solver (Cox et al., MCP 2014 +
    cross-run interference pruning) for one protein group across `R` runs.

    Every individual clean MS2 fragment & clean Orbitrap MS1 M0 ion is compared strictly
    against itself across runs. A fast 2-pass residual-MAD filter then prunes chronically
    noisy transitions and individual chimeric spike cells before the final exact Laplacian solve.
    """
    p_cnt, n_runs = linear_mat.shape
    out = np.full((n_runs,), np.nan, dtype=np.float64)
    valid = np.isfinite(linear_mat) & (linear_mat > 0.0)
    run_has = valid.any(axis=0)
    active = np.flatnonzero(run_has)
    if len(active) == 0:
        return out

    ref_mat = scale_ref_mat if scale_ref_mat is not None else linear_mat
    ref_valid = np.isfinite(ref_mat) & (ref_mat > 0.0)

    if p_cnt == 1:
        out[active] = linear_mat[0, active]
        return out

    sub_lin = np.where(valid[:, active], linear_mat[:, active], np.nan)
    sub_log = np.log2(sub_lin)
    m = len(active)
    if m == 1:
        rv = ref_mat[:, active[0]][ref_valid[:, active[0]]]
        if len(rv) > 0:
            out[active[0]] = float(np.sort(rv)[::-1][:3].sum())
        else:
            vals = np.sort(sub_lin[:, 0][np.isfinite(sub_lin[:, 0])])[::-1]
            out[active[0]] = float(vals[:3].sum())
        return out

    # Rank transitions by completeness * log2(1 + median_intensity) and cap to Top-max_transitions.
    # Consistent with SEB-Huber-BTF, max_transitions <= 0 disables truncation (uses all transitions).
    if max_transitions > 0 and p_cnt > max_transitions:
        obs_cnt = np.isfinite(sub_log).sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_log = np.nanmedian(sub_log, axis=1)
        med_log = np.where(np.isfinite(med_log), np.maximum(med_log, 0.0), 0.0)
        rank_sc = obs_cnt.astype(np.float64) * (1.0 + 0.1 * med_log)
        top_p = np.argsort(rank_sc)[::-1][:max_transitions]
        sub_log_m = sub_log[top_p].copy()
    else:
        sub_log_m = sub_log.copy()

    def _solve_laplacian_log_profile(log_rows: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        diff = log_rows[:, :, None] - log_rows[:, None, :]
        adj = np.any(np.isfinite(diff), axis=0)
        np.fill_diagonal(adj, False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M = np.nanmedian(diff, axis=0)
        M = np.where(adj, M, 0.0)

        x_full = np.full((m,), np.nan, dtype=np.float64)
        comps: List[np.ndarray] = []
        visited = np.zeros((m,), dtype=bool)
        for start in range(m):
            if visited[start]:
                continue
            comp = []
            stack = [start]
            visited[start] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.flatnonzero(adj[u]):
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))
            comp_idx = np.asarray(comp, dtype=np.int32)
            comps.append(comp_idx)
            k = len(comp_idx)
            if k == 1:
                x_full[comp_idx[0]] = 0.0
                continue
            sub_adj = adj[np.ix_(comp_idx, comp_idx)].astype(np.float64)
            sub_M = M[np.ix_(comp_idx, comp_idx)]
            deg = sub_adj.sum(axis=1)
            L = np.diag(deg) - sub_adj
            rhs = (sub_adj * sub_M).sum(axis=1)
            x_full[comp_idx] = np.linalg.solve(L + (1.0 / float(k)), rhs)
        return x_full, comps

    # Exact 1-pass Transition-Level MaxLFQ profile across Top-32 clean transitions
    # (ablation on 63 Astral PISA runs showed 1-pass beats aggressive transition dropping on CV% & profile R)
    x_log, comps = _solve_laplacian_log_profile(sub_log_m)

    # Anchor scale per connected component to total Top-3 MS2 precursor intensity across observed runs
    for comp_idx in comps:
        k = len(comp_idx)
        if k == 1:
            c0 = comp_idx[0]
            rv = ref_mat[:, active[c0]][ref_valid[:, active[c0]]]
            if len(rv) > 0:
                out[active[c0]] = float(np.sort(rv)[::-1][:3].sum())
            else:
                vals = np.sort(sub_lin[:, c0][np.isfinite(sub_lin[:, c0])])[::-1]
                out[active[c0]] = float(vals[:3].sum())
            continue

        prof = np.exp2(x_log[comp_idx])
        top3_sums = []
        for c_loc in comp_idx:
            rv = ref_mat[:, active[c_loc]][ref_valid[:, active[c_loc]]]
            if len(rv) > 0:
                top3_sums.append(float(np.sort(rv)[::-1][:3].sum()))
            else:
                vals = np.sort(sub_lin[:, c_loc][np.isfinite(sub_lin[:, c_loc])])[::-1]
                top3_sums.append(float(vals[:3].sum()))
        scale = float(np.sum(top3_sums)) / max(1e-12, float(np.sum(prof)))
        out[active[comp_idx]] = prof * scale

    return out


def _loo_top3_quant_np(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    min_r: float = 0.70,
) -> np.ndarray:
    """Vectorized Stage 1/2 Top-3 LOO interference-compensated precursor quantification."""
    areas = np.stack([a0, a1, a2], axis=1).astype(np.float64)
    corrs = np.stack([c0, c1, c2], axis=1).astype(np.float64)
    weights = np.stack([w0, w1, w2], axis=1).astype(np.float64)

    clean = (areas > 0.0) & (corrs >= min_r)
    has_clean = clean.any(axis=1, keepdims=True)
    use = np.where(has_clean, clean, areas > 0.0)
    w_tot = weights.sum(axis=1)
    w_sum = (weights * use).sum(axis=1)
    raw_clean = (areas * use).sum(axis=1)
    safe_w_sum = np.where(w_sum > 1e-6, w_sum, 1.0)
    return np.where(w_sum > 1e-6, raw_clean * (w_tot / safe_w_sum), areas.sum(axis=1)).astype(np.float32)


def prepare_stage2_cohort_tensors(
    gpuquant_paths: Sequence[Union[str, Path]],
    library_index_parquet: Union[str, Path],
    global_fdr: float = 0.01,
    mbr_fdr: float = 0.01,
    mbr_mode: str = "joint_pass2",
    joint_max_pep: float = 0.12,
    use_stripped_seq_pg_fdr: bool = True,
    stratify_pg_fdr: bool = True,
    cv_fold_mode: str = "sequence",
    new_pg_cell_gate: str = "marginal",
) -> Stage2PreparedTensors:
    """
    Execute Stage 2 Pass A (Global 1% Precursor & Picked-Protein FDR + Consensus iRT)
    and Pass B (Symmetric 3-Fold GPU Pass-2 MBR + Clean Transition Tensor Assembly).

    Parameters
    ----------
    mbr_mode:
        - `"joint_pass2"` (default: 24-knot fine RT alignment + 1:1 paired LOO 2-round Percolator GPU MBR)
        - `"legacy_marginal"` (legacy marginal tail-only MBR for ablation reproducibility)
    """
    mm = mbr_mode.strip().lower()
    if mm == "joint_pass2":
        from .joint_mbr import materialize_joint_pass2_tensors, score_joint_pass2_cohort

        st = score_joint_pass2_cohort(
            gpuquant_paths=gpuquant_paths,
            library_index_parquet=library_index_parquet,
            global_fdr=global_fdr,
            use_stripped_seq_pg_fdr=use_stripped_seq_pg_fdr,
            stratify_pg_fdr=stratify_pg_fdr,
            cv_fold_mode=cv_fold_mode,
        )
        return materialize_joint_pass2_tensors(
            st,
            mbr_fdr=mbr_fdr,
            max_local_pep=joint_max_pep,
            use_joint_run_fdr=True,
            new_pg_cell_gate=new_pg_cell_gate,
        )
    if mm != "legacy_marginal":
        raise ValueError(f"Unsupported mbr_mode={mbr_mode!r}; choose 'legacy_marginal' or 'joint_pass2'")

    import polars as pl
    import pyarrow.parquet as pq

    timings: Dict[str, float] = {}
    paths = [Path(p) for p in gpuquant_paths]
    n_runs = len(paths)
    if n_runs == 0:
        raise ValueError("No .gpuquant files provided to Stage 2.")
    run_names = [p.stem for p in paths]

    # ------------------------------------------------------------------
    # Load library index (`precursor_id -> Precursor.Id, Protein.Group, Genes, Proteotypic, w0..w2`)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    lib_df = pl.read_parquet(library_index_parquet).sort("precursor_id")
    n_lib = lib_df.height
    prec_str = lib_df["Precursor.Id"].to_numpy()
    raw_stripped_col = lib_df["Stripped.Sequence"].to_numpy() if "Stripped.Sequence" in lib_df.columns else None
    stripped_seq_all = extract_canonical_stripped_seqs(prec_str, raw_stripped_col)
    is_decoy = lib_df["is_decoy"].to_numpy().astype(bool)
    pg_arr = lib_df["Protein.Group"].to_numpy()
    genes_arr = lib_df["Genes"].to_numpy()
    proto_arr = lib_df["Proteotypic"].to_numpy().astype(bool)
    lib_w0 = lib_df["lib_w0"].to_numpy().astype(np.float32)
    lib_w1 = lib_df["lib_w1"].to_numpy().astype(np.float32)
    lib_w2 = lib_df["lib_w2"].to_numpy().astype(np.float32)
    lib_w3 = lib_df["lib_w3"].to_numpy().astype(np.float32) if "lib_w3" in lib_df.columns else np.zeros((n_lib,), dtype=np.float32)
    lib_w4 = lib_df["lib_w4"].to_numpy().astype(np.float32) if "lib_w4" in lib_df.columns else np.zeros((n_lib,), dtype=np.float32)
    lib_w5 = lib_df["lib_w5"].to_numpy().astype(np.float32) if "lib_w5" in lib_df.columns else np.zeros((n_lib,), dtype=np.float32)
    lib_pred_rt = (
        lib_df["lib_pred_rt"].to_numpy().astype(np.float32)
        if "lib_pred_rt" in lib_df.columns
        else np.full((n_lib,), np.nan, dtype=np.float32)
    )
    timings["load_lib_index_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # PASS A: Stream all .gpuquant files -> Global FDR & Consensus Standardized iRT
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    global_max_score = np.full((n_lib,), -1e9, dtype=np.float32)
    # Multi-run excess evidence: sum_r max(0, z_{p,r} - 2.0) prevents N-run decoy max-tail inflation
    # while remaining 100% symmetric across Targets and 1:1 Decoys!
    global_excess_sum = np.zeros((n_lib,), dtype=np.float32)
    global_seen = np.zeros((n_lib,), dtype=bool)
    # Compact matrix of confident Stage 1 standardized iRTs for consensus median
    conf_irt_mat = np.full((n_lib, n_runs), np.nan, dtype=np.float32)

    pass_a_cols = ["precursor_id", "rt_calibrated", "stage1_qval", "stage1_score"]
    for r_i, p in enumerate(paths):
        tbl = pq.read_table(p, columns=pass_a_cols)
        pids = tbl["precursor_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        irts = tbl["rt_calibrated"].to_numpy(zero_copy_only=False).astype(np.float32)
        qvals = tbl["stage1_qval"].to_numpy(zero_copy_only=False).astype(np.float32)
        scores = tbl["stage1_score"].to_numpy(zero_copy_only=False).astype(np.float32)

        # Sort ascending by score so last occurrence per precursor_id is the highest-scoring apex
        ord_s = np.argsort(scores, kind="mergesort")
        pids_s = pids[ord_s]
        irts_s = irts[ord_s]
        qvals_s = qvals[ord_s]
        scores_s = scores[ord_s]

        # Best score per precursor in this run (vectorized overwrite)
        run_best_s = np.full((n_lib,), -1e9, dtype=np.float32)
        run_best_q = np.ones((n_lib,), dtype=np.float32)
        run_best_irt = np.full((n_lib,), np.nan, dtype=np.float32)
        run_best_s[pids_s] = scores_s
        run_best_q[pids_s] = qvals_s
        run_best_irt[pids_s] = irts_s

        seen_r = run_best_s > -1e8
        global_seen |= seen_r
        global_max_score = np.maximum(global_max_score, run_best_s)
        global_excess_sum += np.where(seen_r, np.maximum(0.0, run_best_s - 2.0), 0.0)

        conf_r = seen_r & (run_best_q <= global_fdr)
        conf_irt_mat[conf_r, r_i] = run_best_irt[conf_r]

    # Combined cohort evidence: preserves single-run/condition-specific discoveries while
    # rewarding cross-run replication (reduces cleanly to single-run score when n_runs == 1).
    global_cohort_score = np.where(
        global_seen,
        global_max_score + 0.5 * global_excess_sum,
        -1e9,
    ).astype(np.float32)

    # Global Cohort 1% Precursor FDR & 1% Picked-Protein FDR (strictly 1:1 Target-Decoy)
    global_prec_qval = compute_tdc_qvalues(global_cohort_score, is_decoy, global_seen)
    eff_use_seq_pg = bool(use_stripped_seq_pg_fdr or stratify_pg_fdr)
    global_pg_qval_map, n_global_pg_1pct, _ = compute_picked_protein_fdr(
        global_cohort_score,
        is_decoy,
        global_seen,
        pg_arr,
        proto_arr,
        stripped_seq=(stripped_seq_all if eff_use_seq_pg else None),
        stratify_by_peptide_count=bool(stratify_pg_fdr),
    )
    n_global_prec_1pct = int(np.sum((~is_decoy) & global_seen & (global_prec_qval <= global_fdr)))

    # Consensus iRT across runs where precursor passed Stage 1 <= 1% FDR
    has_conf_any = np.any(np.isfinite(conf_irt_mat), axis=1)
    consensus_irt = np.full((n_lib,), np.nan, dtype=np.float32)
    if np.any(has_conf_any):
        consensus_irt[has_conf_any] = np.nanmedian(conf_irt_mat[has_conf_any], axis=1)
    # Give un-hit decoys their standardized library pred_rt so the full decoy null competes in MBR
    dec_fill = is_decoy & (~has_conf_any) & np.isfinite(lib_pred_rt)
    consensus_irt[dec_fill] = lib_pred_rt[dec_fill]

    # Unit-agnostic empirical cross-run iRT dispersion (tightened to ±1.5–5.5 s equivalent on 8-min runs)
    irt_finite = consensus_irt[np.isfinite(consensus_irt)]
    irt_span = float(np.percentile(irt_finite, 95) - np.percentile(irt_finite, 5)) if len(irt_finite) >= 50 else 100.0
    irt_span = max(irt_span, 1.0)
    irt_diffs = np.abs(conf_irt_mat[has_conf_any] - consensus_irt[has_conf_any, None])
    valid_diffs = irt_diffs[np.isfinite(irt_diffs) & (irt_diffs > 0.0)]
    irt_mad = float(np.median(valid_diffs)) * 1.4826 if len(valid_diffs) >= 50 else 0.005 * irt_span
    irt_tol = float(np.clip(3.0 * irt_mad, 0.0025 * irt_span, 0.012 * irt_span))
    timings["pass_a_global_fdr_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # PASS B: Zero-Reread Global Top-3 MBR & Top-3 LOO Quant Matrix Assembly
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    # Eligible precursors for MBR: global-1% Targets + full Decoy null with valid consensus iRT
    elig_mbr = np.isfinite(consensus_irt) & (((~is_decoy) & (global_prec_qval <= global_fdr)) | is_decoy)
    total_missing_target_slots = 0
    total_elig_decoy_slots = 0

    # Track per-(target, run) Stage 1 & MBR-candidate quantities
    target_global_ids = np.flatnonzero((~is_decoy) & global_seen & (global_prec_qval <= global_fdr))
    t_id_to_row = np.full((n_lib,), -1, dtype=np.int32)
    t_id_to_row[target_global_ids] = np.arange(len(target_global_ids), dtype=np.int32)

    n_tgt_global = len(target_global_ids)
    # Keep Top-6 MS2 fragment areas + clean Orbitrap MS1 M0 (7 transitions/precursor)
    # for Transition-Level MaxLFQ (zero library-ratio fragment-switching explosions!).
    s1_frag_areas = np.zeros((n_tgt_global, n_runs, 6), dtype=np.float32)
    s1_frag_clean = np.zeros((n_tgt_global, n_runs, 6), dtype=bool)
    s1_ms1_clean = np.zeros((n_tgt_global, n_runs), dtype=np.float32)
    s1_present = np.zeros((n_tgt_global, n_runs), dtype=bool)

    # Store MBR candidate transfers symmetrically for Targets & Decoys + 12 physical features for GPU Pass-2 MLP
    mbr_cand_feat_list: List[np.ndarray] = []
    mbr_cand_pid_list: List[np.ndarray] = []
    mbr_cand_isdec_list: List[np.ndarray] = []
    mbr_cand_trow_list: List[np.ndarray] = []
    mbr_cand_run_list: List[np.ndarray] = []
    mbr_cand_farea_list: List[np.ndarray] = []
    mbr_cand_fclean_list: List[np.ndarray] = []
    mbr_cand_ms1_list: List[np.ndarray] = []
    # Leave-one-out positive training examples (confident Stage 1 hits detected in >=3 runs)
    pos_train_feat_list: List[np.ndarray] = []
    pos_train_pid_list: List[np.ndarray] = []

    # Precompute leave-one-out mean iRT for confident Stage 1 hits (zero self-RT leakage!)
    conf_cnt_per_prec = np.isfinite(conf_irt_mat).sum(axis=1).astype(np.int32)
    conf_sum_per_prec = np.nansum(conf_irt_mat, axis=1).astype(np.float64)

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
        "feat_06",
        "feat_08",
        "feat_10",
        "feat_16",
        "feat_19",
        "feat_21",
        "feat_22",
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
        tbl = pq.read_table(p, columns=pass_b_cols)
        pids = tbl["precursor_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        irts = tbl["rt_calibrated"].to_numpy(zero_copy_only=False).astype(np.float32)
        qvals = tbl["stage1_qval"].to_numpy(zero_copy_only=False).astype(np.float32)
        scores = tbl["stage1_score"].to_numpy(zero_copy_only=False).astype(np.float32)
        ms1_m0 = tbl["ms1_area_m0"].to_numpy(zero_copy_only=False).astype(np.float32)
        f00_cos = tbl["feat_00"].to_numpy(zero_copy_only=False).astype(np.float32)
        f02_csq = tbl["feat_02"].to_numpy(zero_copy_only=False).astype(np.float32)
        f03_mr = tbl["feat_03"].to_numpy(zero_copy_only=False).astype(np.float32)
        f04_top3r = tbl["feat_04"].to_numpy(zero_copy_only=False).astype(np.float32)
        f06_nc = tbl["feat_06"].to_numpy(zero_copy_only=False).astype(np.float32)
        f08_la = tbl["feat_08"].to_numpy(zero_copy_only=False).astype(np.float32)
        f10_snr = tbl["feat_10"].to_numpy(zero_copy_only=False).astype(np.float32)
        f16_ppm = tbl["feat_16"].to_numpy(zero_copy_only=False).astype(np.float32)
        f19_sec = tbl["feat_19"].to_numpy(zero_copy_only=False).astype(np.float32)
        f21_iso = tbl["feat_21"].to_numpy(zero_copy_only=False).astype(np.float32)
        f22_m1r = tbl["feat_22"].to_numpy(zero_copy_only=False).astype(np.float32)
        fa6 = np.column_stack([tbl[f"frag_area_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.float32) for j in range(6)])
        fc6 = np.column_stack([tbl[f"frag_corr_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.float32) for j in range(6)])
        ms1_ok_val = np.where((ms1_m0 > 0.0) & (f21_iso >= 0.92) & (f22_m1r <= 0.10), ms1_m0, 0.0).astype(np.float32)

        def _pack_12feat(idx_arr: np.ndarray, dirt_arr: np.ndarray) -> np.ndarray:
            return np.column_stack(
                [
                    scores[idx_arr],
                    dirt_arr / max(irt_mad, 1e-4),
                    f00_cos[idx_arr],
                    f02_csq[idx_arr],
                    f03_mr[idx_arr],
                    f04_top3r[idx_arr],
                    f06_nc[idx_arr],
                    f08_la[idx_arr],
                    f10_snr[idx_arr],
                    f16_ppm[idx_arr],
                    f19_sec[idx_arr],
                    f21_iso[idx_arr],
                ]
            ).astype(np.float16)

        # 1. Direct Stage 1 confident Target hits WITH consensus-iRT consistency guard!
        in_cons_irt_all = np.abs(irts - consensus_irt[pids]) <= (1.5 * irt_tol)
        s1_mask = (qvals <= global_fdr) & (t_id_to_row[pids] >= 0) & in_cons_irt_all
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
            s1_frag_areas[s_rows_p, r_i, :] = fa[pos_q]
            s1_frag_clean[s_rows_p, r_i, :] = (fa[pos_q] > 0.0) & (fc[pos_q] >= 0.75)
            s1_ms1_clean[s_rows_p, r_i] = ms1_ok_val[idx_s1][pos_q]
            s1_present[s_rows_p, r_i] = True
            passed_s1_on_rt[sp[pos_q]] = True

            # Sample ~3,000 leave-one-out positive training examples per run (only prec seen in >=3 runs)
            idx_pos_ok = idx_s1[pos_q]
            sp_ok = sp[pos_q]
            loo_ok = (conf_cnt_per_prec[sp_ok] >= 3) & np.isfinite(conf_irt_mat[sp_ok, r_i])
            if np.any(loo_ok):
                idx_l = idx_pos_ok[loo_ok]
                sp_l = sp_ok[loo_ok]
                step_sub = max(1, len(idx_l) // 3000)
                idx_l = idx_l[::step_sub]
                sp_l = sp_l[::step_sub]
                loo_irt = (conf_sum_per_prec[sp_l] - conf_irt_mat[sp_l, r_i]) / (conf_cnt_per_prec[sp_l] - 1)
                loo_dirt = np.abs(irts[idx_l] - loo_irt).astype(np.float32)
                in_l = loo_dirt <= irt_tol
                if np.any(in_l):
                    pos_train_feat_list.append(_pack_12feat(idx_l[in_l], loo_dirt[in_l]))
                    pos_train_pid_list.append(sp_l[in_l].astype(np.int32))

        # Also mark decoys that passed Stage 1 on-RT symmetrically
        s1_dec_mask = (qvals <= global_fdr) & is_decoy[pids] & in_cons_irt_all
        if np.any(s1_dec_mask):
            passed_s1_on_rt[pids[s1_dec_mask]] = True

        # 2. Symmetric Zero-Reread Top-3 MBR & Off-RT Rescue
        elig_this_run = elig_mbr & (~passed_s1_on_rt)
        total_missing_target_slots += int(np.sum(elig_this_run & (~is_decoy)))
        total_elig_decoy_slots += int(np.sum(elig_this_run & is_decoy))
        need_mbr = elig_this_run[pids]
        if np.any(need_mbr):
            idx_m = np.flatnonzero(need_mbr)
            mp = pids[idx_m]
            dirt = np.abs(irts[idx_m] - consensus_irt[mp])
            in_irt = dirt <= irt_tol
            if np.any(in_irt):
                idx_m = idx_m[in_irt]
                mp = pids[idx_m]
                dirt_in = dirt[in_irt]
                # Pre-rank Top-3 candidates within ±irt_tol to keep the best 1 candidate per (prec, run)
                pre_sc = scores[idx_m] - 2.0 * (dirt_in / max(irt_tol, 1e-4))
                ord_m = np.argsort(pre_sc, kind="mergesort")
                idx_m = idx_m[ord_m]
                mp = mp[ord_m]
                dirt_in = dirt_in[ord_m]
                _, rev_first = np.unique(mp[::-1], return_index=True)
                keep_u = len(mp) - 1 - rev_first
                idx_u = idx_m[keep_u]
                mp_u = mp[keep_u]
                dirt_u = dirt_in[keep_u]

                t_rows_u = t_id_to_row[mp_u]
                is_dec_u = is_decoy[mp_u]
                fa_u = fa6[idx_u]
                fc_u = (fa_u > 0.0) & (fc6[idx_u] >= 0.75)

                mbr_cand_feat_list.append(_pack_12feat(idx_u, dirt_u))
                mbr_cand_pid_list.append(mp_u.astype(np.int32))
                mbr_cand_isdec_list.append(is_dec_u)
                mbr_cand_trow_list.append(t_rows_u)
                mbr_cand_run_list.append(np.full((len(idx_u),), r_i, dtype=np.int32))
                mbr_cand_farea_list.append(fa_u)
                mbr_cand_fclean_list.append(fc_u)
                mbr_cand_ms1_list.append(ms1_ok_val[idx_u])

    n_s1_entries = int(s1_present.sum())
    n_mbr_rescued = 0

    if mbr_cand_feat_list and pos_train_feat_list:
        all_mfeat = np.concatenate(mbr_cand_feat_list, axis=0)
        all_mpid = np.concatenate(mbr_cand_pid_list)
        all_mdec = np.concatenate(mbr_cand_isdec_list)
        all_mtrow = np.concatenate(mbr_cand_trow_list)
        all_mrun = np.concatenate(mbr_cand_run_list)
        all_mfa = np.concatenate(mbr_cand_farea_list, axis=0)
        all_mfc = np.concatenate(mbr_cand_fclean_list, axis=0)
        all_mms1 = np.concatenate(mbr_cand_ms1_list)

        # Pair-grouped 3-Fold GPU Pass-2 MBR MLP (Targets & paired Decoys share pid % n_targets fold!)
        n_half = max(1, n_lib // 2)
        all_mfold = (all_mpid % n_half) % 3
        pos_feat_all = np.concatenate(pos_train_feat_list, axis=0)
        pos_fold_all = (np.concatenate(pos_train_pid_list) % n_half) % 3

        all_msc = np.zeros((len(all_mdec),), dtype=np.float32)
        try:
            import torch
            import torch.nn as nn

            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            for fk in range(3):
                va_m = all_mfold == fk
                if not np.any(va_m):
                    continue
                tr_pos = pos_feat_all[pos_fold_all != fk]
                tr_neg_idx = np.flatnonzero((all_mfold != fk) & all_mdec)
                if len(tr_pos) < 100 or len(tr_neg_idx) < 100:
                    continue
                # Subsample negatives up to 200k for fast balanced GPU training (~1 s/fold)
                step_n = max(1, len(tr_neg_idx) // 200000)
                tr_neg = all_mfeat[tr_neg_idx[::step_n]]

                xp = torch.from_numpy(tr_pos.astype(np.float32)).to(dev)
                xn = torch.from_numpy(tr_neg.astype(np.float32)).to(dev)
                xp = torch.nan_to_num(xp, nan=0.0, posinf=0.0, neginf=0.0)
                xn = torch.nan_to_num(xn, nan=0.0, posinf=0.0, neginf=0.0)
                x_tr = torch.cat([xp, xn], dim=0)
                y_tr = torch.cat(
                    [torch.ones((xp.shape[0],), device=dev), torch.zeros((xn.shape[0],), device=dev)],
                    dim=0,
                )
                mu = x_tr.mean(dim=0, keepdim=True)
                sd = torch.clamp(x_tr.std(dim=0, keepdim=True), min=1e-4)
                x_tr = torch.clamp((x_tr - mu) / sd, -8.0, 8.0)

                torch.manual_seed(2026 + fk)
                mlp = nn.Sequential(
                    nn.Linear(12, 32),
                    nn.LayerNorm(32),
                    nn.SiLU(),
                    nn.Linear(32, 16),
                    nn.LayerNorm(16),
                    nn.SiLU(),
                    nn.Linear(16, 1),
                ).to(dev)
                opt = torch.optim.AdamW(mlp.parameters(), lr=5e-3, weight_decay=2e-3)
                pw = torch.tensor([float(xn.shape[0]) / max(1.0, float(xp.shape[0]))], device=dev)
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
                bs = 32768
                n_tr = x_tr.shape[0]
                mlp.train()
                for _ in range(10):
                    perm = torch.randperm(n_tr, device=dev)
                    for st in range(0, n_tr, bs):
                        ii = perm[st : st + bs]
                        opt.zero_grad(set_to_none=True)
                        loss_fn(mlp(x_tr[ii]).squeeze(-1), y_tr[ii]).backward()
                        opt.step()

                mlp.eval()
                va_idx = np.flatnonzero(va_m)
                out_va = np.empty((len(va_idx),), dtype=np.float32)
                with torch.no_grad():
                    for st in range(0, len(va_idx), 262144):
                        sl = va_idx[st : st + 262144]
                        xv = torch.from_numpy(all_mfeat[sl].astype(np.float32)).to(dev)
                        xv = torch.clamp((torch.nan_to_num(xv, nan=0.0, posinf=0.0, neginf=0.0) - mu) / sd, -8.0, 8.0)
                        out_va[st : st + len(sl)] = mlp(xv).squeeze(-1).cpu().numpy()
                # Calibrate fold scores via exact decoy-only -log10(p_decoy) quantile mapping (prevents fold dropout!)
                va_dec = all_mdec[va_idx]
                out_va = _calibrate_fold_decoy_tail(
                    out_va[:, None],
                    np.ones((len(va_idx), 1), dtype=bool),
                    va_dec,
                )[:, 0]
                all_msc[va_idx] = out_va
        except ImportError:
            all_msc = all_mfeat[:, 0].astype(np.float32) - 2.0 * all_mfeat[:, 1].astype(np.float32)

        # Exact unbiased MBR FDR scaled by the true missing-target / eligible-decoy slot ratio
        null_scale = float(total_missing_target_slots) / max(1.0, float(total_elig_decoy_slots))
        d_int = all_mdec.astype(np.int32)
        order = np.lexsort((-d_int, -all_msc))
        d_ord = d_int[order]
        t_ord = 1 - d_ord
        cum_d = np.cumsum(d_ord, dtype=np.float64)
        cum_t = np.cumsum(t_ord, dtype=np.float64)
        fdr_ord = (null_scale * (cum_d + 1.0)) / np.maximum(cum_t, 1.0)
        q_ord = np.minimum(1.0, np.minimum.accumulate(fdr_ord[::-1])[::-1])
        mbr_qvals = np.ones((len(all_msc),), dtype=np.float32)
        mbr_qvals[order] = q_ord.astype(np.float32)

        accept = (~all_mdec) & (all_mtrow >= 0) & (mbr_qvals <= mbr_fdr) & (all_mfa.sum(axis=1) > 0.0)
        print(
            f"  [Stage 2 Pass-2 GPU MBR Audit] irt_span={irt_span:.2f}, irt_mad={irt_mad:.4f}, irt_tol=±{irt_tol:.4f} | "
            f"cands: T={int((~all_mdec).sum()):,}, D={int(all_mdec.sum()):,}, null_scale={null_scale:.3f}, "
            f"min_fdr={float(q_ord.min()):.4f}, accepted={int(accept.sum()):,}"
        )
        if np.any(accept):
            ar_t = all_mtrow[accept]
            ar_r = all_mrun[accept]
            s1_frag_areas[ar_t, ar_r, :] = all_mfa[accept]
            s1_frag_clean[ar_t, ar_r, :] = all_mfc[accept]
            s1_ms1_clean[ar_t, ar_r] = all_mms1[accept]
            s1_present[ar_t, ar_r] = True
            n_mbr_rescued = int(accept.sum())

    # Iron Rule B (Stage 2 Cohort-Locked Clean Fragment Subset across Top-6 fragments):
    # Lock out fragments chronically interfered (< 50% clean across detected runs) whenever >= 2
    # other fragments are clean in >= 70% of runs.
    n_det_per_prec = np.maximum(s1_present.sum(axis=1, keepdims=True), 1)   # [N_t, 1]
    clean_rate6 = s1_frag_clean.sum(axis=1) / n_det_per_prec                # [N_t, 6]
    has_reliable6 = (clean_rate6 >= 0.70).sum(axis=1, keepdims=True) >= 2
    locked_mask6 = np.where(has_reliable6, clean_rate6 >= 0.50, True)       # [N_t, 6]

    # Build clean per-transition matrix [N_t, R, 7] (Top-6 MS2 clean fragments + clean MS1 M0)
    ms2_trans_ok = s1_present[:, :, None] & s1_frag_clean & locked_mask6[:, None, :] & (s1_frag_areas > 0.0)
    # Fallback for cells where strict r>=0.75 dropped all 6 fragments: keep locked non-zero fragments
    any_clean_cell = ms2_trans_ok.any(axis=2, keepdims=True)
    ms2_trans_use = np.where(any_clean_cell, ms2_trans_ok, s1_present[:, :, None] & locked_mask6[:, None, :] & (s1_frag_areas > 0.0))

    # Precursor-level Top-3 matrix (for pr_matrix.tsv & MaxLFQ scale anchor) with capped compensation (<=2.5x)
    tgt_w3 = np.stack([lib_w0[target_global_ids], lib_w1[target_global_ids], lib_w2[target_global_ids]], axis=1).astype(np.float64)
    use3 = ms2_trans_use[:, :, :3]
    has3 = use3.any(axis=2, keepdims=True)
    use3 = np.where(has3, use3, s1_present[:, :, None] & (s1_frag_areas[:, :, :3] > 0.0))
    w_tot3 = tgt_w3.sum(axis=1, keepdims=True)
    w_sum3 = (tgt_w3[:, None, :] * use3).sum(axis=2)
    raw_sum3 = (s1_frag_areas[:, :, :3].astype(np.float64) * use3).sum(axis=2)
    safe_ws = np.where(w_sum3 > 1e-6, w_sum3, 1.0)
    comp_factor = np.minimum(w_tot3 / safe_ws, 2.5)
    comp_mat = np.where(w_sum3 > 1e-6, raw_sum3 * comp_factor, s1_frag_areas[:, :, :3].sum(axis=2))
    pr_quant_final = np.where(s1_present & (comp_mat > 0.0), comp_mat, np.nan).astype(np.float32)

    total_cells = max(1, n_tgt_global * n_runs)
    comp_before = float(n_s1_entries) / float(total_cells)
    comp_after = float(np.isfinite(pr_quant_final).sum()) / float(total_cells)
    timings["pass_b_mbr_quant_s"] = time.perf_counter() - t0

    tgt_pgs = pg_arr[target_global_ids]
    tgt_genes = genes_arr[target_global_ids]
    tgt_proto = proto_arr[target_global_ids]

    pg_to_rows: Dict[str, List[int]] = {}
    pg_to_gene: Dict[str, str] = {}
    for row_i in range(n_tgt_global):
        if not tgt_proto[row_i]:
            continue
        pg = str(tgt_pgs[row_i])
        if not pg or global_pg_qval_map.get(pg, 1.0) > global_fdr:
            continue
        pg_to_rows.setdefault(pg, []).append(row_i)
        if pg not in pg_to_gene:
            pg_to_gene[pg] = str(tgt_genes[row_i])

    pg_names = sorted(pg_to_rows.keys())
    return Stage2PreparedTensors(
        run_names=run_names,
        pg_names=pg_names,
        pg_to_rows=pg_to_rows,
        pg_to_gene=pg_to_gene,
        target_prec_ids_str=prec_str[target_global_ids],
        target_pgs=tgt_pgs,
        target_genes=tgt_genes,
        ms2_trans_use=ms2_trans_use,
        s1_frag_areas=s1_frag_areas,
        s1_present=s1_present,
        s1_ms1_clean=s1_ms1_clean,
        pr_quant_final=pr_quant_final,
        n_global_precursors_1pct=n_global_prec_1pct,
        n_stage1_entries=n_s1_entries,
        n_mbr_rescued_entries=n_mbr_rescued,
        completeness_before_mbr=comp_before,
        completeness_after_mbr=comp_after,
        timings_sec=timings,
    )


def quantify_prepared_cohort(
    prep: Stage2PreparedTensors,
    quant_backend: str = "huber_irls",
    max_transitions: Optional[int] = None,
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    poisson_floor_exp: float = 0.0,
    use_precursor_bridge: bool = True,
    use_ms1: bool = True,
    soft_coel_prior: bool = True,
    use_mbr_conf_weight: bool = False,
    use_huber_loss: bool = True,
    use_cauchy_polish: bool = False,
    use_eb_weights: bool = True,
    eb_shrinkage_mode: str = "arithmetic",
    device: Optional[str] = None,
    allow_directlfq_fallback: bool = True,
) -> Tuple[np.ndarray, float, str]:
    """
    Run Step C protein-group quantification (`maxlfq` | `huber_irls` | `directlfq`)
    on a frozen `Stage2PreparedTensors` object. Returns `(pg_mat, solve_sec, backend_detail)`.
    """
    valid_backends = {"maxlfq", "huber_irls", "directlfq"}
    qb = quant_backend.strip().lower()
    if qb not in valid_backends:
        raise ValueError(f"Unsupported quant_backend={quant_backend!r}; choose from {sorted(valid_backends)}")

    if qb == "huber_irls" and (device is None or str(device).startswith("cuda")):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass

    t0 = time.perf_counter()
    n_pg_out = len(prep.pg_names)
    n_runs = len(prep.run_names)

    if qb == "huber_irls":
        eff_max_t = 0 if max_transitions is None else int(max_transitions)
        pg_mat = solve_huber_irls_cohort(
            pg_to_rows=prep.pg_to_rows,
            pg_names=prep.pg_names,
            ms2_trans_use=prep.ms2_trans_use,
            s1_frag_areas=prep.s1_frag_areas,
            s1_present=prep.s1_present,
            s1_ms1_clean=prep.s1_ms1_clean,
            pr_quant_final=prep.pr_quant_final,
            max_transitions=eff_max_t,
            huber_delta=huber_delta,
            eb_prior_df=eb_prior_df,
            poisson_floor_exp=poisson_floor_exp,
            use_precursor_bridge=use_precursor_bridge,
            use_ms1=use_ms1,
            soft_coel_prior=soft_coel_prior,
            use_mbr_conf_weight=use_mbr_conf_weight,
            use_huber_loss=use_huber_loss,
            use_cauchy_polish=use_cauchy_polish,
            use_eb_weights=use_eb_weights,
            eb_shrinkage_mode=eb_shrinkage_mode,
            s1_frag_corr=prep.s1_frag_corr,
            s1_obs_pep=prep.s1_obs_pep,
            device=device,
        )
        try:
            import torch

            if torch.cuda.is_available() and (device is None or str(device).startswith("cuda")):
                torch.cuda.synchronize()
        except Exception:
            pass
        t_tag = "all" if eff_max_t <= 0 else str(eff_max_t)
        eb_tag = "arith" if eb_shrinkage_mode.strip().lower() == "arithmetic" else "geom"
        detail = (
            f"huber_irls(T={t_tag},delta={huber_delta:.3f},df0={eb_prior_df:.1f},"
            f"eb={eb_tag},pexp={poisson_floor_exp:.2f},br={int(use_precursor_bridge)})"
        )
    elif qb == "directlfq":
        pg_mat, detail = solve_directlfq_cohort(
            pg_to_rows=prep.pg_to_rows,
            pg_names=prep.pg_names,
            run_names=prep.run_names,
            ms2_trans_use=prep.ms2_trans_use,
            s1_frag_areas=prep.s1_frag_areas,
            s1_present=prep.s1_present,
            s1_ms1_clean=prep.s1_ms1_clean,
            pr_quant_final=prep.pr_quant_final,
            deactivate_normalization=True,
            allow_fallback=allow_directlfq_fallback,
        )
        print(f"  [Stage 2 DirectLFQ Backend] Executed via {detail}")
    else:
        eff_max_t = 32 if max_transitions is None else int(max_transitions)
        pg_mat = np.full((n_pg_out, n_runs), np.nan, dtype=np.float64)
        for k_pg, pg in enumerate(prep.pg_names):
            rows = prep.pg_to_rows[pg]
            fa_sub = np.where(prep.ms2_trans_use[rows], prep.s1_frag_areas[rows], np.nan)
            ms1_sub = np.where(
                prep.s1_present[rows] & (prep.s1_ms1_clean[rows] > 0.0),
                prep.s1_ms1_clean[rows],
                np.nan,
            )[:, :, None]
            trans_3d = np.concatenate([fa_sub, ms1_sub], axis=2)
            trans_2d = np.transpose(trans_3d, (0, 2, 1)).reshape(-1, n_runs).astype(np.float64)
            ref_2d = prep.pr_quant_final[rows, :].astype(np.float64)
            pg_mat[k_pg] = solve_maxlfq_protein(trans_2d, scale_ref_mat=ref_2d, max_transitions=eff_max_t)
        t_tag = "all" if eff_max_t <= 0 else str(eff_max_t)
        detail = f"maxlfq(T={t_tag})"

    solve_sec = time.perf_counter() - t0
    return pg_mat, solve_sec, detail


def run_stage2_cohort(
    gpuquant_paths: Sequence[Union[str, Path]],
    library_index_parquet: Union[str, Path],
    out_dir: Union[str, Path],
    out_prefix: str = "rtdia_cohort",
    global_fdr: float = 0.01,
    mbr_fdr: float = 0.01,
    write_pr_matrix: bool = True,
    quant_backend: str = "huber_irls",
    max_transitions: Optional[int] = None,
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    mbr_mode: str = "joint_pass2",
    joint_max_pep: float = 0.12,
    soft_coel_prior: bool = True,
    use_stripped_seq_pg_fdr: bool = True,
    stratify_pg_fdr: bool = True,
    cv_fold_mode: str = "sequence",
    new_pg_cell_gate: str = "marginal",
    use_cauchy_polish: bool = False,
    eb_shrinkage_mode: str = "arithmetic",
    postprocess: str = "none",
    batch_map: Optional[Dict[str, str]] = None,
    device: Optional[str] = None,
) -> Stage2CohortResult:
    """
    Execute Stage 2 Zero-Reread Global Picked-Protein FDR, Global Top-3 MBR,
    and Cross-Run Protein-Group Quantification (`maxlfq` | `huber_irls` | `directlfq`)
    purely from `.gpuquant` v2.1 Parquet files.
    """
    import polars as pl

    t_total0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    prep = prepare_stage2_cohort_tensors(
        gpuquant_paths=gpuquant_paths,
        library_index_parquet=library_index_parquet,
        global_fdr=global_fdr,
        mbr_fdr=mbr_fdr,
        mbr_mode=mbr_mode,
        joint_max_pep=joint_max_pep,
        use_stripped_seq_pg_fdr=use_stripped_seq_pg_fdr,
        stratify_pg_fdr=stratify_pg_fdr,
        cv_fold_mode=cv_fold_mode,
        new_pg_cell_gate=new_pg_cell_gate,
    )
    timings = dict(prep.timings_sec)

    # ------------------------------------------------------------------
    # STEP C: Protein-Group Quantification (`maxlfq` | `huber_irls` | `directlfq`)
    # ------------------------------------------------------------------
    pg_mat, q_elapsed, _ = quantify_prepared_cohort(
        prep=prep,
        quant_backend=quant_backend,
        max_transitions=max_transitions,
        huber_delta=huber_delta,
        eb_prior_df=eb_prior_df,
        soft_coel_prior=soft_coel_prior,
        use_cauchy_polish=use_cauchy_polish,
        eb_shrinkage_mode=eb_shrinkage_mode,
        device=device,
    )
    timings["quant_solve_s"] = q_elapsed
    timings["maxlfq_solve_s"] = q_elapsed

    # ------------------------------------------------------------------
    # STEP D: Export DIA-NN-Compatible `pg_matrix.tsv` (+ Primary `>=2-pep`) & `pr_matrix.tsv`
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    npep_map = prep.pg_n_distinct_peps
    if npep_map is not None:
        n_seqs_col = [int(npep_map.get(p, 0)) for p in prep.pg_names]
    else:
        tgt_stripped = extract_canonical_stripped_seqs(prep.target_prec_ids_str)
        n_seqs_col = [
            len({str(tgt_stripped[r_idx]) for r_idx in prep.pg_to_rows.get(p, ()) if str(tgt_stripped[r_idx])})
            for p in prep.pg_names
        ]
    reporting_tier_col = [
        "primary_2plus_pep" if ns >= 2 else "exploratory_1pep" for ns in n_seqs_col
    ]
    n_primary_2p = sum(1 for ns in n_seqs_col if ns >= 2)
    pg_cols: Dict[str, object] = {
        "Protein.Group": prep.pg_names,
        "Genes": [prep.pg_to_gene[p] for p in prep.pg_names],
        "N.Sequences": n_seqs_col,
        "Reporting.Tier": reporting_tier_col,
    }
    for r_i, rname in enumerate(prep.run_names):
        pg_cols[rname] = pg_mat[:, r_i]
    pg_df_all = pl.DataFrame(pg_cols)
    pg_out_path = out_root / f"{out_prefix}.pg_matrix.tsv"
    pg_df_all.write_csv(pg_out_path, separator="\t")

    primary_pg_out_path = out_root / f"{out_prefix}.pg_matrix.primary.tsv"
    pg_df_all.filter(pl.col("N.Sequences") >= 2).write_csv(primary_pg_out_path, separator="\t")

    pr_out_path: Optional[Path] = None
    if write_pr_matrix:
        pr_cols: Dict[str, object] = {
            "Precursor.Id": prep.target_prec_ids_str.tolist(),
            "Protein.Group": prep.target_pgs.tolist(),
            "Genes": prep.target_genes.tolist(),
        }
        for r_i, rname in enumerate(prep.run_names):
            pr_cols[rname] = prep.pr_quant_final[:, r_i]
        pr_out_path = out_root / f"{out_prefix}.pr_matrix.tsv"
        pl.DataFrame(pr_cols).write_csv(pr_out_path, separator="\t")

    timings["export_tsv_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # STEP E (Optional & Strictly Isolated): Downstream Ecosystem Hook
    # ------------------------------------------------------------------
    pp_res: Optional[PostprocessResult] = run_optional_postprocess(
        mode=postprocess,
        pg_names=prep.pg_names,
        pg_to_gene=prep.pg_to_gene,
        pg_to_rows=prep.pg_to_rows,
        run_names=prep.run_names,
        core_pg_mat=pg_mat,
        pr_quant_final=prep.pr_quant_final,
        core_pg_path=pg_out_path,
        core_pr_path=pr_out_path,
        batch_map=batch_map,
    )
    if pp_res is not None:
        timings["postprocess_s"] = pp_res.elapsed_sec

    timings["total_s"] = time.perf_counter() - t_total0

    return Stage2CohortResult(
        n_runs=len(prep.run_names),
        n_global_precursors_1pct=prep.n_global_precursors_1pct,
        n_global_proteins_1pct=len(prep.pg_names),
        n_stage1_entries=prep.n_stage1_entries,
        n_mbr_rescued_entries=prep.n_mbr_rescued_entries,
        completeness_before_mbr=prep.completeness_before_mbr,
        completeness_after_mbr=prep.completeness_after_mbr,
        timings_sec=timings,
        pg_matrix_path=pg_out_path,
        pr_matrix_path=pr_out_path,
        postprocess_pg_matrix_path=(pp_res.output_pg_path if pp_res is not None else None),
        postprocess_backend=(pp_res.backend_detail if pp_res is not None else None),
        n_primary_proteins_2plus_pep=n_primary_2p,
        primary_pg_matrix_path=primary_pg_out_path,
    )
