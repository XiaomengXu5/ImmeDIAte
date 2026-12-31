# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Batched GPU O(T * R) Bilinear Protein-Group Quantification Backends (`v1.2`):
  1. `huber_irls`: Studentized Empirical-Bayes Huber-IRLS Bilinear Transition
     Factorization (`SEB-Huber-BTF`) solved via root-pinned Schur-complement
     Preconditioned Conjugate Gradient (PCG) in Flat-CSR `[M, R]` representation:
       - Sort-free 2-pass Winsorized L1 scale estimator (zero `torch.nanmedian` radix sorts
         on GPU: < 0.5 s for 8,500 PGs x 63 runs, ~3 s for 8,500 PGs x 1,000 runs on RTX 3060).
       - Physical Poisson-Background Variance Floor (`sigma_phys^2 = sigma_base^2 * 2^(gamma * Delta_y)`)
         preventing faint background-stabilized fragments from compressing true fold changes.
       - Optional low-weight library-compensated precursor bridge transition (`use_precursor_bridge=True`)
         eliminating disconnected-component jumps caused by fragment-level `r >= 0.75` switching.
  2. `directlfq`: Optional Apache-2.0 Mann Lab `DirectLFQ` (`MannLabs/directlfq`) backend.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

HUBER_DELTA_DEFAULT = 1.345
HUBER_BETA_1345 = 0.7101645
# Unbiasedness constant 1 / E_{Z~N(0,1)}[min(|Z|, 2.0)] = 1 / 0.78090 = 1.28057
WINSOR_L1_C2_SCALE = 1.28057
WINSOR_L1_C15_SCALE = 1.35269
SQRT_HALF_PI = 1.25331414


def _huber_gaussian_consistency(delta: float) -> float:
    """Compute E[min(|Z|, delta)^2] for Z ~ N(0, 1) so winsorized variance is asymptotically unbiased."""
    if abs(delta - HUBER_DELTA_DEFAULT) < 1e-6:
        return HUBER_BETA_1345
    import math

    d = float(delta)
    phi = math.exp(-0.5 * d * d) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + math.erf(d / math.sqrt(2.0)))
    beta = (2.0 * Phi - 1.0) - 2.0 * d * phi + 2.0 * (d * d) * (1.0 - Phi)
    return max(beta, 1e-3)


def _top3_column_sums(mat: np.ndarray) -> np.ndarray:
    """Compute column-wise sum of top-3 positive finite entries of `mat` (`[P, R] -> [R]`)."""
    clean = np.where(np.isfinite(mat) & (mat > 0.0), mat, 0.0)
    p_cnt = clean.shape[0]
    if p_cnt == 0:
        return np.zeros((clean.shape[1],), dtype=np.float64)
    if p_cnt <= 3:
        return clean.sum(axis=0, dtype=np.float64)
    part = np.partition(clean, p_cnt - 3, axis=0)[p_cnt - 3 :, :]
    return part.sum(axis=0, dtype=np.float64)


def _fast_rank_select_rows(
    log_pos: np.ndarray,
    v_pos: np.ndarray,
    max_transitions: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast O(T * R) transition ranking without per-protein `np.nanmedian` overhead."""
    if max_transitions <= 0 or log_pos.shape[0] <= max_transitions:
        return log_pos, v_pos
    obs_cnt = v_pos.sum(axis=1)
    mean_log = np.maximum(log_pos.sum(axis=1, dtype=np.float64) / np.maximum(obs_cnt, 1), 0.0)
    rank_sc = obs_cnt.astype(np.float64) * (1.0 + 0.1 * mean_log)
    top_p = np.argpartition(rank_sc, -max_transitions)[-max_transitions:]
    top_p = top_p[np.argsort(rank_sc[top_p])[::-1]]
    return log_pos[top_p], v_pos[top_p]


def _winsor_l1_row_scale_torch(
    abs_val: "torch.Tensor",
    m_rel: "torch.Tensor",
    n_t: "torch.Tensor",
) -> "torch.Tensor":
    """
    Sort-free O(M * R) 2-pass Winsorized L1 row scale estimator on GPU (`[M, R] -> [M]`).
    Replaces `torch.nanmedian(..., dim=1)` (eliminating 100% of O(R log R) GPU radix sorts!)
    while achieving 2.4x higher Gaussian efficiency than MAD and robust outlier rejection.
    """
    s1 = SQRT_HALF_PI * (torch.where(m_rel, abs_val.clamp(max=1.2), 0.0).sum(dim=1) / n_t)
    cap2 = (2.0 * s1.clamp(min=0.03, max=0.85)).unsqueeze(1)
    s2 = WINSOR_L1_C2_SCALE * (torch.where(m_rel, torch.minimum(abs_val, cap2), 0.0).sum(dim=1) / n_t)
    cap3 = (1.5 * s2.clamp(min=0.03, max=0.85)).unsqueeze(1)
    return WINSOR_L1_C15_SCALE * (torch.where(m_rel, torch.minimum(abs_val, cap3), 0.0).sum(dim=1) / n_t)


def _winsor_l1_row_scale_numpy(
    abs_val: np.ndarray,
    m_rel: np.ndarray,
    n_t: np.ndarray,
) -> np.ndarray:
    """Sort-free O(M * R) NumPy mirror of `_winsor_l1_row_scale_torch`."""
    s1 = SQRT_HALF_PI * (np.where(m_rel, np.minimum(abs_val, 1.2), 0.0).sum(axis=1) / n_t)
    cap2 = (2.0 * np.clip(s1, 0.03, 0.85))[:, None]
    s2 = WINSOR_L1_C2_SCALE * (np.where(m_rel, np.minimum(abs_val, cap2), 0.0).sum(axis=1) / n_t)
    cap3 = (1.5 * np.clip(s2, 0.03, 0.85))[:, None]
    s3 = WINSOR_L1_C15_SCALE * (np.where(m_rel, np.minimum(abs_val, cap3), 0.0).sum(axis=1) / n_t)
    return s3.astype(np.float32)


# ==============================================================================
# 1. FLAT-CSR PYTORCH GPU / CPU SOLVER (`[M, R]` + `t_pg[M]`, ZERO SORTING)
# ==============================================================================


def _schur_pcg_csr_torch(
    log_y: "torch.Tensor",
    W: "torch.Tensor",
    t_pg: "torch.Tensor",
    bsz: int,
    free_mask: "torch.Tensor",
    p_init: "torch.Tensor",
    n_cg_steps: int,
    rel_tol: float = 1e-6,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Exact O(M * R) Segmented Schur-Complement Jacobi-PCG on Flat-CSR transitions `[M, R]`.

    Stops per protein group once the scale-invariant relative preconditioned residual satisfies
    `sqrt((r^T D^-1 r) / (b^T D^-1 b)) <= rel_tol`, running up to `max(n_cg_steps, min(4*R+16, 256))`
    iterations so both dense cohorts (typically 4-8 steps) and ill-conditioned / long-chain sparse
    graphs converge reliably.
    """
    n_runs = log_y.shape[1]
    dev = log_y.device

    w_row = W.sum(dim=1, dtype=torch.float64)
    w_row_inv = torch.where(w_row > 1e-24, 1.0 / w_row.clamp(min=1e-24), 0.0)
    w_row_inv32 = w_row_inv.to(torch.float32)

    # Use native hardware FP32 index_add_ on pre-centered data (64x faster than FP64 atomics on consumer Ampere GPUs!)
    w_col32 = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float32)
    w_col32.index_add_(0, t_pg, W)
    w_col = w_col32.to(torch.float64)
    precond = torch.where(free_mask & (w_col > 1e-24), 1.0 / w_col.clamp(min=1e-24), 0.0)

    y_bar = ((W * log_y).sum(dim=1, dtype=torch.float64) * w_row_inv).to(torch.float32)
    rhs32 = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float32)
    rhs32.index_add_(0, t_pg, W * (log_y - y_bar.unsqueeze(1)))
    rhs = torch.where(free_mask, rhs32.to(torch.float64), 0.0)
    rhs_norm_z = (rhs * precond * rhs).sum(dim=1)
    tol_sq = (rhs_norm_z * (float(rel_tol) * float(rel_tol))).clamp(min=1e-24)

    def apply_laplacian(vec64: "torch.Tensor") -> "torch.Tensor":
        vec32 = vec64.to(torch.float32)
        q_t = ((W * vec32[t_pg]).sum(dim=1, dtype=torch.float64) * w_row_inv).to(torch.float32)
        acc32 = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float32)
        acc32.index_add_(0, t_pg, W * q_t.unsqueeze(1))
        return torch.where(free_mask, w_col * vec64 - acc32.to(torch.float64), 0.0)

    p = torch.where(free_mask, p_init.to(torch.float64), 0.0)
    r_cg = rhs - apply_laplacian(p)
    z_cg = r_cg * precond
    d_cg = z_cg.clone()
    rz_old = (r_cg * z_cg).sum(dim=1)

    max_cg = max(int(n_cg_steps), min(4 * n_runs + 16, 256))
    for cg_it in range(max_cg):
        active = rz_old > tol_sq
        if (cg_it == 0 or (cg_it % 4 == 0)) and not bool(active.any()):
            break
        Ad = apply_laplacian(d_cg)
        d_Ad = (d_cg * Ad).sum(dim=1)
        valid_step = active & (d_Ad > 1e-30)
        alpha_cg = torch.where(valid_step, rz_old / d_Ad.clamp(min=1e-30), 0.0)
        p = p + alpha_cg.unsqueeze(1) * d_cg
        r_cg = r_cg - alpha_cg.unsqueeze(1) * Ad
        z_cg = r_cg * precond
        rz_new = (r_cg * z_cg).sum(dim=1)
        beta_cg = torch.where(valid_step, rz_new / rz_old.clamp(min=1e-30), 0.0)
        d_cg = z_cg + beta_cg.unsqueeze(1) * d_cg
        rz_old = rz_new

    p32 = torch.where(free_mask, p, 0.0).to(torch.float32)
    alpha32 = y_bar - ((W * p32[t_pg]).sum(dim=1) * w_row_inv32)
    alpha32 = torch.where(w_row.to(torch.float32) > 1e-24, alpha32, 0.0)
    return p32, alpha32


def _solve_huber_irls_csr_torch(
    log_y: "torch.Tensor",
    m_rel: "torch.Tensor",
    t_pg: "torch.Tensor",
    run_active: "torch.Tensor",
    ref_anchor: "torch.Tensor",
    fallback_anchor: "torch.Tensor",
    t_class: Optional["torch.Tensor"] = None,
    is_bridge: Optional["torch.Tensor"] = None,
    obs_prior_w: Optional["torch.Tensor"] = None,
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    poisson_floor_exp: float = 0.40,
    max_weight_ratio: float = 196.0,
    n_outer: int = 3,
    n_inner: int = 5,
    n_cg_init: int = 10,
    n_cg_step: int = 6,
    use_huber_loss: bool = True,
    use_cauchy_polish: bool = False,
    use_eb_weights: bool = True,
    eb_shrinkage_mode: str = "arithmetic",
) -> "torch.Tensor":
    """
    Core Flat-CSR Batched GPU Studentized Empirical-Bayes Huber-IRLS solver (`v1.2`).
    - `t_class`: optional ion class ID (`0 = MS2`, `1 = MS1`, `2 = bridge`) for within-class
      Poisson octave depth `Delta_y = y_max_class - y_mean_t`.
    - `is_bridge`: optional boolean mask marking low-weight compensated precursor bridge rows.
    """
    bsz, n_runs = run_active.shape
    dev = run_active.device
    anchor_r = torch.where(ref_anchor > 0.0, ref_anchor, fallback_anchor)
    m_cnt = log_y.shape[0]
    if m_cnt == 0:
        return torch.where(run_active, anchor_r, float("nan"))

    beta_cons = _huber_gaussian_consistency(huber_delta)
    n_t = m_rel.sum(dim=1).to(torch.float32)  # [M], all >= 2

    r_rel_cnt = torch.zeros((bsz, n_runs), device=dev, dtype=torch.int32)
    r_rel_cnt.index_add_(0, t_pg, m_rel.to(torch.int32))
    r_has_rel = r_rel_cnt > 0

    non_bridge = (~is_bridge) if is_bridge is not None else torch.ones((m_cnt,), device=dev, dtype=torch.bool)
    t_per_pg = torch.zeros((bsz,), device=dev, dtype=torch.float32)
    t_per_pg.index_add_(0, t_pg, non_bridge.to(torch.float32))
    # Fallback if a protein only had bridge rows
    t_per_pg_any = torch.zeros((bsz,), device=dev, dtype=torch.float32)
    t_per_pg_any.index_add_(0, t_pg, torch.ones((m_cnt,), device=dev, dtype=torch.float32))
    use_non_bridge_prior = (t_per_pg > 0.0)[t_pg] & non_bridge
    eff_t_per_pg = torch.where(t_per_pg > 0.0, t_per_pg, t_per_pg_any)
    pg_has_rel = t_per_pg_any > 0.0

    # 1. Exact O(M * R) Connected Components via Segmented Bipartite Min-Label Propagation
    # Runs up to `n_runs` hops (guarantees exact single-root pinning for arbitrary graph diameters),
    # checking convergence periodically (every 4 hops) to avoid per-step GPU->CPU sync stalls.
    inf_id = n_runs + 1
    run_idx = torch.arange(n_runs, device=dev, dtype=torch.int32).unsqueeze(0).expand(bsz, n_runs)
    comp_id = torch.where(run_active, run_idx, torch.full_like(run_idx, inf_id))
    t_pg_2d = t_pg.unsqueeze(1).expand(m_cnt, n_runs)
    for step_cc in range(n_runs):
        t_min = torch.where(m_rel, comp_id[t_pg], inf_id).amin(dim=1, keepdim=True)
        cand_r = torch.where(m_rel, t_min.expand(m_cnt, n_runs), inf_id)
        nxt = comp_id.scatter_reduce(0, t_pg_2d, cand_r, reduce="amin", include_self=True)
        if step_cc >= 3 and ((step_cc + 1) % 4 == 0 or step_cc == n_runs - 1) and torch.equal(nxt, comp_id):
            comp_id = nxt
            break
        comp_id = nxt

    is_root = run_active & (comp_id == run_idx)
    free_mask = r_has_rel & (~is_root)

    # Row mean log2 intensity c_row [M] (used BOTH for float32 pre-centering AND Poisson octave floor!)
    c_row = (torch.where(m_rel, log_y, 0.0).sum(dim=1, dtype=torch.float64) / n_t.to(torch.float64)).to(
        torch.float32
    )
    # Physical Poisson-background SD floor per transition: sigma_phys = 0.035 * 2^(0.5 * exp * Delta_y)
    if poisson_floor_exp > 0.0:
        cls_id = t_class if t_class is not None else torch.zeros((m_cnt,), device=dev, dtype=torch.int64)
        grp_key = t_pg * 3 + cls_id.clamp(0, 2)
        neg_inf_c = torch.full((bsz * 3,), -1e20, device=dev, dtype=torch.float32)
        cls_ymax = neg_inf_c.scatter_reduce(0, grp_key, c_row, reduce="amax", include_self=True)
        # Only penalize faint fragments > 2.0 octaves (>4x weaker) below protein's within-class base peak
        delta_oct = (cls_ymax[grp_key] - c_row - 2.0).clamp(min=0.0, max=10.0)
        tau_floor = (0.030 * torch.exp2(0.5 * float(poisson_floor_exp) * delta_oct)).clamp(0.030, 0.55)
    else:
        tau_floor = torch.full((m_cnt,), 0.03, device=dev, dtype=torch.float32)

    if is_bridge is not None:
        tau_floor = torch.where(is_bridge, torch.clamp(tau_floor, min=0.35), tau_floor)

    log_y = torch.where(m_rel, log_y - c_row.unsqueeze(1), 0.0)
    pw_cell = (
        torch.where(m_rel, obs_prior_w.clamp(min=0.05, max=1.0), 0.0)
        if obs_prior_w is not None
        else m_rel.to(torch.float32)
    )
    n_eff_t = pw_cell.sum(dim=1) if obs_prior_w is not None else n_t

    # 2. Unweighted L2 Schur-PCG Initialization + 4-Step Sort-Free Pre-Huber Chimera Cleanup
    w_base0 = torch.where(non_bridge, 1.0, 0.08).unsqueeze(1)
    W0 = torch.where(m_rel, w_base0 * pw_cell, 0.0)
    p_zero = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float32)
    p, alpha = _schur_pcg_csr_torch(
        log_y, W0, t_pg, bsz, free_mask, p_zero, n_cg_steps=(n_cg_init if use_huber_loss else max(n_cg_init, 24))
    )

    if use_huber_loss:
        for _ in range(4):
            err0 = torch.where(m_rel, log_y - alpha.unsqueeze(1) - p[t_pg], 0.0)
            row_s0 = _winsor_l1_row_scale_torch(err0.abs(), m_rel, n_t).clamp(0.04, 0.65)
            log_sc_sum = torch.zeros((bsz,), device=dev, dtype=torch.float32)
            prior_mask_f = torch.where(use_non_bridge_prior, 1.0, 0.0)
            if not bool(use_non_bridge_prior.any()):
                prior_mask_f = torch.ones((m_cnt,), device=dev, dtype=torch.float32)
            log_sc_sum.index_add_(0, t_pg, torch.log(row_s0) * prior_mask_f)
            g_sc = torch.exp(log_sc_sum / eff_t_per_pg.clamp(min=1.0)).clamp(0.04, 0.60)
            u0 = torch.clamp((huber_delta * g_sc[t_pg]).unsqueeze(1) / err0.abs().clamp(min=1e-6), max=1.0)
            W0 = torch.where(m_rel, w_base0 * pw_cell * u0, 0.0)
            p, alpha = _schur_pcg_csr_torch(log_y, W0, t_pg, bsz, free_mask, p, n_cg_steps=n_cg_step)

    # 3. Initial Smyth (2004) Log-Variance Empirical-Bayes Scale + Physical Poisson Floor
    w_col0 = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float32)
    w_col0.index_add_(0, t_pg, W0)
    gamma = torch.where(m_rel, W0 / w_col0[t_pg].clamp(min=1e-12), 0.0)
    one_minus_g = torch.where(m_rel, (1.0 - gamma).clamp(min=0.0), 0.0)
    lev_scale = torch.sqrt(one_minus_g.clamp(min=0.20))

    err = torch.where(m_rel, log_y - alpha.unsqueeze(1) - p[t_pg], 0.0)
    mad_t = _winsor_l1_row_scale_torch(err.abs() / lev_scale, m_rel, n_t).clamp(0.03, 0.85)
    emp_var_init = mad_t * mad_t

    prior_w = torch.where((t_per_pg > 0.0)[t_pg], non_bridge.to(torch.float32), 1.0)
    log_var_sum = torch.zeros((bsz,), device=dev, dtype=torch.float32)
    log_var_sum.index_add_(0, t_pg, torch.log(emp_var_init) * prior_w)
    log_sigma0_sq = (log_var_sum / eff_t_per_pg.clamp(min=1.0)).clamp(
        float(np.log(0.03 * 0.03)), float(np.log(0.50 * 0.50))
    )

    eb_mode = eb_shrinkage_mode.strip().lower()
    if eb_mode not in ("geometric", "arithmetic"):
        raise ValueError(f"Unsupported eb_shrinkage_mode={eb_shrinkage_mode!r}; choose 'geometric' or 'arithmetic'")

    nu_t = (((n_eff_t - 1.0).clamp(min=0.0) / n_eff_t.clamp(min=1.0)) * (one_minus_g * pw_cell).sum(dim=1)).clamp(min=0.0)
    if use_eb_weights:
        if eb_mode == "arithmetic":
            s0_sq = torch.exp(log_sigma0_sq[t_pg])
            tau_sq = (eb_prior_df * s0_sq + nu_t * emp_var_init) / (eb_prior_df + nu_t).clamp(min=1e-6)
            tau_t = torch.maximum(torch.sqrt(tau_sq.clamp(min=1e-12)), tau_floor).clamp(0.03, 0.85)
        else:
            log_tau_sq = (eb_prior_df * log_sigma0_sq[t_pg] + nu_t * torch.log(emp_var_init)) / (eb_prior_df + nu_t)
            tau_t = torch.maximum(torch.exp(0.5 * log_tau_sq), tau_floor).clamp(0.03, 0.85)
        w_t = 1.0 / (tau_t * tau_t)

        max_half_span = float(np.sqrt(max_weight_ratio))
        w_pg_center = torch.exp(-log_sigma0_sq)[t_pg]
        w_t = torch.clamp(w_t, min=w_pg_center / max_half_span, max=w_pg_center * max_half_span)
        if is_bridge is not None:
            w_t = torch.where(is_bridge, torch.clamp(w_t, max=8.0), w_t)
    else:
        tau_t = torch.maximum(torch.exp(0.5 * log_sigma0_sq[t_pg]), tau_floor).clamp(0.03, 0.85)
        w_t = torch.where(non_bridge, 1.0, 0.08).to(torch.float32)

    # 4. Joint Alternating Empirical-Bayes Precision Update x Studentized Huber-IRLS
    for outer in range(n_outer if (use_huber_loss or use_eb_weights) else 0):
        denom_scale = (tau_t.unsqueeze(1) * lev_scale).clamp(min=1e-6)
        W = torch.where(m_rel, w_t.unsqueeze(1) * pw_cell, 0.0)
        is_final_polish = use_huber_loss and use_cauchy_polish and (outer == (n_outer - 1))
        for _ in range(n_inner if use_huber_loss else 1):
            if use_huber_loss:
                err = log_y - alpha.unsqueeze(1) - p[t_pg]
                z_abs = err.abs() / denom_scale
                u = torch.clamp(huber_delta / z_abs.clamp(min=1e-6), max=1.0)
                if is_final_polish:
                    q = z_abs / 3.5
                    u = u / (1.0 + q * q)
                W = torch.where(m_rel, w_t.unsqueeze(1) * pw_cell * u, 0.0)
            p, alpha = _schur_pcg_csr_torch(log_y, W, t_pg, bsz, free_mask, p, n_cg_steps=n_cg_step)

        if outer < n_outer - 1:
            err = torch.where(m_rel, log_y - alpha.unsqueeze(1) - p[t_pg], 0.0)
            w_col_tot = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float32)
            w_col_tot.index_add_(0, t_pg, W)
            gamma = torch.where(m_rel, W / w_col_tot[t_pg].clamp(min=1e-12), 0.0)
            one_minus_g = torch.where(m_rel, (1.0 - gamma).clamp(min=0.0), 0.0)
            lev_scale = torch.sqrt(one_minus_g.clamp(min=0.20))

            z_abs = err.abs() / (tau_t.unsqueeze(1) * lev_scale).clamp(min=1e-6)
            z_win_sq = torch.clamp(z_abs, max=huber_delta).square()
            emp_ss = (tau_t * tau_t) * (1.0 / beta_cons) * (one_minus_g * pw_cell * z_win_sq).sum(dim=1)
            nu_t = (((n_eff_t - 1.0).clamp(min=0.0) / n_eff_t.clamp(min=1.0)) * (one_minus_g * pw_cell).sum(dim=1)).clamp(min=0.0)

            raw_var_t = torch.where(
                nu_t > 0.5,
                emp_ss / nu_t.clamp(min=0.5),
                torch.exp(log_sigma0_sq[t_pg]),
            ).clamp(0.03 * 0.03, 0.85 * 0.85)

            log_var_sum.zero_()
            log_var_sum.index_add_(0, t_pg, torch.log(raw_var_t) * prior_w)
            log_sigma0_sq = torch.where(
                pg_has_rel,
                (log_var_sum / eff_t_per_pg.clamp(min=1.0)).clamp(
                    float(np.log(0.03 * 0.03)), float(np.log(0.50 * 0.50))
                ),
                log_sigma0_sq,
            )

            if use_eb_weights:
                if eb_mode == "arithmetic":
                    s0_sq = torch.exp(log_sigma0_sq[t_pg])
                    tau_sq = (eb_prior_df * s0_sq + nu_t * raw_var_t) / (eb_prior_df + nu_t).clamp(min=1e-6)
                    tau_t = torch.maximum(torch.sqrt(tau_sq.clamp(min=1e-12)), tau_floor).clamp(0.03, 0.85)
                else:
                    log_tau_sq = (eb_prior_df * log_sigma0_sq[t_pg] + nu_t * torch.log(raw_var_t)) / (
                        eb_prior_df + nu_t
                    )
                    tau_t = torch.maximum(torch.exp(0.5 * log_tau_sq), tau_floor).clamp(0.03, 0.85)
                w_t = 1.0 / (tau_t * tau_t)
                w_pg_center = torch.exp(-log_sigma0_sq)[t_pg]
                w_t = torch.clamp(w_t, min=w_pg_center / max_half_span, max=w_pg_center * max_half_span)
                if is_bridge is not None:
                    w_t = torch.where(is_bridge, torch.clamp(w_t, max=8.0), w_t)
            else:
                tau_t = torch.maximum(torch.exp(0.5 * log_sigma0_sq[t_pg]), tau_floor).clamp(0.03, 0.85)
                w_t = torch.where(non_bridge, 1.0, 0.08).to(torch.float32)

    # 5. Vectorized O(B * R) Connected-Component Scale Anchoring (float64)
    cid = comp_id.clamp(max=n_runs - 1).to(torch.int64)
    comp_cnt = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float64)
    comp_cnt.scatter_add_(1, cid, run_active.to(torch.float64))
    my_cnt = comp_cnt.gather(1, cid)

    multi = run_active & r_has_rel & (my_cnt >= 2.0)
    p64 = p.to(torch.float64)
    neg_inf = torch.full((bsz, n_runs), -1e30, device=dev, dtype=torch.float64)
    comp_max = neg_inf.scatter_reduce(
        1, cid, torch.where(multi, p64, neg_inf), reduce="amax", include_self=True
    )
    p_shifted = torch.where(multi, p64 - comp_max.gather(1, cid), 0.0)
    prof = torch.where(multi, torch.exp2(p_shifted), 0.0)

    comp_prof_sum = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float64)
    comp_prof_sum.scatter_add_(1, cid, prof)
    comp_ref_sum = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float64)
    comp_ref_sum.scatter_add_(1, cid, torch.where(multi, anchor_r, 0.0))

    scale = comp_ref_sum.gather(1, cid) / comp_prof_sum.gather(1, cid).clamp(min=1e-12)
    return torch.where(~run_active, float("nan"), torch.where(multi, prof * scale, anchor_r))


# ==============================================================================
# 2. VECTORIZED NUMPY MIRROR FOR TORCH-FREE ENVIRONMENTS (+ PARITY TESTING)
# ==============================================================================


def _schur_pcg_csr_numpy(
    log_y: np.ndarray,
    W: np.ndarray,
    t_pg: np.ndarray,
    bsz: int,
    free_mask: np.ndarray,
    p_init: np.ndarray,
    n_cg_steps: int,
    rel_tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """NumPy mirror of `_schur_pcg_csr_torch` (`O(M * R)`) with relative-residual convergence."""
    n_runs = log_y.shape[1]
    w_row = W.sum(axis=1, dtype=np.float64)
    w_row_inv = np.where(w_row > 1e-24, 1.0 / np.maximum(w_row, 1e-24), 0.0)

    w_col = np.zeros((bsz, n_runs), dtype=np.float64)
    np.add.at(w_col, t_pg, W.astype(np.float64))
    precond = np.where(free_mask & (w_col > 1e-24), 1.0 / np.maximum(w_col, 1e-24), 0.0)

    y_bar = ((W * log_y).sum(axis=1, dtype=np.float64) * w_row_inv).astype(np.float32)
    rhs = np.zeros((bsz, n_runs), dtype=np.float64)
    np.add.at(rhs, t_pg, (W * (log_y - y_bar[:, None])).astype(np.float64))
    rhs = np.where(free_mask, rhs, 0.0)
    rhs_norm_z = (rhs * precond * rhs).sum(axis=1)
    tol_sq = np.maximum(rhs_norm_z * (float(rel_tol) * float(rel_tol)), 1e-24)

    def apply_laplacian(vec64: np.ndarray) -> np.ndarray:
        vec32 = vec64.astype(np.float32)
        q_t = ((W * vec32[t_pg]).sum(axis=1, dtype=np.float64) * w_row_inv).astype(np.float32)
        acc = np.zeros((bsz, n_runs), dtype=np.float64)
        np.add.at(acc, t_pg, (W * q_t[:, None]).astype(np.float64))
        return np.where(free_mask, w_col * vec64 - acc, 0.0)

    p = np.where(free_mask, p_init.astype(np.float64), 0.0)
    r_cg = rhs - apply_laplacian(p)
    z_cg = r_cg * precond
    d_cg = z_cg.copy()
    rz_old = (r_cg * z_cg).sum(axis=1)

    max_cg = max(int(n_cg_steps), min(4 * n_runs + 16, 256))
    for _ in range(max_cg):
        active = rz_old > tol_sq
        if not np.any(active):
            break
        Ad = apply_laplacian(d_cg)
        d_Ad = (d_cg * Ad).sum(axis=1)
        valid_step = active & (d_Ad > 1e-30)
        alpha_cg = np.where(valid_step, rz_old / np.maximum(d_Ad, 1e-30), 0.0)
        p = p + alpha_cg[:, None] * d_cg
        r_cg = r_cg - alpha_cg[:, None] * Ad
        z_cg = r_cg * precond
        rz_new = (r_cg * z_cg).sum(axis=1)
        beta_cg = np.where(valid_step, rz_new / np.maximum(rz_old, 1e-30), 0.0)
        d_cg = z_cg + beta_cg[:, None] * d_cg
        rz_old = rz_new

    p32 = np.where(free_mask, p, 0.0).astype(np.float32)
    alpha32 = y_bar - ((W * p32[t_pg]).sum(axis=1) * w_row_inv.astype(np.float32))
    alpha32 = np.where(w_row > 1e-24, alpha32, 0.0).astype(np.float32)
    return p32, alpha32


def _solve_huber_irls_csr_numpy(
    log_y: np.ndarray,
    m_rel: np.ndarray,
    t_pg: np.ndarray,
    run_active: np.ndarray,
    ref_anchor: np.ndarray,
    fallback_anchor: np.ndarray,
    t_class: Optional[np.ndarray] = None,
    is_bridge: Optional[np.ndarray] = None,
    obs_prior_w: Optional[np.ndarray] = None,
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    poisson_floor_exp: float = 0.40,
    max_weight_ratio: float = 196.0,
    n_outer: int = 3,
    n_inner: int = 5,
    n_cg_init: int = 10,
    n_cg_step: int = 6,
    use_huber_loss: bool = True,
    use_cauchy_polish: bool = False,
    use_eb_weights: bool = True,
    eb_shrinkage_mode: str = "arithmetic",
) -> np.ndarray:
    """Sort-free NumPy mirror of `_solve_huber_irls_csr_torch` (`v1.2`)."""
    bsz, n_runs = run_active.shape
    anchor_r = np.where(ref_anchor > 0.0, ref_anchor, fallback_anchor)
    m_cnt = log_y.shape[0]
    if m_cnt == 0:
        return np.where(run_active, anchor_r, np.nan)

    beta_cons = _huber_gaussian_consistency(huber_delta)
    n_t = m_rel.sum(axis=1).astype(np.float32)

    r_rel_cnt = np.zeros((bsz, n_runs), dtype=np.int32)
    np.add.at(r_rel_cnt, t_pg, m_rel.astype(np.int32))
    r_has_rel = r_rel_cnt > 0

    non_bridge = (~is_bridge) if is_bridge is not None else np.ones((m_cnt,), dtype=bool)
    t_per_pg = np.bincount(t_pg, weights=non_bridge.astype(np.float64), minlength=bsz).astype(np.float32)
    t_per_pg_any = np.bincount(t_pg, minlength=bsz).astype(np.float32)
    eff_t_per_pg = np.where(t_per_pg > 0.0, t_per_pg, t_per_pg_any)
    prior_w = np.where((t_per_pg > 0.0)[t_pg], non_bridge.astype(np.float32), 1.0).astype(np.float32)
    pg_has_rel = t_per_pg_any > 0.0

    inf_id = n_runs + 1
    run_idx = np.broadcast_to(np.arange(n_runs, dtype=np.int32)[None, :], (bsz, n_runs))
    comp_id = np.where(run_active, run_idx, inf_id).copy()
    for _ in range(n_runs):
        t_min = np.where(m_rel, comp_id[t_pg], inf_id).min(axis=1, keepdims=True)
        cand_r = np.where(m_rel, t_min, inf_id)
        nxt = comp_id.copy()
        np.minimum.at(nxt, t_pg, cand_r)
        if np.array_equal(nxt, comp_id):
            break
        comp_id = nxt

    is_root = run_active & (comp_id == run_idx)
    free_mask = r_has_rel & (~is_root)

    c_row = (np.where(m_rel, log_y, 0.0).sum(axis=1, dtype=np.float64) / n_t.astype(np.float64)).astype(
        np.float32
    )
    if poisson_floor_exp > 0.0:
        cls_id = np.clip(t_class, 0, 2) if t_class is not None else np.zeros((m_cnt,), dtype=np.int64)
        grp_key = t_pg * 3 + cls_id
        cls_ymax = np.full((bsz * 3,), -1e20, dtype=np.float32)
        np.maximum.at(cls_ymax, grp_key, c_row)
        delta_oct = np.clip(cls_ymax[grp_key] - c_row - 2.0, 0.0, 10.0)
        tau_floor = np.clip(0.030 * np.exp2(0.5 * float(poisson_floor_exp) * delta_oct), 0.030, 0.55).astype(
            np.float32
        )
    else:
        tau_floor = np.full((m_cnt,), 0.03, dtype=np.float32)

    if is_bridge is not None:
        tau_floor = np.where(is_bridge, np.maximum(tau_floor, 0.35), tau_floor).astype(np.float32)

    log_y = np.where(m_rel, log_y - c_row[:, None], 0.0).astype(np.float32)
    pw_cell = (
        np.where(m_rel, np.clip(obs_prior_w, 0.05, 1.0), 0.0).astype(np.float32)
        if obs_prior_w is not None
        else m_rel.astype(np.float32)
    )
    n_eff_t = pw_cell.sum(axis=1) if obs_prior_w is not None else n_t

    w_base0 = np.where(non_bridge, 1.0, 0.08)[:, None].astype(np.float32)
    W0 = np.where(m_rel, w_base0 * pw_cell, 0.0).astype(np.float32)
    p_zero = np.zeros((bsz, n_runs), dtype=np.float32)
    p, alpha = _schur_pcg_csr_numpy(
        log_y, W0, t_pg, bsz, free_mask, p_zero, n_cg_steps=(n_cg_init if use_huber_loss else max(n_cg_init, 24))
    )

    if use_huber_loss:
        for _ in range(4):
            err0 = np.where(m_rel, log_y - alpha[:, None] - p[t_pg], 0.0)
            row_s0 = np.clip(_winsor_l1_row_scale_numpy(np.abs(err0), m_rel, n_t), 0.04, 0.65)
            log_sc_sum = np.bincount(t_pg, weights=np.log(row_s0) * prior_w, minlength=bsz)
            g_sc = np.clip(np.exp(log_sc_sum / np.maximum(eff_t_per_pg, 1.0)), 0.04, 0.60).astype(np.float32)
            u0 = np.minimum((huber_delta * g_sc[t_pg])[:, None] / np.maximum(np.abs(err0), 1e-6), 1.0)
            W0 = np.where(m_rel, w_base0 * pw_cell * u0, 0.0).astype(np.float32)
            p, alpha = _schur_pcg_csr_numpy(log_y, W0, t_pg, bsz, free_mask, p, n_cg_steps=n_cg_step)

    w_col0 = np.zeros((bsz, n_runs), dtype=np.float32)
    np.add.at(w_col0, t_pg, W0)
    gamma = np.where(m_rel, W0 / np.maximum(w_col0[t_pg], 1e-12), 0.0)
    one_minus_g = np.where(m_rel, np.maximum(1.0 - gamma, 0.0), 0.0)
    lev_scale = np.sqrt(np.maximum(one_minus_g, 0.20))

    err = np.where(m_rel, log_y - alpha[:, None] - p[t_pg], 0.0)
    mad_t = np.clip(_winsor_l1_row_scale_numpy(np.abs(err) / lev_scale, m_rel, n_t), 0.03, 0.85)
    emp_var_init = mad_t * mad_t

    log_var_sum = np.bincount(t_pg, weights=np.log(emp_var_init) * prior_w, minlength=bsz)
    log_sigma0_sq = np.clip(
        log_var_sum / np.maximum(eff_t_per_pg, 1.0), np.log(0.03 * 0.03), np.log(0.50 * 0.50)
    ).astype(np.float32)

    eb_mode = eb_shrinkage_mode.strip().lower()
    if eb_mode not in ("geometric", "arithmetic"):
        raise ValueError(f"Unsupported eb_shrinkage_mode={eb_shrinkage_mode!r}; choose 'geometric' or 'arithmetic'")

    nu_t = np.maximum((np.maximum(n_eff_t - 1.0, 0.0) / np.maximum(n_eff_t, 1.0)) * (one_minus_g * pw_cell).sum(axis=1), 0.0)
    if use_eb_weights:
        if eb_mode == "arithmetic":
            s0_sq = np.exp(log_sigma0_sq[t_pg])
            tau_sq = (eb_prior_df * s0_sq + nu_t * emp_var_init) / np.maximum(eb_prior_df + nu_t, 1e-6)
            tau_t = np.clip(np.maximum(np.sqrt(np.maximum(tau_sq, 1e-12)), tau_floor), 0.03, 0.85).astype(np.float32)
        else:
            log_tau_sq = (eb_prior_df * log_sigma0_sq[t_pg] + nu_t * np.log(emp_var_init)) / (eb_prior_df + nu_t)
            tau_t = np.clip(np.maximum(np.exp(0.5 * log_tau_sq), tau_floor), 0.03, 0.85).astype(np.float32)
        w_t = 1.0 / (tau_t * tau_t)

        max_half_span = float(np.sqrt(max_weight_ratio))
        w_pg_center = np.exp(-log_sigma0_sq)[t_pg]
        w_t = np.clip(w_t, w_pg_center / max_half_span, w_pg_center * max_half_span).astype(np.float32)
        if is_bridge is not None:
            w_t = np.where(is_bridge, np.minimum(w_t, 8.0), w_t).astype(np.float32)
    else:
        tau_t = np.clip(np.maximum(np.exp(0.5 * log_sigma0_sq[t_pg]), tau_floor), 0.03, 0.85).astype(np.float32)
        w_t = np.where(non_bridge, 1.0, 0.08).astype(np.float32)

    for outer in range(n_outer if (use_huber_loss or use_eb_weights) else 0):
        denom_scale = np.maximum(tau_t[:, None] * lev_scale, 1e-6)
        W = np.where(m_rel, w_t[:, None] * pw_cell, 0.0).astype(np.float32)
        is_final_polish = use_huber_loss and use_cauchy_polish and (outer == (n_outer - 1))
        for _ in range(n_inner if use_huber_loss else 1):
            if use_huber_loss:
                err = log_y - alpha[:, None] - p[t_pg]
                z_abs = np.abs(err) / denom_scale
                u = np.minimum(huber_delta / np.maximum(z_abs, 1e-6), 1.0)
                if is_final_polish:
                    q = z_abs / 3.5
                    u = u / (1.0 + q * q)
                W = np.where(m_rel, w_t[:, None] * pw_cell * u, 0.0).astype(np.float32)
            p, alpha = _schur_pcg_csr_numpy(log_y, W, t_pg, bsz, free_mask, p, n_cg_steps=n_cg_step)

        if outer < n_outer - 1:
            err = np.where(m_rel, log_y - alpha[:, None] - p[t_pg], 0.0)
            w_col_tot = np.zeros((bsz, n_runs), dtype=np.float32)
            np.add.at(w_col_tot, t_pg, W)
            gamma = np.where(m_rel, W / np.maximum(w_col_tot[t_pg], 1e-12), 0.0)
            one_minus_g = np.where(m_rel, np.maximum(1.0 - gamma, 0.0), 0.0)
            lev_scale = np.sqrt(np.maximum(one_minus_g, 0.20))

            z_abs = np.abs(err) / np.maximum(tau_t[:, None] * lev_scale, 1e-6)
            z_win_sq = np.square(np.minimum(z_abs, huber_delta))
            emp_ss = (tau_t * tau_t) * (1.0 / beta_cons) * (one_minus_g * pw_cell * z_win_sq).sum(axis=1)
            nu_t = np.maximum((np.maximum(n_eff_t - 1.0, 0.0) / np.maximum(n_eff_t, 1.0)) * (one_minus_g * pw_cell).sum(axis=1), 0.0)

            raw_var_t = np.clip(
                np.where(nu_t > 0.5, emp_ss / np.maximum(nu_t, 0.5), np.exp(log_sigma0_sq[t_pg])),
                0.03 * 0.03,
                0.85 * 0.85,
            )
            lv_sum = np.bincount(t_pg, weights=np.log(raw_var_t) * prior_w, minlength=bsz)
            log_sigma0_sq = np.where(
                pg_has_rel,
                np.clip(lv_sum / np.maximum(eff_t_per_pg, 1.0), np.log(0.03 * 0.03), np.log(0.50 * 0.50)),
                log_sigma0_sq,
            ).astype(np.float32)

            if use_eb_weights:
                if eb_mode == "arithmetic":
                    s0_sq = np.exp(log_sigma0_sq[t_pg])
                    tau_sq = (eb_prior_df * s0_sq + nu_t * raw_var_t) / np.maximum(eb_prior_df + nu_t, 1e-6)
                    tau_t = np.clip(np.maximum(np.sqrt(np.maximum(tau_sq, 1e-12)), tau_floor), 0.03, 0.85).astype(np.float32)
                else:
                    log_tau_sq = (eb_prior_df * log_sigma0_sq[t_pg] + nu_t * np.log(raw_var_t)) / (
                        eb_prior_df + nu_t
                    )
                    tau_t = np.clip(np.maximum(np.exp(0.5 * log_tau_sq), tau_floor), 0.03, 0.85).astype(np.float32)
                w_t = 1.0 / (tau_t * tau_t)
                w_pg_center = np.exp(-log_sigma0_sq)[t_pg]
                w_t = np.clip(w_t, w_pg_center / max_half_span, w_pg_center * max_half_span).astype(np.float32)
                if is_bridge is not None:
                    w_t = np.where(is_bridge, np.minimum(w_t, 8.0), w_t).astype(np.float32)
            else:
                tau_t = np.clip(np.maximum(np.exp(0.5 * log_sigma0_sq[t_pg]), tau_floor), 0.03, 0.85).astype(np.float32)
                w_t = np.where(non_bridge, 1.0, 0.08).astype(np.float32)

    out = np.full((bsz, n_runs), np.nan, dtype=np.float64)
    p64 = p.astype(np.float64)
    for b in range(bsz):
        act = np.flatnonzero(run_active[b])
        if len(act) == 0:
            continue
        cids_b = comp_id[b, act]
        for c in np.unique(cids_b):
            loc = act[cids_b == c]
            if len(loc) == 1 or not np.all(r_has_rel[b, loc]):
                out[b, loc] = anchor_r[b, loc]
            else:
                prof = np.exp2(p64[b, loc] - np.max(p64[b, loc]))
                sc = float(anchor_r[b, loc].sum()) / max(1e-12, float(prof.sum()))
                out[b, loc] = prof * sc
    return out


# Convenience 3D->CSR wrappers kept for unit-test compatibility
def _solve_huber_irls_bucket_numpy(
    log_y: np.ndarray,
    mask: np.ndarray,
    ref_anchor: np.ndarray,
    fallback_anchor: np.ndarray,
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    poisson_floor_exp: float = 0.0,
) -> np.ndarray:
    run_active = mask.any(axis=1)
    obs = mask.sum(axis=2) >= 2
    b_idx, t_idx = np.nonzero(obs)
    return _solve_huber_irls_csr_numpy(
        log_y[b_idx, t_idx, :],
        mask[b_idx, t_idx, :],
        b_idx.astype(np.int64),
        run_active,
        ref_anchor,
        fallback_anchor,
        huber_delta=huber_delta,
        eb_prior_df=eb_prior_df,
        poisson_floor_exp=poisson_floor_exp,
    )


def _solve_huber_irls_bucket_torch(
    log_y: "torch.Tensor",
    mask: "torch.Tensor",
    ref_anchor: "torch.Tensor",
    fallback_anchor: "torch.Tensor",
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    poisson_floor_exp: float = 0.0,
) -> "torch.Tensor":
    run_active = mask.any(dim=1)
    obs = mask.sum(dim=2) >= 2
    b_idx, t_idx = torch.nonzero(obs, as_tuple=True)
    return _solve_huber_irls_csr_torch(
        log_y[b_idx, t_idx, :],
        mask[b_idx, t_idx, :],
        b_idx.to(torch.int64),
        run_active,
        ref_anchor,
        fallback_anchor,
        huber_delta=huber_delta,
        eb_prior_df=eb_prior_df,
        poisson_floor_exp=poisson_floor_exp,
    )


def solve_huber_irls_protein(
    linear_mat: np.ndarray,
    scale_ref_mat: Optional[np.ndarray] = None,
    max_transitions: int = 0,
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    poisson_floor_exp: float = 0.0,
    device: str = "cpu",
) -> np.ndarray:
    """Single-protein wrapper for `SEB-Huber-BTF`."""
    n_runs = linear_mat.shape[1]
    valid = np.isfinite(linear_mat) & (linear_mat > 0.0)
    row_has = valid.any(axis=1)
    if not np.any(row_has):
        return np.full((n_runs,), np.nan, dtype=np.float64)

    lin_v = linear_mat[row_has]
    val_v = valid[row_has]
    log_v = np.zeros(lin_v.shape, dtype=np.float32)
    log_v[val_v] = np.log2(lin_v[val_v]).astype(np.float32)
    log_v, val_v = _fast_rank_select_rows(log_v, val_v, max_transitions=max_transitions)

    fb_anc = _top3_column_sums(linear_mat)
    ref_anc = _top3_column_sums(scale_ref_mat) if scale_ref_mat is not None else fb_anc

    if HAS_TORCH:
        dev = torch.device(device)
        with torch.no_grad():
            out_t = _solve_huber_irls_bucket_torch(
                torch.from_numpy(log_v[None, :, :]).to(dev, dtype=torch.float32),
                torch.from_numpy(val_v[None, :, :]).to(dev),
                torch.from_numpy(ref_anc[None, :]).to(dev, dtype=torch.float64),
                torch.from_numpy(fb_anc[None, :]).to(dev, dtype=torch.float64),
                huber_delta=huber_delta,
                eb_prior_df=eb_prior_df,
                poisson_floor_exp=poisson_floor_exp,
            )
        return out_t[0].cpu().numpy()

    return _solve_huber_irls_bucket_numpy(
        log_v[None, :, :],
        val_v[None, :, :],
        ref_anc[None, :],
        fb_anc[None, :],
        huber_delta=huber_delta,
        eb_prior_df=eb_prior_df,
        poisson_floor_exp=poisson_floor_exp,
    )[0]


def solve_huber_irls_cohort(
    pg_to_rows: Dict[str, List[int]],
    pg_names: Sequence[str],
    ms2_trans_use: np.ndarray,
    s1_frag_areas: np.ndarray,
    s1_present: np.ndarray,
    s1_ms1_clean: np.ndarray,
    pr_quant_final: np.ndarray,
    max_transitions: int = 0,
    huber_delta: float = HUBER_DELTA_DEFAULT,
    eb_prior_df: float = 3.0,
    poisson_floor_exp: float = 0.0,
    use_precursor_bridge: bool = True,
    use_ms1: bool = True,
    soft_coel_prior: bool = False,
    use_mbr_conf_weight: bool = False,
    use_huber_loss: bool = True,
    use_cauchy_polish: bool = False,
    use_eb_weights: bool = True,
    eb_shrinkage_mode: str = "arithmetic",
    s1_frag_corr: Optional[np.ndarray] = None,
    s1_obs_pep: Optional[np.ndarray] = None,
    device: Optional[str] = None,
    target_chunk_cells: int = 24_000_000,
) -> np.ndarray:
    """
    Sort-Free Streaming Flat-CSR Batched GPU O(T * R) `SEB-Huber-BTF` (`v1.2`).
    """
    n_pg = len(pg_names)
    n_runs = s1_present.shape[1]
    out_pg = np.full((n_pg, n_runs), np.nan, dtype=np.float64)
    if n_pg == 0:
        return out_pg

    dev: Any = None
    use_gpu_pack = False
    if HAS_TORCH:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
        use_gpu_pack = True

    avg_trans_per_pg = 45
    pg_chunk = max(64, min(n_pg, target_chunk_cells // max(1, avg_trans_per_pg * n_runs)))
    n_slots = 8 if use_precursor_bridge else 7

    for pg_st in range(0, n_pg, pg_chunk):
        pg_en = min(n_pg, pg_st + pg_chunk)
        bsz = pg_en - pg_st

        chunk_rows: List[int] = []
        chunk_prec_pg: List[int] = []
        pg_off = np.zeros((bsz + 1,), dtype=np.int32)
        for b_loc, k_pg in enumerate(range(pg_st, pg_en)):
            rows = pg_to_rows[pg_names[k_pg]]
            chunk_rows.extend(rows)
            chunk_prec_pg.extend([b_loc] * len(rows))
            pg_off[b_loc + 1] = len(chunk_rows)

        if not chunk_rows:
            continue

        rows_arr = np.asarray(chunk_rows, dtype=np.int32)
        prec_pg_arr = np.asarray(chunk_prec_pg, dtype=np.int64)

        pr_sub_all = pr_quant_final[rows_arr]
        pr_clean = np.where(np.isfinite(pr_sub_all) & (pr_sub_all > 0.0), pr_sub_all, 0.0)
        pr_clean64 = pr_clean.astype(np.float64)
        ref_anc = np.zeros((bsz, n_runs), dtype=np.float64)
        for b_loc in range(bsz):
            p0, p1 = int(pg_off[b_loc]), int(pg_off[b_loc + 1])
            cnt = p1 - p0
            if cnt <= 0:
                continue
            if cnt <= 3:
                ref_anc[b_loc] = pr_clean64[p0:p1].sum(axis=0)
            else:
                sl = pr_clean64[p0:p1]
                ref_anc[b_loc] = np.partition(sl, cnt - 3, axis=0)[cnt - 3 :].sum(axis=0)

        if use_gpu_pack and max_transitions <= 0:
            with torch.no_grad():
                fa_t = torch.from_numpy(s1_frag_areas[rows_arr]).to(dev)
                use_t = torch.from_numpy(ms2_trans_use[rows_arr]).to(dev)
                ms1_t = torch.from_numpy(s1_ms1_clean[rows_arr]).to(dev)
                pres_t = torch.from_numpy(s1_present[rows_arr]).to(dev)
                prec_pg_t = torch.from_numpy(prec_pg_arr).to(dev)
                n_p = prec_pg_t.shape[0]

                if soft_coel_prior and s1_frag_corr is not None:
                    fa_clean = torch.where(pres_t.unsqueeze(2) & (fa_t > 0.0), fa_t, 0.0)
                    fc_t = torch.from_numpy(s1_frag_corr[rows_arr].astype(np.float32)).to(dev)
                    pw_ms2 = ((fc_t - 0.10) / 0.65).clamp(0.15, 1.0)
                else:
                    fa_clean = torch.where(use_t & (fa_t > 0.0), fa_t, 0.0)
                    pw_ms2 = torch.ones_like(fa_clean)

                if use_ms1:
                    ms1_clean = torch.where(pres_t & (ms1_t > 0.0), ms1_t, 0.0).unsqueeze(2)
                else:
                    ms1_clean = torch.zeros((n_p, n_runs, 1), device=dev, dtype=torch.float32)
                pw_ms1 = torch.ones((n_p, n_runs, 1), device=dev, dtype=torch.float32)

                if use_precursor_bridge:
                    pr_t = torch.from_numpy(pr_clean.astype(np.float32)).to(dev).unsqueeze(2)
                    cat_3d = torch.cat([fa_clean, ms1_clean, pr_t], dim=2)  # [Np, R, 8]
                    pw_3d = torch.cat([pw_ms2, pw_ms1, torch.ones_like(pr_t)], dim=2)
                    slot_cls = torch.tensor([0, 0, 0, 0, 0, 0, 1, 2], device=dev, dtype=torch.int64)
                    slot_br = torch.tensor(
                        [False, False, False, False, False, False, False, True], device=dev, dtype=torch.bool
                    )
                else:
                    cat_3d = torch.cat([fa_clean, ms1_clean], dim=2)  # [Np, R, 7]
                    pw_3d = torch.cat([pw_ms2, pw_ms1], dim=2)
                    slot_cls = torch.tensor([0, 0, 0, 0, 0, 0, 1], device=dev, dtype=torch.int64)
                    slot_br = torch.zeros((7,), device=dev, dtype=torch.bool)

                if use_mbr_conf_weight and s1_obs_pep is not None:
                    pep_t = torch.from_numpy(s1_obs_pep[rows_arr].astype(np.float32)).to(dev)
                    w_mbr = torch.where(pep_t > 0.0, (0.50 * (1.0 - 3.0 * pep_t)).clamp(0.15, 0.50), 1.0)
                    pw_3d = pw_3d * w_mbr.unsqueeze(2)

                trans_2d = cat_3d.permute(0, 2, 1).reshape(-1, n_runs)
                pw_2d = pw_3d.permute(0, 2, 1).reshape(-1, n_runs)
                t_pg_all = prec_pg_t.unsqueeze(1).expand(n_p, n_slots).reshape(-1)
                t_cls_all = slot_cls.unsqueeze(0).expand(n_p, n_slots).reshape(-1)
                t_br_all = slot_br.unsqueeze(0).expand(n_p, n_slots).reshape(-1)

                valid_2d = trans_2d > 0.0
                run_act_cnt = torch.zeros((bsz, n_runs), device=dev, dtype=torch.int32)
                run_act_cnt.index_add_(0, t_pg_all, valid_2d.to(torch.int32))
                run_active_t = run_act_cnt > 0

                fb_anc_t = torch.zeros((bsz, n_runs), device=dev, dtype=torch.float64)
                fb_anc_t.index_add_(
                    0, t_pg_all, torch.where(~t_br_all.unsqueeze(1), trans_2d, 0.0).to(torch.float64)
                )

                keep_rel = valid_2d.sum(dim=1) >= 2
                m_rel_t = valid_2d[keep_rel]
                trans_rel = trans_2d[keep_rel]
                log_y_t = torch.where(m_rel_t, torch.log2(trans_rel.clamp(min=1e-12)), 0.0)
                use_pw_arg = pw_2d[keep_rel] if ((soft_coel_prior and s1_frag_corr is not None) or (use_mbr_conf_weight and s1_obs_pep is not None)) else None

                res_t = _solve_huber_irls_csr_torch(
                    log_y=log_y_t,
                    m_rel=m_rel_t,
                    t_pg=t_pg_all[keep_rel],
                    run_active=run_active_t,
                    ref_anchor=torch.from_numpy(ref_anc).to(dev),
                    fallback_anchor=fb_anc_t,
                    t_class=t_cls_all[keep_rel],
                    is_bridge=t_br_all[keep_rel],
                    obs_prior_w=use_pw_arg,
                    huber_delta=huber_delta,
                    eb_prior_df=eb_prior_df,
                    poisson_floor_exp=poisson_floor_exp,
                    use_huber_loss=use_huber_loss,
                    use_cauchy_polish=use_cauchy_polish,
                    use_eb_weights=use_eb_weights,
                    eb_shrinkage_mode=eb_shrinkage_mode,
                )
                out_pg[pg_st:pg_en] = res_t.cpu().numpy()
        else:
            if soft_coel_prior and s1_frag_corr is not None:
                fa_c = np.where(s1_present[rows_arr, :, None] & (s1_frag_areas[rows_arr] > 0.0), s1_frag_areas[rows_arr], 0.0)
                pw_ms2_np = np.clip((s1_frag_corr[rows_arr].astype(np.float32) - 0.10) / 0.65, 0.15, 1.0)
            else:
                fa_c = np.where(ms2_trans_use[rows_arr], s1_frag_areas[rows_arr], 0.0)
                pw_ms2_np = np.ones_like(fa_c, dtype=np.float32)
            if use_ms1:
                ms1_c = np.where(
                    s1_present[rows_arr] & (s1_ms1_clean[rows_arr] > 0.0),
                    s1_ms1_clean[rows_arr],
                    0.0,
                )[:, :, None]
            else:
                ms1_c = np.zeros((len(rows_arr), n_runs, 1), dtype=np.float32)
            pw_ms1_np = np.ones((len(rows_arr), n_runs, 1), dtype=np.float32)
            if use_precursor_bridge and max_transitions <= 0:
                cat_np = np.concatenate([fa_c, ms1_c, pr_clean.astype(np.float32)[:, :, None]], axis=2)
                pw_np_3d = np.concatenate([pw_ms2_np, pw_ms1_np, np.ones_like(ms1_c)], axis=2)
                slot_cls_np = np.array([0, 0, 0, 0, 0, 0, 1, 2], dtype=np.int64)
                slot_br_np = np.array([False, False, False, False, False, False, False, True], dtype=bool)
                ns_loc = 8
            else:
                cat_np = np.concatenate([fa_c, ms1_c], axis=2)
                pw_np_3d = np.concatenate([pw_ms2_np, pw_ms1_np], axis=2)
                slot_cls_np = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.int64)
                slot_br_np = np.zeros((7,), dtype=bool)
                ns_loc = 7

            if use_mbr_conf_weight and s1_obs_pep is not None:
                pep_np = s1_obs_pep[rows_arr].astype(np.float32)
                w_mbr_np = np.where(pep_np > 0.0, np.clip(0.50 * (1.0 - 3.0 * pep_np), 0.15, 0.50), 1.0)
                pw_np_3d = pw_np_3d * w_mbr_np[:, :, None]

            trans_2d_np = np.transpose(cat_np, (0, 2, 1)).reshape(-1, n_runs)
            pw_2d_np = np.transpose(pw_np_3d, (0, 2, 1)).reshape(-1, n_runs)
            n_p = len(rows_arr)
            cls_all_np = np.broadcast_to(slot_cls_np[None, :], (n_p, ns_loc)).reshape(-1)
            br_all_np = np.broadcast_to(slot_br_np[None, :], (n_p, ns_loc)).reshape(-1)

            log_chunks: List[np.ndarray] = []
            mask_chunks: List[np.ndarray] = []
            pw_chunks: List[np.ndarray] = []
            tpg_chunks: List[np.ndarray] = []
            cls_chunks: List[np.ndarray] = []
            br_chunks: List[np.ndarray] = []
            run_act_np = np.zeros((bsz, n_runs), dtype=bool)
            fb_anc_np = np.zeros((bsz, n_runs), dtype=np.float64)

            for b_loc in range(bsz):
                t0, t1 = int(pg_off[b_loc]) * ns_loc, int(pg_off[b_loc + 1]) * ns_loc
                if t1 <= t0:
                    continue
                tsl = trans_2d_np[t0:t1]
                psl = pw_2d_np[t0:t1]
                csl = cls_all_np[t0:t1]
                bsl = br_all_np[t0:t1]
                vsl = tsl > 0.0
                r_has = vsl.any(axis=1)
                if not np.any(r_has):
                    continue
                run_act_np[b_loc] = vsl.any(axis=0)
                t_pos = tsl[r_has]
                p_pos = psl[r_has]
                v_pos = vsl[r_has]
                c_pos = csl[r_has]
                b_pos = bsl[r_has]
                non_b_pos = t_pos[~b_pos]
                if non_b_pos.shape[0] > 0:
                    fb_anc_np[b_loc] = non_b_pos.sum(axis=0, dtype=np.float64)
                l_pos = np.zeros(t_pos.shape, dtype=np.float32)
                l_pos[v_pos] = np.log2(t_pos[v_pos])
                if max_transitions > 0 and l_pos.shape[0] > max_transitions:
                    obs_cnt = v_pos.sum(axis=1)
                    mean_log = np.maximum(l_pos.sum(axis=1, dtype=np.float64) / np.maximum(obs_cnt, 1), 0.0)
                    rank_sc = obs_cnt.astype(np.float64) * (1.0 + 0.1 * mean_log)
                    top_p = np.argpartition(rank_sc, -max_transitions)[-max_transitions:]
                    top_p = top_p[np.argsort(rank_sc[top_p])[::-1]]
                    l_pos, p_pos, v_pos, c_pos, b_pos = l_pos[top_p], p_pos[top_p], v_pos[top_p], c_pos[top_p], b_pos[top_p]

                rel_ok = v_pos.sum(axis=1) >= 2
                if np.any(rel_ok):
                    log_chunks.append(l_pos[rel_ok])
                    pw_chunks.append(p_pos[rel_ok])
                    mask_chunks.append(v_pos[rel_ok])
                    cls_chunks.append(c_pos[rel_ok])
                    br_chunks.append(b_pos[rel_ok])
                    tpg_chunks.append(np.full((int(rel_ok.sum()),), b_loc, dtype=np.int64))

            if log_chunks:
                ly_cat = np.concatenate(log_chunks, axis=0)
                pw_cat = np.concatenate(pw_chunks, axis=0)
                mr_cat = np.concatenate(mask_chunks, axis=0)
                tp_cat = np.concatenate(tpg_chunks, axis=0)
                cl_cat = np.concatenate(cls_chunks, axis=0)
                br_cat = np.concatenate(br_chunks, axis=0)
            else:
                ly_cat = np.zeros((0, n_runs), dtype=np.float32)
                pw_cat = np.zeros((0, n_runs), dtype=np.float32)
                mr_cat = np.zeros((0, n_runs), dtype=bool)
                tp_cat = np.zeros((0,), dtype=np.int64)
                cl_cat = np.zeros((0,), dtype=np.int64)
                br_cat = np.zeros((0,), dtype=bool)

            use_pw_np = pw_cat if ((soft_coel_prior and s1_frag_corr is not None) or (use_mbr_conf_weight and s1_obs_pep is not None)) else None
            if HAS_TORCH:
                with torch.no_grad():
                    res_t = _solve_huber_irls_csr_torch(
                        log_y=torch.from_numpy(ly_cat).to(dev),
                        m_rel=torch.from_numpy(mr_cat).to(dev),
                        t_pg=torch.from_numpy(tp_cat).to(dev),
                        run_active=torch.from_numpy(run_act_np).to(dev),
                        ref_anchor=torch.from_numpy(ref_anc).to(dev),
                        fallback_anchor=torch.from_numpy(fb_anc_np).to(dev),
                        t_class=torch.from_numpy(cl_cat).to(dev),
                        is_bridge=torch.from_numpy(br_cat).to(dev),
                        obs_prior_w=(torch.from_numpy(use_pw_np).to(dev) if use_pw_np is not None else None),
                        huber_delta=huber_delta,
                        eb_prior_df=eb_prior_df,
                        poisson_floor_exp=poisson_floor_exp,
                        use_huber_loss=use_huber_loss,
                        use_cauchy_polish=use_cauchy_polish,
                        use_eb_weights=use_eb_weights,
                        eb_shrinkage_mode=eb_shrinkage_mode,
                    )
                out_pg[pg_st:pg_en] = res_t.cpu().numpy()
            else:
                out_pg[pg_st:pg_en] = _solve_huber_irls_csr_numpy(
                    log_y=ly_cat,
                    m_rel=mr_cat,
                    t_pg=tp_cat,
                    run_active=run_act_np,
                    ref_anchor=ref_anc,
                    fallback_anchor=fb_anc_np,
                    t_class=cl_cat,
                    is_bridge=br_cat,
                    obs_prior_w=use_pw_np,
                    huber_delta=huber_delta,
                    eb_prior_df=eb_prior_df,
                    poisson_floor_exp=poisson_floor_exp,
                    use_huber_loss=use_huber_loss,
                    use_cauchy_polish=use_cauchy_polish,
                    use_eb_weights=use_eb_weights,
                    eb_shrinkage_mode=eb_shrinkage_mode,
                )

    return out_pg


# ==============================================================================
# 3. MANN LAB APACHE-2.0 DIRECTLFQ BACKEND (+ BUILT-IN REFERENCE FALLBACK)
# ==============================================================================


def _solve_directlfq_trace_shift_protein(
    linear_mat: np.ndarray,
    scale_ref_mat: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Clean-room built-in reference implementation of DirectLFQ linear-time trace shifting."""
    n_runs = linear_mat.shape[1]
    out = np.full((n_runs,), np.nan, dtype=np.float64)
    valid = np.isfinite(linear_mat) & (linear_mat > 0.0)
    run_has = valid.any(axis=0)
    if not np.any(run_has):
        return out

    fb_anc = _top3_column_sums(linear_mat)
    ref_anc = _top3_column_sums(scale_ref_mat) if scale_ref_mat is not None else fb_anc
    anc = np.where(ref_anc > 0.0, ref_anc, fb_anc)

    row_has = valid.any(axis=1)
    sub_v = valid[row_has]
    sub_lin = linear_mat[row_has]
    if sub_lin.shape[0] == 1:
        active = np.flatnonzero(run_has)
        prof = sub_lin[0, active].astype(np.float64)
        scale = float(anc[active].sum()) / max(1e-12, float(prof.sum()))
        out[active] = prof * scale
        return out

    log_m = np.where(sub_v, np.log2(np.where(sub_v, sub_lin, 1.0)), np.nan)
    obs_cnt = sub_v.sum(axis=1)
    order = np.argsort(obs_cnt)[::-1]
    log_ord = log_m[order]

    consensus = log_ord[0].copy()
    aligned = np.full_like(log_ord, np.nan)
    aligned[0] = consensus

    for i in range(1, log_ord.shape[0]):
        tr = log_ord[i]
        both = np.isfinite(tr) & np.isfinite(consensus)
        if np.any(both):
            shift = float(np.median(consensus[both] - tr[both]))
            aligned[i] = tr + shift
        else:
            aligned[i] = tr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            consensus = np.nanmedian(aligned[: i + 1], axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p_log = np.nanmedian(aligned, axis=0)

    active = np.flatnonzero(np.isfinite(p_log) & run_has)
    if len(active) == 0:
        return out
    p_shift = p_log[active] - float(np.max(p_log[active]))
    prof = np.exp2(p_shift)
    scale = float(anc[active].sum()) / max(1e-12, float(prof.sum()))
    out[active] = prof * scale
    return out


def solve_directlfq_cohort(
    pg_to_rows: Dict[str, List[int]],
    pg_names: Sequence[str],
    run_names: Sequence[str],
    ms2_trans_use: np.ndarray,
    s1_frag_areas: np.ndarray,
    s1_present: np.ndarray,
    s1_ms1_clean: np.ndarray,
    pr_quant_final: np.ndarray,
    deactivate_normalization: bool = True,
    num_cores: Optional[int] = None,
    allow_fallback: bool = True,
) -> Tuple[np.ndarray, str]:
    """Quantify all `N_pg` protein groups x `R` runs using Mann Lab's Apache-2.0 `DirectLFQ`."""
    n_pg = len(pg_names)
    n_runs = len(run_names)
    out_pg = np.full((n_pg, n_runs), np.nan, dtype=np.float64)
    if n_pg == 0:
        return out_pg, "directlfq_empty"

    if num_cores is None:
        num_cores = max(1, min(16, 1024 // max(n_runs, 1) * 8))

    try:
        import pandas as pd
        import directlfq.protein_intensity_estimation as lfq_pie

        has_official = True
    except ImportError:
        has_official = False

    if has_official:
        import pandas as pd
        import directlfq.protein_intensity_estimation as lfq_pie

        flat_rows: List[int] = []
        ion_pgs: List[str] = []
        ion_ids: List[str] = []
        for pg in pg_names:
            rows = pg_to_rows[pg]
            for r_idx in rows:
                flat_rows.append(r_idx)
                for j in range(7):
                    ion_pgs.append(pg)
                    ion_ids.append(f"p{r_idx}_t{j}")

        rows_arr = np.asarray(flat_rows, dtype=np.int32)
        fa_all = np.where(ms2_trans_use[rows_arr], s1_frag_areas[rows_arr], 0.0)
        ms1_all = np.where(
            s1_present[rows_arr] & (s1_ms1_clean[rows_arr] > 0.0),
            s1_ms1_clean[rows_arr],
            0.0,
        )[:, :, None]
        trans_all = np.transpose(np.concatenate([fa_all, ms1_all], axis=2), (0, 2, 1)).reshape(-1, n_runs)
        keep_ion = (trans_all > 0.0).any(axis=1)
        trans_keep = trans_all[keep_ion]

        keep_idx = np.flatnonzero(keep_ion)
        df_dict: Dict[str, object] = {
            "protein": [ion_pgs[i] for i in keep_idx],
            "ion": [ion_ids[i] for i in keep_idx],
        }
        for r_i, rname in enumerate(run_names):
            df_dict[rname] = trans_keep[:, r_i].astype(np.float64)
        ion_df = pd.DataFrame(df_dict)

        prot_df = None
        try:
            import directlfq.normalization as lfq_norm
            import directlfq.utils as lfq_utils

            work_df = lfq_utils.index_and_log_transform_input_df(ion_df)
            if not deactivate_normalization:
                work_df = lfq_norm.NormalizationManagerSamplesOnSelectedProteins(
                    work_df, num_samples_quadratic=50
                ).complete_dataframe
            sig = inspect.signature(lfq_pie.estimate_protein_intensities)
            kwargs: Dict[str, object] = {"min_nonan": 1}
            if "num_samples_quadratic" in sig.parameters:
                kwargs["num_samples_quadratic"] = 50
            if "num_cores" in sig.parameters:
                kwargs["num_cores"] = num_cores
            res_pie = lfq_pie.estimate_protein_intensities(work_df, **kwargs)
            prot_df = res_pie[0] if isinstance(res_pie, tuple) else res_pie
        except Exception:
            import directlfq.lfq_manager as lfq_mgr

            with tempfile.TemporaryDirectory() as td:
                aq_path = Path(td) / "rtdia_ions.aq_reformat.tsv"
                ion_df.to_csv(aq_path, sep="\t", index=False)
                sig_m = inspect.signature(lfq_mgr.run_lfq)
                mkw: Dict[str, object] = {}
                if "deactivate_normalization" in sig_m.parameters:
                    mkw["deactivate_normalization"] = deactivate_normalization
                if "num_cores" in sig_m.parameters and num_cores is not None:
                    mkw["num_cores"] = num_cores
                lfq_mgr.run_lfq(str(aq_path), **mkw)
                out_p = Path(f"{aq_path}.protein_intensities.tsv")
                prot_df = pd.read_csv(out_p, sep="\t")

        if prot_df is not None:
            if "protein" in prot_df.columns:
                prot_df = prot_df.set_index("protein")
            pg_to_idx = {pg: i for i, pg in enumerate(pg_names)}
            avail_runs = [r for r in run_names if r in prot_df.columns]
            run_col_idxs = [run_names.index(r) for r in avail_runs]
            vals = prot_df[avail_runs].to_numpy(dtype=np.float64)
            vals = np.where(np.isfinite(vals) & (vals > 0.0), vals, np.nan)
            for pg_key, row_v in zip(prot_df.index.astype(str), vals):
                k_i = pg_to_idx.get(pg_key)
                if k_i is not None:
                    out_pg[k_i, run_col_idxs] = row_v
            return out_pg, f"directlfq_official(cores={num_cores})"

    if not allow_fallback:
        raise ImportError("Official MannLabs `directlfq` package is not installed.")

    for k_pg, pg in enumerate(pg_names):
        rows = pg_to_rows[pg]
        fa_sub = np.where(ms2_trans_use[rows], s1_frag_areas[rows], np.nan)
        ms1_sub = np.where(s1_present[rows] & (s1_ms1_clean[rows] > 0.0), s1_ms1_clean[rows], np.nan)[
            :, :, None
        ]
        trans_2d = np.transpose(np.concatenate([fa_sub, ms1_sub], axis=2), (0, 2, 1)).reshape(
            -1, n_runs
        ).astype(np.float64)
        ref_2d = pr_quant_final[rows, :].astype(np.float64)
        out_pg[k_pg] = _solve_directlfq_trace_shift_protein(trans_2d, scale_ref_mat=ref_2d)

    return out_pg, "directlfq_builtin_fallback"
