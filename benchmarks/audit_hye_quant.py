#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

r"""
3-Species HYE Ground-Truth Quantitative Accuracy &
Ratio-Compression Auditor (e.g. PXD046444, Guzman/Olsen Nature Biotechnology 2024).

Explicitly guards against low-CV artifacts (ratio compression, low-abundance shrinkage,
and shared-protein survivor bias) by reporting BOTH Full-Matrix (per-tool unfiltered)
and Strictly Shared-Protein (head-to-head) metrics across all supplied tools:
  1. Per-species (HUMAN 1:1, YEAST 4:1, ECOLI 1:4) quantified count, completeness %,
     raw & Human-centered median log2FC(A/B), Bias, MAD, IQR, RMSE, and within-condition CV%.
  2. Global ratio-compression diagnostics:
       - Anchored span slope = (med_yeast - med_ecoli) / (true_yeast - true_ecoli)
       - Species-balanced OLS slope of obs_log2FC vs true_log2FC
       - Per-arm recovery fractions (obs_yeast / +2.0, obs_ecoli / -2.0)
  3. Abundance-stratified (Q1..Q5) Bias, Anchored Slope, MAD, IQR, and replicate CV%
     to test whether low-abundance (Q1/Q2) fold changes are compressed toward zero.
  4. Empirical differential-abundance AUROC & TPR at 1% / 5% empirical FDP
     (True Positives = YEAST + ECOLI; True Negatives = HUMAN 1:1).

Usage (Windows CMD):
  python benchmarks/audit_hye_quant.py \
    --fasta ./hye_demo/HYE_reviewed.fasta \
    --method ImmeDIAte=./hye_demo/out_search/immediate_hye.pg_matrix.tsv \
    --tsv-out ./hye_demo/hye_quant_audit.tsv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple
import warnings

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine"))
sys.path.insert(0, str(REPO_ROOT))

def canonical_run_stem(col_name: str) -> str:
    """Strip directory prefix and trailing `.raw` suffix from matrix run column headers."""
    p = col_name.replace("\\", "/").split("/")[-1]
    if p.lower().endswith(".raw"):
        p = p[:-4]
    return p
from rtdia.predict_lib import parse_uniprot_header  # noqa: E402

META_COLS = {
    "Protein.Group",
    "Protein.Ids",
    "Protein.Names",
    "Genes",
    "First.Protein.Description",
    "N.Sequences",
    "N.Proteotypic.Sequences",
    "Reporting.Tier",
    "pg",
    "protein_group",
    "pg_master",
    "genes",
    "__index_level_0__",
}

PG_COL_CANDIDATES = (
    "Protein.Group",
    "pg",
    "protein_group",
    "pg_master",
    "Protein.Ids",
    "__index_level_0__",
)


def _normalize_pg_id(pg_str: str) -> str:
    """Normalize optional UniProt pipe headers (`sp|ACC|NAME`) while leaving bare accession strings intact."""
    s = pg_str.strip()
    if "|" not in s:
        return s
    toks = []
    for tok in s.split(";"):
        t = tok.strip()
        if not t:
            continue
        if "|" in t:
            parts = t.split("|")
            if len(parts) >= 2 and parts[1]:
                t = parts[1].strip()
        toks.append(t)
    return ";".join(toks)

SPECIES_ORDER = ("HUMAN", "YEAST", "ECOLI")


def load_species_accession_map(
    combined_fasta: Optional[Path] = None,
    human_fasta: Optional[Path] = None,
    yeast_fasta: Optional[Path] = None,
    ecoli_fasta: Optional[Path] = None,
) -> Dict[str, str]:
    """
    Build `accession -> species ('HUMAN' | 'YEAST' | 'ECOLI')` from either 3 separate
    UniProt FASTAs or a single combined UniProt FASTA (matching `OX=` taxon IDs and
    UniProt entry-name suffixes `_HUMAN`, `_YEAST`, `_ECOLI`).
    """
    acc_to_sp: Dict[str, str] = {}

    def _scan_fasta(path: Path, fixed_species: Optional[str]) -> None:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.startswith(">"):
                    continue
                acc, _ = parse_uniprot_header(line)
                if not acc:
                    continue
                if fixed_species is not None:
                    acc_to_sp[acc] = fixed_species
                    continue
                # Classify from UniProt OX= taxon or entry suffix
                sp: Optional[str] = None
                ox_m = re.search(r"OX=(\d+)", line)
                if ox_m:
                    ox = ox_m.group(1)
                    if ox == "9606":
                        sp = "HUMAN"
                    elif ox in ("559292", "4932", "285006"):
                        sp = "YEAST"
                    elif ox in ("83333", "562", "83334", "511145"):
                        sp = "ECOLI"
                if sp is None:
                    first_tok = line[1:].strip().split()[0]
                    u_tok = first_tok.upper()
                    if "_HUMAN" in u_tok or "HOMO SAPIENS" in line.upper():
                        sp = "HUMAN"
                    elif "_YEAST" in u_tok or "SACCHAROMYCES CEREVISIAE" in line.upper():
                        sp = "YEAST"
                    elif "_ECOLI" in u_tok or "ESCHERICHIA COLI" in line.upper():
                        sp = "ECOLI"
                if sp is not None:
                    acc_to_sp[acc] = sp

    if human_fasta is not None:
        _scan_fasta(human_fasta, "HUMAN")
    if yeast_fasta is not None:
        _scan_fasta(yeast_fasta, "YEAST")
    if ecoli_fasta is not None:
        _scan_fasta(ecoli_fasta, "ECOLI")
    if combined_fasta is not None:
        _scan_fasta(combined_fasta, None)

    if not acc_to_sp:
        raise ValueError(
            "No HUMAN/YEAST/ECOLI accessions parsed from FASTA. Provide --fasta or --human/yeast/ecoli-fasta."
        )
    return acc_to_sp


def classify_hye_protein_group(pg_str: str, acc_to_sp: Dict[str, str]) -> str:
    """
    Strictly classify a `;`-joined `Protein.Group`:
      - 'HUMAN' / 'YEAST' / 'ECOLI' if ALL mapped accessions belong to that single species
      - 'MULTI' if accessions span >= 2 species (excluded from ground-truth species metrics)
      - 'UNKNOWN' if no accession is found in the FASTA map
    """
    if not pg_str:
        return "UNKNOWN"
    found: Set[str] = set()
    for tok in pg_str.split(";"):
        acc = tok.strip()
        if not acc:
            continue
        if "|" in acc:
            parts = acc.split("|")
            if len(parts) >= 2 and parts[1]:
                acc = parts[1].strip()
        sp = acc_to_sp.get(acc)
        if sp is None and "-" in acc:
            # Map UniProt isoform accession (e.g. P12345-2) to canonical P12345
            sp = acc_to_sp.get(acc.split("-", 1)[0])
        if sp is not None:
            found.add(sp)
    if len(found) == 1:
        return next(iter(found))
    if len(found) > 1:
        return "MULTI"
    return "UNKNOWN"


def _compute_empirical_de_metrics(
    scores: np.ndarray,
    is_true_de: np.ndarray,
) -> Dict[str, float]:
    """
    Compute exact empirical AUROC, True Positive Rate (TPR) at 1% and 5% empirical FDP
    (FDP = FP / (TP + FP)), minimum achievable empirical FDP, and ROC operating-point
    TPR at 1% and 5% FPR (FPR = FP / N_neg).
    (True Positives = Yeast + E. coli; True Negatives = Human 1:1.)
    """
    valid = np.isfinite(scores)
    s = scores[valid]
    y = is_true_de[valid].astype(np.int32)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {
            "auroc": float("nan"),
            "tpr_fdp1pct": float("nan"),
            "tpr_fdp5pct": float("nan"),
            "min_fdp": float("nan"),
            "tpr_fpr1pct": float("nan"),
            "tpr_fpr5pct": float("nan"),
        }

    # Descending score; break ties conservatively (false positive y=0 ahead of true positive y=1)
    order = np.lexsort((y, -s))
    y_ord = y[order]
    tp = np.cumsum(y_ord, dtype=np.float64)
    fp = np.cumsum(1 - y_ord, dtype=np.float64)

    tpr_curve = tp / float(n_pos)
    fpr_curve = fp / float(n_neg)
    auroc = float(np.trapezoid(tpr_curve, fpr_curve)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_curve, fpr_curve))

    fdp = fp / np.maximum(tp + fp, 1.0)
    # Monotonic q-style upper envelope for empirical FDP
    q_emp = np.minimum.accumulate(fdp[::-1])[::-1]

    idx_01 = np.flatnonzero(q_emp <= 0.01)
    idx_05 = np.flatnonzero(q_emp <= 0.05)
    tpr_01 = float(tp[idx_01[-1]] / n_pos) if len(idx_01) > 0 else 0.0
    tpr_05 = float(tp[idx_05[-1]] / n_pos) if len(idx_05) > 0 else 0.0
    min_fdp = float(np.min(q_emp)) if len(q_emp) > 0 else float("nan")

    idx_fpr01 = np.flatnonzero(fpr_curve <= 0.01)
    idx_fpr05 = np.flatnonzero(fpr_curve <= 0.05)
    tpr_fpr01 = float(tpr_curve[idx_fpr01[-1]]) if len(idx_fpr01) > 0 else 0.0
    tpr_fpr05 = float(tpr_curve[idx_fpr05[-1]]) if len(idx_fpr05) > 0 else 0.0
    return {
        "auroc": auroc,
        "tpr_fdp1pct": tpr_01,
        "tpr_fdp5pct": tpr_05,
        "min_fdp": min_fdp,
        "tpr_fpr1pct": tpr_fpr01,
        "tpr_fpr5pct": tpr_fpr05,
    }


def _welch_two_sided_pvalues(abs_t: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Two-sided Welch t-test p-values using SciPy if available (normal approximation fallback)."""
    p = np.full(abs_t.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(abs_t) & np.isfinite(df) & (df > 0.0)
    if not np.any(ok):
        return p
    try:
        from scipy import stats as _sp_stats

        p[ok] = 2.0 * _sp_stats.t.sf(abs_t[ok], df[ok])
    except Exception:
        # Pure-math erfc fallback if scipy is absent
        import math

        p_ok = np.empty((int(ok.sum()),), dtype=np.float64)
        for idx_i, (tv, dv) in enumerate(zip(abs_t[ok].tolist(), df[ok].tolist())):
            # Wallace (1959) t-to-z approximation accurate for df >= 2
            z = math.sqrt(dv * math.log1p((tv * tv) / dv)) * (1.0 - 1.0 / (4.0 * dv))
            p_ok[idx_i] = math.erfc(z / math.sqrt(2.0))
        p[ok] = p_ok
    return np.clip(p, 0.0, 1.0)


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Standard Benjamini-Hochberg adjusted q-values (NaN-safe, zero ground-truth peeking)."""
    q = np.full(pvals.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(pvals)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = pvals[ok]
    ord_i = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = pv[ord_i] * (float(m) / ranks)
    adj_q = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])
    out_ok = np.empty((m,), dtype=np.float64)
    out_ok[ord_i] = adj_q
    q[ok] = out_ok
    return q


def _compute_real_user_bh_welch(
    log_a: np.ndarray,
    log_b: np.ndarray,
    is_de: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Unsupervised real-user differential-abundance audit (ZERO species truth used for
    normalization, centering, or thresholding):
      1. Uses each tool's as-outputted log2 protein intensities directly (avoiding both
         species-truth centering and global-median centering artifacts under asymmetric
         multi-species perturbation mixes);
      2. Two-sided Welch t-test with Welch-Satterthwaite degrees of freedom;
      3. Standard Benjamini-Hochberg adjustment at nominal q <= 0.01 and q <= 0.05;
      4. Reports actual achieved empirical FDP and TPR.
    """
    out = {
        "n_tested": 0,
        "bh01_called": 0,
        "bh01_tpr": float("nan"),
        "bh01_fdp": float("nan"),
        "bh05_called": 0,
        "bh05_tpr": float("nan"),
        "bh05_fdp": float("nan"),
    }
    if not np.any(valid_mask):
        return out

    la = log_a
    lb = log_b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        na = np.isfinite(la).sum(axis=1)
        nb = np.isfinite(lb).sum(axis=1)
        ma = np.nanmean(la, axis=1)
        mb = np.nanmean(lb, axis=1)
        va = np.where(na >= 2, np.nanvar(la, axis=1, ddof=1), np.nan)
        vb = np.where(nb >= 2, np.nanvar(lb, axis=1, ddof=1), np.nan)
        sa = va / np.maximum(na, 1)
        sb = vb / np.maximum(nb, 1)
        se = np.sqrt(sa + sb)
        denom_df = (sa * sa) / np.maximum(na - 1, 1) + (sb * sb) / np.maximum(nb - 1, 1)
        df = np.where(denom_df > 1e-18, (sa + sb) ** 2 / np.maximum(denom_df, 1e-18), np.nan)
        abs_t = np.where(se > 1e-12, np.abs(ma - mb) / np.maximum(se, 1e-12), np.nan)

    test_ok = valid_mask & np.isfinite(abs_t) & np.isfinite(df) & (df > 0.0)
    if not np.any(test_ok):
        return out
    pvals = _welch_two_sided_pvalues(abs_t[test_ok], df[test_ok])
    qvals = _benjamini_hochberg(pvals)
    y_de = is_de[test_ok].astype(bool)
    n_pos = max(1, int(y_de.sum()))
    out["n_tested"] = int(test_ok.sum())
    for tag, thr in (("bh01", 0.01), ("bh05", 0.05)):
        called = np.isfinite(qvals) & (qvals <= thr)
        n_c = int(called.sum())
        tp = int(np.sum(called & y_de))
        fp = n_c - tp
        out[f"{tag}_called"] = n_c
        out[f"{tag}_tpr"] = float(tp / n_pos)
        out[f"{tag}_fdp"] = float(fp / n_c) if n_c > 0 else 0.0
    return out


def _evaluate_matrix_arrays(
    pg_names: Sequence[str],
    species: np.ndarray,
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    true_fc: Dict[str, float],
    min_reps_per_cond: int = 2,
    fixed_quintile_map: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    """Core numerical HYE audit on aligned `(mat_a, mat_b)` linear intensity matrices."""
    n_pg = len(pg_names)
    n_a = mat_a.shape[1]
    n_b = mat_b.shape[1]

    va = np.isfinite(mat_a) & (mat_a > 0.0)
    vb = np.isfinite(mat_b) & (mat_b > 0.0)
    cnt_a = va.sum(axis=1)
    cnt_b = vb.sum(axis=1)
    quant_ok = (cnt_a >= min_reps_per_cond) & (cnt_b >= min_reps_per_cond)
    full_ok = (cnt_a == n_a) & (cnt_b == n_b)

    log_a = np.where(va, np.log2(np.where(va, mat_a, 1.0)), np.nan)
    log_b = np.where(vb, np.log2(np.where(vb, mat_b, 1.0)), np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_la = np.nanmean(log_a, axis=1)
        mean_lb = np.nanmean(log_b, axis=1)
        mean_ab = 0.5 * (mean_la + mean_lb)
        raw_fc = mean_la - mean_lb

        # Within-condition technical replicate CV% (linear scale, ddof=1)
        cv_a = np.where(
            cnt_a >= 2,
            np.nanstd(np.where(va, mat_a, np.nan), axis=1, ddof=1)
            / np.nanmean(np.where(va, mat_a, np.nan), axis=1)
            * 100.0,
            np.nan,
        )
        cv_b = np.where(
            cnt_b >= 2,
            np.nanstd(np.where(vb, mat_b, np.nan), axis=1, ddof=1)
            / np.nanmean(np.where(vb, mat_b, np.nan), axis=1)
            * 100.0,
            np.nan,
        )
        pooled_cv = np.nanmean(np.column_stack([cv_a, cv_b]), axis=1)

        # Welch t-statistic on log2 intensities for empirical DE ranking
        var_a = np.where(cnt_a >= 2, np.nanvar(log_a, axis=1, ddof=1), np.nan)
        var_b = np.where(cnt_b >= 2, np.nanvar(log_b, axis=1, ddof=1), np.nan)
        se_ab = np.sqrt(var_a / np.maximum(cnt_a, 1) + var_b / np.maximum(cnt_b, 1))

    is_single = np.isin(species, list(SPECIES_ORDER))
    n_multi = int(np.sum(species == "MULTI"))
    n_unk = int(np.sum(species == "UNKNOWN"))

    # Human median offset (pipetting / global injection load check — reported transparently!)
    h_q = (species == "HUMAN") & quant_ok & np.isfinite(raw_fc)
    human_raw_med = float(np.median(raw_fc[h_q])) if np.any(h_q) else 0.0
    centered_fc = raw_fc - (human_raw_med - true_fc["HUMAN"])
    abs_t_stat = np.where(
        quant_ok & np.isfinite(se_ab) & (se_ab > 1e-9),
        np.abs(centered_fc) / np.maximum(se_ab, 1e-9),
        np.nan,
    )

    # Per-species summary
    per_species: Dict[str, Dict[str, float]] = {}
    for sp in SPECIES_ORDER:
        sp_all = species == sp
        sp_q = sp_all & quant_ok & np.isfinite(raw_fc)
        sp_f = sp_all & full_ok
        tfc = float(true_fc[sp])
        n_sp_all = int(sp_all.sum())
        n_sp_q = int(sp_q.sum())
        n_sp_f = int(sp_f.sum())
        comp_sp = (
            float((va[sp_all].sum() + vb[sp_all].sum()) / max(1, n_sp_all * (n_a + n_b))) * 100.0
            if n_sp_all > 0
            else float("nan")
        )
        if n_sp_q > 0:
            r_vals = raw_fc[sp_q]
            c_vals = centered_fc[sp_q]
            err_c = c_vals - tfc
            err_r = r_vals - tfc
            obs_raw_med = float(np.median(r_vals))
            obs_ctr_med = float(np.median(c_vals))
            bias_raw = float(obs_raw_med - tfc)
            bias_ctr = float(obs_ctr_med - tfc)
            mad_ctr = float(np.median(np.abs(err_c)))
            mae_ctr = float(np.mean(np.abs(err_c)))
            mad_raw = float(np.median(np.abs(err_r)))
            iqr_val = float(np.percentile(c_vals, 75) - np.percentile(c_vals, 25))
            rmse_ctr = float(np.sqrt(np.mean(err_c * err_c)))
            cv_vals = pooled_cv[sp_q]
            med_cv = float(np.nanmedian(cv_vals)) if np.any(np.isfinite(cv_vals)) else float("nan")
        else:
            obs_raw_med = obs_ctr_med = bias_raw = bias_ctr = mad_ctr = mae_ctr = mad_raw = iqr_val = rmse_ctr = med_cv = float("nan")

        per_species[sp] = {
            "n_total": n_sp_all,
            "n_quant": n_sp_q,
            "n_full": n_sp_f,
            "completeness_pct": comp_sp,
            "missing_pct": (100.0 - comp_sp) if np.isfinite(comp_sp) else float("nan"),
            "true_log2fc": tfc,
            "obs_med_raw": obs_raw_med,
            "obs_med_centered": obs_ctr_med,
            "bias_raw": bias_raw,
            "bias_centered": bias_ctr,
            "mad_raw": mad_raw,
            "mad_centered": mad_ctr,
            "mae_centered": mae_ctr,
            "iqr": iqr_val,
            "rmse_centered": rmse_ctr,
            "median_cv_pct": med_cv,
        }

    # Global Ratio-Compression Diagnostics (+ deterministic 200-bootstrap 95% CI on AnchoredSlope)
    true_span = float(true_fc["YEAST"] - true_fc["ECOLI"])
    obs_y = per_species["YEAST"]["obs_med_centered"]
    obs_e = per_species["ECOLI"]["obs_med_centered"]
    anchored_slope = (
        float((obs_y - obs_e) / true_span)
        if np.isfinite(obs_y) and np.isfinite(obs_e) and abs(true_span) > 1e-6
        else float("nan")
    )
    y_vals_all = centered_fc[(species == "YEAST") & quant_ok & np.isfinite(centered_fc)]
    e_vals_all = centered_fc[(species == "ECOLI") & quant_ok & np.isfinite(centered_fc)]
    if len(y_vals_all) >= 5 and len(e_vals_all) >= 5 and abs(true_span) > 1e-6:
        rng_b = np.random.default_rng(2025)
        n_boot = 200
        y_b = np.median(y_vals_all[rng_b.integers(0, len(y_vals_all), size=(n_boot, len(y_vals_all)))], axis=1)
        e_b = np.median(e_vals_all[rng_b.integers(0, len(e_vals_all), size=(n_boot, len(e_vals_all)))], axis=1)
        slp_b = (y_b - e_b) / true_span
        anchored_slope_ci_lo = float(np.percentile(slp_b, 2.5))
        anchored_slope_ci_hi = float(np.percentile(slp_b, 97.5))
    else:
        anchored_slope_ci_lo = anchored_slope_ci_hi = float("nan")
    yeast_recovery = (
        float(obs_y / true_fc["YEAST"])
        if np.isfinite(obs_y) and abs(true_fc["YEAST"]) > 1e-6
        else float("nan")
    )
    ecoli_recovery = (
        float(obs_e / true_fc["ECOLI"])
        if np.isfinite(obs_e) and abs(true_fc["ECOLI"]) > 1e-6
        else float("nan")
    )

    # Species-balanced OLS slope (equal weight per species so Human doesn't drown out Yeast/E. coli)
    q_single = is_single & quant_ok & np.isfinite(centered_fc)
    if np.any(q_single):
        x_true = np.array([true_fc[str(s)] for s in species[q_single]], dtype=np.float64)
        y_obs = centered_fc[q_single].astype(np.float64)
        sp_counts = {sp: max(1, int(np.sum(species[q_single] == sp))) for sp in SPECIES_ORDER}
        w_bal = np.array([1.0 / sp_counts[str(s)] for s in species[q_single]], dtype=np.float64)
        w_bal /= w_bal.sum()
        xm = float(np.sum(w_bal * x_true))
        ym = float(np.sum(w_bal * y_obs))
        denom_v = float(np.sum(w_bal * (x_true - xm) ** 2))
        balanced_ols_slope = float(np.sum(w_bal * (x_true - xm) * (y_obs - ym)) / denom_v) if denom_v > 1e-9 else float("nan")
    else:
        balanced_ols_slope = float("nan")

    # Abundance-Stratified (Q1..Q5) Shrinkage & Precision Analysis
    # Uses fixed consensus quintiles when supplied (same proteins across all tools!), else per-tool edges
    quintiles: List[Dict[str, float]] = []
    quintile_mode = "consensus" if fixed_quintile_map is not None else "per_tool"
    if int(q_single.sum()) >= 25:
        if fixed_quintile_map is not None:
            pg_q_bins = np.array([int(fixed_quintile_map.get(pg, 0)) for pg in pg_names], dtype=np.int32)
            q_edges = None
        else:
            ab_all = mean_ab[q_single]
            q_edges = np.quantile(ab_all[np.isfinite(ab_all)], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            pg_q_bins = None
        for qi in range(5):
            if pg_q_bins is not None:
                in_q = q_single & (pg_q_bins == (qi + 1))
                lo = float(np.nanmin(mean_ab[in_q])) if np.any(in_q) else float("nan")
                hi = float(np.nanmax(mean_ab[in_q])) if np.any(in_q) else float("nan")
            else:
                assert q_edges is not None
                lo, hi = float(q_edges[qi]), float(q_edges[qi + 1])
                in_q = q_single & (mean_ab >= lo) & (mean_ab <= hi if qi == 4 else mean_ab < hi)
            q_rec: Dict[str, float] = {
                "quintile": qi + 1,
                "log2_lo": lo,
                "log2_hi": hi,
                "n_quant": int(in_q.sum()),
                "median_cv_pct": float(np.nanmedian(pooled_cv[in_q])) if np.any(in_q) else float("nan"),
            }
            sp_meds = {}
            for sp in SPECIES_ORDER:
                m_sq = in_q & (species == sp)
                n_sq = int(m_sq.sum())
                q_rec[f"{sp.lower()}_n"] = n_sq
                if n_sq >= 3:
                    cv_s = centered_fc[m_sq]
                    err_s = cv_s - true_fc[sp]
                    med_s = float(np.median(cv_s))
                    sp_meds[sp] = med_s
                    q_rec[f"{sp.lower()}_bias"] = float(med_s - true_fc[sp])
                    q_rec[f"{sp.lower()}_mad"] = float(np.median(np.abs(err_s)))
                    q_rec[f"{sp.lower()}_iqr"] = float(np.percentile(cv_s, 75) - np.percentile(cv_s, 25))
                    q_rec[f"{sp.lower()}_cv"] = float(np.nanmedian(pooled_cv[m_sq]))
                else:
                    sp_meds[sp] = float("nan")
                    q_rec[f"{sp.lower()}_bias"] = float("nan")
                    q_rec[f"{sp.lower()}_mad"] = float("nan")
                    q_rec[f"{sp.lower()}_iqr"] = float("nan")
                    q_rec[f"{sp.lower()}_cv"] = float("nan")
            q_rec["anchored_slope"] = (
                float((sp_meds["YEAST"] - sp_meds["ECOLI"]) / true_span)
                if np.isfinite(sp_meds["YEAST"]) and np.isfinite(sp_meds["ECOLI"]) and abs(true_span) > 1e-6
                else float("nan")
            )
            quintiles.append(q_rec)

    # Empirical Differential-Abundance ROC / FDP (True DE = Yeast + E. coli vs Null = Human)
    # Plus Unsupervised Real-User Welch t-test + BH q<=0.01 / q<=0.05 (ZERO truth peeking!)
    top_human_outliers: List[Dict[str, object]] = []
    de_bh_welch = _compute_real_user_bh_welch(log_a, log_b, species != "HUMAN", q_single)
    if np.any(q_single):
        is_de = species[q_single] != "HUMAN"
        de_fc = _compute_empirical_de_metrics(np.abs(centered_fc[q_single]), is_de)
        de_t = _compute_empirical_de_metrics(abs_t_stat[q_single], is_de)
        # Forensic Top-5 Human |log2FC| false positives (explains FDP cliffs cleanly)
        h_idx = np.flatnonzero(h_q)
        if len(h_idx) > 0:
            h_ord = h_idx[np.argsort(np.abs(centered_fc[h_idx]))[::-1][:5]]
            for hi in h_ord:
                top_human_outliers.append(
                    {
                        "pg": str(pg_names[int(hi)]),
                        "centered_fc": float(centered_fc[int(hi)]),
                        "welch_t": float(abs_t_stat[int(hi)]) if np.isfinite(abs_t_stat[int(hi)]) else float("nan"),
                        "n_a": int(cnt_a[int(hi)]),
                        "n_b": int(cnt_b[int(hi)]),
                        "mean_log2_int": float(mean_ab[int(hi)]) if np.isfinite(mean_ab[int(hi)]) else float("nan"),
                    }
                )
    else:
        _empty_de = {
            "auroc": float("nan"),
            "tpr_fdp1pct": float("nan"),
            "tpr_fdp5pct": float("nan"),
            "min_fdp": float("nan"),
            "tpr_fpr1pct": float("nan"),
            "tpr_fpr5pct": float("nan"),
        }
        de_fc = dict(_empty_de)
        de_t = dict(_empty_de)

    n_single_all = int(is_single.sum())
    comp_all = (
        float((va[is_single].sum() + vb[is_single].sum()) / max(1, n_single_all * (n_a + n_b))) * 100.0
        if n_single_all > 0
        else float("nan")
    )
    med_cv_all = float(np.nanmedian(pooled_cv[q_single])) if np.any(q_single) else float("nan")

    return {
        "n_rows_total": n_pg,
        "n_single_species_total": n_single_all,
        "n_multi_species_excluded": n_multi,
        "n_unknown_excluded": n_unk,
        "n_quant_single_species": int(q_single.sum()),
        "n_full_single_species": int((is_single & full_ok).sum()),
        "completeness_pct": comp_all,
        "missing_pct": (100.0 - comp_all) if np.isfinite(comp_all) else float("nan"),
        "median_cv_pct_all": med_cv_all,
        "human_raw_offset_log2": human_raw_med,
        "anchored_slope": anchored_slope,
        "anchored_slope_ci_lo": anchored_slope_ci_lo,
        "anchored_slope_ci_hi": anchored_slope_ci_hi,
        "balanced_ols_slope": balanced_ols_slope,
        "yeast_recovery_ratio": yeast_recovery,
        "ecoli_recovery_ratio": ecoli_recovery,
        "de_abs_fc": de_fc,
        "de_welch_t": de_t,
        "de_bh_welch": de_bh_welch,
        "top_human_outliers": top_human_outliers,
        "per_species": per_species,
        "quintile_mode": quintile_mode,
        "quintiles": quintiles,
    }


def load_pg_matrix_for_hye(
    pg_path: Path,
    cond_a_regex: str,
    cond_b_regex: str,
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str], List[str]]:
    """Load DIA-NN/ImmeDIAte `pg_matrix.tsv` or AlphaDIA `pg.matrix.parquet` and split runs into Cond A & B."""
    if pg_path.suffix.lower() in (".parquet", ".pq"):
        df = pl.read_parquet(pg_path)
    else:
        df = pl.read_csv(pg_path, separator="\t", null_values=["NA", "NaN", "nan", ""], infer_schema_length=10000)

    pg_col: Optional[str] = None
    for cand in PG_COL_CANDIDATES:
        if cand in df.columns:
            pg_col = cand
            break
    if pg_col is None:
        lower_map = {c.lower(): c for c in df.columns}
        for cand in PG_COL_CANDIDATES:
            if cand.lower() in lower_map:
                pg_col = lower_map[cand.lower()]
                break
    if pg_col is None:
        pat_a_tmp = re.compile(cond_a_regex, re.IGNORECASE)
        pat_b_tmp = re.compile(cond_b_regex, re.IGNORECASE)
        for c in df.columns:
            if df.schema[c] in (pl.Utf8, pl.String, pl.Categorical):
                stem = canonical_run_stem(c)
                if not pat_a_tmp.search(stem) and not pat_b_tmp.search(stem):
                    pg_col = c
                    break
    if pg_col is None:
        raise ValueError(
            f"Missing protein-group ID column (tried {PG_COL_CANDIDATES}) in {pg_path}; "
            f"available columns: {df.columns}"
        )

    meta_exclude = META_COLS | {pg_col}
    run_cols = [c for c in df.columns if c not in meta_exclude]
    pat_a = re.compile(cond_a_regex, re.IGNORECASE)
    pat_b = re.compile(cond_b_regex, re.IGNORECASE)

    cols_a = sorted([c for c in run_cols if pat_a.search(canonical_run_stem(c))])
    cols_b = sorted([c for c in run_cols if pat_b.search(canonical_run_stem(c))])
    overlap = set(cols_a) & set(cols_b)
    if overlap:
        raise ValueError(f"Columns matched BOTH Cond A and Cond B regexes in {pg_path}: {sorted(overlap)}")
    if not cols_a or not cols_b:
        raise ValueError(
            f"Could not match Cond A ({cond_a_regex!r}: {len(cols_a)}) and Cond B ({cond_b_regex!r}: {len(cols_b)}) "
            f"in {pg_path.name}; available run columns: {[canonical_run_stem(c) for c in run_cols]}"
        )

    raw_pgs = df[pg_col].cast(pl.Utf8, strict=False).to_list()
    pg_names = [_normalize_pg_id(x) if x is not None else "" for x in raw_pgs]
    mat_a = np.column_stack([df[c].cast(pl.Float64, strict=False).to_numpy() for c in cols_a])
    mat_b = np.column_stack([df[c].cast(pl.Float64, strict=False).to_numpy() for c in cols_b])
    return pg_names, mat_a, mat_b, [canonical_run_stem(c) for c in cols_a], [canonical_run_stem(c) for c in cols_b]


def evaluate_hye_pg_matrix(
    pg_path: Path,
    acc_to_sp: Dict[str, str],
    cond_a_regex: str = "E10H50Y40",
    cond_b_regex: str = "E40H50Y10",
    true_fc: Optional[Dict[str, float]] = None,
    min_reps_per_cond: int = 2,
    restrict_pg_set: Optional[Set[str]] = None,
    fixed_quintile_map: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    """Evaluate one `pg_matrix.tsv` on full matrix or restricted shared-protein set."""
    tfc = true_fc if true_fc is not None else {"HUMAN": 0.0, "YEAST": 2.0, "ECOLI": -2.0}
    pg_names, mat_a, mat_b, runs_a, runs_b = load_pg_matrix_for_hye(pg_path, cond_a_regex, cond_b_regex)

    if restrict_pg_set is not None:
        keep_idx = [i for i, pg in enumerate(pg_names) if pg in restrict_pg_set]
        pg_names = [pg_names[i] for i in keep_idx]
        mat_a = mat_a[keep_idx]
        mat_b = mat_b[keep_idx]

    species = np.array([classify_hye_protein_group(pg, acc_to_sp) for pg in pg_names], dtype=object)
    res = _evaluate_matrix_arrays(
        pg_names,
        species,
        mat_a,
        mat_b,
        tfc,
        min_reps_per_cond=min_reps_per_cond,
        fixed_quintile_map=fixed_quintile_map,
    )
    res["runs_a"] = runs_a
    res["runs_b"] = runs_b
    res["pg_path"] = str(pg_path)
    return res


def build_consensus_abundance_quintiles(
    method_specs: Sequence[Tuple[str, Path]],
    shared_pgs: Set[str],
    acc_to_sp: Dict[str, str],
    cond_a_regex: str = "E10H50Y40",
    cond_b_regex: str = "E40H50Y10",
) -> Dict[str, int]:
    """
    Build a single fixed Q1..Q5 abundance bin map across all compared tools using the
    cross-tool median standardized log2 abundance of every shared single-species protein.
    Ensures every method's Q1..Q5 bins contain the EXACT same protein set!
    """
    pg_list = sorted(pg for pg in shared_pgs if classify_hye_protein_group(pg, acc_to_sp) in SPECIES_ORDER)
    if len(pg_list) < 25:
        return {}
    pg_to_i = {pg: i for i, pg in enumerate(pg_list)}
    z_cols: List[np.ndarray] = []
    for _, pth in method_specs:
        pns, ma, mb, _, _ = load_pg_matrix_for_hye(pth, cond_a_regex, cond_b_regex)
        ab = np.full((len(pg_list),), np.nan, dtype=np.float64)
        for row_i, pg in enumerate(pns):
            ti = pg_to_i.get(pg)
            if ti is None:
                continue
            vals = np.concatenate([ma[row_i], mb[row_i]])
            v = vals[np.isfinite(vals) & (vals > 0.0)]
            if len(v) > 0:
                ab[ti] = float(np.mean(np.log2(v)))
        fin = np.isfinite(ab)
        if int(fin.sum()) >= 10:
            med = float(np.median(ab[fin]))
            sd = max(1e-6, float(np.std(ab[fin])))
            z_cols.append((ab - med) / sd)
    if not z_cols:
        return {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cons_ab = np.nanmedian(np.column_stack(z_cols), axis=1)
    fin_c = np.isfinite(cons_ab)
    if int(fin_c.sum()) < 25:
        return {}
    edges = np.quantile(cons_ab[fin_c], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    out: Dict[str, int] = {}
    for i, pg in enumerate(pg_list):
        v = cons_ab[i]
        if not np.isfinite(v):
            continue
        q = int(np.searchsorted(edges[1:-1], v, side="right")) + 1
        out[pg] = min(5, max(1, q))
    return out


def compute_paired_bootstrap_diff(
    pg_path_a: Path,
    pg_path_b: Path,
    shared_pgs: Set[str],
    acc_to_sp: Dict[str, str],
    cond_a_regex: str = "E10H50Y40",
    cond_b_regex: str = "E40H50Y10",
    true_fc: Optional[Dict[str, float]] = None,
    min_reps_per_cond: int = 2,
    n_boot: int = 1000,
    fixed_quintile_map: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """
    Compute paired protein-level bootstrap 95% CIs (n_boot=1,000) for Method A minus Method B
    on jointly quantified shared single-species proteins: ΔAnchoredSlope, ΔQ1Slope (when
    `fixed_quintile_map` is provided), ΔMedCV%, ΔHumanMAE, ΔYeastMAE, and ΔEcoliMAE.
    """
    tfc = true_fc if true_fc is not None else {"HUMAN": 0.0, "YEAST": 2.0, "ECOLI": -2.0}
    true_span = float(tfc["YEAST"] - tfc["ECOLI"])

    def _per_pg_stats(pth: Path) -> Dict[str, Tuple[str, float, float]]:
        pns, ma, mb, _, _ = load_pg_matrix_for_hye(pth, cond_a_regex, cond_b_regex)
        keep = [i for i, pg in enumerate(pns) if pg in shared_pgs]
        pns = [pns[i] for i in keep]
        ma, mb = ma[keep], mb[keep]
        sp = np.array([classify_hye_protein_group(pg, acc_to_sp) for pg in pns], dtype=object)
        va = np.isfinite(ma) & (ma > 0.0)
        vb = np.isfinite(mb) & (mb > 0.0)
        ok = (va.sum(axis=1) >= min_reps_per_cond) & (vb.sum(axis=1) >= min_reps_per_cond) & np.isin(sp, list(SPECIES_ORDER))
        la = np.where(va, np.log2(np.where(va, ma, 1.0)), np.nan)
        lb = np.where(vb, np.log2(np.where(vb, mb, 1.0)), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fc = np.nanmean(la, axis=1) - np.nanmean(lb, axis=1)
            cva = np.nanstd(np.where(va, ma, np.nan), axis=1, ddof=1) / np.nanmean(np.where(va, ma, np.nan), axis=1) * 100.0
            cvb = np.nanstd(np.where(vb, mb, np.nan), axis=1, ddof=1) / np.nanmean(np.where(vb, mb, np.nan), axis=1) * 100.0
            cv = np.nanmean(np.column_stack([cva, cvb]), axis=1)
        h_m = ok & (sp == "HUMAN") & np.isfinite(fc)
        h_off = float(np.median(fc[h_m])) if np.any(h_m) else 0.0
        cfc = fc - (h_off - tfc["HUMAN"])
        return {pns[i]: (str(sp[i]), float(cfc[i]), float(cv[i])) for i in np.flatnonzero(ok & np.isfinite(cfc))}

    sa = _per_pg_stats(pg_path_a)
    sb = _per_pg_stats(pg_path_b)
    common = sorted(set(sa.keys()) & set(sb.keys()))
    if len(common) < 20:
        return {}

    sp_c = np.array([sa[p][0] for p in common], dtype=object)
    fc_a = np.array([sa[p][1] for p in common], dtype=np.float64)
    fc_b = np.array([sb[p][1] for p in common], dtype=np.float64)
    cv_a = np.array([sa[p][2] for p in common], dtype=np.float64)
    cv_b = np.array([sb[p][2] for p in common], dtype=np.float64)

    rng = np.random.default_rng(2026)
    y_m = sp_c == "YEAST"
    e_m = sp_c == "ECOLI"
    h_m = sp_c == "HUMAN"

    # Paired bootstrap within each species so species counts stay exact across resamples
    ya, yb = fc_a[y_m], fc_b[y_m]
    ea, eb = fc_a[e_m], fc_b[e_m]
    ha, hb = np.abs(fc_a[h_m] - tfc["HUMAN"]), np.abs(fc_b[h_m] - tfc["HUMAN"])
    yma, ymb = np.abs(ya - tfc["YEAST"]), np.abs(yb - tfc["YEAST"])
    ema, emb = np.abs(ea - tfc["ECOLI"]), np.abs(eb - tfc["ECOLI"])

    yi = rng.integers(0, len(ya), size=(n_boot, len(ya)))
    ei = rng.integers(0, len(ea), size=(n_boot, len(ea)))
    hi = rng.integers(0, len(ha), size=(n_boot, len(ha)))
    ci = rng.integers(0, len(common), size=(n_boot, len(common)))

    d_slope = ((np.median(ya[yi], axis=1) - np.median(ea[ei], axis=1)) - (np.median(yb[yi], axis=1) - np.median(eb[ei], axis=1))) / true_span
    d_hmae = np.mean(ha[hi], axis=1) - np.mean(hb[hi], axis=1)
    d_ymae = np.mean(yma[yi], axis=1) - np.mean(ymb[yi], axis=1)
    d_emae = np.mean(ema[ei], axis=1) - np.mean(emb[ei], axis=1)
    d_cv = np.nanmedian(cv_a[ci], axis=1) - np.nanmedian(cv_b[ci], axis=1)

    pt_slope = ((float(np.median(ya)) - float(np.median(ea))) - (float(np.median(yb)) - float(np.median(eb)))) / true_span
    pt_hmae = float(np.mean(ha) - np.mean(hb))
    pt_ymae = float(np.mean(yma) - np.mean(ymb))
    pt_emae = float(np.mean(ema) - np.mean(emb))
    pt_cv = float(np.nanmedian(cv_a) - np.nanmedian(cv_b))

    out: Dict[str, float] = {
        "n_paired": len(common),
        "d_slope": pt_slope,
        "d_slope_lo": float(np.percentile(d_slope, 2.5)),
        "d_slope_hi": float(np.percentile(d_slope, 97.5)),
        "d_cv_pp": pt_cv,
        "d_cv_lo": float(np.percentile(d_cv, 2.5)),
        "d_cv_hi": float(np.percentile(d_cv, 97.5)),
        "d_hmae": pt_hmae,
        "d_hmae_lo": float(np.percentile(d_hmae, 2.5)),
        "d_hmae_hi": float(np.percentile(d_hmae, 97.5)),
        "d_ymae": pt_ymae,
        "d_ymae_lo": float(np.percentile(d_ymae, 2.5)),
        "d_ymae_hi": float(np.percentile(d_ymae, 97.5)),
        "d_emae": pt_emae,
        "d_emae_lo": float(np.percentile(d_emae, 2.5)),
        "d_emae_hi": float(np.percentile(d_emae, 97.5)),
    }

    if fixed_quintile_map is not None:
        qb = np.array([int(fixed_quintile_map.get(p, 0)) for p in common], dtype=np.int32)
        q1y_m = y_m & (qb == 1)
        q1e_m = e_m & (qb == 1)
        if int(q1y_m.sum()) >= 5 and int(q1e_m.sum()) >= 5:
            q1ya, q1yb = fc_a[q1y_m], fc_b[q1y_m]
            q1ea, q1eb = fc_a[q1e_m], fc_b[q1e_m]
            q1yi = rng.integers(0, len(q1ya), size=(n_boot, len(q1ya)))
            q1ei = rng.integers(0, len(q1ea), size=(n_boot, len(q1ea)))
            d_q1s = ((np.median(q1ya[q1yi], axis=1) - np.median(q1ea[q1ei], axis=1)) - (np.median(q1yb[q1yi], axis=1) - np.median(q1eb[q1ei], axis=1))) / true_span
            pt_q1s = ((float(np.median(q1ya)) - float(np.median(q1ea))) - (float(np.median(q1yb)) - float(np.median(q1eb)))) / true_span
            out["d_q1_slope"] = pt_q1s
            out["d_q1_slope_lo"] = float(np.percentile(d_q1s, 2.5))
            out["d_q1_slope_hi"] = float(np.percentile(d_q1s, 97.5))
    return out


def _print_method_report(label: str, scope: str, res: Dict[str, object]) -> None:
    print(f"\n--- [{scope}] {label} ---")
    print(
        f"  Runs: CondA={len(res['runs_a'])} | CondB={len(res['runs_b'])} | "
        f"Single-species PGs={res['n_single_species_total']:,} "
        f"(Quant={res['n_quant_single_species']:,}, Full={res['n_full_single_species']:,}, "
        f"Comp={res['completeness_pct']:.2f}%, Miss={res['missing_pct']:.2f}%, MultiExcl={res['n_multi_species_excluded']:,})"
    )
    print(
        f"  Accuracy & Slope: AnchoredSlope={res['anchored_slope']:.4f} "
        f"[95% CI {res['anchored_slope_ci_lo']:.4f}..{res['anchored_slope_ci_hi']:.4f}] | "
        f"BalancedOLS={res['balanced_ols_slope']:.4f} | "
        f"YeastRec={res['yeast_recovery_ratio']:.4f} | EcoliRec={res['ecoli_recovery_ratio']:.4f} | "
        f"HumanRawOffset={res['human_raw_offset_log2']:+.4f} | AllMedCV={res['median_cv_pct_all']:.2f}%"
    )
    de_fc = res["de_abs_fc"]
    de_t = res["de_welch_t"]
    de_bh = res.get("de_bh_welch") or {}
    bh_str = ""
    if de_bh.get("n_tested", 0) > 0:
        bh_str = (
            f"\n    Real-User BH-Welch (unsupervised as-output, n={de_bh['n_tested']:,}): "
            f"BH q<=1%: TPR={100*de_bh['bh01_tpr']:.1f}%, empFDP={100*de_bh['bh01_fdp']:.2f}% (n={de_bh['bh01_called']:,}) | "
            f"BH q<=5%: TPR={100*de_bh['bh05_tpr']:.1f}%, empFDP={100*de_bh['bh05_fdp']:.2f}% (n={de_bh['bh05_called']:,})"
        )
    print(
        f"  Empirical DE (Yeast+Ecoli vs Human):\n"
        f"    |log2FC| : AUROC={de_fc['auroc']:.4f} | TPR@1%FDP={100*de_fc['tpr_fdp1pct']:.1f}% "
        f"(minFDP={100*de_fc['min_fdp']:.2f}%), @5%FDP={100*de_fc['tpr_fdp5pct']:.1f}% | "
        f"TPR@1%FPR={100*de_fc['tpr_fpr1pct']:.1f}%, @5%FPR={100*de_fc['tpr_fpr5pct']:.1f}%\n"
        f"    Welch|t| : AUROC={de_t['auroc']:.4f} | TPR@1%FDP={100*de_t['tpr_fdp1pct']:.1f}% "
        f"(minFDP={100*de_t['min_fdp']:.2f}%), @5%FDP={100*de_t['tpr_fdp5pct']:.1f}% | "
        f"TPR@1%FPR={100*de_t['tpr_fpr1pct']:.1f}%, @5%FPR={100*de_t['tpr_fpr5pct']:.1f}%"
        f"{bh_str}"
    )
    h_out = res.get("top_human_outliers") or []
    if h_out:
        out_str = ", ".join(
            f"{o['pg']}({o['centered_fc']:+.2f}, |t|={o['welch_t']:.1f}, n={o['n_a']}/{o['n_b']})"
            for o in h_out[:5]
        )
        print(f"    Top-5 Human |log2FC| FPs: {out_str}")
    print(
        f"  {'Species':<7} | {'N_Quant':>7} | {'Comp%':>6} | {'True':>5} | {'RawMed':>7} | "
        f"{'CtrMed':>7} | {'Bias':>7} | {'MAD':>6} | {'MAE':>6} | {'IQR':>6} | {'RMSE':>6} | {'MedCV%':>6}"
    )
    print("  " + "-" * 105)
    ps = res["per_species"]
    for sp in SPECIES_ORDER:
        m = ps[sp]
        print(
            f"  {sp:<7} | {m['n_quant']:7,d} | {m['completeness_pct']:5.2f}% | {m['true_log2fc']:+5.2f} | "
            f"{m['obs_med_raw']:+7.3f} | {m['obs_med_centered']:+7.3f} | {m['bias_centered']:+7.3f} | "
            f"{m['mad_centered']:6.3f} | {m['mae_centered']:6.3f} | {m['iqr']:6.3f} | {m['rmse_centered']:6.3f} | {m['median_cv_pct']:5.2f}%"
        )

    quintiles = res["quintiles"]
    q_mode = res.get("quintile_mode", "per_tool")
    if quintiles:
        print(
            f"\n  [Abundance Quintiles Q1(Low)..Q5(High) Shrinkage & Precision Check ({q_mode})]\n"
            f"  {'Q':<3} | {'N':>5} | {'Slope':>6} | {'AllCV%':>6} | "
            f"{'H_Bias/IQR/CV':>19} | {'Y_Bias/IQR/CV':>19} | {'E_Bias/IQR/CV':>19}"
        )
        print("  " + "-" * 94)
        for q in quintiles:
            def _f3(prefix: str) -> str:
                b, iqr, cv = q[f"{prefix}_bias"], q[f"{prefix}_iqr"], q[f"{prefix}_cv"]
                if not np.isfinite(b):
                    return "      n/a          "
                return f"{b:+.2f}/{iqr:.2f}/{cv:4.1f}%"

            slp = f"{q['anchored_slope']:.3f}" if np.isfinite(q["anchored_slope"]) else "  n/a "
            print(
                f"  Q{int(q['quintile']):<2} | {int(q['n_quant']):5d} | {slp:>6} | {q['median_cv_pct']:5.2f}% | "
                f"{_f3('human'):>19} | {_f3('yeast'):>19} | {_f3('ecoli'):>19}"
            )


def _flatten_summary_row(label: str, scope: str, res: Dict[str, object]) -> Dict[str, object]:
    ps = res["per_species"]
    q1 = res["quintiles"][0] if len(res["quintiles"]) >= 1 else {}
    q5 = res["quintiles"][4] if len(res["quintiles"]) >= 5 else {}
    return {
        "scope": scope,
        "method": label,
        "n_quant_single": res["n_quant_single_species"],
        "n_full_single": res["n_full_single_species"],
        "completeness_pct": round(float(res["completeness_pct"]), 3),
        "missing_pct": round(float(res["missing_pct"]), 3),
        "median_cv_pct_all": round(float(res["median_cv_pct_all"]), 3),
        "human_raw_offset_log2": round(float(res["human_raw_offset_log2"]), 4),
        "anchored_slope": round(float(res["anchored_slope"]), 4),
        "anchored_slope_ci_lo": round(float(res["anchored_slope_ci_lo"]), 4),
        "anchored_slope_ci_hi": round(float(res["anchored_slope_ci_hi"]), 4),
        "balanced_ols_slope": round(float(res["balanced_ols_slope"]), 4),
        "yeast_recovery": round(float(res["yeast_recovery_ratio"]), 4),
        "ecoli_recovery": round(float(res["ecoli_recovery_ratio"]), 4),
        "human_n": ps["HUMAN"]["n_quant"],
        "human_mae": round(float(ps["HUMAN"]["mae_centered"]), 4),
        "human_iqr": round(float(ps["HUMAN"]["iqr"]), 4),
        "human_cv": round(float(ps["HUMAN"]["median_cv_pct"]), 3),
        "yeast_n": ps["YEAST"]["n_quant"],
        "yeast_bias": round(float(ps["YEAST"]["bias_centered"]), 4),
        "yeast_mad": round(float(ps["YEAST"]["mad_centered"]), 4),
        "yeast_mae": round(float(ps["YEAST"]["mae_centered"]), 4),
        "yeast_iqr": round(float(ps["YEAST"]["iqr"]), 4),
        "yeast_cv": round(float(ps["YEAST"]["median_cv_pct"]), 3),
        "ecoli_n": ps["ECOLI"]["n_quant"],
        "ecoli_bias": round(float(ps["ECOLI"]["bias_centered"]), 4),
        "ecoli_mad": round(float(ps["ECOLI"]["mad_centered"]), 4),
        "ecoli_mae": round(float(ps["ECOLI"]["mae_centered"]), 4),
        "ecoli_iqr": round(float(ps["ECOLI"]["iqr"]), 4),
        "ecoli_cv": round(float(ps["ECOLI"]["median_cv_pct"]), 3),
        "q1_slope": round(float(q1.get("anchored_slope", float("nan"))), 4),
        "q1_cv": round(float(q1.get("median_cv_pct", float("nan"))), 3),
        "q5_slope": round(float(q5.get("anchored_slope", float("nan"))), 4),
        "q5_cv": round(float(q5.get("median_cv_pct", float("nan"))), 3),
        "de_fc_auroc": round(float(res["de_abs_fc"]["auroc"]), 4),
        "de_fc_tpr_1pct_fdp": round(float(res["de_abs_fc"]["tpr_fdp1pct"]), 4),
        "de_fc_min_fdp": round(float(res["de_abs_fc"]["min_fdp"]), 4),
        "de_fc_tpr_1pct_fpr": round(float(res["de_abs_fc"]["tpr_fpr1pct"]), 4),
        "de_t_auroc": round(float(res["de_welch_t"]["auroc"]), 4),
        "de_t_tpr_1pct_fdp": round(float(res["de_welch_t"]["tpr_fdp1pct"]), 4),
        "de_t_tpr_1pct_fpr": round(float(res["de_welch_t"]["tpr_fpr1pct"]), 4),
        "bh01_tpr": round(float((res.get("de_bh_welch") or {}).get("bh01_tpr", float("nan"))), 4),
        "bh01_emp_fdp": round(float((res.get("de_bh_welch") or {}).get("bh01_fdp", float("nan"))), 4),
        "bh05_tpr": round(float((res.get("de_bh_welch") or {}).get("bh05_tpr", float("nan"))), 4),
        "bh05_emp_fdp": round(float((res.get("de_bh_welch") or {}).get("bh05_fdp", float("nan"))), 4),
        "quintile_mode": str(res.get("quintile_mode", "per_tool")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ImmeDIAte 3-Species HYE Ground-Truth Quantitative Accuracy & Ratio-Compression Auditor"
    )
    parser.add_argument("--fasta", default=None, help="Combined reviewed HYE UniProt FASTA path")
    parser.add_argument("--human-fasta", default=None, help="Optional separate Human FASTA")
    parser.add_argument("--yeast-fasta", default=None, help="Optional separate Yeast FASTA")
    parser.add_argument("--ecoli-fasta", default=None, help="Optional separate E. coli FASTA")
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        help="Method specification as LABEL=PATH_TO_PG_MATRIX_TSV (repeatable for head-to-head comparison)",
    )
    parser.add_argument("--rtdia-pg", default=None, help="Convenience alias for --method RT-GPU-DIA=PATH")
    parser.add_argument("--diann-pg", default=None, help="Convenience alias for --method DIA-NN=PATH")
    parser.add_argument("--cond-a-regex", default="E10H50Y40", help="Regex matching Condition A runs (default E10H50Y40)")
    parser.add_argument("--cond-b-regex", default="E40H50Y10", help="Regex matching Condition B runs (default E40H50Y10)")
    parser.add_argument("--true-human", type=float, default=0.0, help="Expected log2(A/B) for Human (default 0.0)")
    parser.add_argument("--true-yeast", type=float, default=2.0, help="Expected log2(A/B) for Yeast (default +2.0)")
    parser.add_argument("--true-ecoli", type=float, default=-2.0, help="Expected log2(A/B) for E. coli (default -2.0)")
    parser.add_argument(
        "--min-reps",
        type=int,
        default=2,
        help="Minimum valid replicates in EACH condition to compute log2FC (default 2)",
    )
    parser.add_argument("--tsv-out", default=None, help="Optional summary TSV output path")
    parser.add_argument("--json-out", default=None, help="Optional detailed JSON output path")
    parser.add_argument(
        "--strict-common-quant",
        action="store_true",
        help="Restrict SHARED_ONLY & paired CIs strictly to proteins jointly quantified (>=min-reps/cond) by EVERY method",
    )
    parser.add_argument("--manifest-out", default=None, help="Optional TSV listing shared-set PG IDs, species, and consensus Q1..Q5 bins")
    args = parser.parse_args()

    methods: List[Tuple[str, Path]] = []
    if args.rtdia_pg:
        methods.append(("RT-GPU-DIA", Path(args.rtdia_pg)))
    if args.diann_pg:
        methods.append(("DIA-NN", Path(args.diann_pg)))
    for spec in args.method:
        if "=" not in spec:
            raise ValueError(f"--method must be LABEL=PATH, got {spec!r}")
        lbl, pth = spec.split("=", 1)
        methods.append((lbl.strip(), Path(pth.strip())))
    if not methods:
        raise ValueError("Provide at least one --method LABEL=PATH (or --rtdia-pg / --diann-pg).")

    acc_to_sp = load_species_accession_map(
        combined_fasta=Path(args.fasta) if args.fasta else None,
        human_fasta=Path(args.human_fasta) if args.human_fasta else None,
        yeast_fasta=Path(args.yeast_fasta) if args.yeast_fasta else None,
        ecoli_fasta=Path(args.ecoli_fasta) if args.ecoli_fasta else None,
    )
    sp_counts = {sp: sum(1 for v in acc_to_sp.values() if v == sp) for sp in SPECIES_ORDER}
    true_fc = {"HUMAN": args.true_human, "YEAST": args.true_yeast, "ECOLI": args.true_ecoli}

    print("=== RT-GPU-DIA 3-Species HYE Ground-Truth Quantitative Audit ===")
    print(
        f"[FASTA] Accessions mapped: HUMAN={sp_counts['HUMAN']:,}, YEAST={sp_counts['YEAST']:,}, "
        f"ECOLI={sp_counts['ECOLI']:,}"
    )
    print(
        f"[Design] CondA=/{args.cond_a_regex}/ vs CondB=/{args.cond_b_regex}/ | "
        f"Ground-Truth log2(A/B): HUMAN={true_fc['HUMAN']:+.2f}, YEAST={true_fc['YEAST']:+.2f}, "
        f"ECOLI={true_fc['ECOLI']:+.2f} | min_reps={args.min_reps}"
    )

    all_reports: Dict[str, Dict[str, object]] = {"full_matrix": {}, "shared_proteins": {}}
    summary_rows: List[Dict[str, object]] = []
    pg_sets: List[Set[str]] = []

    for lbl, pth in methods:
        res_full = evaluate_hye_pg_matrix(
            pth,
            acc_to_sp,
            cond_a_regex=args.cond_a_regex,
            cond_b_regex=args.cond_b_regex,
            true_fc=true_fc,
            min_reps_per_cond=args.min_reps,
        )
        all_reports["full_matrix"][lbl] = res_full
        _print_method_report(lbl, "FULL_MATRIX", res_full)
        summary_rows.append(_flatten_summary_row(lbl, "FULL_MATRIX", res_full))

        pg_names_i, _, _, _, _ = load_pg_matrix_for_hye(pth, args.cond_a_regex, args.cond_b_regex)
        pg_sets.append(set(pg_names_i))

    # Strictly Shared-Protein Head-to-Head (eliminates survivor bias when >= 2 methods supplied)
    if len(methods) >= 2:
        shared_pgs = set.intersection(*pg_sets)
        if args.strict_common_quant:
            # Further intersect to proteins jointly quantified (>=min_reps/cond) in EVERY supplied method
            joint_quant_sets: List[Set[str]] = []
            for _, pth in methods:
                pns_q, ma_q, mb_q, _, _ = load_pg_matrix_for_hye(pth, args.cond_a_regex, args.cond_b_regex)
                ok_a = (np.isfinite(ma_q) & (ma_q > 0.0)).sum(axis=1) >= args.min_reps
                ok_b = (np.isfinite(mb_q) & (mb_q > 0.0)).sum(axis=1) >= args.min_reps
                joint_quant_sets.append(
                    {pns_q[i] for i in np.flatnonzero(ok_a & ok_b) if classify_hye_protein_group(pns_q[i], acc_to_sp) in SPECIES_ORDER}
                )
            shared_pgs = set.intersection(shared_pgs, *joint_quant_sets)
        cons_q_map = build_consensus_abundance_quintiles(
            methods,
            shared_pgs,
            acc_to_sp,
            cond_a_regex=args.cond_a_regex,
            cond_b_regex=args.cond_b_regex,
        )
        import hashlib

        sorted_shared = sorted(shared_pgs)
        set_sha = hashlib.sha256("\n".join(sorted_shared).encode("utf-8")).hexdigest()[:16]
        scope_tag = "STRICT_COMMON_QUANT" if args.strict_common_quant else "SHARED_ONLY"
        print(
            f"\n=== STRICTLY SHARED PROTEINS HEAD-TO-HEAD "
            f"(n = {len(shared_pgs):,} PGs [{scope_tag}, sha256={set_sha}]; Fixed Consensus Q1..Q5 across all tools) ==="
        )
        if args.manifest_out:
            man_p = Path(args.manifest_out)
            man_p.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                {
                    "Protein.Group": sorted_shared,
                    "Species": [classify_hye_protein_group(pg, acc_to_sp) for pg in sorted_shared],
                    "Consensus.Quintile": [int(cons_q_map.get(pg, 0)) for pg in sorted_shared],
                }
            ).write_csv(man_p, separator="\t")
            print(f"[Saved] Shared-set membership manifest (sha256={set_sha}) -> {man_p}")
        for lbl, pth in methods:
            res_sh = evaluate_hye_pg_matrix(
                pth,
                acc_to_sp,
                cond_a_regex=args.cond_a_regex,
                cond_b_regex=args.cond_b_regex,
                true_fc=true_fc,
                min_reps_per_cond=args.min_reps,
                restrict_pg_set=shared_pgs,
                fixed_quintile_map=(cons_q_map if cons_q_map else None),
            )
            all_reports["shared_proteins"][lbl] = res_sh
            _print_method_report(lbl, scope_tag, res_sh)
            summary_rows.append(_flatten_summary_row(lbl, scope_tag, res_sh))

        # Paired 1,000-resample bootstrap 95% CIs vs reference method (preferring DIA-NN HighAcc / DIA-NN if present)
        ref_lbl, ref_pth = methods[-1]
        for lbl_c, pth_c in methods:
            if "highacc" in lbl_c.lower() or "high_acc" in lbl_c.lower():
                ref_lbl, ref_pth = lbl_c, pth_c
                break
        else:
            for lbl_c, pth_c in methods:
                if "diann" in lbl_c.lower():
                    ref_lbl, ref_pth = lbl_c, pth_c
                    break
        paired_diffs: Dict[str, Dict[str, float]] = {}
        print(f"\n=== PAIRED PROTEIN-LEVEL BOOTSTRAP 95% CI (n_boot=1,000; Method minus {ref_lbl}) ===")
        for lbl, pth in methods:
            if lbl == ref_lbl:
                continue
            pd = compute_paired_bootstrap_diff(
                pth,
                ref_pth,
                shared_pgs,
                acc_to_sp,
                cond_a_regex=args.cond_a_regex,
                cond_b_regex=args.cond_b_regex,
                true_fc=true_fc,
                min_reps_per_cond=args.min_reps,
                n_boot=1000,
                fixed_quintile_map=(cons_q_map if cons_q_map else None),
            )
            if pd:
                paired_diffs[f"{lbl}_vs_{ref_lbl}"] = pd
                q1_s = (
                    f" | ΔQ1Slp={pd['d_q1_slope']:+.4f} [{pd['d_q1_slope_lo']:+.4f}..{pd['d_q1_slope_hi']:+.4f}]"
                    if "d_q1_slope" in pd
                    else ""
                )
                print(
                    f"  {lbl:<18} - {ref_lbl:<15} (n={pd['n_paired']:,}) | "
                    f"ΔSlope={pd['d_slope']:+.4f} [{pd['d_slope_lo']:+.4f}..{pd['d_slope_hi']:+.4f}]"
                    f"{q1_s} | "
                    f"ΔCV={pd['d_cv_pp']:+.2f}pp [{pd['d_cv_lo']:+.2f}..{pd['d_cv_hi']:+.2f}] | "
                    f"ΔH_MAE={pd['d_hmae']:+.4f} [{pd['d_hmae_lo']:+.4f}..{pd['d_hmae_hi']:+.4f}] | "
                    f"ΔY_MAE={pd['d_ymae']:+.4f} [{pd['d_ymae_lo']:+.4f}..{pd['d_ymae_hi']:+.4f}] | "
                    f"ΔE_MAE={pd['d_emae']:+.4f} [{pd['d_emae_lo']:+.4f}..{pd['d_emae_hi']:+.4f}]"
                )
        all_reports["paired_bootstrap_diffs"] = paired_diffs
        all_reports["shared_set_sha256"] = set_sha

    if args.tsv_out:
        out_p = Path(args.tsv_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(summary_rows).write_csv(out_p, separator="\t")
        print(f"\n[Saved] HYE summary table -> {out_p}")
    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"[Saved] HYE detailed JSON -> {out_j}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
