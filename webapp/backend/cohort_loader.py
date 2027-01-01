# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
High-speed read-only Cohort Result Loader & Quantitative Matrix Analytics Engine.

Consumes standard RT-GPU-DIA / ImmeDIAte output directories (`pg_matrix.tsv`, `pr_matrix.tsv`,
`qc_summary.tsv`, `library_index.parquet`, `gpuquant/*.gpuquant`, and optional `.csrbin` /
spectral library `.parquet`) using Polars + PyArrow + NumPy on CPU with zero GPU requirement.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from qc_plugin.causal_qc import SafetyCircuitBreaker, diagnose_run_causal_qc

from .config import AppConfig, LocalStateStore


def _cohort_id_for_path(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


def infer_condition_group(run_name: str) -> str:
    """Heuristically infer sample condition group by stripping replicate suffix (e.g. `_R1`, `_Rep2`, `_01`)."""
    s = run_name.strip()
    patterns = [
        r"[_\-\s]+(?:rep|r|run|inj|bio|tech)[_\-]?0*\d+$",
        r"[_\-\s]+0*\d+$",
    ]
    for pat in patterns:
        out = re.sub(pat, "", s, flags=re.IGNORECASE)
        if out and out != s:
            return out
    return "All"


def _read_gpuquant_footer_fast(gq_path: Path) -> Dict[str, Any]:
    """Read self-contained JSON metadata from `.gpuquant` Parquet footer in < 1 ms."""
    try:
        schema = pq.read_schema(gq_path)
        meta = schema.metadata or {}
        raw = meta.get(b"rtdia_run_metadata")
        if raw:
            return json.loads(raw.decode("utf-8"))
    except Exception:
        pass
    return {}


def _normal_two_sided_p(t_stat: np.ndarray, df: np.ndarray) -> np.ndarray:
    """
    Accurate dependency-free two-sided Student-t p-value approximation (no SciPy required!).
    Uses Abramowitz & Stegun / Hill's Cornish-Fisher normal mapping for df >= 2, accurate
    to < 1e-3 across typical proteomics volcano ranges.
    """
    abs_t = np.abs(t_stat)
    df_safe = np.maximum(df, 1.0)
    # Transform t -> approximate standard normal z (Wallace / Bailey transform)
    # Exact for df -> inf; highly accurate for df >= 3
    a = df_safe - 0.5
    b = 48.0 * a * a
    z_sq = a * np.log1p((abs_t * abs_t) / df_safe)
    z = np.sqrt(np.maximum(z_sq, 0.0)) * (
        1.0 + (z_sq + 3.0) / b - (4.0 * z_sq * z_sq + 33.0 * z_sq + 240.0) / (10.0 * b * b)
    )
    # Two-sided normal p = erfc(z / sqrt(2))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    out = np.array([math.erfc(float(val) * inv_sqrt2) if np.isfinite(val) else 1.0 for val in z], dtype=np.float64)
    return np.clip(out, 1e-300, 1.0)


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty((n,), dtype=np.float64)
    out[order] = q
    return out


@dataclass
class CohortArtifactPaths:
    cohort_id: str
    root_dir: Path
    label: str
    pg_matrix_path: Optional[Path]
    pr_matrix_path: Optional[Path]
    qc_summary_path: Optional[Path]
    staver_pg_path: Optional[Path]
    library_index_path: Optional[Path]
    speclib_path: Optional[Path]
    gpuquant_map: Dict[str, Path]
    csrbin_map: Dict[str, Path]


class LoadedCohort:
    """In-memory cached analytical view over a single cohort directory."""

    def __init__(
        self,
        paths: CohortArtifactPaths,
        state_store: LocalStateStore,
    ):
        self.paths = paths
        self.state_store = state_store
        self.cohort_key = str(paths.root_dir.resolve())

        self.pg_df: Optional[pl.DataFrame] = None
        self.pr_df: Optional[pl.DataFrame] = None
        self.qc_df: Optional[pl.DataFrame] = None
        self.lib_idx_df: Optional[pl.DataFrame] = None

        self.run_names: List[str] = []
        self.pg_ids: np.ndarray = np.array([], dtype=object)
        self.pg_genes: np.ndarray = np.array([], dtype=object)
        self.pg_mat: np.ndarray = np.zeros((0, 0), dtype=np.float64)  # linear intensity
        self.pg_log2: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.pg_prec_counts: Dict[str, int] = {}

        self.pr_ids: np.ndarray = np.array([], dtype=object)
        self.pr_pgs: np.ndarray = np.array([], dtype=object)
        self.pr_genes: np.ndarray = np.array([], dtype=object)
        self.pr_mat: np.ndarray = np.zeros((0, 0), dtype=np.float64)

        self._gpuquant_footers: Dict[str, Dict[str, Any]] = {}
        self._load_core_tables()

    def _load_core_tables(self) -> None:
        # 1. Load PG Matrix
        if self.paths.pg_matrix_path and self.paths.pg_matrix_path.is_file():
            self.pg_df = pl.read_csv(self.paths.pg_matrix_path, separator="\t", infer_schema_length=2000)
            meta_cols = {
                "Protein.Group",
                "Genes",
                "Protein.Ids",
                "Protein.Names",
                "First.Protein.Description",
                "N.Sequences",
                "N.Proteotypic.Sequences",
                "Reporting.Tier",
            }
            self.run_names = [c for c in self.pg_df.columns if c not in meta_cols]
            self.pg_ids = np.asarray(
                self.pg_df["Protein.Group"].cast(pl.String).fill_null("").to_list(), dtype=object
            )
            if "Genes" in self.pg_df.columns:
                self.pg_genes = np.asarray(
                    self.pg_df["Genes"].cast(pl.String).fill_null("").to_list(), dtype=object
                )
            else:
                self.pg_genes = np.full((len(self.pg_ids),), "", dtype=object)

            if self.run_names:
                num_df = self.pg_df.select(
                    [pl.col(c).cast(pl.Float64, strict=False) for c in self.run_names]
                )
                self.pg_mat = num_df.to_numpy().astype(np.float64, copy=False)
                self.pg_mat = np.where(np.isfinite(self.pg_mat) & (self.pg_mat > 0.0), self.pg_mat, np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    self.pg_log2 = np.log2(self.pg_mat)

        # 2. Load PR Matrix
        if self.paths.pr_matrix_path and self.paths.pr_matrix_path.is_file():
            self.pr_df = pl.read_csv(self.paths.pr_matrix_path, separator="\t", infer_schema_length=2000)
            meta_cols_pr = {"Precursor.Id", "Protein.Group", "Genes"}
            if not self.run_names:
                self.run_names = [c for c in self.pr_df.columns if c not in meta_cols_pr]
            self.pr_ids = np.asarray(
                self.pr_df["Precursor.Id"].cast(pl.String).fill_null("").to_list(), dtype=object
            )
            self.pr_pgs = np.asarray(
                self.pr_df["Protein.Group"].cast(pl.String).fill_null("").to_list(), dtype=object
            )
            self.pr_genes = (
                np.asarray(self.pr_df["Genes"].cast(pl.String).fill_null("").to_list(), dtype=object)
                if "Genes" in self.pr_df.columns
                else np.full((len(self.pr_ids),), "", dtype=object)
            )
            pr_run_cols = [c for c in self.run_names if c in self.pr_df.columns]
            if pr_run_cols:
                self.pr_mat = (
                    self.pr_df.select([pl.col(c).cast(pl.Float64, strict=False) for c in pr_run_cols])
                    .to_numpy()
                    .astype(np.float64, copy=False)
                )
                self.pr_mat = np.where(np.isfinite(self.pr_mat) & (self.pr_mat > 0.0), self.pr_mat, np.nan)

            # Count precursors per protein group
            counts: Dict[str, int] = {}
            for pg in self.pr_pgs:
                counts[pg] = counts.get(pg, 0) + 1
            self.pg_prec_counts = counts

        if not self.run_names and self.paths.gpuquant_map:
            self.run_names = sorted(self.paths.gpuquant_map.keys())

        # 3. Load QC summary TSV if present
        if self.paths.qc_summary_path and self.paths.qc_summary_path.is_file():
            try:
                self.qc_df = pl.read_csv(self.paths.qc_summary_path, separator="\t", infer_schema_length=1000)
            except Exception:
                self.qc_df = None

        # 4. Load library_index.parquet if present
        if self.paths.library_index_path and self.paths.library_index_path.is_file():
            try:
                self.lib_idx_df = pl.read_parquet(self.paths.library_index_path)
            except Exception:
                self.lib_idx_df = None

        # 5. Read all .gpuquant Parquet footers (< 1 ms each)
        for rname, gq_p in self.paths.gpuquant_map.items():
            self._gpuquant_footers[rname] = _read_gpuquant_footer_fast(gq_p)

    # ------------------------------------------------------------------
    # Sample Groups
    # ------------------------------------------------------------------
    def get_sample_groups(self) -> Dict[str, str]:
        saved = self.state_store.get_groups(self.cohort_key)
        out: Dict[str, str] = {}
        for r in self.run_names:
            if saved and r in saved and saved[r]:
                out[r] = str(saved[r])
            else:
                out[r] = infer_condition_group(r)
        return out

    def set_sample_groups(self, groups: Dict[str, str]) -> Dict[str, str]:
        cleaned = {r: str(groups.get(r, infer_condition_group(r))).strip() or "All" for r in self.run_names}
        self.state_store.set_groups(self.cohort_key, cleaned)
        return cleaned

    # ------------------------------------------------------------------
    # Overview & Run QC
    # ------------------------------------------------------------------
    def get_overview(self) -> Dict[str, Any]:
        groups = self.get_sample_groups()
        n_runs = len(self.run_names)
        n_pg = len(self.pg_ids)
        n_pr = len(self.pr_ids)

        if self.pg_mat.size > 0:
            valid_pg = np.isfinite(self.pg_mat)
            completeness = float(valid_pg.mean())
            per_run_pg = valid_pg.sum(axis=0).astype(int)
        else:
            completeness = 0.0
            per_run_pg = np.zeros((n_runs,), dtype=int)

        if self.pr_mat.size > 0:
            per_run_pr = np.isfinite(self.pr_mat).sum(axis=0).astype(int)
        else:
            per_run_pr = np.zeros((n_runs,), dtype=int)

        # Build QC map from qc_summary.tsv if present
        qc_by_run: Dict[str, Dict[str, Any]] = {}
        if self.qc_df is not None and "run_stem" in self.qc_df.columns:
            for row in self.qc_df.to_dicts():
                qc_by_run[str(row["run_stem"])] = row

        # Synthesize / enrich run QC rows with .gpuquant footer telemetry & FAIMS causal QC
        cb = SafetyCircuitBreaker(max_reinject_per_vial=1, consecutive_missed_limit=2)
        rolling_pg: List[int] = []
        rolling_bg: List[float] = []
        rolling_grad: List[float] = []

        runs_out: List[Dict[str, Any]] = []
        n_healthy = 0

        for idx, rname in enumerate(self.run_names):
            qrow = qc_by_run.get(rname, {})
            footer = self._gpuquant_footers.get(rname, {})
            cal = footer.get("calibration", {}) if isinstance(footer, dict) else {}
            tel = footer.get("telemetry", {}) if isinstance(footer, dict) else {}

            n_pg_r = int(qrow.get("n_proteins_1pct", per_run_pg[idx] if idx < len(per_run_pg) else 0))
            n_pr_r = int(qrow.get("n_precursors_1pct", per_run_pr[idx] if idx < len(per_run_pr) else 0))
            rt_mad = float(qrow.get("rt_mad_sec", cal.get("rt_mad_sec", 0.0)) or 0.0)
            ms2_ppm = float(qrow.get("ms2_ppm_bias", cal.get("ms2_ppm_bias", 0.0)) or 0.0)
            ms1_ppm = float(qrow.get("ms1_ppm_bias", cal.get("ms1_ppm_bias", 0.0)) or 0.0)
            peg_score = float(qrow.get("peg_comb_score", tel.get("peg_comb_score", 0.0)) or 0.0)
            pre_bg = float(tel.get("pre_grad_bg_tic_mean", 0.0) or 0.0)
            grad_tic = float(tel.get("grad_tic_mean", 0.0) or 0.0)
            pct_max_iit = float(tel.get("pct_ms1_at_max_iit", 0.0) or 0.0)
            fwhm_sec = float(cal.get("empirical_fwhm_sec", 0.0) or 0.0)

            qc_fault = str(qrow.get("qc_fault", "") or "")
            qc_action = str(qrow.get("qc_action", "") or "")
            qc_reason = ""
            if not qc_fault:
                ref_pg = int(np.median(rolling_pg)) if rolling_pg else max(n_pg_r, 1)
                ref_bg = float(np.median(rolling_bg)) if rolling_bg else max(pre_bg, 1.0)
                ref_grad = float(np.median(rolling_grad)) if rolling_grad else max(grad_tic, 1.0)
                diag = diagnose_run_causal_qc(
                    run_name=rname,
                    vial_position=f"Run-{idx + 1:02d}",
                    is_blank_sample=("blank" in rname.lower()),
                    n_proteins_1pct=n_pg_r,
                    baseline_expected_proteins=ref_pg,
                    pre_grad_bg_tic=pre_bg if pre_bg > 0 else ref_bg,
                    rolling_ref_pre_grad_bg_tic=ref_bg,
                    grad_tic_mean=grad_tic if grad_tic > 0 else ref_grad,
                    rolling_ref_grad_tic_mean=ref_grad,
                    pct_ms1_at_max_iit=pct_max_iit,
                    peg_comb_score=peg_score,
                    circuit_breaker=cb,
                )
                qc_fault = diag.fault.value
                qc_action = diag.action.value
                qc_reason = diag.reason
            if qc_fault in ("NORMAL", "HEALTHY"):
                qc_fault = "NORMAL"
                n_healthy += 1
                rolling_pg.append(n_pg_r)
                if pre_bg > 0:
                    rolling_bg.append(pre_bg)
                if grad_tic > 0:
                    rolling_grad.append(grad_tic)

            gq_p = self.paths.gpuquant_map.get(rname)
            gq_mb = float(qrow.get("gpuquant_mb", round(gq_p.stat().st_size / (1024 * 1024), 2) if gq_p and gq_p.exists() else 0.0))

            runs_out.append(
                {
                    "run_name": rname,
                    "group": groups.get(rname, "All"),
                    "n_proteins": int(per_run_pg[idx]) if idx < len(per_run_pg) else n_pg_r,
                    "n_precursors": int(per_run_pr[idx]) if idx < len(per_run_pr) else n_pr_r,
                    "n_proteins_1pct": n_pg_r,
                    "n_precursors_1pct": n_pr_r,
                    "missing_pct": round(100.0 * (1.0 - (per_run_pg[idx] / max(1, n_pg))), 2) if n_pg else 0.0,
                    "decode_s": float(qrow.get("decode_s", 0.0) or 0.0),
                    "stage1_total_s": float(qrow.get("stage1_total_s", 0.0) or 0.0),
                    "ms2_kernel_ms": float(qrow.get("ms2_kernel_ms", 0.0) or 0.0),
                    "rt_mad_sec": round(rt_mad, 3),
                    "ms2_ppm_bias": round(ms2_ppm, 3),
                    "ms1_ppm_bias": round(ms1_ppm, 3),
                    "peg_comb_score": round(peg_score, 4),
                    "pre_grad_bg_tic": pre_bg,
                    "grad_tic_mean": grad_tic,
                    "pct_ms1_at_max_iit": round(pct_max_iit, 3),
                    "empirical_fwhm_sec": round(fwhm_sec, 2),
                    "gpuquant_mb": gq_mb,
                    "qc_fault": qc_fault,
                    "qc_action": qc_action or "GREEN_CONTINUE",
                    "qc_reason": qc_reason,
                    "has_gpuquant": rname in self.paths.gpuquant_map,
                    "has_csrbin": rname in self.paths.csrbin_map,
                }
            )

        # Compute quick median replicate CV%
        cv_summary = self.get_cv_distribution()

        return {
            "cohort_id": self.paths.cohort_id,
            "label": self.paths.label,
            "root_dir": str(self.paths.root_dir),
            "artifacts": {
                "pg_matrix": self.paths.pg_matrix_path.name if self.paths.pg_matrix_path else None,
                "pr_matrix": self.paths.pr_matrix_path.name if self.paths.pr_matrix_path else None,
                "qc_summary": self.paths.qc_summary_path.name if self.paths.qc_summary_path else None,
                "staver_pg": self.paths.staver_pg_path.name if self.paths.staver_pg_path else None,
                "library_index": self.paths.library_index_path.name if self.paths.library_index_path else None,
                "speclib": str(self.paths.speclib_path) if self.paths.speclib_path else None,
                "n_gpuquant": len(self.paths.gpuquant_map),
                "n_csrbin": len(self.paths.csrbin_map),
                "tier1_explain_ready": bool(self.paths.gpuquant_map),
                "tier2_xic_ready": bool(self.paths.csrbin_map and self.paths.speclib_path),
            },
            "kpis": {
                "n_runs": n_runs,
                "n_proteins": n_pg,
                "n_precursors": n_pr,
                "matrix_completeness_pct": round(100.0 * completeness, 2),
                "median_cv_pct": cv_summary["overall_median_cv_pct"],
                "n_healthy_runs": n_healthy,
                "n_groups": len(set(groups.values())),
            },
            "groups": groups,
            "unique_groups": sorted(set(groups.values())),
            "runs": runs_out,
        }

    # ------------------------------------------------------------------
    # Matrix Analytics: Correlation, Quantiles, PCA, CV%, Volcano
    # ------------------------------------------------------------------
    def get_matrix_analytics(self) -> Dict[str, Any]:
        groups = self.get_sample_groups()
        n_runs = len(self.run_names)
        if self.pg_log2.size == 0 or n_runs == 0:
            return {
                "run_names": self.run_names,
                "groups": groups,
                "correlation_matrix": [],
                "intensity_quantiles": [],
                "pca": {"points": [], "explained_variance_pct": [0.0, 0.0]},
                "cv": self.get_cv_distribution(),
            }

        # 1. Pairwise Pearson R on log2 protein intensities
        corr = np.full((n_runs, n_runs), np.nan, dtype=np.float64)
        for i in range(n_runs):
            corr[i, i] = 1.0
            xi = self.pg_log2[:, i]
            for j in range(i + 1, n_runs):
                xj = self.pg_log2[:, j]
                ok = np.isfinite(xi) & np.isfinite(xj)
                if int(ok.sum()) >= 5:
                    a = xi[ok] - xi[ok].mean()
                    b = xj[ok] - xj[ok].mean()
                    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
                    r = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
                else:
                    r = 0.0
                corr[i, j] = r
                corr[j, i] = r

        # 2. Per-run log2 intensity quantiles for boxplot
        quantiles_out: List[Dict[str, Any]] = []
        for i, rname in enumerate(self.run_names):
            col = self.pg_log2[:, i]
            ok = col[np.isfinite(col)]
            if len(ok) >= 5:
                q05, q25, q50, q75, q95 = np.percentile(ok, [5, 25, 50, 75, 95])
                quantiles_out.append(
                    {
                        "run_name": rname,
                        "group": groups.get(rname, "All"),
                        "q05": round(float(q05), 3),
                        "q25": round(float(q25), 3),
                        "median": round(float(q50), 3),
                        "q75": round(float(q75), 3),
                        "q95": round(float(q95), 3),
                        "n_detected": int(len(ok)),
                        "missing_pct": round(100.0 * (1.0 - len(ok) / max(1, len(col))), 2),
                    }
                )
            else:
                quantiles_out.append(
                    {
                        "run_name": rname,
                        "group": groups.get(rname, "All"),
                        "q05": 0.0,
                        "q25": 0.0,
                        "median": 0.0,
                        "q75": 0.0,
                        "q95": 0.0,
                        "n_detected": int(len(ok)),
                        "missing_pct": 100.0,
                    }
                )

        # 3. PCA via SVD on proteins with >= 50% presence (row-median imputed)
        pca_out = self._compute_pca(groups)
        cv_out = self.get_cv_distribution()

        return {
            "run_names": self.run_names,
            "groups": groups,
            "correlation_matrix": [[round(float(v), 4) if np.isfinite(v) else 0.0 for v in row] for row in corr],
            "intensity_quantiles": quantiles_out,
            "pca": pca_out,
            "cv": cv_out,
        }

    def _compute_pca(self, groups: Dict[str, str]) -> Dict[str, Any]:
        n_pg, n_runs = self.pg_log2.shape
        if n_runs < 2 or n_pg < 3:
            return {"points": [], "explained_variance_pct": [0.0, 0.0]}

        valid = np.isfinite(self.pg_log2)
        keep = valid.sum(axis=1) >= max(2, int(math.ceil(0.5 * n_runs)))
        if int(keep.sum()) < 3:
            keep = valid.sum(axis=1) >= 2
        if int(keep.sum()) < 3:
            return {"points": [], "explained_variance_pct": [0.0, 0.0]}

        sub = self.pg_log2[keep].copy()  # [P, R]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            row_med = np.nanmedian(sub, axis=1)
        inds = np.where(~np.isfinite(sub))
        sub[inds] = np.take(row_med, inds[0])

        # Samples as rows [R, P], zero-centered per protein
        X = sub.T
        X = X - X.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(X, full_matrices=False)
        var = (s ** 2)
        total_var = float(var.sum()) if var.size else 0.0
        exp_pct = [
            round(100.0 * float(var[k]) / total_var, 2) if (k < len(var) and total_var > 1e-12) else 0.0
            for k in range(2)
        ]
        coords = u[:, :2] * s[:2]
        points = []
        for idx, rname in enumerate(self.run_names):
            points.append(
                {
                    "run_name": rname,
                    "group": groups.get(rname, "All"),
                    "pc1": round(float(coords[idx, 0]), 4) if coords.shape[1] >= 1 else 0.0,
                    "pc2": round(float(coords[idx, 1]), 4) if coords.shape[1] >= 2 else 0.0,
                }
            )
        return {
            "points": points,
            "explained_variance_pct": exp_pct,
            "n_features_used": int(sub.shape[0]),
        }

    def get_cv_distribution(self) -> Dict[str, Any]:
        groups = self.get_sample_groups()
        by_group: Dict[str, List[int]] = {}
        for idx, rname in enumerate(self.run_names):
            by_group.setdefault(groups.get(rname, "All"), []).append(idx)

        group_summaries: List[Dict[str, Any]] = []
        all_cvs: List[np.ndarray] = []

        edges = np.linspace(0.0, 50.0, 26)  # 2% bins up to 50%
        hist_by_group: Dict[str, List[int]] = {}

        if self.pg_mat.size > 0:
            for gname, cols in sorted(by_group.items()):
                if len(cols) < 2:
                    continue
                sub = self.pg_mat[:, cols]
                cnt = np.isfinite(sub).sum(axis=1)
                elig = cnt >= 2
                if not elig.any():
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    means = np.nanmean(sub[elig], axis=1)
                    stds = np.nanstd(sub[elig], axis=1, ddof=1)
                cvs = 100.0 * stds / np.maximum(means, 1e-12)
                cvs = cvs[np.isfinite(cvs)]
                if len(cvs) == 0:
                    continue
                all_cvs.append(cvs)
                counts_bin, _ = np.histogram(np.clip(cvs, 0.0, 49.99), bins=edges)
                hist_by_group[gname] = [int(x) for x in counts_bin]
                group_summaries.append(
                    {
                        "group": gname,
                        "n_runs": len(cols),
                        "n_proteins": int(len(cvs)),
                        "median_cv_pct": round(float(np.median(cvs)), 2),
                        "pct_under_20": round(100.0 * float((cvs < 20.0).mean()), 1),
                        "pct_under_10": round(100.0 * float((cvs < 10.0).mean()), 1),
                    }
                )

        overall_med = (
            round(float(np.median(np.concatenate(all_cvs))), 2) if all_cvs else 0.0
        )
        return {
            "overall_median_cv_pct": overall_med,
            "bin_edges": [round(float(e), 1) for e in edges],
            "groups": group_summaries,
            "hist_by_group": hist_by_group,
        }

    def compute_volcano(
        self,
        group_a: str,
        group_b: str,
        fc_threshold: float = 0.585,
        fdr_threshold: float = 0.05,
    ) -> Dict[str, Any]:
        """Vectorized Welch t-test (group_b vs group_a) + BH FDR for Volcano Plot."""
        groups = self.get_sample_groups()
        cols_a = [i for i, r in enumerate(self.run_names) if groups.get(r) == group_a]
        cols_b = [i for i, r in enumerate(self.run_names) if groups.get(r) == group_b]

        if len(cols_a) < 2 or len(cols_b) < 2 or self.pg_log2.size == 0:
            return {
                "group_a": group_a,
                "group_b": group_b,
                "n_runs_a": len(cols_a),
                "n_runs_b": len(cols_b),
                "fc_threshold": fc_threshold,
                "fdr_threshold": fdr_threshold,
                "n_up": 0,
                "n_down": 0,
                "points": [],
                "warning": "Need at least 2 runs in each selected group for Welch t-test.",
            }

        sub_a = self.pg_log2[:, cols_a]
        sub_b = self.pg_log2[:, cols_b]
        n_a = np.isfinite(sub_a).sum(axis=1)
        n_b = np.isfinite(sub_b).sum(axis=1)
        elig = (n_a >= 2) & (n_b >= 2)
        idx_elig = np.flatnonzero(elig)
        if len(idx_elig) == 0:
            return {
                "group_a": group_a,
                "group_b": group_b,
                "n_runs_a": len(cols_a),
                "n_runs_b": len(cols_b),
                "fc_threshold": fc_threshold,
                "fdr_threshold": fdr_threshold,
                "n_up": 0,
                "n_down": 0,
                "points": [],
            }

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ma = np.nanmean(sub_a[idx_elig], axis=1)
            mb = np.nanmean(sub_b[idx_elig], axis=1)
            va = np.nanvar(sub_a[idx_elig], axis=1, ddof=1)
            vb = np.nanvar(sub_b[idx_elig], axis=1, ddof=1)

        na_f = n_a[idx_elig].astype(np.float64)
        nb_f = n_b[idx_elig].astype(np.float64)
        # Small log2 variance floor (SD ~ 0.01 log2 ~= 0.7% CV) prevents identical-value
        # replicates from producing t=1e6 / -log10(p)=300 outliers that crush the Y-axis.
        var_floor = 1e-4
        se_a = np.maximum(va, var_floor) / na_f
        se_b = np.maximum(vb, var_floor) / nb_f
        se_tot = np.sqrt(se_a + se_b)
        log2fc = mb - ma
        t_stat = log2fc / se_tot

        # Welch-Satterthwaite degrees of freedom
        num_df = (se_a + se_b) ** 2
        den_df = (se_a ** 2) / np.maximum(na_f - 1.0, 1.0) + (se_b ** 2) / np.maximum(nb_f - 1.0, 1.0)
        df = np.where(den_df > 1e-15, num_df / den_df, na_f + nb_f - 2.0)

        pvals = _normal_two_sided_p(t_stat, df)
        qvals = _benjamini_hochberg(pvals)
        neg_log10_p = np.minimum(-np.log10(np.clip(pvals, 1e-50, 1.0)), 50.0)

        points: List[Dict[str, Any]] = []
        n_up = 0
        n_down = 0
        for k, p_idx in enumerate(idx_elig):
            fc = float(log2fc[k])
            qv = float(qvals[k])
            if qv <= fdr_threshold and fc >= fc_threshold:
                reg = "up"
                n_up += 1
            elif qv <= fdr_threshold and fc <= -fc_threshold:
                reg = "down"
                n_down += 1
            else:
                reg = "ns"
            points.append(
                {
                    "protein_group": str(self.pg_ids[p_idx]),
                    "genes": str(self.pg_genes[p_idx]),
                    "log2fc": round(fc, 4),
                    "neg_log10_p": round(float(neg_log10_p[k]), 3),
                    "pval": float(pvals[k]),
                    "qval": round(qv, 5),
                    "mean_a": round(float(ma[k]), 3),
                    "mean_b": round(float(mb[k]), 3),
                    "regulation": reg,
                }
            )

        return {
            "group_a": group_a,
            "group_b": group_b,
            "n_runs_a": len(cols_a),
            "n_runs_b": len(cols_b),
            "fc_threshold": fc_threshold,
            "fdr_threshold": fdr_threshold,
            "n_up": n_up,
            "n_down": n_down,
            "points": points,
        }

    # ------------------------------------------------------------------
    # Protein Search & Detail
    # ------------------------------------------------------------------
    def search_proteins(
        self,
        query: str = "",
        offset: int = 0,
        limit: int = 50,
        sort_by: str = "median_log2",
        descending: bool = True,
    ) -> Dict[str, Any]:
        n_pg = len(self.pg_ids)
        if n_pg == 0:
            return {"total": 0, "items": []}

        q = query.strip().lower()
        n_runs = max(1, len(self.run_names))
        valid = np.isfinite(self.pg_log2)
        det_cnt = valid.sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_log2 = np.nanmedian(self.pg_log2, axis=1)
            mean_lin = np.nanmean(self.pg_mat, axis=1)
            std_lin = np.nanstd(self.pg_mat, axis=1, ddof=1)
        cv_pct = np.where((det_cnt >= 2) & (mean_lin > 0), 100.0 * std_lin / mean_lin, np.nan)

        matched_indices: List[int] = []
        for i in range(n_pg):
            pg_s = str(self.pg_ids[i])
            g_s = str(self.pg_genes[i])
            if not q or (q in pg_s.lower()) or (q in g_s.lower()):
                matched_indices.append(i)

        def _sort_key(i: int) -> Any:
            if sort_by == "genes":
                return str(self.pg_genes[i]).lower()
            if sort_by == "protein_group":
                return str(self.pg_ids[i]).lower()
            if sort_by == "completeness":
                return int(det_cnt[i])
            if sort_by == "n_precursors":
                return int(self.pg_prec_counts.get(str(self.pg_ids[i]), 0))
            if sort_by == "cv_pct":
                v = cv_pct[i]
                return float(v) if np.isfinite(v) else (1e9 if not descending else -1.0)
            v = med_log2[i]
            return float(v) if np.isfinite(v) else -1e9

        matched_indices.sort(key=_sort_key, reverse=descending)
        total = len(matched_indices)
        page = matched_indices[offset : offset + limit]

        items = []
        for i in page:
            pg_s = str(self.pg_ids[i])
            items.append(
                {
                    "protein_group": pg_s,
                    "genes": str(self.pg_genes[i]),
                    "n_precursors": int(self.pg_prec_counts.get(pg_s, 0)),
                    "n_detected_runs": int(det_cnt[i]),
                    "n_total_runs": len(self.run_names),
                    "completeness_pct": round(100.0 * float(det_cnt[i]) / n_runs, 1),
                    "median_log2": round(float(med_log2[i]), 3) if np.isfinite(med_log2[i]) else None,
                    "cv_pct": round(float(cv_pct[i]), 2) if np.isfinite(cv_pct[i]) else None,
                }
            )
        return {"total": total, "offset": offset, "limit": limit, "items": items}

    def get_protein_detail(self, protein_group: str) -> Dict[str, Any]:
        matches = np.flatnonzero(self.pg_ids == protein_group)
        if len(matches) == 0:
            raise KeyError(f"Protein group not found: {protein_group}")
        idx = int(matches[0])
        groups = self.get_sample_groups()

        profile = []
        for r_i, rname in enumerate(self.run_names):
            lin = float(self.pg_mat[idx, r_i]) if r_i < self.pg_mat.shape[1] else float("nan")
            l2 = float(self.pg_log2[idx, r_i]) if r_i < self.pg_log2.shape[1] else float("nan")
            profile.append(
                {
                    "run_name": rname,
                    "group": groups.get(rname, "All"),
                    "intensity": lin if np.isfinite(lin) else None,
                    "log2_intensity": round(l2, 4) if np.isfinite(l2) else None,
                    "has_gpuquant": rname in self.paths.gpuquant_map,
                    "has_csrbin": rname in self.paths.csrbin_map,
                }
            )

        # Gather constituent precursors from pr_matrix + library_index
        lib_pid_map: Dict[str, Dict[str, Any]] = {}
        if self.lib_idx_df is not None and "Precursor.Id" in self.lib_idx_df.columns:
            sub_lib = self.lib_idx_df.filter(pl.col("Protein.Group") == protein_group)
            for row in sub_lib.to_dicts():
                if not row.get("is_decoy", False):
                    lib_pid_map[str(row["Precursor.Id"])] = row

        pr_rows = np.flatnonzero(self.pr_pgs == protein_group) if len(self.pr_pgs) else np.array([], dtype=int)
        precursors_out: List[Dict[str, Any]] = []
        n_runs = max(1, len(self.run_names))
        for pr_i in pr_rows:
            pid_str = str(self.pr_ids[pr_i])
            vals = self.pr_mat[pr_i] if self.pr_mat.size else np.array([])
            ok = np.isfinite(vals)
            det = int(ok.sum())
            med_l2 = round(float(np.median(np.log2(vals[ok]))), 3) if det else None
            lmeta = lib_pid_map.get(pid_str, {})
            run_vals = [
                {
                    "run_name": rname,
                    "log2_intensity": round(float(np.log2(vals[r_i])), 3)
                    if (r_i < len(vals) and np.isfinite(vals[r_i]))
                    else None,
                    "has_gpuquant": rname in self.paths.gpuquant_map,
                    "has_csrbin": rname in self.paths.csrbin_map,
                }
                for r_i, rname in enumerate(self.run_names)
            ]
            precursors_out.append(
                {
                    "precursor_id": int(lmeta["precursor_id"]) if "precursor_id" in lmeta else None,
                    "precursor_str": pid_str,
                    "pred_rt": round(float(lmeta["lib_pred_rt"]), 2) if "lib_pred_rt" in lmeta else None,
                    "proteotypic": bool(lmeta.get("Proteotypic", True)),
                    "n_detected_runs": det,
                    "completeness_pct": round(100.0 * det / n_runs, 1),
                    "median_log2": med_l2,
                    "runs": run_vals,
                }
            )

        precursors_out.sort(key=lambda x: (x["n_detected_runs"], x["median_log2"] or -1e9), reverse=True)

        return {
            "protein_group": protein_group,
            "genes": str(self.pg_genes[idx]),
            "profile": profile,
            "precursors": precursors_out,
        }


class CohortRegistry:
    """Manages loaded cohorts with LRU cache, auto-discovery, and external `.csrbin` / speclib linking."""

    def __init__(self, config: AppConfig, state_store: LocalStateStore):
        self.config = config
        self.state_store = state_store
        self._cache: Dict[str, LoadedCohort] = {}
        self._id_to_path: Dict[str, Path] = {}

        # Pre-register pinned cohorts from local state
        for item in self.state_store.list_pinned():
            p = Path(item["path"])
            if p.is_dir():
                self._id_to_path[item["id"]] = p

    def discover_artifacts(self, directory: Path) -> CohortArtifactPaths:
        resolved = directory.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Cohort directory not found: {resolved}")
        if not self.config.is_path_allowed(resolved):
            raise PermissionError(f"Directory outside allowed roots: {resolved}")

        cid = _cohort_id_for_path(resolved)
        links = self.state_store.get_links(str(resolved))

        pg_files = sorted(
            [p for p in resolved.glob("*.pg_matrix.tsv") if "staver_postprocessed" not in p.name]
        )
        staver_files = sorted(resolved.glob("*.staver_postprocessed.tsv"))
        pr_files = sorted(resolved.glob("*.pr_matrix.tsv"))
        qc_files = sorted(resolved.glob("*.qc_summary.tsv"))
        lib_idx = resolved / "library_index.parquet"

        # Spectral library auto-discovery (rtdia_empirical > predicted_lib > report-lib > any other .parquet)
        speclib: Optional[Path] = None
        if links.get("speclib_path"):
            cand = Path(links["speclib_path"]).expanduser()
            if cand.is_file():
                speclib = cand.resolve()
        if speclib is None:
            for pref in ("rtdia_empirical.parquet", "predicted_lib.parquet", "report-lib.parquet"):
                cand = resolved / pref
                if cand.is_file():
                    speclib = cand
                    break
        if speclib is None:
            others = [p for p in sorted(resolved.glob("*.parquet")) if p.name != "library_index.parquet"]
            if others:
                speclib = others[0]

        # `.gpuquant` map
        gq_dir = resolved / "gpuquant"
        gq_files = sorted(gq_dir.glob("*.gpuquant")) if gq_dir.is_dir() else sorted(resolved.glob("*.gpuquant"))
        gq_map = {p.stem: p for p in gq_files}

        # `.csrbin` map (local `csrbin/` or root or user-linked external folder)
        csr_map: Dict[str, Path] = {}
        csr_dirs: List[Path] = []
        if links.get("csrbin_dir"):
            ld = Path(links["csrbin_dir"]).expanduser()
            if ld.is_dir():
                csr_dirs.append(ld.resolve())
        if (resolved / "csrbin").is_dir():
            csr_dirs.append(resolved / "csrbin")
        csr_dirs.append(resolved)
        for d in csr_dirs:
            for p in sorted(d.glob("*.csrbin")):
                csr_map.setdefault(p.stem, p)

        return CohortArtifactPaths(
            cohort_id=cid,
            root_dir=resolved,
            label=resolved.name,
            pg_matrix_path=pg_files[0] if pg_files else None,
            pr_matrix_path=pr_files[0] if pr_files else None,
            qc_summary_path=qc_files[0] if qc_files else None,
            staver_pg_path=staver_files[0] if staver_files else None,
            library_index_path=lib_idx if lib_idx.is_file() else None,
            speclib_path=speclib,
            gpuquant_map=gq_map,
            csrbin_map=csr_map,
        )

    def open_cohort(self, directory: Path, pin: bool = True, reload: bool = False) -> LoadedCohort:
        paths = self.discover_artifacts(directory)
        self._id_to_path[paths.cohort_id] = paths.root_dir
        if pin:
            self.state_store.pin_cohort(paths.cohort_id, str(paths.root_dir), paths.label)
        if reload or paths.cohort_id not in self._cache:
            # Cap cache size to 4 cohorts to keep memory low
            if len(self._cache) >= 4:
                oldest = next(iter(self._cache))
                self._cache.pop(oldest, None)
            self._cache[paths.cohort_id] = LoadedCohort(paths, self.state_store)
        return self._cache[paths.cohort_id]

    def get_cohort(self, cohort_id: str) -> LoadedCohort:
        if cohort_id in self._cache:
            return self._cache[cohort_id]
        if cohort_id in self._id_to_path:
            return self.open_cohort(self._id_to_path[cohort_id], pin=False)
        # Check pinned list
        for item in self.state_store.list_pinned():
            if item.get("id") == cohort_id:
                return self.open_cohort(Path(item["path"]), pin=False)
        raise KeyError(f"Unknown cohort_id: {cohort_id}")

    def update_links(
        self,
        cohort_id: str,
        csrbin_dir: Optional[str] = None,
        speclib_path: Optional[str] = None,
    ) -> LoadedCohort:
        cohort = self.get_cohort(cohort_id)
        self.state_store.set_links(cohort.cohort_key, csrbin_dir=csrbin_dir, speclib_path=speclib_path)
        return self.open_cohort(cohort.paths.root_dir, pin=True, reload=True)
