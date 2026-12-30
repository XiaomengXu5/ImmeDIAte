# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Two-Tier Chromatographic & Scoring Explainability Engine for ImmeDIAte Web.

- Tier 1 (Zero-Reread, < 10 ms): reads `.gpuquant` v2.1 Top-3 candidate apexes, 12-fragment
  unsmoothed areas & LOO co-elution correlations, all 32 frozen `FeatureIdx` physical features,
  and cross-run MBR provenance across the cohort.
- Tier 2 (Raw Scan-by-Scan XIC, < 5 ms on CPU): zero-copy `mmap` over `.csrbin` (`CsrRunView`)
  using the exact `2.0 Da` coarse-bin lookup + calibrated MS2/MS1 ppm bias to extract raw MS2
  12-fragment XIC curves, MS1 isotope envelope XICs (`M-1`, `M0`, `M+1`, `M+2`), integration
  window bounds, and apex fragment mass errors (ppm).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from rtdia.protocol import (
    RTDIA_COARSE_BIN_DA,
    RTDIA_MZ_MIN_DA,
    RTDIA_N_COARSE_BINS,
    CsrRunView,
    FeatureIdx,
)

from .cohort_loader import LoadedCohort
from .ion_annotator import (
    C13_DELTA,
    annotate_fragment_mzs,
    compute_precursor_mz,
    theoretical_averagine_envelope,
)

# Frozen 32-feature physical pillar metadata for intuitive scientific explanation
_FEATURE_SPECS: List[Tuple[str, FeatureIdx, str, str, str]] = [
    # (pillar_id, FeatureIdx, label, unit, description)
    ("ms2_fidelity", FeatureIdx.COSINE_RAW, "Raw MS2 Cosine", "", "Unsmoothed apex fragment cosine similarity vs spectral library"),
    ("ms2_fidelity", FeatureIdx.SPECTRAL_ANGLE, "Spectral Angle", "", "Normalized spectral contrast angle [0..1]"),
    ("ms2_fidelity", FeatureIdx.COSINE_SQRT, "Sqrt-Weighted Cosine", "", "Chimera-resistant sqrt-intensity cosine similarity"),
    ("ms2_fidelity", FeatureIdx.N_MATCHED_FRAGS, "Matched Fragments", "ions", "Library fragments with non-zero raw signal at apex"),
    ("ms2_fidelity", FeatureIdx.N_CLEAN_FRAGS, "Clean Quant Fragments", "ions", "Fragments passing LOO co-elution r >= 0.70"),
    ("ms2_fidelity", FeatureIdx.CLEAN_LIB_FRACTION, "Clean Library Weight", "", "Fraction of total library intensity retained after interference pruning"),
    ("ms2_fidelity", FeatureIdx.TOP1_FRAG_FRAC_ERR, "Top-1 Ratio Error", "", "|Observed top-1 fragment fraction - library top-1 fraction|"),
    ("ms2_fidelity", FeatureIdx.MS2_PPM_MEDIAN, "MS2 Mass Error", "ppm", "Intensity-weighted median fragment mass error"),
    ("ms2_fidelity", FeatureIdx.MS2_PPM_ABS_MAD, "MS2 Mass MAD", "ppm", "Fragment mass error dispersion across matched ions"),

    ("chromatography", FeatureIdx.COELUTION_MEAN_R, "Mean LOO Co-Elution r", "", "Mean leave-one-out fragment co-elution Pearson r"),
    ("chromatography", FeatureIdx.COELUTION_MAX_R, "Top-3 Co-Elution r", "", "Mean co-elution Pearson r across top-3 cleanest fragments"),
    ("chromatography", FeatureIdx.APEX_SNR, "Apex Signal/Noise", "x", "Apex signal divided by local +/-15 s baseline median"),
    ("chromatography", FeatureIdx.APEX_FWHM_SCANS, "Peak FWHM", "scans", "Empirical chromatographic peak width in MS2 cycles"),
    ("chromatography", FeatureIdx.APEX_ASYMMETRY, "Peak Asymmetry", "", "Right half-width / left half-width symmetry ratio (~1.0 ideal)"),
    ("chromatography", FeatureIdx.CHIMERIC_BG_RATIO, "Out-of-Peak Background", "", "Fragment signal fraction outside peak footprint (lower is cleaner)"),

    ("ms1_verification", FeatureIdx.MS1_ISO_COSINE, "MS1 Isotope Cosine", "", "Theoretical Averagine vs observed (M0, M+1, M+2) cosine"),
    ("ms1_verification", FeatureIdx.MS1_MINUS1_RATIO, "M-1 Chimera Ratio", "", "M-1 (-1.00335 Da) / M0 ratio (flags co-isolated heavier-isotope chimera)"),
    ("ms1_verification", FeatureIdx.MS1_PPM_ERR, "MS1 M0 Mass Error", "ppm", "Calibrated Orbitrap MS1 monoisotopic mass error"),
    ("ms1_verification", FeatureIdx.MS1_MS2_COELUTION_R, "MS1-MS2 Co-Elution r", "", "Correlation between Orbitrap MS1 M0 and MS2 consensus trace"),
    ("ms1_verification", FeatureIdx.LOG2_MS1_M0_AREA, "Log2 MS1 M0 Area", "log2", "Integrated Orbitrap MS1 monoisotopic peak area"),
    ("ms1_verification", FeatureIdx.MS1_TO_MS2_LOG_RATIO, "MS1 / MS2 Log2 Ratio", "log2", "Balance between MS1 precursor and clean MS2 fragment signal"),

    ("rt_context", FeatureIdx.DELTA_RT_SEC, "Delta RT (Obs - Pred)", "s", "Signed deviation from calibrated predicted retention time"),
    ("rt_context", FeatureIdx.ABS_DELTA_RT_SEC, "|Delta RT|", "s", "Absolute retention time deviation"),
    ("rt_context", FeatureIdx.SECOND_APEX_RATIO, "2nd Apex Competition", "", "Score ratio of runner-up local apex vs selected apex"),
    ("rt_context", FeatureIdx.DIST_TO_WINDOW_EDGE_TH, "Window Edge Margin", "Th", "Distance from precursor m/z to nearest isolation window boundary"),
    ("rt_context", FeatureIdx.LOG2_RAW_AREA_SUM, "Log2 Raw MS2 Area", "log2", "Total unsmoothed raw MS2 area across matched fragments"),
    ("rt_context", FeatureIdx.LOG2_COMPENSATED_QUANT, "Log2 Stage-1 Quant", "log2", "Library-ratio compensated Stage 1 precursor quantity"),
    ("rt_context", FeatureIdx.PRECURSOR_CHARGE, "Charge State", "+", "Precursor ion charge state"),
    ("rt_context", FeatureIdx.LIB_ENTROPY, "Library Entropy", "bits", "Shannon spectral entropy of library fragment distribution"),
    ("rt_context", FeatureIdx.N_LIB_FRAGS, "Library Fragments", "ions", "Number of valid transitions in spectral library"),
]

_PILLAR_TITLES = {
    "ms2_fidelity": "MS2 Spectral & Fragment Fidelity",
    "chromatography": "Chromatographic Co-Elution & Peak Shape",
    "ms1_verification": "Orbitrap MS1 Isotope Verification",
    "rt_context": "RT Calibration & Apex Context",
}


def _feature_status(fidx: FeatureIdx, val: float) -> str:
    """Return intuitive traffic-light status (`good` | `warn` | `alert` | `neutral`)."""
    if not np.isfinite(val):
        return "neutral"
    if fidx in (FeatureIdx.COSINE_RAW, FeatureIdx.COSINE_SQRT, FeatureIdx.MS1_ISO_COSINE):
        return "good" if val >= 0.80 else ("warn" if val >= 0.65 else "alert")
    if fidx in (FeatureIdx.COELUTION_MEAN_R, FeatureIdx.COELUTION_MAX_R, FeatureIdx.MS1_MS2_COELUTION_R):
        return "good" if val >= 0.78 else ("warn" if val >= 0.60 else "alert")
    if fidx == FeatureIdx.N_CLEAN_FRAGS:
        return "good" if val >= 5 else ("warn" if val >= 3 else "alert")
    if fidx == FeatureIdx.ABS_DELTA_RT_SEC:
        return "good" if val <= 3.0 else ("warn" if val <= 7.0 else "alert")
    if fidx in (FeatureIdx.MS2_PPM_MEDIAN, FeatureIdx.MS1_PPM_ERR):
        return "good" if abs(val) <= 5.0 else ("warn" if abs(val) <= 10.0 else "alert")
    if fidx == FeatureIdx.MS1_MINUS1_RATIO:
        return "good" if val <= 0.10 else ("warn" if val <= 0.25 else "alert")
    if fidx == FeatureIdx.CHIMERIC_BG_RATIO:
        return "good" if val <= 0.20 else ("warn" if val <= 0.40 else "alert")
    if fidx == FeatureIdx.APEX_SNR:
        return "good" if val >= 8.0 else ("warn" if val >= 4.0 else "alert")
    return "neutral"


def _lookup_speclib_transition_info(
    speclib_path: Optional[Path],
    precursor_str: str,
) -> Optional[Dict[str, Any]]:
    """
    Look up precursor m/z, charge, predicted RT, and 12 fragment m/z + relative intensities
    from either an `rtdia_empirical.parquet` / `predicted_lib.parquet` (wide format)
    OR a DIA-NN `report-lib.parquet` (long transition-row format) using PyArrow predicate pushdown.
    """
    if speclib_path is None or not speclib_path.is_file():
        return None
    try:
        schema = pq.read_schema(speclib_path)
        cols = set(schema.names)
        if "Precursor.Id" not in cols:
            return None
        tbl = pq.read_table(speclib_path, filters=[("Precursor.Id", "==", precursor_str)])
        if tbl.num_rows == 0:
            return None

        # Format A: RT-GPU-DIA wide format (`frag_mz_00..11`, `frag_int_00..11`)
        if "frag_mz_00" in cols:
            row = tbl.to_pylist()[0]
            frag_mz = [float(row.get(f"frag_mz_{j:02d}") or 0.0) for j in range(12)]
            frag_int = [float(row.get(f"frag_int_{j:02d}") or 0.0) for j in range(12)]
            labels = annotate_fragment_mzs(precursor_str, frag_mz)
            return {
                "precursor_str": precursor_str,
                "stripped_sequence": str(row.get("Stripped.Sequence") or ""),
                "prec_mz": float(row.get("Precursor.Mz") or 0.0),
                "charge": int(row.get("Precursor.Charge") or 2),
                "pred_rt": float(row.get("Pred.RT") or 0.0),
                "frag_mz": frag_mz,
                "frag_int": frag_int,
                "frag_labels": labels,
            }

        # Format B: DIA-NN long transition format (`Product.Mz`, `Relative.Intensity`, `Fragment.Type`, ...)
        if "Product.Mz" in cols:
            rows = tbl.to_pylist()
            rows.sort(key=lambda r: float(r.get("Relative.Intensity") or 0.0), reverse=True)
            rows = rows[:12]
            frag_mz = [0.0] * 12
            frag_int = [0.0] * 12
            existing_labels: List[Optional[str]] = [None] * 12
            for j, r in enumerate(rows):
                frag_mz[j] = float(r.get("Product.Mz") or 0.0)
                frag_int[j] = float(r.get("Relative.Intensity") or 0.0)
                ft = r.get("Fragment.Type")
                fn = r.get("Fragment.Series.Number")
                fc = r.get("Fragment.Charge")
                if ft and fn is not None:
                    chg_s = "+" * int(fc or 1)
                    existing_labels[j] = f"{ft}{fn}{chg_s}"
            s_int = sum(frag_int)
            if s_int > 0:
                frag_int = [v / s_int for v in frag_int]
            labels = annotate_fragment_mzs(precursor_str, frag_mz, existing_labels=existing_labels)
            r0 = rows[0]
            return {
                "precursor_str": precursor_str,
                "stripped_sequence": str(r0.get("Stripped.Sequence") or ""),
                "prec_mz": float(r0.get("Precursor.Mz") or 0.0),
                "charge": int(r0.get("Precursor.Charge") or 2),
                "pred_rt": float(r0.get("RT") or r0.get("Pred.RT") or 0.0),
                "frag_mz": frag_mz,
                "frag_int": frag_int,
                "frag_labels": labels,
            }
    except Exception:
        return None
    return None


def _resolve_precursor_meta(
    cohort: LoadedCohort,
    precursor_str: str,
) -> Dict[str, Any]:
    """Resolve numeric `precursor_id`, library metadata, and theoretical fragment info."""
    pid: Optional[int] = None
    protein_group = ""
    genes = ""
    pred_rt = 0.0
    lib_w = [0.0] * 12

    if cohort.lib_idx_df is not None and "Precursor.Id" in cohort.lib_idx_df.columns:
        sub = cohort.lib_idx_df.filter(
            (pl.col("Precursor.Id") == precursor_str) & (~pl.col("is_decoy"))
        )
        if sub.height > 0:
            row = sub.to_dicts()[0]
            pid = int(row["precursor_id"])
            protein_group = str(row.get("Protein.Group") or "")
            genes = str(row.get("Genes") or "")
            pred_rt = float(row.get("lib_pred_rt") or 0.0)
            for k in range(3):
                if f"lib_w{k}" in row:
                    lib_w[k] = float(row[f"lib_w{k}"] or 0.0)

    if not protein_group and len(cohort.pr_ids) > 0:
        m = np.flatnonzero(cohort.pr_ids == precursor_str)
        if len(m) > 0:
            protein_group = str(cohort.pr_pgs[m[0]])
            genes = str(cohort.pr_genes[m[0]])

    spec = _lookup_speclib_transition_info(cohort.paths.speclib_path, precursor_str)
    if spec is not None:
        prec_mz = spec["prec_mz"]
        charge = spec["charge"]
        if pred_rt == 0.0:
            pred_rt = spec["pred_rt"]
        frag_mz = spec["frag_mz"]
        frag_int = spec["frag_int"]
        frag_labels = spec["frag_labels"]
    else:
        prec_mz, charge = compute_precursor_mz(precursor_str)
        frag_mz = [0.0] * 12
        frag_int = lib_w
        frag_labels = [f"F{j + 1}" for j in range(12)]

    return {
        "precursor_id": pid,
        "precursor_str": precursor_str,
        "protein_group": protein_group,
        "genes": genes,
        "prec_mz": round(float(prec_mz), 4),
        "charge": int(charge),
        "pred_rt": round(float(pred_rt), 2),
        "frag_mz": frag_mz,
        "frag_int": frag_int,
        "frag_labels": frag_labels,
    }


def explain_precursor_in_run(
    cohort: LoadedCohort,
    precursor_str: str,
    run_name: str,
    selected_rank: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build the complete Tier-1 (Zero-Reread `.gpuquant`) explainability report for
    `(precursor_str, run_name)`, including Top-3 candidate apex competition, 12-fragment
    mirror & LOO co-elution audit, and 32-feature 4-pillar physical breakdown.
    """
    pmeta = _resolve_precursor_meta(cohort, precursor_str)
    gq_path = cohort.paths.gpuquant_map.get(run_name)
    csr_path = cohort.paths.csrbin_map.get(run_name)
    footer = cohort._gpuquant_footers.get(run_name, {})

    # Pull final quant from pr_matrix for this (precursor, run)
    pr_final_quant: Optional[float] = None
    if len(cohort.pr_ids) > 0 and run_name in cohort.run_names:
        r_idx = cohort.run_names.index(run_name)
        m_pr = np.flatnonzero(cohort.pr_ids == precursor_str)
        if len(m_pr) > 0 and r_idx < cohort.pr_mat.shape[1]:
            v = float(cohort.pr_mat[m_pr[0], r_idx])
            if np.isfinite(v) and v > 0.0:
                pr_final_quant = v

    if gq_path is None or not gq_path.is_file() or pmeta["precursor_id"] is None:
        return {
            "available": False,
            "reason": "Missing .gpuquant file or library_index.parquet precursor_id mapping for this run.",
            "precursor": pmeta,
            "run_name": run_name,
            "pr_final_quant": pr_final_quant,
            "has_csrbin": bool(csr_path and csr_path.is_file()),
            "top3_apexes": [],
            "fragments": [],
            "feature_pillars": [],
            "run_calibration": footer.get("calibration", {}),
            "run_telemetry": footer.get("telemetry", {}),
        }

    pid = int(pmeta["precursor_id"])
    tbl = pq.read_table(
        gq_path,
        filters=[("precursor_id", "==", pid), ("is_decoy", "==", False)],
    )
    rows = tbl.to_pylist()
    rows.sort(key=lambda r: int(r.get("apex_rank", 0)))

    if not rows:
        return {
            "available": False,
            "reason": "Precursor had < 2 matched fragments in this run (no candidate apex recorded in .gpuquant).",
            "precursor": pmeta,
            "run_name": run_name,
            "pr_final_quant": pr_final_quant,
            "has_csrbin": bool(csr_path and csr_path.is_file()),
            "top3_apexes": [],
            "fragments": [],
            "feature_pillars": [],
            "run_calibration": footer.get("calibration", {}),
            "run_telemetry": footer.get("telemetry", {}),
        }

    # Determine which apex is the primary/MBR-selected apex (closest calibrated RT if Stage 2 rescued, else Rank 0)
    best_stage1_idx = 0
    for idx_r, r in enumerate(rows):
        if float(r.get("stage1_qval", 1.0)) <= 0.01:
            best_stage1_idx = idx_r
            break
    else:
        # No Stage 1 1% hit -> MBR picks candidate minimizing |rt_calibrated - pred_rt| among strong scores
        best_stage1_idx = int(
            np.argmin([abs(float(r.get("rt_calibrated", 0.0)) - pmeta["pred_rt"]) for r in rows])
        )

    active_idx = best_stage1_idx
    if selected_rank is not None:
        for idx_r, r in enumerate(rows):
            if int(r.get("apex_rank", -1)) == selected_rank:
                active_idx = idx_r
                break

    top3_out: List[Dict[str, Any]] = []
    for idx_r, r in enumerate(rows):
        qval = float(r.get("stage1_qval", 1.0))
        score = float(r.get("stage1_score", 0.0))
        rt_s = float(r.get("rt_sec", 0.0))
        rt_cal = float(r.get("rt_calibrated", 0.0))
        drt = float(r.get(f"feat_{int(FeatureIdx.DELTA_RT_SEC):02d}", rt_cal - pmeta["pred_rt"]))
        is_rec = idx_r == best_stage1_idx
        if is_rec and qval <= 0.01:
            sel_reason = "Stage 1 Primary Apex (1% FDR)"
        elif is_rec and pr_final_quant is not None:
            sel_reason = "Stage 2 MBR Consensus Rescue"
        elif is_rec:
            sel_reason = "Best Candidate Apex (Below 1% FDR)"
        else:
            sel_reason = "Competing Local Apex"

        top3_out.append(
            {
                "apex_rank": int(r.get("apex_rank", idx_r)),
                "rt_sec": round(rt_s, 2),
                "rt_calibrated": round(rt_cal, 2),
                "delta_rt_sec": round(drt, 2),
                "stage1_score": round(score, 3),
                "stage1_qval": round(qval, 5),
                "ms1_area_m0": float(r.get("ms1_area_m0", 0.0)),
                "cosine_raw": round(float(r.get(f"feat_{int(FeatureIdx.COSINE_RAW):02d}", 0.0)), 3),
                "coelution_mean_r": round(float(r.get(f"feat_{int(FeatureIdx.COELUTION_MEAN_R):02d}", 0.0)), 3),
                "n_matched_frags": int(round(float(r.get(f"feat_{int(FeatureIdx.N_MATCHED_FRAGS):02d}", 0.0)))),
                "n_clean_frags": int(round(float(r.get(f"feat_{int(FeatureIdx.N_CLEAN_FRAGS):02d}", 0.0)))),
                "is_recommended": is_rec,
                "is_selected": idx_r == active_idx,
                "selection_reason": sel_reason,
            }
        )

    active_row = rows[active_idx]

    # Build 12-Fragment Library-vs-Observed Mirror + LOO Co-Elution table
    obs_areas = [float(active_row.get(f"frag_area_{j:02d}", 0.0) or 0.0) for j in range(12)]
    obs_corrs = [float(active_row.get(f"frag_corr_{j:02d}", 0.0) or 0.0) for j in range(12)]
    max_obs = max(obs_areas) if any(a > 0 for a in obs_areas) else 1.0
    max_lib = max(pmeta["frag_int"]) if any(w > 0 for w in pmeta["frag_int"]) else 1.0

    fragments_out: List[Dict[str, Any]] = []
    for j in range(12):
        mz_j = float(pmeta["frag_mz"][j])
        lib_w = float(pmeta["frag_int"][j])
        area_j = obs_areas[j]
        corr_j = obs_corrs[j]
        if mz_j <= 0.0 and lib_w <= 0.0 and area_j <= 0.0:
            continue
        if area_j <= 0.0:
            status = "missing"
            used = False
        elif corr_j >= 0.70:
            status = "clean"
            used = True
        else:
            status = "interfered"
            used = False
        fragments_out.append(
            {
                "index": j,
                "label": pmeta["frag_labels"][j],
                "mz": round(mz_j, 4) if mz_j > 0 else None,
                "lib_rel_int": round(lib_w / max_lib, 4) if max_lib > 0 else 0.0,
                "obs_area": round(area_j, 1),
                "obs_rel_int": round(area_j / max_obs, 4) if max_obs > 0 else 0.0,
                "loo_corr": round(corr_j, 3),
                "status": status,
                "used_in_quant": used,
            }
        )

    # Build 4-pillar 32-feature breakdown
    pillars_map: Dict[str, List[Dict[str, Any]]] = {k: [] for k in _PILLAR_TITLES}
    for pillar_id, fidx, label, unit, desc in _FEATURE_SPECS:
        raw_val = float(active_row.get(f"feat_{int(fidx):02d}", 0.0) or 0.0)
        pillars_map[pillar_id].append(
            {
                "index": int(fidx),
                "key": fidx.name,
                "label": label,
                "value": round(raw_val, 4),
                "unit": unit,
                "status": _feature_status(fidx, raw_val),
                "description": desc,
            }
        )

    pillars_out = [
        {
            "id": pid_k,
            "title": _PILLAR_TITLES[pid_k],
            "features": pillars_map[pid_k],
        }
        for pid_k in ("ms2_fidelity", "chromatography", "ms1_verification", "rt_context")
    ]

    # Radar summary (6 intuitive normalized axes [0..100])
    def _feat(f: FeatureIdx) -> float:
        return float(active_row.get(f"feat_{int(f):02d}", 0.0) or 0.0)

    radar = [
        {"axis": "MS2 Cosine", "score": round(100.0 * np.clip(_feat(FeatureIdx.COSINE_SQRT), 0.0, 1.0), 1)},
        {"axis": "Co-Elution", "score": round(100.0 * np.clip(_feat(FeatureIdx.COELUTION_MEAN_R), 0.0, 1.0), 1)},
        {"axis": "MS1 Isotope", "score": round(100.0 * np.clip(_feat(FeatureIdx.MS1_ISO_COSINE), 0.0, 1.0), 1)},
        {"axis": "RT Alignment", "score": round(100.0 * np.clip(1.0 - _feat(FeatureIdx.ABS_DELTA_RT_SEC) / 15.0, 0.0, 1.0), 1)},
        {"axis": "Mass Accuracy", "score": round(100.0 * np.clip(1.0 - abs(_feat(FeatureIdx.MS2_PPM_MEDIAN)) / 15.0, 0.0, 1.0), 1)},
        {"axis": "Peak Purity", "score": round(100.0 * np.clip(1.0 - _feat(FeatureIdx.CHIMERIC_BG_RATIO), 0.0, 1.0), 1)},
    ]

    # Plain-language automatic interpretation summary
    n_clean = sum(1 for f in fragments_out if f["status"] == "clean")
    n_interf = sum(1 for f in fragments_out if f["status"] == "interfered")
    m1_ratio = _feat(FeatureIdx.MS1_MINUS1_RATIO)
    notes: List[str] = []
    if top3_out[active_idx]["is_recommended"] and top3_out[active_idx]["stage1_qval"] <= 0.01:
        notes.append(
            f"High-confidence Stage 1 identification (q = {top3_out[active_idx]['stage1_qval']:.4f}, score = {top3_out[active_idx]['stage1_score']:.2f})."
        )
    elif top3_out[active_idx]["is_recommended"] and pr_final_quant is not None:
        notes.append(
            f"Rescued by Stage 2 Joint MBR at ΔRT = {top3_out[active_idx]['delta_rt_sec']:+.2f} s from calibrated library iRT."
        )
    if n_interf > 0:
        interf_names = ", ".join(f["label"] for f in fragments_out if f["status"] == "interfered")
        notes.append(
            f"LOO co-elution filter detected {n_interf} interfered/chimeric fragment(s) ({interf_names}, r < 0.70) and excluded them from quantification, retaining {n_clean} clean fragments."
        )
    else:
        notes.append(f"All {n_clean} detected fragments show tight chromatographic co-elution (r >= 0.70).")
    if m1_ratio > 0.15:
        notes.append(
            f"Elevated MS1 M-1 ratio ({m1_ratio:.2f}) indicates a co-isolated heavier-isotope precursor; MS2 clean fragments anchor quantification safely."
        )

    return {
        "available": True,
        "precursor": pmeta,
        "run_name": run_name,
        "pr_final_quant": pr_final_quant,
        "pr_final_log2": round(float(np.log2(pr_final_quant)), 3) if (pr_final_quant and pr_final_quant > 0) else None,
        "has_csrbin": bool(csr_path and csr_path.is_file()),
        "selected_rank": top3_out[active_idx]["apex_rank"],
        "top3_apexes": top3_out,
        "fragments": fragments_out,
        "feature_pillars": pillars_out,
        "radar": radar,
        "interpretation_notes": notes,
        "run_calibration": footer.get("calibration", {}),
        "run_telemetry": footer.get("telemetry", {}),
    }


def get_precursor_cohort_provenance(
    cohort: LoadedCohort,
    precursor_str: str,
) -> Dict[str, Any]:
    """
    Across all runs in the cohort, summarize how this precursor was identified/rescued/quantified
    (Stage 1 ID vs Stage 2 MBR rescue vs Missing, RT residual, clean fragment count, log2 intensity).
    """
    pmeta = _resolve_precursor_meta(cohort, precursor_str)
    pid = pmeta["precursor_id"]
    groups = cohort.get_sample_groups()

    m_pr = np.flatnonzero(cohort.pr_ids == precursor_str) if len(cohort.pr_ids) else np.array([], dtype=int)
    pr_row_vals = cohort.pr_mat[m_pr[0]] if (len(m_pr) > 0 and cohort.pr_mat.size) else None

    runs_prov: List[Dict[str, Any]] = []
    for r_i, rname in enumerate(cohort.run_names):
        final_q = (
            float(pr_row_vals[r_i])
            if (pr_row_vals is not None and r_i < len(pr_row_vals) and np.isfinite(pr_row_vals[r_i]))
            else None
        )
        gq_p = cohort.paths.gpuquant_map.get(rname)
        best_r: Optional[Dict[str, Any]] = None
        if pid is not None and gq_p is not None and gq_p.is_file():
            try:
                tbl = pq.read_table(
                    gq_p,
                    columns=[
                        "apex_rank",
                        "rt_sec",
                        "rt_calibrated",
                        "stage1_qval",
                        "stage1_score",
                        "ms1_area_m0",
                        f"feat_{int(FeatureIdx.DELTA_RT_SEC):02d}",
                        f"feat_{int(FeatureIdx.N_CLEAN_FRAGS):02d}",
                        f"feat_{int(FeatureIdx.COELUTION_MEAN_R):02d}",
                    ],
                    filters=[("precursor_id", "==", int(pid)), ("is_decoy", "==", False)],
                )
                rlist = tbl.to_pylist()
                if rlist:
                    rlist.sort(key=lambda x: int(x.get("apex_rank", 0)))
                    s1_hits = [x for x in rlist if float(x.get("stage1_qval", 1.0)) <= 0.01]
                    if s1_hits:
                        best_r = s1_hits[0]
                    else:
                        best_r = min(
                            rlist,
                            key=lambda x: abs(float(x.get("rt_calibrated", 0.0)) - pmeta["pred_rt"]),
                        )
            except Exception:
                best_r = None

        if best_r is not None:
            qval = float(best_r.get("stage1_qval", 1.0))
            if qval <= 0.01:
                ev_state = "stage1_id"
            elif final_q is not None:
                ev_state = "mbr_rescued"
            else:
                ev_state = "candidate_only"
        else:
            ev_state = "mbr_rescued" if final_q is not None else "missing"

        runs_prov.append(
            {
                "run_name": rname,
                "group": groups.get(rname, "All"),
                "evidence_state": ev_state,
                "log2_quant": round(float(np.log2(final_q)), 3) if (final_q and final_q > 0) else None,
                "rt_sec": round(float(best_r["rt_sec"]), 2) if best_r else None,
                "delta_rt_sec": round(float(best_r[f"feat_{int(FeatureIdx.DELTA_RT_SEC):02d}"]), 2) if best_r else None,
                "stage1_qval": round(float(best_r["stage1_qval"]), 5) if best_r else None,
                "stage1_score": round(float(best_r["stage1_score"]), 3) if best_r else None,
                "apex_rank": int(best_r["apex_rank"]) if best_r else None,
                "n_clean_frags": int(round(float(best_r[f"feat_{int(FeatureIdx.N_CLEAN_FRAGS):02d}"]))) if best_r else 0,
                "coelution_mean_r": round(float(best_r[f"feat_{int(FeatureIdx.COELUTION_MEAN_R):02d}"]), 3) if best_r else None,
                "has_gpuquant": rname in cohort.paths.gpuquant_map,
                "has_csrbin": rname in cohort.paths.csrbin_map,
            }
        )

    return {
        "precursor": pmeta,
        "runs": runs_prov,
    }


def extract_csr_xic(
    cohort: LoadedCohort,
    precursor_str: str,
    run_name: str,
    center_rt_sec: Optional[float] = None,
    half_win_sec: float = 25.0,
    ms2_tol_ppm: Optional[float] = None,
    ms1_tol_ppm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tier-2 True Scan-by-Scan XIC Extractor directly from `.csrbin` (`RTDIAV21`) on CPU (< 5 ms).

    Uses zero-copy `CsrRunView` + exact `2.0 Da` `coarse_bin` indexing to extract:
      - 12 MS2 fragment raw intensity traces across `[center_rt - half_win, center_rt + half_win]`
      - Orbitrap MS1 precursor isotope envelope traces (`M-1`, `M0`, `M+1`, `M+2`)
      - Apex scan fragment mass accuracy (ppm) & integration window bounds
    """
    pmeta = _resolve_precursor_meta(cohort, precursor_str)
    csr_path = cohort.paths.csrbin_map.get(run_name)
    if csr_path is None or not csr_path.is_file():
        return {
            "available": False,
            "reason": f"No .csrbin file linked for run '{run_name}'. Link a .csrbin directory to unlock Tier-2 raw scan-by-scan XIC traces.",
            "precursor": pmeta,
            "run_name": run_name,
        }

    if not any(m > 0 for m in pmeta["frag_mz"]):
        return {
            "available": False,
            "reason": "Spectral library (.parquet with fragment m/z) is required alongside .csrbin for Tier-2 XIC extraction.",
            "precursor": pmeta,
            "run_name": run_name,
        }

    # Pull calibration & Tier-1 apex/fragment correlation metadata if available
    tier1 = explain_precursor_in_run(cohort, precursor_str, run_name)
    cal = tier1.get("run_calibration", {}) if isinstance(tier1, dict) else {}
    ms2_bias = float(cal.get("ms2_ppm_bias", 0.0) or 0.0)
    ms1_bias = float(cal.get("ms1_ppm_bias", 0.0) or 0.0)
    tol_ms2 = float(ms2_tol_ppm if ms2_tol_ppm is not None else max(12.0, float(cal.get("ms2_tol_ppm", 15.0) or 15.0)))
    tol_ms1 = float(ms1_tol_ppm if ms1_tol_ppm is not None else max(10.0, float(cal.get("ms1_tol_ppm", 12.0) or 12.0)))
    hw_scans = int(cal.get("auto_half_scans", 1) or 1)

    if center_rt_sec is None:
        rec = [a for a in tier1.get("top3_apexes", []) if a.get("is_recommended")]
        if rec:
            center_rt_sec = float(rec[0]["rt_sec"])
        elif tier1.get("top3_apexes"):
            center_rt_sec = float(tier1["top3_apexes"][0]["rt_sec"])
        else:
            center_rt_sec = float(pmeta["pred_rt"])

    frag_status_map = {f["index"]: f["status"] for f in tier1.get("fragments", [])}
    frag_corr_map = {f["index"]: f["loo_corr"] for f in tier1.get("fragments", [])}

    with CsrRunView(csr_path) as run:
        # 1. Locate precursor isolation bucket via nearest window center
        centers = 0.5 * (run.bucket_bounds[:, 0] + run.bucket_bounds[:, 1])
        b_id = int(np.argmin(np.abs(centers - pmeta["prec_mz"])))
        iso_lo, iso_hi = float(run.bucket_bounds[b_id, 0]), float(run.bucket_bounds[b_id, 1])

        s_start = int(run.bucket_scan_off[b_id])
        s_end = int(run.bucket_scan_off[b_id + 1])
        b_rts = run.ms2_rt[s_start:s_end]

        rt_lo = center_rt_sec - half_win_sec
        rt_hi = center_rt_sec + half_win_sec
        i0 = int(np.searchsorted(b_rts, rt_lo, side="left"))
        i1 = int(np.searchsorted(b_rts, rt_hi, side="right"))
        scan_indices = np.arange(s_start + i0, s_start + i1, dtype=np.int32)
        rt_axis_ms2 = run.ms2_rt[scan_indices].astype(np.float64)

        # Nearest scan to center_rt_sec for integration window & apex ppm audit
        apex_local_i = int(np.argmin(np.abs(rt_axis_ms2 - center_rt_sec))) if len(rt_axis_ms2) else 0
        int_lo_rt = float(rt_axis_ms2[max(0, apex_local_i - hw_scans)]) if len(rt_axis_ms2) else center_rt_sec
        int_hi_rt = float(rt_axis_ms2[min(len(rt_axis_ms2) - 1, apex_local_i + hw_scans)]) if len(rt_axis_ms2) else center_rt_sec

        # 2. Extract 12 MS2 fragment XICs using exact 2.0 Da coarse_bin index
        ms2_traces: List[Dict[str, Any]] = []
        apex_ppm_errors: List[Dict[str, Any]] = []

        for j in range(12):
            fmz = float(pmeta["frag_mz"][j])
            if fmz <= 0.0:
                continue
            target_mz = fmz * (1.0 + ms2_bias * 1e-6)
            dmz = target_mz * tol_ms2 * 1e-6
            lo_mz = target_mz - dmz
            hi_mz = target_mz + dmz

            b_lo = int(np.clip(math.floor((lo_mz - RTDIA_MZ_MIN_DA) / RTDIA_COARSE_BIN_DA), 0, RTDIA_N_COARSE_BINS - 1))
            b_hi = int(np.clip(math.floor((hi_mz - RTDIA_MZ_MIN_DA) / RTDIA_COARSE_BIN_DA), 0, RTDIA_N_COARSE_BINS - 1))

            trace = np.zeros((len(scan_indices),), dtype=np.float64)
            apex_obs_mz = 0.0
            apex_obs_int = 0.0

            for k_s, s_idx in enumerate(scan_indices):
                p_base = int(run.ms2_off[s_idx])
                c_lo = int(run.coarse_bin[s_idx, b_lo])
                c_hi = int(run.coarse_bin[s_idx, b_hi + 1])
                if c_hi <= c_lo:
                    continue
                seg_mz = run.ms2_mz[p_base + c_lo : p_base + c_hi]
                seg_int = run.ms2_int[p_base + c_lo : p_base + c_hi]
                mask = (seg_mz >= lo_mz) & (seg_mz <= hi_mz)
                if np.any(mask):
                    matched_i = seg_int[mask]
                    matched_m = seg_mz[mask]
                    best_m_idx = int(np.argmax(matched_i))
                    val = float(matched_i.sum())
                    trace[k_s] = val
                    if k_s == apex_local_i:
                        apex_obs_mz = float(matched_m[best_m_idx])
                        apex_obs_int = float(matched_i[best_m_idx])

            status = frag_status_map.get(j, "clean" if trace.max() > 0 else "missing")
            ms2_traces.append(
                {
                    "index": j,
                    "label": pmeta["frag_labels"][j],
                    "mz": round(fmz, 4),
                    "lib_rel_int": round(float(pmeta["frag_int"][j]), 4),
                    "loo_corr": frag_corr_map.get(j, None),
                    "status": status,
                    "intensities": [round(float(v), 1) for v in trace],
                }
            )
            if apex_obs_mz > 0.0:
                err_ppm = (apex_obs_mz - target_mz) / target_mz * 1e6
                apex_ppm_errors.append(
                    {
                        "label": pmeta["frag_labels"][j],
                        "theo_mz": round(fmz, 4),
                        "obs_mz": round(apex_obs_mz, 4),
                        "ppm_error": round(float(err_ppm), 2),
                        "apex_intensity": round(apex_obs_int, 1),
                        "status": status,
                    }
                )

        # 3. Extract Orbitrap MS1 isotope envelope XICs (`M-1`, `M0`, `M+1`, `M+2`)
        m1_i0 = int(np.searchsorted(run.ms1_rt, rt_lo, side="left"))
        m1_i1 = int(np.searchsorted(run.ms1_rt, rt_hi, side="right"))
        rt_axis_ms1 = run.ms1_rt[m1_i0:m1_i1].astype(np.float64)

        z = max(1, int(pmeta["charge"]))
        pmz = float(pmeta["prec_mz"])
        neutral_mass = pmz * z - z * 1.007276
        w0, w1, w2 = theoretical_averagine_envelope(neutral_mass)
        iso_specs = [
            ("M-1", -1, 0.0),
            ("M0", 0, w0),
            ("M+1", 1, w1),
            ("M+2", 2, w2),
        ]

        ms1_traces: List[Dict[str, Any]] = []
        for iso_lbl, iso_k, theo_rel in iso_specs:
            base_mz = pmz + iso_k * (C13_DELTA / z)
            target_mz = base_mz * (1.0 + ms1_bias * 1e-6)
            dmz = target_mz * tol_ms1 * 1e-6
            lo_mz, hi_mz = target_mz - dmz, target_mz + dmz
            trace = np.zeros((m1_i1 - m1_i0,), dtype=np.float64)
            for k_m, s_m in enumerate(range(m1_i0, m1_i1)):
                p0, p1 = int(run.ms1_off[s_m]), int(run.ms1_off[s_m + 1])
                if p1 <= p0:
                    continue
                seg_mz = run.ms1_mz[p0:p1]
                # MS1 peaks are sorted by m/z -> O(log P) binary search!
                a = int(np.searchsorted(seg_mz, lo_mz, side="left"))
                b = int(np.searchsorted(seg_mz, hi_mz, side="right"))
                if b > a:
                    trace[k_m] = float(run.ms1_int[p0 + a : p0 + b].sum())
            ms1_traces.append(
                {
                    "label": iso_lbl,
                    "isotope_offset": iso_k,
                    "mz": round(base_mz, 4),
                    "theo_rel_int": round(float(theo_rel), 4),
                    "intensities": [round(float(v), 1) for v in trace],
                }
            )

    return {
        "available": True,
        "precursor": pmeta,
        "run_name": run_name,
        "isolation_window": [round(iso_lo, 2), round(iso_hi, 2)],
        "bucket_id": b_id,
        "center_rt_sec": round(float(center_rt_sec), 2),
        "integration_window_rt": [round(int_lo_rt, 2), round(int_hi_rt, 2)],
        "auto_half_scans": hw_scans,
        "ms2_tol_ppm": tol_ms2,
        "ms1_tol_ppm": tol_ms1,
        "ms2_ppm_bias": ms2_bias,
        "ms1_ppm_bias": ms1_bias,
        "rt_axis_ms2": [round(float(t), 2) for t in rt_axis_ms2],
        "ms2_traces": ms2_traces,
        "rt_axis_ms1": [round(float(t), 2) for t in rt_axis_ms1],
        "ms1_traces": ms1_traces,
        "apex_ppm_errors": apex_ppm_errors,
        "top3_apexes": tier1.get("top3_apexes", []),
    }
