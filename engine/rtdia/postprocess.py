# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Step 4 Optional Isolated Downstream Clinical / Multi-Batch Ecosystem Hook (`--postprocess`).

SCIENTIFIC ISOLATION GUARANTEE:
  - Default mode is strictly `postprocess="none"`.
  - Main benchmark tables against DIA-NN / Spectronaut MUST ALWAYS compare the raw core
    engine output (`*.pg_matrix.tsv`) with zero downstream post-processing.
  - When explicitly requested (`--postprocess staver`), this hook NEVER overwrites
    `*.pg_matrix.tsv`. Instead, it writes an explicitly tagged companion artifact:
      `*.pg_matrix.staver_postprocessed.tsv` + `*.staver_postprocess_meta.json`
    marking `isolated_from_core_benchmark=true` for clinical multi-batch / lab workflows.

Execution Priority for `--postprocess staver`:
  1. External official `staver` Python package (if installed in the active environment),
     bridged via DIA-NN-compatible precursor/protein tables.
  2. Clean-room built-in Reference-Peptide Consistency Filter (`staver_builtin_reference_consensus`)
     when `allow_fallback=True`, selecting stable cross-run reference peptides per protein
     and applying optional batch-aware median centering if `batch_map` is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np


@dataclass
class PostprocessResult:
    mode: str
    backend_detail: str
    input_pg_path: Path
    output_pg_path: Path
    metadata_json_path: Path
    elapsed_sec: float
    n_proteins_in: int
    n_proteins_out: int
    isolated_from_core_benchmark: bool = True


def _write_pg_tsv(
    out_path: Path,
    pg_names: Sequence[str],
    genes: Sequence[str],
    run_names: Sequence[str],
    mat: np.ndarray,
) -> None:
    """Dependency-free TSV writer matching DIA-NN `pg_matrix.tsv` column layout."""
    header = ["Protein.Group", "Genes"] + list(run_names)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(header) + "\n")
        for i, pg in enumerate(pg_names):
            vals = []
            for j in range(len(run_names)):
                v = float(mat[i, j])
                vals.append(f"{v:.6g}" if (np.isfinite(v) and v > 0.0) else "")
            fh.write(f"{pg}\t{genes[i]}\t" + "\t".join(vals) + "\n")


def _staver_builtin_reference_consensus(
    pg_names: Sequence[str],
    pg_to_rows: Dict[str, List[int]],
    pr_quant_final: np.ndarray,
    core_pg_mat: np.ndarray,
    run_names: Sequence[str],
    batch_map: Optional[Dict[str, str]] = None,
    min_peptides_for_ref_select: int = 4,
    keep_top_frac: float = 0.70,
    max_cv_mad_log2: float = 0.65,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Clean-room reference-peptide stability consensus filter for multi-batch
    clinical proteomics cohorts (inspired by STAVER's high-confidence reference-peptide
    denoising philosophy; strictly isolated from core engine benchmarks).

    For every protein with >= `min_peptides_for_ref_select` proteotypic precursors:
      1. Estimates each precursor's cross-run residual MAD relative to the protein's
         robust core profile `log2(core_pg_mat)`.
      2. Retains the most consistent `keep_top_frac` reference precursors (excluding
         chronically unstable precursors with residual MAD > `max_cv_mad_log2`).
      3. Reconstructs the stabilized log2 protein profile by median-centering each
         retained reference peptide onto the protein scale and taking the cross-peptide
         median per run (preserving exact biological fold changes and core scale).
      4. If explicit `batch_map` (`run_name -> batch_id`) is provided with >= 2 batches,
         applies per-protein batch median alignment on complete batches (never alters
         unbatched single-cohort runs unless `batch_map` is explicitly supplied!).
    """
    n_pg, n_runs = core_pg_mat.shape
    out_mat = core_pg_mat.copy().astype(np.float64)
    n_refined = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k_pg, pg in enumerate(pg_names):
            rows = pg_to_rows.get(pg, [])
            if len(rows) < min_peptides_for_ref_select:
                continue
            core_row = core_pg_mat[k_pg]
            ok_core = np.isfinite(core_row) & (core_row > 0.0)
            if int(ok_core.sum()) < 3:
                continue

            sub_pr = pr_quant_final[rows].astype(np.float64)  # [P, R]
            ok_pr = np.isfinite(sub_pr) & (sub_pr > 0.0)
            # Require precursor present in >= 3 runs overlapping core_row
            overlap = ok_pr & ok_core[None, :]
            n_ov = overlap.sum(axis=1)
            elig = np.flatnonzero(n_ov >= 3)
            if len(elig) < min_peptides_for_ref_select:
                continue

            log_core = np.where(ok_core, np.log2(np.where(ok_core, core_row, 1.0)), np.nan)
            log_pr = np.where(ok_pr[elig], np.log2(np.where(ok_pr[elig], sub_pr[elig], 1.0)), np.nan)

            # Per-precursor offset & robust residual MAD vs core protein trajectory
            diff = log_pr - log_core[None, :]
            offsets = np.nanmedian(diff, axis=1)
            centered = log_pr - offsets[:, None]
            res_mad = np.nanmedian(np.abs(centered - log_core[None, :]), axis=1) * 1.4826

            n_keep = max(3, int(np.ceil(len(elig) * keep_top_frac)))
            ord_m = np.argsort(np.where(np.isfinite(res_mad), res_mad, 1e9))
            sel = ord_m[:n_keep]
            # Drop only blatantly noisy outliers while preserving >= 3 reference peptides
            good_sel = sel[res_mad[sel] <= max_cv_mad_log2]
            if len(good_sel) >= 3:
                sel = good_sel

            ref_log = np.nanmedian(centered[sel], axis=0)
            ok_ref = np.isfinite(ref_log) & ok_core
            if int(ok_ref.sum()) >= 3:
                # Re-anchor smoothly to exact core total scale
                scale_shift = float(np.nanmedian(log_core[ok_ref] - ref_log[ok_ref]))
                out_mat[k_pg, ok_ref] = np.exp2(ref_log[ok_ref] + scale_shift)
                n_refined += 1

        # Optional explicit multi-batch median alignment ONLY when caller supplies `batch_map`
        n_batches = 0
        if batch_map:
            b_to_cols: Dict[str, List[int]] = {}
            for r_i, rname in enumerate(run_names):
                b_id = batch_map.get(rname)
                if b_id is not None:
                    b_to_cols.setdefault(str(b_id), []).append(r_i)
            if len(b_to_cols) >= 2:
                n_batches = len(b_to_cols)
                log_all = np.where(np.isfinite(out_mat) & (out_mat > 0.0), np.log2(np.where(out_mat > 0.0, out_mat, 1.0)), np.nan)
                global_med = np.nanmedian(log_all, axis=1)
                for b_cols in b_to_cols.values():
                    if len(b_cols) < 2:
                        continue
                    b_med = np.nanmedian(log_all[:, b_cols], axis=1)
                    shift = global_med - b_med
                    ok_s = np.isfinite(shift)
                    for c_i in b_cols:
                        ok_c = ok_s & np.isfinite(log_all[:, c_i])
                        out_mat[ok_c, c_i] = np.exp2(log_all[ok_c, c_i] + shift[ok_c])

    stats: Dict[str, object] = {
        "n_proteins_refined_by_ref_peptides": n_refined,
        "n_batches_aligned": n_batches,
        "keep_top_frac": keep_top_frac,
        "max_cv_mad_log2": max_cv_mad_log2,
    }
    return out_mat, stats


def run_optional_postprocess(
    mode: str,
    pg_names: Sequence[str],
    pg_to_gene: Dict[str, str],
    pg_to_rows: Dict[str, List[int]],
    run_names: Sequence[str],
    core_pg_mat: np.ndarray,
    pr_quant_final: np.ndarray,
    core_pg_path: Union[str, Path],
    core_pr_path: Optional[Union[str, Path]] = None,
    batch_map: Optional[Dict[str, str]] = None,
    allow_fallback: bool = True,
) -> Optional[PostprocessResult]:
    """
    Run an optional, strictly isolated downstream post-processing hook (`none` | `staver`).
    NEVER modifies `core_pg_path` in place; writes a separate `*.staver_postprocessed.tsv`.
    """
    m = (mode or "none").strip().lower()
    if m in ("", "none", "off"):
        return None
    if m != "staver":
        raise ValueError(f"Unsupported postprocess={mode!r}; choose from ['none', 'staver'].")

    t0 = time.perf_counter()
    core_p = Path(core_pg_path)
    if core_p.name.endswith(".pg_matrix.tsv"):
        stem = core_p.name[: -len(".pg_matrix.tsv")]
        out_pg_path = core_p.with_name(f"{stem}.pg_matrix.staver_postprocessed.tsv")
        meta_path = core_p.with_name(f"{stem}.staver_postprocess_meta.json")
    else:
        out_pg_path = core_p.with_name(f"{core_p.stem}.staver_postprocessed.tsv")
        meta_path = core_p.with_name(f"{core_p.stem}.staver_postprocess_meta.json")

    genes = [pg_to_gene.get(p, "") for p in pg_names]
    backend_detail = ""
    extra_stats: Dict[str, object] = {}
    out_mat = core_pg_mat

    # 1. Try official external `staver` package if installed in the active Python environment
    has_official_staver = False
    try:
        import staver as _staver_mod  # type: ignore[import-not-found]

        has_official_staver = hasattr(_staver_mod, "staver") or hasattr(_staver_mod, "run")
    except ImportError:
        _staver_mod = None

    if has_official_staver and core_pr_path is not None and Path(core_pr_path).exists():
        try:
            if hasattr(_staver_mod, "run"):
                _staver_mod.run(input_path=str(core_pr_path), output_path=str(out_pg_path))
                backend_detail = "staver_official_pkg"
            elif hasattr(_staver_mod, "staver"):
                _staver_mod.staver(str(core_pr_path), str(out_pg_path))
                backend_detail = "staver_official_pkg"
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(f"Official `staver` package failed: {exc}") from exc
            extra_stats["official_staver_error"] = str(exc)

    # 2. Clean-room built-in Reference-Peptide Consistency Stabilizer fallback
    if not backend_detail:
        if not allow_fallback:
            raise ImportError(
                "External `staver` package is not installed and allow_fallback=False. "
                "Install `staver` or pass allow_fallback=True to use the built-in reference-peptide stabilizer."
            )
        out_mat, extra_stats = _staver_builtin_reference_consensus(
            pg_names=pg_names,
            pg_to_rows=pg_to_rows,
            pr_quant_final=pr_quant_final,
            core_pg_mat=core_pg_mat,
            run_names=run_names,
            batch_map=batch_map,
        )
        _write_pg_tsv(out_pg_path, pg_names, genes, run_names, out_mat)
        backend_detail = "staver_builtin_reference_consensus"

    elapsed = time.perf_counter() - t0
    meta_payload = {
        "postprocess": "staver",
        "backend_detail": backend_detail,
        "isolated_from_core_benchmark": True,
        "warning": (
            "Downstream clinical/multi-batch post-processed matrix. "
            "Do NOT mix into core search-engine head-to-head benchmark tables against DIA-NN."
        ),
        "input_core_pg_matrix": str(core_p),
        "output_postprocessed_pg_matrix": str(out_pg_path),
        "n_proteins_in": int(len(pg_names)),
        "n_proteins_out": int(len(pg_names)),
        "elapsed_sec": round(elapsed, 3),
        "stats": extra_stats,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return PostprocessResult(
        mode="staver",
        backend_detail=backend_detail,
        input_pg_path=core_p,
        output_pg_path=out_pg_path,
        metadata_json_path=meta_path,
        elapsed_sec=elapsed,
        n_proteins_in=len(pg_names),
        n_proteins_out=len(pg_names),
        isolated_from_core_benchmark=True,
    )
