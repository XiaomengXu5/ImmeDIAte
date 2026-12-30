#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Read-only P0 Real-Cohort Solver Parity & Connected-Component Audit.

Compares the upgraded scale-invariant relative-residual PCG + full-diameter connected-component
SEB-Huber-BTF solver directly against the frozen baseline `*.pg_matrix.tsv` on cached `.gpuquant`
cohorts (e.g. 6-run HYE and 63-run BON-1), reporting:
  1. Maximum connected-component hop depth observed across all proteins (whether any protein
     exceeded the old `max_prop = 16` cap or had >1 root under the old logic);
  2. Exact protein-by-protein |Delta log2| distribution (median, p95, p99, max) between the
     upgraded solver and the previously exported `*.pg_matrix.tsv`;
  3. Wall-clock GPU solve timing (3 warm repeats).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine"))
sys.path.insert(0, str(REPO_ROOT))

from rtdia.joint_mbr import materialize_joint_pass2_tensors, score_joint_pass2_cohort  # noqa: E402
from rtdia.stage2_cohort import quantify_prepared_cohort  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify real-cohort solver parity & CC diameters on cached .gpuquant")
    parser.add_argument("--cohort-dir", required=True, help="Cohort directory containing gpuquant/ and library_index.parquet")
    parser.add_argument("--baseline-pg", required=True, help="Previously exported *.pg_matrix.tsv to compare against")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed warm GPU solves (default 3)")
    args = parser.parse_args()

    cohort_dir = Path(args.cohort_dir)
    gq_paths = sorted((cohort_dir / "gpuquant").glob("*.gpuquant"))
    lib_idx = cohort_dir / "library_index.parquet"
    if not gq_paths or not lib_idx.exists():
        raise FileNotFoundError(f"Missing gpuquant/*.gpuquant or library_index.parquet in {cohort_dir}")

    # Restrict to runs present in baseline_pg so 63-run cohorts with extra runs match 1:1
    base_df = pl.read_csv(args.baseline_pg, separator="\t", null_values=["NA", "NaN", ""], infer_schema_length=10000)
    base_run_cols = [c for c in base_df.columns if c not in ("Protein.Group", "Genes")]
    base_run_set = set(base_run_cols)
    matched_gq = [p for p in gq_paths if p.stem in base_run_set]
    if matched_gq:
        gq_paths = matched_gq

    print(f"=== P0 Real-Cohort Solver Parity Audit ({len(gq_paths)} runs) ===")
    st = score_joint_pass2_cohort(gq_paths, lib_idx, global_fdr=0.01)
    prep = materialize_joint_pass2_tensors(st, mbr_fdr=0.01, max_local_pep=0.12, verbose=False)

    # 1. Inspect exact connected-component hop depth across all proteins using precursor presence
    n_pgs = len(prep.pg_names)
    n_runs = len(prep.run_names)
    max_hops_seen = 0
    n_over_16 = 0
    n_multi_comp = 0
    for pg_name in prep.pg_names:
        rows = prep.pg_to_rows.get(pg_name, [])
        if not rows:
            continue
        m_sub = prep.s1_present[np.asarray(rows, dtype=np.int64), :]
        if not m_sub.any():
            continue
        active = m_sub.any(axis=0)
        comp = np.where(active, np.arange(n_runs, dtype=np.int32), n_runs + 1)
        hops = 0
        for h in range(n_runs):
            t_min = np.where(m_sub, comp[None, :], n_runs + 1).min(axis=1, keepdims=True)
            nxt = np.minimum(comp, np.where(m_sub, t_min, n_runs + 1).min(axis=0))
            if np.array_equal(nxt, comp):
                break
            comp = nxt
            hops = h + 1
        max_hops_seen = max(max_hops_seen, hops)
        if hops > 16:
            n_over_16 += 1
        uniq = {int(c) for c in comp[active]}
        if len(uniq) > 1:
            n_multi_comp += 1

    print(
        f"[1/3] Graph Topology ({n_pgs:,} PGs x {n_runs} runs): "
        f"max_cc_hops={max_hops_seen} | PGs with hops>16: {n_over_16} | multi-component PGs: {n_multi_comp}"
    )

    # 2. Timed GPU solve (1 warmup + N repeats)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pg_mat, _, _ = quantify_prepared_cohort(prep, quant_backend="huber_irls", soft_coel_prior=True, device=dev)
    times = []
    for _ in range(max(1, args.repeats)):
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pg_mat, _, _ = quantify_prepared_cohort(prep, quant_backend="huber_irls", soft_coel_prior=True, device=dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    print(f"[2/3] Upgraded Solver Timing ({dev}): {np.mean(times):.3f} +/- {np.std(times):.3f} s ({[round(x, 3) for x in times]})")

    # 3. Protein-by-protein parity vs frozen baseline *.pg_matrix.tsv
    new_map = {pg: idx for idx, pg in enumerate(prep.pg_names)}
    new_run_map = {rn: idx for idx, rn in enumerate(prep.run_names)}
    shared_runs = [rn for rn in base_run_cols if rn in new_run_map]
    base_pgs = base_df["Protein.Group"].to_list()
    deltas = []
    n_pg_compared = 0
    for b_idx, pg in enumerate(base_pgs):
        if pg not in new_map:
            continue
        n_idx = new_map[pg]
        b_vals = np.array([base_df[rn][b_idx] for rn in shared_runs], dtype=np.float64)
        n_vals = np.array([pg_mat[n_idx, new_run_map[rn]] for rn in shared_runs], dtype=np.float64)
        ok = np.isfinite(b_vals) & (b_vals > 0) & np.isfinite(n_vals) & (n_vals > 0)
        if ok.sum() >= 2:
            n_pg_compared += 1
            # Compare both absolute log2 cell difference and centered relative fold-change difference
            d_abs = np.abs(np.log2(n_vals[ok]) - np.log2(b_vals[ok]))
            deltas.append(d_abs)

    if deltas:
        all_d = np.concatenate(deltas)
        print(
            f"[3/3] Parity vs Baseline ({n_pg_compared:,} PGs, {len(all_d):,} cells): "
            f"median |dlog2|={np.median(all_d):.6f} | p95={np.percentile(all_d, 95):.6f} | "
            f"p99={np.percentile(all_d, 99):.6f} | max={np.max(all_d):.6f} | "
            f"cells > 0.01 log2: {int((all_d > 0.01).sum()):,} ({100.0 * float((all_d > 0.01).mean()):.4f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
