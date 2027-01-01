#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

r"""
Round-2 P0 Closure & Provenance Verification Runner (`ImmeDIAte v2.3.1`).

Addresses every remaining P0 alignment and reproducibility check in one clean run:
  [Part A — P0-1a] Internal PG-FDR Stratum (`PEP < 0.15` distinct sequences) vs Exported `N.Sequences`
                   2x2 Contingency Cross-Tab + `Reporting.Tier` & `*.pg_matrix.primary.tsv` check.
  [Part B — P0-1b & P0-3] Primary-Tier (`ImmeDIAte N.Sequences >= 2`) AND `ALL-Shared` 5-Arm
                   Jointly-Quantified Common-Set Paired 1,000-Bootstrap 95% CIs (Slope, Q1 Slope,
                   CV, H_MAE, Y_MAE, E_MAE), Full 4-Bin Weighted Human MAE Decomposition (summing to 100%),
                   plus exact member manifest TSV with SHA-256 checksum.
  [Part C — P0-4]  Full End-to-End `v2.3.1` Pass-1 Stratified Distillation (`stratify_pg_fdr=True`)
                   Provenance on 6-Run Arabidopsis (if `pass1_cache/*.npz` & `predicted_lib.parquet`
                   are present): prints old vs new empirical library SHA-256 hashes, Human/Entrapment
                   member delta, optional Pass-2 + Stage-2 full re-run if `--arath-raw-dir` is passed,
                   exact FASTA SHA-256 & taxonomy exclusion breakdown, and both PyTorch allocated VRAM
                   and process-level GPU VRAM + CPU RSS RAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import warnings

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "engine"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rtdia  # noqa: E402
from benchmarks.audit_entrapment_fdr import (  # noqa: E402
    classify_pg_species,
    compute_entrapment_fdp,
    stratify_entrapment_precs_and_pgs,
)
from benchmarks.audit_hye_quant import (  # noqa: E402
    SPECIES_ORDER,
    build_consensus_abundance_quintiles,
    classify_hye_protein_group,
    compute_paired_bootstrap_diff,
    evaluate_hye_pg_matrix,
    load_pg_matrix_for_hye,
    load_species_accession_map,
)
from rtdia.joint_mbr import materialize_joint_pass2_tensors, score_joint_pass2_cohort  # noqa: E402
from rtdia.predict_lib import parse_fasta, parse_uniprot_header, tryptic_digest_protein  # noqa: E402
from rtdia.scoring import extract_canonical_stripped_seqs  # noqa: E402
from rtdia.search_libfree import distill_empirical_library, load_pass1_result_npz  # noqa: E402
from rtdia.speclib import load_rtdia_parquet_library  # noqa: E402
from rtdia.stage2_cohort import run_stage2_cohort  # noqa: E402


class _Utf8Tee:
    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(log_path, "w", encoding="utf-8", buffering=1)
        self._orig = sys.stdout

    def write(self, s: str) -> int:
        self._fh.write(s)
        try:
            self._orig.write(s)
        except UnicodeEncodeError:
            enc = getattr(self._orig, "encoding", None) or "ascii"
            self._orig.write(s.encode(enc, errors="replace").decode(enc, errors="replace"))
        return len(s)

    def flush(self) -> None:
        self._fh.flush()
        self._orig.flush()

    def close(self) -> None:
        self._fh.close()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sample_process_memory() -> Dict[str, float]:
    """Capture both PyTorch allocated/reserved VRAM and process-level CPU RSS + GPU VRAM."""
    info: Dict[str, float] = {}
    try:
        import psutil

        rss_gb = psutil.Process().memory_info().rss / (1024.0 ** 3)
        info["process_cpu_rss_gb"] = round(rss_gb, 3)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            info["torch_vram_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)
            info["torch_vram_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / (1024.0 ** 3), 3)
            free_b, total_b = torch.cuda.mem_get_info()
            info["device_vram_used_gb"] = round((total_b - free_b) / (1024.0 ** 3), 3)
    except Exception:
        pass
    return info


def _load_gqs(cohort_dir: Path) -> Tuple[List[Path], Path]:
    gq_dir = cohort_dir / "gpuquant"
    gqs = sorted(gq_dir.glob("*.gpuquant")) if gq_dir.is_dir() else sorted(cohort_dir.glob("*.gpuquant"))
    lib_idx = cohort_dir / "library_index.parquet"
    if not gqs or not lib_idx.is_file():
        raise FileNotFoundError(f"Missing .gpuquant or library_index.parquet in {cohort_dir}")
    return gqs, lib_idx


def run_part_a_tier_crosstab(cohorts: Sequence[Tuple[str, Path]], out_dir: Path) -> Dict[str, object]:
    print("\n" + "=" * 108)
    print(f"PART A — INTERNAL PG-FDR STRATUM vs FINAL EXPORTED N.Sequences 2x2 CROSS-TAB (rtdia {rtdia.__version__})")
    print("=" * 108)
    out: Dict[str, object] = {}
    for lbl, cdir in cohorts:
        if not cdir.is_dir():
            continue
        gqs, lib_idx = _load_gqs(cdir)
        st = score_joint_pass2_cohort(gqs, lib_idx)
        res = run_stage2_cohort(gqs, lib_idx, out_dir / "part_a_default" / lbl, out_prefix=lbl, write_pr_matrix=False)
        pg_df = pl.read_csv(res.pg_matrix_path, separator="\t", infer_schema_length=5000)
        prim_df = pl.read_csv(res.primary_pg_matrix_path, separator="\t", infer_schema_length=5000) if res.primary_pg_matrix_path else None

        # Compare internal PG-FDR support sequence count (PEP<0.15) vs final exported N.Sequences
        internal_map = (st.pg_fdr_details or {}).get("pg_n_distinct_peps", {})
        exported_map = dict(
            zip(
                pg_df["Protein.Group"].cast(pl.Utf8).to_list(),
                pg_df["N.Sequences"].cast(pl.Int64).to_list(),
            )
        )
        c_2_2 = c_2_1 = c_1_2 = c_1_1 = 0
        for pg, exp_n in exported_map.items():
            int_n = int(internal_map.get(pg, 0))
            if int_n >= 2 and exp_n >= 2:
                c_2_2 += 1
            elif int_n >= 2 and exp_n <= 1:
                c_2_1 += 1
            elif int_n <= 1 and exp_n >= 2:
                c_1_2 += 1
            else:
                c_1_1 += 1
        agree_pct = 100.0 * (c_2_2 + c_1_1) / max(1, len(exported_map))
        print(
            f"  [{lbl}] total={len(exported_map):,} | primary_file_rows={(prim_df.height if prim_df is not None else -1):,} "
            f"(N.Seq>=2={res.n_primary_proteins_2plus_pep:,}) | cols[:4]={pg_df.columns[:4]}\n"
            f"    2x2 (Internal_FDR >=2/<=1 x Exported_NSeq >=2/<=1): "
            f"(>=2,>=2)={c_2_2:,} | (>=2,<=1)={c_2_1:,} | (<=1,>=2)={c_1_2:,} | (<=1,<=1)={c_1_1:,} | Agreement={agree_pct:.2f}%"
        )
        out[lbl] = {
            "total_pgs": len(exported_map),
            "primary_pgs": res.n_primary_proteins_2plus_pep,
            "crosstab": {"int2_exp2": c_2_2, "int2_exp1": c_2_1, "int1_exp2": c_1_2, "int1_exp1": c_1_1},
            "agreement_pct": round(agree_pct, 3),
            "pg_matrix_path": str(res.pg_matrix_path),
            "primary_pg_matrix_path": str(res.primary_pg_matrix_path),
        }
    return out


def run_part_b_primary_tier_5arm_and_mae_decomp(
    hye_fasta: Path,
    v23_lf_full: Path,
    v23_lf_prim: Path,
    v23_sl_full: Optional[Path],
    v23_sl_prim: Optional[Path],
    diann_ha_pg: Path,
    diann_prec_pg: Path,
    alphadia_pg: Path,
    out_dir: Path,
) -> Dict[str, object]:
    print("\n" + "=" * 108)
    print("PART B — PRIMARY-TIER (N.Sequences >= 2) & ALL-SHARED 5-ARM PAIRED CIs + FULL 4-BIN WEIGHTED HUMAN MAE")
    print("=" * 108)
    acc_to_sp = load_species_accession_map(combined_fasta=hye_fasta)

    def _run_5arm_block(block_label: str, lf_p: Path, sl_p: Optional[Path], manifest_name: str) -> Dict[str, object]:
        arms: List[Tuple[str, Path]] = [
            ("ImmeDIAte_LibFree", lf_p),
            ("DIANN22_HighAcc", diann_ha_pg),
            ("DIANN22_Prec", diann_prec_pg),
            ("AlphaDIA_292", alphadia_pg),
        ]
        if sl_p is not None and sl_p.is_file():
            arms.insert(1, ("ImmeDIAte_SameLib", sl_p))

        # Strict multi-arm jointly-quantified single-species common set (>=2 reps/cond in EVERY arm)
        quant_sets: List[Set[str]] = []
        id_sets: List[Set[str]] = []
        for _, pth in arms:
            pns, ma, mb, _, _ = load_pg_matrix_for_hye(pth, "E10H50Y40", "E40H50Y10")
            id_sets.append(set(pns))
            ok_a = (np.isfinite(ma) & (ma > 0.0)).sum(axis=1) >= 2
            ok_b = (np.isfinite(mb) & (mb > 0.0)).sum(axis=1) >= 2
            quant_sets.append(
                {pns[i] for i in np.flatnonzero(ok_a & ok_b) if classify_hye_protein_group(pns[i], acc_to_sp) in SPECIES_ORDER}
            )
        shared_ids = set.intersection(*id_sets)
        common_pgs = set.intersection(*quant_sets)
        sorted_common = sorted(common_pgs)
        sha = hashlib.sha256("\n".join(sorted_common).encode("utf-8")).hexdigest()[:16]
        q_map = build_consensus_abundance_quintiles(arms, common_pgs, acc_to_sp)

        sp_cnt = {sp: sum(1 for p in sorted_common if classify_hye_protein_group(p, acc_to_sp) == sp) for sp in SPECIES_ORDER}
        print(
            f"\n--- [{block_label}] shared_IDs={len(shared_ids):,} -> strictly_joint_quant={len(common_pgs):,} "
            f"(H={sp_cnt['HUMAN']:,}, Y={sp_cnt['YEAST']:,}, E={sp_cnt['ECOLI']:,}; sha256={sha}) ---"
        )
        man_path = out_dir / manifest_name
        pl.DataFrame(
            {
                "Protein.Group": sorted_common,
                "Species": [classify_hye_protein_group(p, acc_to_sp) for p in sorted_common],
                "Consensus.Quintile": [int(q_map.get(p, 0)) for p in sorted_common],
            }
        ).write_csv(man_path, separator="\t")

        per_arm_res: Dict[str, object] = {}
        print(
            f"  {'Method':<20} | {'CV%':>5} | {'Slope':>6} | {'Q1Slp':>5} | {'H_MAE':>5} | {'Y_MAE':>5} | {'E_MAE':>5} | "
            f"{'t@1FDP':>6} | {'BH1%(TPR/FDP)':>14}"
        )
        print("  " + "-" * 102)
        for lbl, pth in arms:
            r = evaluate_hye_pg_matrix(pth, acc_to_sp, restrict_pg_set=common_pgs, fixed_quintile_map=q_map)
            ps = r["per_species"]
            q1 = r["quintiles"][0] if r.get("quintiles") else {}
            bh = r["de_bh_welch"]
            print(
                f"  {lbl:<20} | {r['median_cv_pct_all']:4.2f}% | {r['anchored_slope']:6.4f} | "
                f"{q1.get('anchored_slope', float('nan')):5.3f} | {ps['HUMAN']['mae_centered']:5.3f} | "
                f"{ps['YEAST']['mae_centered']:5.3f} | {ps['ECOLI']['mae_centered']:5.3f} | "
                f"{100*r['de_welch_t']['tpr_fdp1pct']:5.1f}% | {100*bh['bh01_tpr']:4.1f}%/{100*bh['bh01_fdp']:5.2f}%"
            )
            per_arm_res[lbl] = {
                "cv": round(float(r["median_cv_pct_all"]), 3),
                "slope": round(float(r["anchored_slope"]), 4),
                "q1_slope": round(float(q1.get("anchored_slope", float("nan"))), 4),
                "h_mae": round(float(ps["HUMAN"]["mae_centered"]), 4),
                "y_mae": round(float(ps["YEAST"]["mae_centered"]), 4),
                "e_mae": round(float(ps["ECOLI"]["mae_centered"]), 4),
                "t_tpr1": round(float(r["de_welch_t"]["tpr_fdp1pct"]), 4),
                "bh01_tpr": round(float(bh["bh01_tpr"]), 4),
                "bh01_fdp": round(float(bh["bh01_fdp"]), 4),
            }

        # Paired 1,000-bootstrap 95% CIs vs DIA-NN HighAcc (and LibFree vs Prec & AlphaDIA)
        arm_dict = dict(arms)
        paired_list = [
            ("ImmeDIAte_LibFree", "DIANN22_HighAcc"),
            ("ImmeDIAte_LibFree", "DIANN22_Prec"),
            ("ImmeDIAte_LibFree", "AlphaDIA_292"),
        ]
        if "ImmeDIAte_SameLib" in arm_dict:
            paired_list.insert(0, ("ImmeDIAte_SameLib", "DIANN22_HighAcc"))
        paired_out: Dict[str, object] = {}
        print(f"  [Paired 1,000-Bootstrap 95% CIs on exact n={len(common_pgs):,} set]:")
        for a_lbl, b_lbl in paired_list:
            pd = compute_paired_bootstrap_diff(
                arm_dict[a_lbl], arm_dict[b_lbl], common_pgs, acc_to_sp, n_boot=1000, fixed_quintile_map=q_map
            )
            paired_out[f"{a_lbl}_minus_{b_lbl}"] = pd
            print(
                f"    {a_lbl:<18} - {b_lbl:<15} | ΔSlp={pd['d_slope']:+.4f} [{pd['d_slope_lo']:+.4f}..{pd['d_slope_hi']:+.4f}] | "
                f"ΔQ1={pd.get('d_q1_slope', float('nan')):+.4f} [{pd.get('d_q1_slope_lo', float('nan')):+.4f}..{pd.get('d_q1_slope_hi', float('nan')):+.4f}] | "
                f"ΔCV={pd['d_cv_pp']:+.2f}pp [{pd['d_cv_lo']:+.2f}..{pd['d_cv_hi']:+.2f}] | "
                f"ΔH={pd['d_hmae']:+.4f} [{pd['d_hmae_lo']:+.4f}..{pd['d_hmae_hi']:+.4f}] | "
                f"ΔY={pd['d_ymae']:+.4f} [{pd['d_ymae_lo']:+.4f}..{pd['d_ymae_hi']:+.4f}] | "
                f"ΔE={pd['d_emae']:+.4f} [{pd['d_emae_lo']:+.4f}..{pd['d_emae_hi']:+.4f}]"
            )
        return {
            "n_shared_ids": len(shared_ids),
            "n_common_quant": len(common_pgs),
            "species_counts": sp_cnt,
            "sha256": sha,
            "manifest": str(man_path),
            "per_arm": per_arm_res,
            "paired_ci": paired_out,
            "sorted_common": sorted_common,
        }

    blk_prim = _run_5arm_block("PRIMARY_TIER (ImmeDIAte N.Sequences >= 2)", v23_lf_prim, v23_sl_prim, "manifest_5arm_primary_2plus.tsv")
    blk_all = _run_5arm_block("ALL_SHARED (Unfiltered ImmeDIAte)", v23_lf_full, v23_sl_full, "manifest_5arm_all_shared.tsv")

    # Full 4-Bin Weighted Human MAE Contribution Table (summing exactly to 100.0% of total ΔH_MAE!)
    common_all = blk_all["sorted_common"]
    df_lf = pl.read_csv(v23_lf_full, separator="\t", infer_schema_length=5000)
    ns_map = dict(zip(df_lf["Protein.Group"].cast(pl.Utf8).to_list(), df_lf["N.Sequences"].cast(pl.Int64).to_list()))

    def _ctr_human_abs_err(pth: Path, pgs: Sequence[str]) -> np.ndarray:
        pns, ma, mb, _, _ = load_pg_matrix_for_hye(pth, "E10H50Y40", "E40H50Y10")
        p2i = {p: i for i, p in enumerate(pns)}
        out_fc = np.full((len(pgs),), np.nan, dtype=np.float64)
        for k, pg in enumerate(pgs):
            idx = p2i[pg]
            va = ma[idx][np.isfinite(ma[idx]) & (ma[idx] > 0.0)]
            vb = mb[idx][np.isfinite(mb[idx]) & (mb[idx] > 0.0)]
            out_fc[k] = float(np.mean(np.log2(va)) - np.mean(np.log2(vb)))
        return np.abs(out_fc - float(np.median(out_fc)))

    h_pgs = [p for p in common_all if classify_hye_protein_group(p, acc_to_sp) == "HUMAN"]
    err_lf = _ctr_human_abs_err(v23_lf_full, h_pgs)
    err_ha = _ctr_human_abs_err(diann_ha_pg, h_pgs)
    ns_h = np.array([int(ns_map.get(p, 0)) for p in h_pgs], dtype=np.int32)
    tot_dh = float(np.mean(err_lf) - np.mean(err_ha))

    print(f"\n--- [FULL 4-BIN WEIGHTED HUMAN MAE DECOMPOSITION (n_H={len(h_pgs):,}, Total ΔH_MAE={tot_dh:+.4f})] ---")
    print(f"  {'N.Sequences Bin':<16} | {'n_H':>5} | {'Wt%':>6} | {'Im_LF MAE':>9} | {'DIANN_HA MAE':>12} | {'ΔMAE':>8} | {'Wt*ΔMAE':>9} | {'Share%':>7}")
    print("  " + "-" * 94)
    decomp_rows = []
    for b_lbl, mask in [
        ("1-pep", ns_h == 1),
        ("2-pep", ns_h == 2),
        ("3-5 pep", (ns_h >= 3) & (ns_h <= 5)),
        (">=6 pep", ns_h >= 6),
    ]:
        cnt = int(mask.sum())
        wt = cnt / float(len(h_pgs))
        m_lf = float(np.mean(err_lf[mask]))
        m_ha = float(np.mean(err_ha[mask]))
        dm = m_lf - m_ha
        w_dm = wt * dm
        sh = 100.0 * w_dm / tot_dh if abs(tot_dh) > 1e-12 else 0.0
        print(f"  {b_lbl:<16} | {cnt:5d} | {100*wt:5.2f}% | {m_lf:9.4f} | {m_ha:12.4f} | {dm:+8.4f} | {w_dm:+9.5f} | {sh:6.1f}%")
        decomp_rows.append({"bin": b_lbl, "n_h": cnt, "wt_pct": round(100 * wt, 2), "im_lf_mae": round(m_lf, 4), "diann_ha_mae": round(m_ha, 4), "d_mae": round(dm, 4), "share_pct": round(sh, 1)})

    blk_prim.pop("sorted_common", None)
    blk_all.pop("sorted_common", None)
    return {"primary_2plus": blk_prim, "all_shared": blk_all, "human_mae_weighted_decomp": decomp_rows}


def run_part_c_arath_pass1_provenance_and_fasta(
    hye_fasta: Path,
    human_fasta: Path,
    arath_fasta: Path,
    arath_dir: Path,
    arath_raw_dir: Optional[Path],
    out_dir: Path,
) -> Dict[str, object]:
    print("\n" + "=" * 108)
    print(f"PART C — FASTA PROVENANCE & END-TO-END v{rtdia.__version__} PASS-1 STRATIFIED DISTILLATION CHECK")
    print("=" * 108)
    # 1. Exact FASTA SHA-256 and taxonomy breakdown
    fasta_info: Dict[str, object] = {}
    for tag, fp in [("hye_combined", hye_fasta), ("human_reviewed", human_fasta), ("arath_reviewed", arath_fasta)]:
        if not fp.is_file():
            continue
        sha = _sha256_file(fp)[:16]
        n_tot = n_9606 = n_yeast = n_ecoli = n_arath = n_other = 0
        with fp.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln.startswith(">"):
                    continue
                n_tot += 1
                m = re.search(r"OX=(\d+)", ln)
                ox = m.group(1) if m else ""
                if ox == "9606":
                    n_9606 += 1
                elif ox in ("559292", "4932", "285006"):
                    n_yeast += 1
                elif ox in ("83333", "562", "83334", "511145"):
                    n_ecoli += 1
                elif ox == "3702":
                    n_arath += 1
                else:
                    n_other += 1
        print(
            f"  [FASTA {tag:<15}] sha256={sha} | total={n_tot:,} "
            f"(OX=9606:{n_9606:,}, Yeast:{n_yeast:,}, Ecoli:{n_ecoli:,}, Arath:{n_arath:,}, Other/Viral:{n_other:,})"
        )
        fasta_info[tag] = {
            "path": str(fp),
            "sha256_16": sha,
            "total": n_tot,
            "ox_9606": n_9606,
            "yeast": n_yeast,
            "ecoli": n_ecoli,
            "arath": n_arath,
            "other_viral": n_other,
        }

    # 2. Check cached Pass-1 artifacts in `arath_dir` for end-to-end v2.3.1 stratified distillation!
    p1_cache_dir = arath_dir / "pass1_cache"
    pred_lib_p = arath_dir / "predicted_lib.parquet"
    old_emp_p = arath_dir / "rtdia_empirical.parquet"
    distill_info: Dict[str, object] = {}

    if p1_cache_dir.is_dir() and pred_lib_p.is_file():
        npz_files = sorted(p1_cache_dir.glob("*.npz"))
        print(f"\n  [Pass-1 Re-Distill] Found {len(npz_files)} cached Pass-1 .npz files + {pred_lib_p.name}!")
        human_accs = {p.accession for p in parse_fasta(human_fasta)}
        entrap_accs = {p.accession for p in parse_fasta(arath_fasta)} - human_accs

        t0 = time.perf_counter()
        pred_lib = load_rtdia_parquet_library(pred_lib_p, bucket_bounds=None)
        p1_res = [load_pass1_result_npz(f) for f in npz_files]
        new_emp_dir = out_dir / "arath_v231_redistilled"
        new_emp_dir.mkdir(parents=True, exist_ok=True)
        new_emp_p = new_emp_dir / "rtdia_empirical_v231.parquet"
        d_res = distill_empirical_library(pred_lib, p1_res, out_parquet=new_emp_p, distill_fdr=0.01, stratify_pg_fdr=True)
        dt_dist = time.perf_counter() - t0

        def _count_lib_species(lib_p: Path) -> Dict[str, int]:
            df = pl.read_parquet(lib_p, columns=["Precursor.Id", "Protein.Group", "Proteotypic"])
            pgs = df.filter(pl.col("Proteotypic"))["Protein.Group"].cast(pl.Utf8).unique().to_list()
            h_pg = sum(1 for pg in pgs if classify_pg_species(pg, human_accs, entrap_accs) == "HUMAN")
            e_pg = sum(1 for pg in pgs if classify_pg_species(pg, human_accs, entrap_accs) == "ENTRAP")
            return {"n_precs": df.height, "n_h_pg": h_pg, "n_e_pg": e_pg}

        new_stats = _count_lib_species(new_emp_p)
        old_stats = _count_lib_species(old_emp_p) if old_emp_p.is_file() else {}
        old_sha = _sha256_file(old_emp_p)[:16] if old_emp_p.is_file() else "n/a"
        new_sha = _sha256_file(new_emp_p)[:16]
        print(
            f"    Old empirical lib (sha={old_sha}): precs={old_stats.get('n_precs', -1):,}, "
            f"H_PG={old_stats.get('n_h_pg', -1):,}, E_PG={old_stats.get('n_e_pg', -1):,}\n"
            f"    New v2.3.1 lib    (sha={new_sha}): precs={new_stats['n_precs']:,}, "
            f"H_PG={new_stats['n_h_pg']:,}, E_PG={new_stats['n_e_pg']:,} (distilled in {dt_dist:.2f}s)"
        )
        distill_info = {
            "n_pass1_npz": len(npz_files),
            "old_sha256_16": old_sha,
            "new_sha256_16": new_sha,
            "old_lib_stats": old_stats,
            "new_lib_stats": new_stats,
            "distill_sec": round(dt_dist, 2),
            "mem_after_distill": _sample_process_memory(),
        }

        # If raw_dir is provided, run the complete v2.3.1 Stage-1 + Stage-2 on the newly distilled library!
        if arath_raw_dir is not None and arath_raw_dir.is_dir():
            print(f"\n  [End-to-End Pass-2 + Stage-2] Running run_cohort_stage1.py with NEW v2.3.1 empirical library on {arath_raw_dir}...")
            t_p2 = time.perf_counter()
            cmd = [
                sys.executable,
                str(REPO_ROOT / "benchmarks" / "run_cohort_stage1.py"),
                "--raw-dir",
                str(arath_raw_dir),
                "--speclib",
                str(new_emp_p),
                "--decoy-mode",
                "mutated",
                "--out-dir",
                str(new_emp_dir),
                "--out-prefix",
                "arath_v231_full",
            ]
            rc = subprocess.call(cmd)
            dt_p2 = time.perf_counter() - t_p2
            print(f"    [Pass-2 + Stage-2 Exit rc={rc}] wall_time={dt_p2:.2f}s | mem={_sample_process_memory()}")
            distill_info["pass2_stage2_rc"] = rc
            distill_info["pass2_stage2_sec"] = round(dt_p2, 2)

            if rc == 0:
                pg_p = new_emp_dir / "arath_v231_full.pg_matrix.tsv"
                pr_p = new_emp_dir / "arath_v231_full.pr_matrix.tsv"
                pg_df = pl.read_csv(pg_p, separator="\t", infer_schema_length=5000)
                pr_df = pl.read_csv(pr_p, separator="\t", infer_schema_length=5000)

                human_il_set: Set[str] = set()
                for hp in parse_fasta(human_fasta):
                    for pep_seq, _ in tryptic_digest_protein(hp.sequence):
                        human_il_set.add(pep_seq.replace("I", "L"))
                homolog_cache: Dict[str, bool] = {}

                pr_seqs = extract_canonical_stripped_seqs(pr_df["Precursor.Id"].cast(pl.Utf8).to_numpy()).tolist()
                pr_pgs = pr_df["Protein.Group"].cast(pl.Utf8).to_list()
                pg_all = set(pg_df["Protein.Group"].cast(pl.Utf8).to_list())
                pg_2p = set(pg_df.filter(pl.col("N.Sequences") >= 2)["Protein.Group"].cast(pl.Utf8).to_list())
                pg_1p = set(pg_df.filter(pl.col("N.Sequences") == 1)["Protein.Group"].cast(pl.Utf8).to_list())

                print("\n  [END-TO-END v2.3.1 6-RUN ARABIDOPSIS ENTRAPMENT AUDIT (Fresh Stratified Pass-1 -> Pass-2 -> Stage-2)]")
                print(f"  {'Tier':<20} | {'Filter':<7} | {'H':>6} | {'E':>4} | {'FDP_low':>8} | {'FDP_comb':>8}")
                print("  " + "-" * 68)
                e2e_audit: Dict[str, object] = {}
                for tier_lbl, fset in [("ALL_PGs (full)", pg_all), ("Primary (>=2-pep)", pg_2p), ("Exploratory (1-pep)", pg_1p)]:
                    st_f = stratify_entrapment_precs_and_pgs(pr_seqs, pr_pgs, human_accs, entrap_accs, human_il_set, homolog_cache, pg_filter_set=fset)
                    e2e_audit[tier_lbl] = {}
                    for fn, ek in (("Raw", "ne_g_raw"), ("No-I/L", "ne_g_no_il"), ("No-1AA", "ne_g_unrel")):
                        hc, ec = int(st_f["nt_g"]), int(st_f[ek])
                        fc, fl = compute_entrapment_fdp(hc, ec, 0.7050) if (hc + ec) > 0 else (0.0, 0.0)
                        print(f"  {tier_lbl:<20} | {fn:<7} | {hc:6,d} | {ec:4,d} | {100*fl:7.2f}% | {100*fc:7.2f}%")
                        e2e_audit[tier_lbl][fn] = {"H": hc, "E": ec, "fdp_low": fl, "fdp_comb": fc}
                distill_info["e2e_arath_audit"] = e2e_audit
    else:
        print(f"  [Pass-1 Re-Distill] Skipped (missing pass1_cache/ or predicted_lib.parquet in {arath_dir})")

    return {"fasta": fasta_info, "pass1_redistill": distill_info, "final_mem": _sample_process_memory()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-2 P0 Closure & Provenance Verification Runner (v2.3.1)")
    parser.add_argument("--hye-fasta", required=True)
    parser.add_argument("--hye-libfree-dir", required=True)
    parser.add_argument("--hye-samelib-dir", default=None)
    parser.add_argument("--diann-prec-dir", required=True)
    parser.add_argument("--diann-highacc-dir", required=True)
    parser.add_argument("--alphadia-dir", required=True)
    parser.add_argument("--arath-cohort-dir", required=True)
    parser.add_argument("--arath-raw-dir", default=None, help="Optional 6-run .raw dir to run full v2.3.1 Pass-2+Stage-2 on newly stratified empirical lib")
    parser.add_argument("--human-fasta", required=True)
    parser.add_argument("--arath-fasta", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "p0_round2_closure.log"
    tee = _Utf8Tee(log_path)
    orig = sys.stdout
    sys.stdout = tee  # type: ignore[assignment]
    t0 = time.perf_counter()
    try:
        print(f"[ImmeDIAte Package Version] rtdia.__version__ = {rtdia.__version__} | initial_mem={_sample_process_memory()}")
        cohorts_a: List[Tuple[str, Path]] = [
            ("arath_6run", Path(args.arath_cohort_dir)),
            ("hye_libfree", Path(args.hye_libfree_dir)),
        ]
        if args.hye_samelib_dir:
            cohorts_a.append(("hye_samelib", Path(args.hye_samelib_dir)))

        part_a = run_part_a_tier_crosstab(cohorts_a, out_dir)

        lf_full = Path(part_a["hye_libfree"]["pg_matrix_path"])
        lf_prim = Path(part_a["hye_libfree"]["primary_pg_matrix_path"])
        sl_full = Path(part_a["hye_samelib"]["pg_matrix_path"]) if "hye_samelib" in part_a else None
        sl_prim = Path(part_a["hye_samelib"]["primary_pg_matrix_path"]) if "hye_samelib" in part_a else None

        part_b = run_part_b_primary_tier_5arm_and_mae_decomp(
            Path(args.hye_fasta),
            lf_full,
            lf_prim,
            sl_full,
            sl_prim,
            Path(args.diann_highacc_dir) / "report.pg_matrix.tsv",
            Path(args.diann_prec_dir) / "report.pg_matrix.tsv",
            Path(args.alphadia_dir) / "pg.matrix.parquet",
            out_dir,
        )

        part_c = run_part_c_arath_pass1_provenance_and_fasta(
            Path(args.hye_fasta),
            Path(args.human_fasta),
            Path(args.arath_fasta),
            Path(args.arath_cohort_dir),
            Path(args.arath_raw_dir) if args.arath_raw_dir else None,
            out_dir,
        )

        payload = {
            "rtdia_version": rtdia.__version__,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "part_a_tier_crosstab": part_a,
            "part_b_primary_5arm_and_mae": part_b,
            "part_c_provenance": part_c,
        }
        out_json = out_dir / "p0_round2_closure.json"
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[DONE] Round-2 P0 closure complete in {payload['elapsed_s']:.1f} s -> {log_path}")
        return 0
    finally:
        sys.stdout = orig
        tee.close()


if __name__ == "__main__":
    raise SystemExit(main())
