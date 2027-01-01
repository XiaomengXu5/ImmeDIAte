#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Entrapment FDR Audit (Wen et al., Nature Methods 2025).

Evaluates empirical False Discovery Proportion (FDP) on real pure-Human Orbitrap Astral runs
searched against a combined `Human + Arabidopsis thaliana (Taxon 3702)` proteome library:
  1. Single-run Pass-1 Library-Free Precursor & Picked-Protein FDP calibration curve
     (`nominal FDR = 0.5%, 1.0%, 2.0%, 5.0%`) from `pass1_cache/*.npz`.
  2. Distilled Empirical Library (`rtdia_empirical.parquet`) Precursor & Protein-Group FDP.
  3. Final Stage-2 Zero-Reread Cohort (`pr_matrix.tsv` & `pg_matrix.tsv`) Precursor & Protein-Group FDP.

Reports BOTH exact Wen et al. (2025) / FDRBench estimators:
  - Combined (upper-bound) FDP : `N_E * (1 + 1/r) / (N_T + N_E)`
  - Lower-bound FDP            : `N_E             / (N_T + N_E)` (no `1/r` factor)
across three transparent eukaryotic homology tiers:
  - `Raw`            : excludes exact string-shared Human+Arath peptides
  - `Excl. I/L`      : additionally excludes I/L-isobaric Human peptides (mandatory per Wen et al. 2025)
  - `Excl. I/L+1AA`  : additionally excludes 1-AA conserved eukaryotic homologs (e.g. Tubulin/Histone/VCP)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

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
from rtdia.predict_lib import parse_fasta  # noqa: E402
from rtdia.scoring import compute_picked_protein_fdr, compute_tdc_qvalues  # noqa: E402
from rtdia.search_libfree import load_pass1_result_npz  # noqa: E402
from rtdia.speclib import load_rtdia_parquet_library  # noqa: E402

_STD_AA_IL = "ACDEFGHKLMNPQRSTVWY"  # 19 canonical residues with I collapsed -> L
_META_COLS = {
    "Protein.Group",
    "Protein.Ids",
    "Protein.Names",
    "Genes",
    "First.Protein.Description",
    "N.Sequences",
    "N.Proteotypic.Sequences",
    "Reporting.Tier",
    "Precursor.Id",
    "Stripped.Sequence",
    "Modified.Sequence",
    "Precursor.Charge",
    "Proteotypic",
}


def classify_pg_species(pg_str: str, human_accs: Set[str], entrap_accs: Set[str]) -> str:
    """
    Classify a `;`-joined `Protein.Group` string:
      - 'HUMAN'  : contains >= 1 Human accession (including conserved Human+Arath orthologs)
      - 'ENTRAP' : contains >= 1 Entrapment accession and ZERO Human accessions
      - 'OTHER'  : empty or unmapped
    """
    if not pg_str:
        return "OTHER"
    parts = [p.strip() for p in pg_str.split(";") if p.strip()]
    if any(p in human_accs for p in parts):
        return "HUMAN"
    if any(p in entrap_accs for p in parts):
        return "ENTRAP"
    return "OTHER"


def is_1aa_homolog(seq_il: str, human_il_set: Set[str], cache: Dict[str, bool]) -> bool:
    """Exact O(19 * L) hash lookup checking whether `seq_il` is 1-AA from any Human I/L sequence."""
    cached = cache.get(seq_il)
    if cached is not None:
        return cached
    L = len(seq_il)
    for i in range(L):
        orig = seq_il[i]
        pre = seq_il[:i]
        suf = seq_il[i + 1 :]
        for c in _STD_AA_IL:
            if c != orig and (pre + c + suf) in human_il_set:
                cache[seq_il] = True
                return True
    cache[seq_il] = False
    return False


def compute_entrapment_fdp(n_t: int, n_e: int, r_ratio: float) -> Tuple[float, float]:
    """
    Return `(fdp_combined, fdp_lower)` following Wen et al. (Nature Methods 2025) / FDRBench:
      - `fdp_combined = N_E * (1 + 1/r) / (N_T + N_E)` (upper bound accounting for false targets)
      - `fdp_lower    = N_E             / (N_T + N_E)` (strict lower bound; zero false-target assumption)
    """
    denom = max(1, n_t + n_e)
    inv_r = 1.0 / max(r_ratio, 1e-9)
    fdp_combined = float(n_e * (1.0 + inv_r) / denom)
    fdp_lower = float(n_e / denom)
    return fdp_combined, fdp_lower


def compare_three_pg_fdr_schemes(
    best_scores: np.ndarray,
    is_decoy: np.ndarray,
    valid_mask: np.ndarray,
    protein_group: np.ndarray,
    proteotypic: np.ndarray,
    stripped_seq: np.ndarray,
    fdr_thresh: float = 0.01,
    pep_cut: float = 0.15,
) -> Dict[str, object]:
    """
    Compare three Protein-Group FDR schemes on identical Pass-1 scores & 1:1 paired Target/Decoys:
      1. `global_picked`           : Existing global multi-peptide Log-PEP Picked-Protein 1% FDR.
      2. `global_picked_2plus`     : Post-hoc >=2 distinct proteotypic peptides (pep < pep_cut) filter
                                     applied to Scheme 1 (measures pure evidence-bar effect).
      3. `picked_then_stratified`  : Exact Savitski 1:1 Picked-Protein competition FIRST (preserving
                                     strict H0 exchangeability Pr(T wins | winner in S_k, H0) = 1/2
                                     even when Target & Decoy have different observed peptide counts!),
                                     then independent TDC q-values inside the winning `1-pep` stratum
                                     and winning `>=2-pep` stratum separately.

    Also reports exact Target vs Decoy winner counts in each stratum under Scheme 1 vs Scheme 3
    to empirically verify (not assume!) decoy budget allocation across `1-pep` vs `>=2-pep` strata.
    """
    from rtdia.scoring import _estimate_monotonic_pep

    idx = np.flatnonzero(valid_mask & proteotypic)
    if len(idx) == 0:
        return {}

    # Count distinct proteotypic sequences per protein across the entire library (symmetric T & D)
    pg_lib_seqs: Dict[str, Set[str]] = {}
    proto_t_idx = np.flatnonzero(proteotypic & (~is_decoy))
    for pg_s, sq_s in zip(protein_group[proto_t_idx].tolist(), stripped_seq[proto_t_idx].tolist()):
        pg_str = str(pg_s)
        if pg_str:
            pg_lib_seqs.setdefault(pg_str, set()).add(str(sq_s))

    # Deduplicate to best charge state per (is_decoy, base_pg, stripped_seq)
    seq_best_t: Dict[Tuple[str, str], float] = {}
    seq_best_d: Dict[Tuple[str, str], float] = {}
    for sc, is_d, pg_s, sq_s in zip(
        best_scores[idx].tolist(),
        is_decoy[idx].tolist(),
        protein_group[idx].tolist(),
        stripped_seq[idx].tolist(),
    ):
        pg_str = str(pg_s)
        if not pg_str:
            continue
        sq_str = str(sq_s)
        if is_d:
            base = pg_str[6:] if pg_str.startswith("DECOY_") else pg_str
            prev = seq_best_d.get((base, sq_str))
            if prev is None or sc > prev:
                seq_best_d[(base, sq_str)] = sc
        else:
            prev = seq_best_t.get((pg_str, sq_str))
            if prev is None or sc > prev:
                seq_best_t[(pg_str, sq_str)] = sc

    t_keys = list(seq_best_t.keys())
    d_keys = list(seq_best_d.keys())
    n_st = len(t_keys)
    all_seq_scores = np.array(
        [seq_best_t[k] for k in t_keys] + [seq_best_d[k] for k in d_keys], dtype=np.float64
    )
    all_seq_dec = np.concatenate(
        [np.zeros((n_st,), dtype=bool), np.ones((len(d_keys),), dtype=bool)]
    )
    all_seq_pep = _estimate_monotonic_pep(all_seq_scores, all_seq_dec)

    neg_ln_cut = -float(np.log(pep_cut))
    ev_t: Dict[str, float] = {}
    max_t: Dict[str, float] = {}
    npep_t: Dict[str, int] = {}
    for pos, (base, _) in enumerate(t_keys):
        sc = all_seq_scores[pos]
        if base not in max_t or sc > max_t[base]:
            max_t[base] = sc
        pep_v = all_seq_pep[pos]
        if pep_v < pep_cut:
            ev_t[base] = ev_t.get(base, 0.0) + (-float(np.log(pep_v)) - neg_ln_cut)
            npep_t[base] = npep_t.get(base, 0) + 1

    ev_d: Dict[str, float] = {}
    max_d: Dict[str, float] = {}
    npep_d: Dict[str, int] = {}
    for pos, (base, _) in enumerate(d_keys):
        sc = all_seq_scores[n_st + pos]
        if base not in max_d or sc > max_d[base]:
            max_d[base] = sc
        pep_v = all_seq_pep[n_st + pos]
        if pep_v < pep_cut:
            ev_d[base] = ev_d.get(base, 0.0) + (-float(np.log(pep_v)) - neg_ln_cut)
            npep_d[base] = npep_d.get(base, 0) + 1

    all_pgs = list(set(max_t.keys()) | set(max_d.keys()))
    n_pg = len(all_pgs)
    picked_scores = np.empty((n_pg,), dtype=np.float64)
    picked_decoy = np.zeros((n_pg,), dtype=np.int32)
    picked_npep = np.zeros((n_pg,), dtype=np.int32)
    for k, base in enumerate(all_pgs):
        n_lib_s = max(1, len(pg_lib_seqs.get(base, ())))
        pen = 0.75 * float(np.log(n_lib_s))
        st = ((ev_t[base] - pen) if base in ev_t else (max_t[base] - 100.0 - pen)) if base in max_t else -1e9
        sd = ((ev_d[base] - pen) if base in ev_d else (max_d[base] - 100.0 - pen)) if base in max_d else -1e9
        if st > sd:
            picked_scores[k] = st
            picked_decoy[k] = 0
            picked_npep[k] = npep_t.get(base, 0)
        else:
            picked_scores[k] = sd
            picked_decoy[k] = 1
            picked_npep[k] = npep_d.get(base, 0)

    def _tdc_subset(mask: np.ndarray) -> Tuple[Set[str], int, int]:
        sub_i = np.flatnonzero(mask)
        if len(sub_i) == 0:
            return set(), 0, 0
        d_sub = picked_decoy[sub_i]
        s_sub = picked_scores[sub_i]
        ord_s = np.lexsort((-d_sub, -s_sub))
        d_o = d_sub[ord_s]
        t_o = 1 - d_o
        fdr = (np.cumsum(d_o, dtype=np.float64) + 1.0) / np.maximum(np.cumsum(t_o, dtype=np.float64), 1.0)
        q_o = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1])
        pass_pos = np.flatnonzero(q_o <= fdr_thresh)
        t_pgs: Set[str] = set()
        n_d = 0
        for p_idx in pass_pos:
            orig_k = int(sub_i[ord_s[p_idx]])
            if picked_decoy[orig_k] == 0:
                t_pgs.add(all_pgs[orig_k])
            else:
                n_d += 1
        return t_pgs, len(t_pgs), n_d

    # Scheme 1: Global Picked-Protein 1% FDR + empirical breakdown of winning T & D by npep stratum
    all_mask = np.ones((n_pg,), dtype=bool)
    s1_pgs, s1_nt, s1_nd = _tdc_subset(all_mask)
    # Count exact global-1% T and D winners landing in 1-pep vs >=2-pep strata
    ord_g = np.lexsort((-picked_decoy, -picked_scores))
    dg = picked_decoy[ord_g]
    fdr_g = (np.cumsum(dg, dtype=np.float64) + 1.0) / np.maximum(np.cumsum(1 - dg, dtype=np.float64), 1.0)
    qg = np.minimum(1.0, np.minimum.accumulate(fdr_g[::-1])[::-1])
    g_pass_orig = ord_g[qg <= fdr_thresh]
    g_t_1pep = int(np.sum((picked_decoy[g_pass_orig] == 0) & (picked_npep[g_pass_orig] <= 1)))
    g_d_1pep = int(np.sum((picked_decoy[g_pass_orig] == 1) & (picked_npep[g_pass_orig] <= 1)))
    g_t_2p = int(np.sum((picked_decoy[g_pass_orig] == 0) & (picked_npep[g_pass_orig] >= 2)))
    g_d_2p = int(np.sum((picked_decoy[g_pass_orig] == 1) & (picked_npep[g_pass_orig] >= 2)))

    # Scheme 2: Post-hoc >=2 distinct proteotypic peptides (pep < pep_cut) filter on Scheme 1
    s2_pgs = {pg for pg in s1_pgs if npep_t.get(pg, 0) >= 2}

    # Scheme 3: Picked-then-Stratified independent 1% TDC within winning `>=2-pep` and `<=1-pep` strata
    s3_2p_pgs, s3_2p_nt, s3_2p_nd = _tdc_subset(picked_npep >= 2)
    s3_1p_pgs, s3_1p_nt, s3_1p_nd = _tdc_subset(picked_npep <= 1)

    return {
        "scheme1_global_pgs": s1_pgs,
        "scheme1_decoy_total": s1_nd,
        "scheme1_t_1pep": g_t_1pep,
        "scheme1_d_1pep": g_d_1pep,
        "scheme1_t_2plus": g_t_2p,
        "scheme1_d_2plus": g_d_2p,
        "scheme2_posthoc_2plus_pgs": s2_pgs,
        "scheme3_strat_2plus_pgs": s3_2p_pgs,
        "scheme3_strat_2plus_decoy": s3_2p_nd,
        "scheme3_strat_1pep_pgs": s3_1p_pgs,
        "scheme3_strat_1pep_decoy": s3_1p_nd,
        "scheme3_combined_pgs": s3_2p_pgs | s3_1p_pgs,
    }


def stratify_entrapment_precs_and_pgs(
    seqs: Iterable[str],
    pgs: Iterable[str],
    human_accs: Set[str],
    entrap_accs: Set[str],
    human_il_set: Set[str],
    homolog_cache: Dict[str, bool],
    pg_filter_set: Set[str] | None = None,
) -> Dict[str, int]:
    """
    Break down detected Human vs Entrapment precursors & PGs into:
      - raw entrapment
      - I/L-identical to Human
      - 1-AA eukaryotic homolog to Human
      - strictly unrelated entrapment
    """
    nt_p = 0
    ne_p_raw = 0
    ne_p_il = 0
    ne_p_1aa = 0
    # Track per-entrapment-PG evidence categories
    h_pgs: Set[str] = set()
    e_pg_flags: Dict[str, List[int]] = {}  # 0=I/L, 1=1-AA, 2=unrelated

    for seq, pg in zip(seqs, pgs):
        cls = classify_pg_species(pg, human_accs, entrap_accs)
        if cls == "HUMAN":
            nt_p += 1
            if pg_filter_set is None or pg in pg_filter_set:
                h_pgs.add(pg)
        elif cls == "ENTRAP":
            ne_p_raw += 1
            s_il = str(seq).replace("I", "L")
            if s_il in human_il_set:
                ne_p_il += 1
                cat = 0
            elif is_1aa_homolog(s_il, human_il_set, homolog_cache):
                ne_p_1aa += 1
                cat = 1
            else:
                cat = 2
            if pg_filter_set is None or pg in pg_filter_set:
                e_pg_flags.setdefault(pg, []).append(cat)

    ne_g_raw = len(e_pg_flags)
    # A PG supported exclusively by I/L-identical (or I/L+1AA) peptides is homolog-driven
    ne_g_no_il = sum(1 for cats in e_pg_flags.values() if any(c >= 1 for c in cats))
    ne_g_unrel = sum(1 for cats in e_pg_flags.values() if any(c >= 2 for c in cats))
    return {
        "nt_p": nt_p,
        "ne_p_raw": ne_p_raw,
        "ne_p_il": ne_p_il,
        "ne_p_1aa": ne_p_1aa,
        "ne_p_no_il": ne_p_raw - ne_p_il,
        "ne_p_unrel": ne_p_raw - ne_p_il - ne_p_1aa,
        "nt_g": len(h_pgs),
        "ne_g_raw": ne_g_raw,
        "ne_g_no_il": ne_g_no_il,
        "ne_g_unrel": ne_g_unrel,
    }


def _fmt_tier(nt: int, ne: int, r_ratio: float) -> str:
    fc, fl = compute_entrapment_fdp(nt, ne, r_ratio)
    return f"E={ne:4,d} comb={100*fc:5.2f}% (low={100*fl:4.2f}%)"


def analyze_pg_peptide_support(
    seqs: Iterable[str],
    pgs: Iterable[str],
    human_accs: Set[str],
    entrap_accs: Set[str],
    human_il_set: Set[str],
    homolog_cache: Dict[str, bool],
    pg_filter_set: Optional[Set[str]] = None,
    scores: Optional[Iterable[float]] = None,
    prec_qvals: Optional[Iterable[float]] = None,
) -> Dict[str, object]:
    """
    Forensic Protein-Group breakdown by distinct supporting peptide count (`1-pep` vs `>=2-pep`).
    Directly diagnoses whether protein-level entrapment FDP inflation comes from single-hit
    tail amplification (`1-peptide` PGs) vs multi-peptide (`>=2-peptide`) false proteins.
    """
    h_pg_seqs: Dict[str, Set[str]] = {}
    e_pg_seqs: Dict[str, Dict[str, int]] = {}  # pg -> {stripped_seq: homology_cat (0=IL,1=1AA,2=unrel)}
    e_pg_best: Dict[str, Tuple[float, float, str]] = {}  # pg -> (best_score, best_prec_q, best_seq)

    sc_iter = scores if scores is not None else (float("nan") for _ in range(10**9))
    q_iter = prec_qvals if prec_qvals is not None else (float("nan") for _ in range(10**9))

    for seq, pg, sc_v, q_v in zip(seqs, pgs, sc_iter, q_iter):
        if pg_filter_set is not None and pg not in pg_filter_set:
            continue
        cls = classify_pg_species(pg, human_accs, entrap_accs)
        sq = str(seq)
        if cls == "HUMAN":
            h_pg_seqs.setdefault(pg, set()).add(sq)
        elif cls == "ENTRAP":
            s_il = sq.replace("I", "L")
            if s_il in human_il_set:
                cat = 0
            elif is_1aa_homolog(s_il, human_il_set, homolog_cache):
                cat = 1
            else:
                cat = 2
            d_s = e_pg_seqs.setdefault(pg, {})
            if sq not in d_s or cat > d_s[sq]:
                d_s[sq] = cat
            if np.isfinite(sc_v):
                prev = e_pg_best.get(pg)
                if prev is None or sc_v > prev[0]:
                    e_pg_best[pg] = (float(sc_v), float(q_v), sq)

    def _bucket_counts(min_cat: int) -> Dict[str, int]:
        h_1 = sum(1 for sset in h_pg_seqs.values() if len(sset) == 1)
        h_2p = sum(1 for sset in h_pg_seqs.values() if len(sset) >= 2)
        e_1 = 0
        e_2p = 0
        for d_s in e_pg_seqs.values():
            valid_peps = [sq for sq, c in d_s.items() if c >= min_cat]
            if len(valid_peps) == 1:
                e_1 += 1
            elif len(valid_peps) >= 2:
                e_2p += 1
        return {"h_1pep": h_1, "e_1pep": e_1, "h_2plus": h_2p, "e_2plus": e_2p}

    # Summarize 1-pep vs >=2-pep unrelated entrapment PG scores/qvals & Top-10 examples
    unrel_1pep_q: List[float] = []
    unrel_2p_q: List[float] = []
    top_unrel: List[Tuple[float, str, int, float, str]] = []
    for pg, d_s in e_pg_seqs.items():
        unrel_peps = [sq for sq, c in d_s.items() if c >= 2]
        if not unrel_peps:
            continue
        n_u = len(unrel_peps)
        best = e_pg_best.get(pg)
        if best is not None:
            sc_b, q_b, sq_b = best
            if np.isfinite(q_b):
                (unrel_1pep_q if n_u == 1 else unrel_2p_q).append(q_b)
            top_unrel.append((sc_b, pg, n_u, q_b, sq_b))
    top_unrel.sort(key=lambda x: x[0], reverse=True)

    return {
        "raw": _bucket_counts(0),
        "no_il": _bucket_counts(1),
        "unrel": _bucket_counts(2),
        "unrel_1pep_med_prec_q": float(np.median(unrel_1pep_q)) if unrel_1pep_q else float("nan"),
        "unrel_1pep_pct_q_le_001": float(100.0 * np.mean(np.array(unrel_1pep_q) <= 0.01)) if unrel_1pep_q else float("nan"),
        "unrel_2p_med_prec_q": float(np.median(unrel_2p_q)) if unrel_2p_q else float("nan"),
        "top10_unrel": top_unrel[:10],
    }


def _print_pg_forensics(stage_tag: str, fstats: Dict[str, object], r_pg: float) -> None:
    print(f"  [PG 1-Hit vs >=2-Pep Forensics ({stage_tag})]")
    for tier_key, tier_lbl in (("raw", "Raw   "), ("no_il", "No-I/L"), ("unrel", "No-1AA")):
        b = fstats[tier_key]
        h1, e1 = b["h_1pep"], b["e_1pep"]
        h2, e2 = b["h_2plus"], b["e_2plus"]
        e_tot = max(1, e1 + e2)
        print(
            f"    {tier_lbl} | 1-pep PGs (H={h1:5,d}): {_fmt_tier(h1, e1, r_pg)} ({100.0*e1/e_tot:4.1f}% of E) | "
            f">=2-pep PGs (H={h2:5,d}): {_fmt_tier(h2, e2, r_pg)}"
        )
    if np.isfinite(fstats["unrel_1pep_med_prec_q"]):
        print(
            f"    Unrelated 1-pep Entrapment PGs: median best_prec_q={fstats['unrel_1pep_med_prec_q']:.5f} "
            f"({fstats['unrel_1pep_pct_q_le_001']:.1f}% have prec_q <= 1%)"
        )
    top10 = fstats["top10_unrel"]
    if top10:
        print("    Top-5 Highest-Scoring Unrelated Entrapment PGs:")
        for sc_b, pg, n_u, q_b, sq_b in top10[:5]:
            print(f"      {pg:<14} | n_peps={n_u:2d} | best_score={sc_b:6.3f} | best_prec_q={q_b:.5f} | seq={sq_b}")


def audit_matrix_cell_level_entrapment(
    pg_df: pl.DataFrame,
    human_accs: Set[str],
    entrap_accs: Set[str],
    r_pg: float,
    absent_runs_regex: Optional[str] = None,
) -> Dict[str, float]:
    """
    Audit multi-run PG matrix at the cell level (per-run average FDP & total quantified-cell FDP)
    to verify Stage-2 MBR does not inflate false positives across runs, plus optional absent-run
    negative-control check.
    """
    run_cols = [c for c in pg_df.columns if c not in _META_COLS]
    if not run_cols:
        return {}
    pgs = pg_df["Protein.Group"].cast(pl.Utf8).to_list()
    cls = np.array([classify_pg_species(p, human_accs, entrap_accs) for p in pgs], dtype=object)
    is_h = cls == "HUMAN"
    is_e = cls == "ENTRAP"
    mat = np.column_stack([pg_df[c].cast(pl.Float64, strict=False).to_numpy() for c in run_cols])
    pres = np.isfinite(mat) & (mat > 0.0)

    h_cells = int(pres[is_h].sum())
    e_cells = int(pres[is_e].sum())
    fc_cell, fl_cell = compute_entrapment_fdp(h_cells, e_cells, r_pg)

    run_fcs, run_fls = [], []
    for r_i in range(len(run_cols)):
        nh = int(pres[is_h, r_i].sum())
        ne = int(pres[is_e, r_i].sum())
        fc_r, fl_r = compute_entrapment_fdp(nh, ne, r_pg)
        run_fcs.append(fc_r)
        run_fls.append(fl_r)

    out = {
        "n_runs": len(run_cols),
        "h_cells": h_cells,
        "e_cells": e_cells,
        "cell_fdp_comb": fc_cell,
        "cell_fdp_low": fl_cell,
        "per_run_mean_fdp_comb": float(np.mean(run_fcs)),
        "per_run_mean_fdp_low": float(np.mean(run_fls)),
    }
    if absent_runs_regex:
        pat = re.compile(absent_runs_regex, re.IGNORECASE)
        abs_idx = [i for i, c in enumerate(run_cols) if pat.search(canonical_run_stem(c))]
        if abs_idx:
            nh_abs = int(pres[is_h][:, abs_idx].sum())
            ne_abs = int(pres[is_e][:, abs_idx].sum())
            fc_a, fl_a = compute_entrapment_fdp(nh_abs, ne_abs, r_pg)
            out["absent_n_runs"] = len(abs_idx)
            out["absent_h_cells"] = nh_abs
            out["absent_e_cells"] = ne_abs
            out["absent_fdp_comb"] = fc_a
            out["absent_fdp_low"] = fl_a
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="ImmeDIAte Entrapment FDR Audit (Wen et al., Nature Methods 2025)")
    parser.add_argument("--human-fasta", required=True, help="Path to reviewed Human FASTA")
    parser.add_argument("--entrap-fasta", required=True, help="Path to reviewed Arabidopsis / Shuffled entrapment FASTA")
    parser.add_argument("--predicted-lib", required=True, help="Path to combined predicted_lib.parquet")
    parser.add_argument("--out-dir", required=True, help="RT-GPU-DIA entrapment pipeline output directory")
    parser.add_argument("--out-prefix", default="rtdia_entrapment", help="Matrix filename prefix inside --out-dir")
    parser.add_argument(
        "--absent-runs-regex",
        default=None,
        help="Optional regex identifying negative-control / blank runs for MBR false-rescue audit",
    )
    parser.add_argument(
        "--external-pg",
        action="append",
        default=[],
        help="Optional external tool PG matrix (LABEL=PATH, e.g. DIA-NN=report.pg_matrix.tsv) audited with identical FASTA & r_pg",
    )
    parser.add_argument(
        "--external-pr",
        action="append",
        default=[],
        help="Optional matching external tool PR matrix (LABEL=PATH) for precursor & 1-pep/2-pep breakdown",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    human_accs = {p.accession for p in parse_fasta(args.human_fasta)}
    entrap_accs = {p.accession for p in parse_fasta(args.entrap_fasta)} - human_accs
    print("=== RT-GPU-DIA Arabidopsis Entrapment FDR Audit (Wen et al., Nature Methods 2025) ===")
    print(f"[FASTA] Human accessions = {len(human_accs):,} | Entrapment (Arath) accessions = {len(entrap_accs):,}")

    # 1. Measure exact search-space entrapment ratios r_prec and r_pg from predicted_lib.parquet
    lib = load_rtdia_parquet_library(args.predicted_lib, bucket_bounds=None)
    n_lib = len(lib.prec_mz)
    pg_strs = lib.protein_group.astype(str).tolist()
    seq_strs = (
        lib.stripped_seq.astype(str).tolist()
        if lib.stripped_seq is not None
        else lib.precursor_str_ids.astype(str).tolist()
    )
    proto = lib.proteotypic.astype(bool)

    lib_cls = np.array([classify_pg_species(p, human_accs, entrap_accs) for p in pg_strs], dtype=object)
    human_il_set = {seq_strs[i].replace("I", "L") for i in range(n_lib) if lib_cls[i] == "HUMAN"}
    homolog_cache: Dict[str, bool] = {}

    n_lib_h_prec = int(np.sum(lib_cls == "HUMAN"))
    n_lib_e_prec = int(np.sum(lib_cls == "ENTRAP"))
    n_lib_e_il = sum(
        1 for i in range(n_lib) if lib_cls[i] == "ENTRAP" and seq_strs[i].replace("I", "L") in human_il_set
    )
    r_prec_raw = float(n_lib_e_prec) / max(1.0, float(n_lib_h_prec))
    r_prec_no_il = float(n_lib_e_prec - n_lib_e_il) / max(1.0, float(n_lib_h_prec))

    lib_h_pg_seqs: Dict[str, Set[str]] = {}
    lib_e_pg_seqs: Dict[str, Set[str]] = {}
    for i in range(n_lib):
        if not proto[i]:
            continue
        if lib_cls[i] == "HUMAN":
            lib_h_pg_seqs.setdefault(pg_strs[i], set()).add(seq_strs[i])
        elif lib_cls[i] == "ENTRAP":
            lib_e_pg_seqs.setdefault(pg_strs[i], set()).add(seq_strs[i])

    lib_h_pgs = set(lib_h_pg_seqs.keys())
    lib_e_pgs = set(lib_e_pg_seqs.keys())
    lib_h_pgs_2p = {pg for pg, sset in lib_h_pg_seqs.items() if len(sset) >= 2}
    lib_e_pgs_2p = {pg for pg, sset in lib_e_pg_seqs.items() if len(sset) >= 2}
    r_fasta = float(len(entrap_accs)) / max(1.0, float(len(human_accs)))
    r_pg = float(len(lib_e_pgs)) / max(1.0, float(len(lib_h_pgs)))
    r_pg_2p_theory = float(len(lib_e_pgs_2p)) / max(1.0, float(len(lib_h_pgs_2p)))
    print(
        f"[Search Space & Database Ratios (Wen et al. 2025: FDP_low=E/(T+E), FDP_comb=E*(1+1/r)/(T+E))]\n"
        f"  FASTA accessions             : Human={len(human_accs):,}, Entrap={len(entrap_accs):,} (r_fasta={r_fasta:.4f})\n"
        f"  Searchable Precursors        : Human={n_lib_h_prec:,}, Entrap-only={n_lib_e_prec:,} "
        f"(I/L-identical={n_lib_e_il:,} -> r_prec_raw={r_prec_raw:.4f}, r_prec_no_il={r_prec_no_il:.4f})\n"
        f"  Searchable Proteotypic PGs   : >=1 seq: Human={len(lib_h_pgs):,}, Entrap={len(lib_e_pgs):,} (r_pg={r_pg:.4f})\n"
        f"                                 >=2 seqs (theoretical): Human={len(lib_h_pgs_2p):,}, Entrap={len(lib_e_pgs_2p):,} (r_pg_2p_theory={r_pg_2p_theory:.4f})\n"
        f"  Note: PG FDP_comb below uses searchable proteotypic r_pg={r_pg:.4f}; theoretical r_pg_2p_theory is shown\n"
        f"        explicitly for transparency because inferred/observed PG ratios can differ under protein grouping."
    )

    calib_rows: List[Dict[str, object]] = []
    thresholds = (0.005, 0.01, 0.02, 0.05)

    def _record_row(stage: str, thr: float, st: Dict[str, int]) -> None:
        fc_pr, fl_pr = compute_entrapment_fdp(st["nt_p"], st["ne_p_raw"], r_prec_raw)
        fc_pi, fl_pi = compute_entrapment_fdp(st["nt_p"], st["ne_p_no_il"], r_prec_no_il)
        fc_pu, fl_pu = compute_entrapment_fdp(st["nt_p"], st["ne_p_unrel"], r_prec_no_il)
        fc_gr, fl_gr = compute_entrapment_fdp(st["nt_g"], st["ne_g_raw"], r_pg)
        fc_gi, fl_gi = compute_entrapment_fdp(st["nt_g"], st["ne_g_no_il"], r_pg)
        fc_gu, fl_gu = compute_entrapment_fdp(st["nt_g"], st["ne_g_unrel"], r_pg)
        calib_rows.append(
            {
                "stage": stage,
                "nominal_fdr": thr,
                "prec_human": st["nt_p"],
                "prec_entrap_raw": st["ne_p_raw"],
                "prec_entrap_il": st["ne_p_il"],
                "prec_entrap_1aa": st["ne_p_1aa"],
                "prec_entrap_no_il": st["ne_p_no_il"],
                "prec_entrap_unrel": st["ne_p_unrel"],
                "prec_fdp_comb_raw": round(fc_pr, 5),
                "prec_fdp_low_raw": round(fl_pr, 5),
                "prec_fdp_comb_no_il": round(fc_pi, 5),
                "prec_fdp_low_no_il": round(fl_pi, 5),
                "prec_fdp_comb_unrel": round(fc_pu, 5),
                "prec_fdp_low_unrel": round(fl_pu, 5),
                "pg_human": st["nt_g"],
                "pg_entrap_raw": st["ne_g_raw"],
                "pg_entrap_no_il": st["ne_g_no_il"],
                "pg_entrap_unrel": st["ne_g_unrel"],
                "pg_fdp_comb_raw": round(fc_gr, 5),
                "pg_fdp_low_raw": round(fl_gr, 5),
                "pg_fdp_comb_no_il": round(fc_gi, 5),
                "pg_fdp_low_no_il": round(fl_gi, 5),
                "pg_fdp_comb_unrel": round(fc_gu, 5),
                "pg_fdp_low_unrel": round(fl_gu, 5),
            }
        )

    # 2. Single-run Pass-1 calibration curve from first pass1_cache/*.npz
    p1_files = sorted((out_dir / "pass1_cache").glob("*.npz"))
    if p1_files:
        r0 = load_pass1_result_npz(p1_files[0])
        sc_all = np.concatenate([r0.target_scores, r0.decoy_scores])
        dec_all = np.concatenate([np.zeros((n_lib,), dtype=bool), np.ones((n_lib,), dtype=bool)])
        seen_all = np.concatenate([r0.target_seen, r0.decoy_seen])
        q_prec = compute_tdc_qvalues(sc_all, dec_all, seen_all)[:n_lib]

        pg_t = lib.protein_group
        pg_d = np.array([f"DECOY_{p}" if p else "" for p in pg_strs], dtype=object)
        seq_t = lib.stripped_seq if lib.stripped_seq is not None else lib.precursor_str_ids
        pg_qmap, _, _ = compute_picked_protein_fdr(
            sc_all,
            dec_all,
            seen_all,
            np.concatenate([pg_t, pg_d]),
            np.concatenate([proto, proto]),
            stripped_seq=np.concatenate([seq_t, seq_t]),
        )

        print(f"\n[1/3] Single-Run Pass-1 Library-Free Calibration ({p1_files[0].stem}):")
        for thr in thresholds:
            m_idx = np.flatnonzero(r0.target_seen & (q_prec <= thr))
            pass_pgs = {pg for pg, q in pg_qmap.items() if q <= thr}
            # Include all passing proteotypic precursors for PG homology attribution
            pg_attr_idx = np.flatnonzero(r0.target_seen & proto & (q_prec <= max(thr, 0.15)))
            st_p = stratify_entrapment_precs_and_pgs(
                (seq_strs[i] for i in m_idx),
                (pg_strs[i] for i in m_idx),
                human_accs,
                entrap_accs,
                human_il_set,
                homolog_cache,
            )
            st_g = stratify_entrapment_precs_and_pgs(
                (seq_strs[i] for i in pg_attr_idx),
                (pg_strs[i] for i in pg_attr_idx),
                human_accs,
                entrap_accs,
                human_il_set,
                homolog_cache,
                pg_filter_set=pass_pgs,
            )
            # Ensure exact raw PG counts match pass_pgs even if a PG passed via PEP<0.15
            nt_g_exact = sum(1 for pg in pass_pgs if classify_pg_species(pg, human_accs, entrap_accs) == "HUMAN")
            ne_g_exact = sum(1 for pg in pass_pgs if classify_pg_species(pg, human_accs, entrap_accs) == "ENTRAP")
            st = dict(st_p)
            st["nt_g"] = nt_g_exact
            st["ne_g_raw"] = ne_g_exact
            st["ne_g_no_il"] = min(ne_g_exact, st_g["ne_g_no_il"])
            st["ne_g_unrel"] = min(ne_g_exact, st_g["ne_g_unrel"])

            print(
                f"  Nominal {100*thr:4.1f}% | Precs (H={st['nt_p']:7,d}): "
                f"Raw [{_fmt_tier(st['nt_p'], st['ne_p_raw'], r_prec_raw)}] | "
                f"No-I/L [{_fmt_tier(st['nt_p'], st['ne_p_no_il'], r_prec_no_il)}] | "
                f"No-1AA [{_fmt_tier(st['nt_p'], st['ne_p_unrel'], r_prec_no_il)}]\n"
                f"                 | PGs   (H={st['nt_g']:7,d}): "
                f"Raw [{_fmt_tier(st['nt_g'], st['ne_g_raw'], r_pg)}] | "
                f"No-I/L [{_fmt_tier(st['nt_g'], st['ne_g_no_il'], r_pg)}] | "
                f"No-1AA [{_fmt_tier(st['nt_g'], st['ne_g_unrel'], r_pg)}]"
            )
            if abs(thr - 0.01) < 1e-6:
                f_p1 = analyze_pg_peptide_support(
                    (seq_strs[i] for i in pg_attr_idx),
                    (pg_strs[i] for i in pg_attr_idx),
                    human_accs,
                    entrap_accs,
                    human_il_set,
                    homolog_cache,
                    pg_filter_set=pass_pgs,
                    scores=(float(r0.target_scores[i]) for i in pg_attr_idx),
                    prec_qvals=(float(q_prec[i]) for i in pg_attr_idx),
                )
                _print_pg_forensics("Pass-1 1% PG FDR", f_p1, r_pg)

                # Three-Scheme Protein-Group FDR Comparison (Global vs Post-hoc >=2-pep vs Picked-then-Stratified)
                s_cmp = compare_three_pg_fdr_schemes(
                    sc_all,
                    dec_all,
                    seen_all,
                    np.concatenate([pg_t, pg_d]),
                    np.concatenate([proto, proto]),
                    np.concatenate([seq_t, seq_t]),
                    fdr_thresh=0.01,
                    pep_cut=0.15,
                )
                if s_cmp:
                    print(
                        f"  [3-Scheme Protein-Group 1% FDR Comparison (Pass-1, exact r_pg={r_pg:.4f}, "
                        f"decoy winners under Global 1%: 1-pep D={s_cmp['scheme1_d_1pep']} / T={s_cmp['scheme1_t_1pep']}, "
                        f">=2-pep D={s_cmp['scheme1_d_2plus']} / T={s_cmp['scheme1_t_2plus']})]"
                    )
                    for sc_lbl, sc_pgs in (
                        ("1_Global_Picked_1pct     ", s_cmp["scheme1_global_pgs"]),
                        ("2_Global_PostHoc_2plus   ", s_cmp["scheme2_posthoc_2plus_pgs"]),
                        ("3a_Stratified_2plus_1pct ", s_cmp["scheme3_strat_2plus_pgs"]),
                        ("3b_Stratified_1pep_1pct  ", s_cmp["scheme3_strat_1pep_pgs"]),
                        ("3c_Stratified_Combined   ", s_cmp["scheme3_combined_pgs"]),
                    ):
                        st_sc = stratify_entrapment_precs_and_pgs(
                            (seq_strs[i] for i in pg_attr_idx),
                            (pg_strs[i] for i in pg_attr_idx),
                            human_accs,
                            entrap_accs,
                            human_il_set,
                            homolog_cache,
                            pg_filter_set=sc_pgs,
                        )
                        nh_s = sum(1 for pg in sc_pgs if classify_pg_species(pg, human_accs, entrap_accs) == "HUMAN")
                        ne_raw_s = sum(1 for pg in sc_pgs if classify_pg_species(pg, human_accs, entrap_accs) == "ENTRAP")
                        ne_noil_s = min(ne_raw_s, st_sc["ne_g_no_il"])
                        ne_no1aa_s = min(ne_raw_s, st_sc["ne_g_unrel"])
                        print(
                            f"    {sc_lbl} | H={nh_s:5,d} | "
                            f"Raw [{_fmt_tier(nh_s, ne_raw_s, r_pg)}] | "
                            f"No-I/L [{_fmt_tier(nh_s, ne_noil_s, r_pg)}] | "
                            f"No-1AA [{_fmt_tier(nh_s, ne_no1aa_s, r_pg)}]"
                        )
            _record_row("Pass1_SingleRun", thr, st)

    # 3. Distilled Empirical Library (`rtdia_empirical.parquet`)
    emp_p = out_dir / "rtdia_empirical.parquet"
    if emp_p.exists():
        edf = pl.read_parquet(emp_p, columns=["Precursor.Id", "Stripped.Sequence", "Protein.Group", "Proteotypic"])
        epgs = edf["Protein.Group"].cast(pl.Utf8).to_list()
        eseqs = edf["Stripped.Sequence"].cast(pl.Utf8).to_list()
        eproto = edf["Proteotypic"].to_numpy().astype(bool)
        proto_pgs = {epgs[i] for i in range(len(epgs)) if eproto[i]}

        st = stratify_entrapment_precs_and_pgs(
            eseqs,
            epgs,
            human_accs,
            entrap_accs,
            human_il_set,
            homolog_cache,
            pg_filter_set=proto_pgs,
        )
        print(
            f"\n[2/3] Distilled Empirical Library (`rtdia_empirical.parquet`, 1% FDR):\n"
            f"  Breakdown: Arath precs={st['ne_p_raw']:,} (I/L-exact={st['ne_p_il']:,}, 1-AA-homolog={st['ne_p_1aa']:,}, unrelated={st['ne_p_unrel']:,})\n"
            f"  Precs (H={st['nt_p']:7,d}): "
            f"Raw [{_fmt_tier(st['nt_p'], st['ne_p_raw'], r_prec_raw)}] | "
            f"No-I/L [{_fmt_tier(st['nt_p'], st['ne_p_no_il'], r_prec_no_il)}] | "
            f"No-1AA [{_fmt_tier(st['nt_p'], st['ne_p_unrel'], r_prec_no_il)}]\n"
            f"  PGs   (H={st['nt_g']:7,d}): "
            f"Raw [{_fmt_tier(st['nt_g'], st['ne_g_raw'], r_pg)}] | "
            f"No-I/L [{_fmt_tier(st['nt_g'], st['ne_g_no_il'], r_pg)}] | "
            f"No-1AA [{_fmt_tier(st['nt_g'], st['ne_g_unrel'], r_pg)}]"
        )
        f_emp = analyze_pg_peptide_support(
            (eseqs[i] for i in range(len(epgs)) if eproto[i]),
            (epgs[i] for i in range(len(epgs)) if eproto[i]),
            human_accs,
            entrap_accs,
            human_il_set,
            homolog_cache,
            pg_filter_set=proto_pgs,
        )
        _print_pg_forensics("Distilled Empirical Lib", f_emp, r_pg)
        _record_row("Distilled_EmpiricalLib", 0.01, st)

    # 4. Final Stage-2 Zero-Reread Cohort Matrix (`pr_matrix.tsv` & `pg_matrix.tsv`)
    pg_mat_p = out_dir / f"{args.out_prefix}.pg_matrix.tsv"
    pr_mat_p = out_dir / f"{args.out_prefix}.pr_matrix.tsv"
    if pg_mat_p.exists():
        pg_df = pl.read_csv(pg_mat_p, separator="\t")
        pg_set = set(pg_df["Protein.Group"].cast(pl.Utf8).to_list())
        # Map Precursor.Id -> Stripped.Sequence from predicted_lib (or empirical lib)
        pid_to_seq = dict(zip(lib.precursor_str_ids.astype(str).tolist(), seq_strs))

        if pr_mat_p.exists():
            pr_df = pl.read_csv(pr_mat_p, separator="\t")
            pr_ids = pr_df["Precursor.Id"].cast(pl.Utf8).to_list()
            pr_pgs = pr_df["Protein.Group"].cast(pl.Utf8).to_list()
            pr_seqs = [pid_to_seq.get(pid, pid) for pid in pr_ids]
            st = stratify_entrapment_precs_and_pgs(
                pr_seqs,
                pr_pgs,
                human_accs,
                entrap_accs,
                human_il_set,
                homolog_cache,
                pg_filter_set=pg_set,
            )
            st["nt_g"] = sum(1 for pg in pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "HUMAN")
            st["ne_g_raw"] = sum(1 for pg in pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "ENTRAP")
        else:
            nt_g = sum(1 for pg in pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "HUMAN")
            ne_g = sum(1 for pg in pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "ENTRAP")
            st = {
                "nt_p": 0, "ne_p_raw": 0, "ne_p_il": 0, "ne_p_1aa": 0,
                "ne_p_no_il": 0, "ne_p_unrel": 0,
                "nt_g": nt_g, "ne_g_raw": ne_g, "ne_g_no_il": ne_g, "ne_g_unrel": ne_g,
            }

        print(
            f"\n[3/3] Final Stage-2 Cohort Matrix (`{pg_mat_p.name}`, 1% Global FDR + MBR):\n"
            f"  Breakdown: Arath precs={st['ne_p_raw']:,} (I/L-exact={st['ne_p_il']:,}, 1-AA-homolog={st['ne_p_1aa']:,}, unrelated={st['ne_p_unrel']:,})\n"
            f"  Precs (H={st['nt_p']:7,d}): "
            f"Raw [{_fmt_tier(st['nt_p'], st['ne_p_raw'], r_prec_raw)}] | "
            f"No-I/L [{_fmt_tier(st['nt_p'], st['ne_p_no_il'], r_prec_no_il)}] | "
            f"No-1AA [{_fmt_tier(st['nt_p'], st['ne_p_unrel'], r_prec_no_il)}]\n"
            f"  PGs   (H={st['nt_g']:7,d}): "
            f"Raw [{_fmt_tier(st['nt_g'], st['ne_g_raw'], r_pg)}] | "
            f"No-I/L [{_fmt_tier(st['nt_g'], st['ne_g_no_il'], r_pg)}] | "
            f"No-1AA [{_fmt_tier(st['nt_g'], st['ne_g_unrel'], r_pg)}]"
        )
        if pr_mat_p.exists():
            f_s2 = analyze_pg_peptide_support(
                pr_seqs,
                pr_pgs,
                human_accs,
                entrap_accs,
                human_il_set,
                homolog_cache,
                pg_filter_set=pg_set,
            )
            _print_pg_forensics("Stage-2 Cohort Matrix", f_s2, r_pg)
        cell_st = audit_matrix_cell_level_entrapment(
            pg_df, human_accs, entrap_accs, r_pg, absent_runs_regex=args.absent_runs_regex
        )
        if cell_st.get("n_runs", 0) >= 2:
            print(
                f"  [Multi-Run Cell-Level PG FDP ({cell_st['n_runs']} runs)] "
                f"Cells: H={cell_st['h_cells']:,}, E={cell_st['e_cells']:,} -> "
                f"comb={100*cell_st['cell_fdp_comb']:.2f}% (low={100*cell_st['cell_fdp_low']:.2f}%) | "
                f"Per-run mean comb={100*cell_st['per_run_mean_fdp_comb']:.2f}% "
                f"(low={100*cell_st['per_run_mean_fdp_low']:.2f}%)"
            )
            if "absent_n_runs" in cell_st:
                print(
                    f"  [Absent/Negative-Control Runs ({cell_st['absent_n_runs']} runs)] "
                    f"H_cells={cell_st['absent_h_cells']:,}, E_cells={cell_st['absent_e_cells']:,} -> "
                    f"comb={100*cell_st['absent_fdp_comb']:.2f}% (low={100*cell_st['absent_fdp_low']:.2f}%)"
                )
        _record_row("Stage2_Cohort_Final", 0.01, st)

    # 5. Optional External Tool Head-to-Head Parity Audit (e.g., DIA-NN 2.x on exact same FASTA & .raw)
    if args.external_pg:
        ext_pr_map: Dict[str, Path] = {}
        for spec in args.external_pr:
            if "=" in spec:
                lbl_e, p_e = spec.split("=", 1)
                ext_pr_map[lbl_e.strip()] = Path(p_e.strip())
        pid_to_seq_ext = dict(zip(lib.precursor_str_ids.astype(str).tolist(), seq_strs))

        print("\n[External Tool Head-to-Head Entrapment Audit (Identical FASTA, r_prec, r_pg & Homology Tiers)]")
        for spec in args.external_pg:
            if "=" not in spec:
                raise ValueError(f"--external-pg must be LABEL=PATH, got {spec!r}")
            lbl_e, p_e = spec.split("=", 1)
            lbl_e = lbl_e.strip()
            ext_pg_df = pl.read_csv(Path(p_e.strip()), separator="\t", null_values=["NA", "NaN", ""], infer_schema_length=10000)
            ext_pg_set = set(ext_pg_df["Protein.Group"].cast(pl.Utf8).to_list())
            ext_pr_path = ext_pr_map.get(lbl_e)

            if ext_pr_path is not None and ext_pr_path.exists():
                ext_pr_df = pl.read_csv(ext_pr_path, separator="\t", null_values=["NA", "NaN", ""], infer_schema_length=10000)
                e_pgs = ext_pr_df["Protein.Group"].cast(pl.Utf8).to_list()
                if "Stripped.Sequence" in ext_pr_df.columns:
                    e_seqs = ext_pr_df["Stripped.Sequence"].cast(pl.Utf8).to_list()
                else:
                    e_ids = ext_pr_df["Precursor.Id"].cast(pl.Utf8).to_list()
                    e_seqs = [pid_to_seq_ext.get(pid, re.sub(r"\([^)]*\)|\d+$", "", pid)) for pid in e_ids]
                st_e = stratify_entrapment_precs_and_pgs(
                    e_seqs, e_pgs, human_accs, entrap_accs, human_il_set, homolog_cache, pg_filter_set=ext_pg_set
                )
                st_e["nt_g"] = sum(1 for pg in ext_pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "HUMAN")
                st_e["ne_g_raw"] = sum(1 for pg in ext_pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "ENTRAP")
                f_ext = analyze_pg_peptide_support(
                    e_seqs, e_pgs, human_accs, entrap_accs, human_il_set, homolog_cache, pg_filter_set=ext_pg_set
                )
            else:
                nt_g = sum(1 for pg in ext_pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "HUMAN")
                ne_g = sum(1 for pg in ext_pg_set if classify_pg_species(pg, human_accs, entrap_accs) == "ENTRAP")
                st_e = {
                    "nt_p": 0, "ne_p_raw": 0, "ne_p_il": 0, "ne_p_1aa": 0,
                    "ne_p_no_il": 0, "ne_p_unrel": 0,
                    "nt_g": nt_g, "ne_g_raw": ne_g, "ne_g_no_il": ne_g, "ne_g_unrel": ne_g,
                }
                f_ext = None

            print(
                f"  [{lbl_e}] Precs (H={st_e['nt_p']:7,d}): "
                f"Raw [{_fmt_tier(st_e['nt_p'], st_e['ne_p_raw'], r_prec_raw)}] | "
                f"No-I/L [{_fmt_tier(st_e['nt_p'], st_e['ne_p_no_il'], r_prec_no_il)}] | "
                f"No-1AA [{_fmt_tier(st_e['nt_p'], st_e['ne_p_unrel'], r_prec_no_il)}]\n"
                f"  [{lbl_e}] PGs   (H={st_e['nt_g']:7,d}): "
                f"Raw [{_fmt_tier(st_e['nt_g'], st_e['ne_g_raw'], r_pg)}] | "
                f"No-I/L [{_fmt_tier(st_e['nt_g'], st_e['ne_g_no_il'], r_pg)}] | "
                f"No-1AA [{_fmt_tier(st_e['nt_g'], st_e['ne_g_unrel'], r_pg)}]"
            )
            if f_ext is not None:
                _print_pg_forensics(lbl_e, f_ext, r_pg)
            _record_row(f"External_{lbl_e}", 0.01, st_e)

    if calib_rows:
        out_tsv = out_dir / f"{args.out_prefix}.entrapment_audit.tsv"
        pl.DataFrame(calib_rows).write_csv(out_tsv, separator="\t")
        print(f"\n[Saved] Entrapment calibration table -> {out_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
