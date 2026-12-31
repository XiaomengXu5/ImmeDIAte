# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Sequence-Grouped 3-Fold GPU MLP Scoring & Target-Decoy / Picked-Protein FDR (`v2.1`).

Statistical Guarantees (MCP / Percolator / Savitski 2015 standard):
  1. Strict Sequence-Grouped 3-Fold CV: Target peptides, ALL their charge states, and
     their 1:1 paired pseudo-reversed Decoys share the exact same `fnv1a_64(seq) % 3`
     fold key — mathematically guaranteeing ZERO sequence leakage across CV folds.
  2. Symmetric Best-Rank Selection: Both Targets and Decoys pick `argmax_r score[i, r]`
     across their Top-3 candidate apexes using strictly out-of-fold predictions.
  3. Conservative `+1` Pseudocount Target-Decoy Competition (TDC) for Precursor Q-Values
     and Savitski Picked-Protein Competition for 1% Protein-Group FDR.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .protocol import FeatureIdx, fnv1a_64

_MOD_BRACKET_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_TRAIL_CHARGE_RE = re.compile(r"(?:[._]?\d+)$")


def canonical_stripped_sequence(prec_id: str) -> str:
    """
    Extract canonical unmodified peptide sequence from a `Precursor.Id` string.

    Strips leading `DECOY_` prefix, UniMod/bracket modifications, and trailing charge
    digits so paired Targets and 1:1 Decoys map to the exact same canonical sequence key
    (guaranteeing symmetric multi-peptide counting and zero cross-charge CV fold leakage).
    """
    s = str(prec_id).strip()
    if s.startswith("DECOY_"):
        s = s[6:]
    s = _MOD_BRACKET_RE.sub("", s)
    s = _TRAIL_CHARGE_RE.sub("", s)
    return s


def extract_canonical_stripped_seqs(
    precursor_ids: np.ndarray,
    stripped_seq_col: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized canonical stripped-sequence extraction for Target + 1:1 Decoy arrays."""
    if stripped_seq_col is not None:
        out = [
            s[6:] if s.startswith("DECOY_") else s
            for s in (str(x).strip() for x in stripped_seq_col.tolist())
        ]
        return np.asarray(out, dtype=object)
    return np.asarray(
        [canonical_stripped_sequence(x) for x in precursor_ids.tolist()],
        dtype=object,
    )

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class Stage1FdrResult:
    scores_top3: np.ndarray        # float32 [N, 3] out-of-fold z-calibrated scores
    best_rank: np.ndarray          # int32   [N]    winning rank in {0, 1, 2}
    best_score: np.ndarray         # float32 [N]
    precursor_qval: np.ndarray     # float32 [N]    monotonic TDC precursor q-value
    stage1_qval_top3: np.ndarray   # float16 [N, 3] per-rank q-value for .gpuquant
    pg_qval_map: Dict[str, float]  # canonical Protein.Group -> Picked-Protein q-value
    n_precursors_1pct: int
    n_decoys_1pct: int
    n_proteins_1pct: int
    n_decoy_proteins_1pct: int


if HAS_TORCH:

    class _SmallMlp(nn.Module):
        def __init__(self, in_dim: int = 32):
            super().__init__()
            # First-layer LayerNorm(64) stabilizes fast 12-epoch convergence on 330k
            # spectral libraries & 5M library-free searches, while keeping the final
            # hidden layer (32) + residual skip(x) completely unbounded (NO final
            # LayerNorm!) so high-confidence peptides never hit the unit-sphere logit
            # ceiling above the 1% FDR boundary.
            self.skip = nn.Linear(in_dim, 1)
            self.net = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(32, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return (self.net(x) + self.skip(x)).squeeze(-1)


def compute_tdc_qvalues(scores: np.ndarray, is_decoy: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """
    Exact monotonic Target-Decoy Competition q-values with conservative `+1` pseudocount.
    Ties are broken conservatively (Decoys ranked ahead of Targets).
    """
    n = len(scores)
    qvals = np.ones((n,), dtype=np.float32)
    idx = np.flatnonzero(valid_mask)
    if len(idx) == 0:
        return qvals

    s = scores[idx]
    d = is_decoy[idx].astype(np.int32)
    # Sort descending by score; for ties, decoy=1 comes BEFORE target=0 (-d ascending)
    order = np.lexsort((-d, -s))
    d_ord = d[order]
    t_ord = 1 - d_ord

    cum_d = np.cumsum(d_ord, dtype=np.float64)
    cum_t = np.cumsum(t_ord, dtype=np.float64)
    fdr = (cum_d + 1.0) / np.maximum(cum_t, 1.0)
    q_ord = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1]).astype(np.float32)
    qvals[idx[order]] = q_ord
    return qvals


def _estimate_monotonic_pep(scores: np.ndarray, is_decoy: np.ndarray) -> np.ndarray:
    """
    Estimate strictly monotonic local Posterior Error Probability `PEP(s) in [1e-5, 1.0]`
    from pooled Target + Decoy scores using equal-count bins + PAVA isotonic regression.
    """
    n = len(scores)
    if n < 200:
        return np.ones((n,), dtype=np.float64)
    d = is_decoy.astype(np.int32)
    order = np.lexsort((-d, -scores))  # descending score; decoy ahead on ties
    s_ord = scores[order]
    d_ord = d[order]

    # Adaptive Upper-Tail Binning:
    # On proteome-scale libraries (2M-10M sequences), global equal-count 250-binning wastes
    # ~247 bins on the PEP=1.0 noise floor and collapses ALL 75k true peptides into 2 giant bins!
    # Instead, allocate up to 200 fine bins strictly across the informative upper tail (TDC q <= 0.50)
    # and 20 coarse bins across the noise floor -> ~100x finer local PEP resolution in [0.001%, 15%]!
    cum_d = np.cumsum(d_ord, dtype=np.float64)
    cum_t = np.cumsum(1 - d_ord, dtype=np.float64)
    q_cum = np.minimum(1.0, np.minimum.accumulate(((cum_d + 1.0) / np.maximum(cum_t, 1.0))[::-1])[::-1])
    inf_idx = np.flatnonzero(q_cum <= 0.50)
    tail_end = int(inf_idx[-1]) + 1 if len(inf_idx) > 0 else 0
    tail_end = min(n, max(tail_end, min(n, 20000)))

    if tail_end < n - 4000:
        n_top = min(200, max(20, tail_end // 300))
        top_edges = np.linspace(0, tail_end, n_top + 1, dtype=int)
        bot_edges = np.linspace(tail_end, n, 21, dtype=int)[1:]
        edges = np.concatenate([top_edges, bot_edges])
    else:
        n_bins_all = min(250, max(20, n // 400))
        edges = np.linspace(0, n, n_bins_all + 1, dtype=int)
    edges = np.unique(edges)
    n_bins = len(edges) - 1
    bin_s = np.empty((n_bins,), dtype=np.float64)
    bin_pep = np.empty((n_bins,), dtype=np.float64)
    bin_w = np.empty((n_bins,), dtype=np.float64)

    for b in range(n_bins):
        i0, i1 = int(edges[b]), int(edges[b + 1])
        cnt = max(1, i1 - i0)
        nd = float(d_ord[i0:i1].sum())
        nt = float(cnt) - nd
        bin_s[b] = float(np.median(s_ord[i0:i1]))
        bin_pep[b] = min(1.0, (nd + 0.5) / max(nt + 0.5, 1.0))
        bin_w[b] = float(cnt)

    # PAVA non-decreasing along descending score (= non-increasing PEP as score increases!)
    blocks = []
    for i in range(n_bins):
        blocks.append([bin_pep[i] * bin_w[i], bin_w[i], i, i])
        while len(blocks) >= 2:
            if (blocks[-2][0] / blocks[-2][1]) <= (blocks[-1][0] / blocks[-1][1]):
                break
            bc = blocks.pop()
            blocks[-1][0] += bc[0]
            blocks[-1][1] += bc[1]
            blocks[-1][3] = bc[3]
    iso_pep = np.empty((n_bins,), dtype=np.float64)
    for ws, wt, s0, e0 in blocks:
        iso_pep[s0 : e0 + 1] = ws / wt
    iso_pep = np.clip(iso_pep, 1e-6, 1.0)

    # Map every score monotonically (ascending bin_s for np.interp)
    xs = bin_s[::-1]
    ys = iso_pep[::-1]
    return np.interp(scores, xs, ys).astype(np.float64)


def compute_picked_protein_fdr(
    best_scores: np.ndarray,
    is_decoy: np.ndarray,
    valid_mask: np.ndarray,
    protein_group: np.ndarray,
    proteotypic: np.ndarray,
    stripped_seq: Optional[np.ndarray] = None,
    stratify_by_peptide_count: bool = False,
    return_details: bool = False,
) -> Tuple[Any, ...]:
    """
    Savitski et al. (2015 MCP) Picked-Protein 1% FDR on proteotypic precursors.

    When `stripped_seq` is supplied on proteome-scale libraries (`>= 500` proteins),
    computes exact sequence-deduplicated Multi-Peptide Empirical Log-PEP evidence
    with symmetric protein-size Bonferroni correction (`-0.75 * ln(N_lib_seqs)`):
      - Targets & paired Decoys share identical `N_lib_seqs` and identical `PEP(s)`
        (100% symmetric null).
      - Prevents giant absent proteins (Titin/Nebulin/FSIP2 with 500+ peptides) from
        inflating the max-decoy tail while combining independent peptide evidence
        (best charge state per stripped sequence) for true multi-peptide proteins.

    When `stratify_by_peptide_count=True` (Picked-then-Stratified TDC), picked winners
    are partitioned strictly by the winning entity's distinct stripped-sequence support
    (`>=2` vs `<=1` sequences with `PEP < 0.15`) and TDC q-values are computed
    independently within each stratum (100% symmetric across Target and Decoy winners).
    """
    idx = np.flatnonzero(valid_mask & proteotypic)
    if len(idx) == 0:
        empty_det = {
            "used_multi_pep": False,
            "stratified": False,
            "pg_n_distinct_peps": {},
            "n_t_1pep_1pct": 0,
            "n_d_1pep_1pct": 0,
            "n_t_2plus_1pct": 0,
            "n_d_2plus_1pct": 0,
        }
        return ({}, 0, 0, empty_det) if return_details else ({}, 0, 0)

    # Check whether proteome-scale multi-peptide Log-PEP mode should activate
    use_multi_pep = stripped_seq is not None and len(idx) >= 2000
    npep_t: Dict[str, int] = {}
    npep_d: Dict[str, int] = {}

    if use_multi_pep:
        # 1. Deduplicate to best charge state per (is_decoy, base_pg, stripped_seq)
        #    AND count total library sequences per protein group (symmetric across T & D!)
        seq_best_t: Dict[Tuple[str, str], float] = {}
        seq_best_d: Dict[Tuple[str, str], float] = {}
        pg_lib_seqs: Dict[str, set] = {}

        # Count distinct proteotypic stripped sequences per protein across the entire library
        proto_all_idx = np.flatnonzero(proteotypic & (~is_decoy))
        pg_list_all = protein_group[proto_all_idx].tolist()
        seq_list_all = stripped_seq[proto_all_idx].tolist()
        for pg_s, sq_s in zip(pg_list_all, seq_list_all):
            pg_str = str(pg_s)
            if pg_str:
                s_set = pg_lib_seqs.get(pg_str)
                if s_set is None:
                    pg_lib_seqs[pg_str] = {str(sq_s)}
                else:
                    s_set.add(str(sq_s))

        sc_list = best_scores[idx].tolist()
        dec_list = is_decoy[idx].tolist()
        pg_v_list = protein_group[idx].tolist()
        sq_v_list = stripped_seq[idx].tolist()

        for sc, is_d, pg_s, sq_s in zip(sc_list, dec_list, pg_v_list, sq_v_list):
            pg_str = str(pg_s)
            if not pg_str:
                continue
            sq_str = str(sq_s)
            if is_d:
                base = pg_str[6:] if pg_str.startswith("DECOY_") else pg_str
                key = (base, sq_str)
                prev = seq_best_d.get(key)
                if prev is None or sc > prev:
                    seq_best_d[key] = sc
            else:
                key = (pg_str, sq_str)
                prev = seq_best_t.get(key)
                if prev is None or sc > prev:
                    seq_best_t[key] = sc

        n_st = len(seq_best_t)
        n_sd = len(seq_best_d)
        if n_st >= 500 and n_sd >= 500:
            t_keys = list(seq_best_t.keys())
            d_keys = list(seq_best_d.keys())
            all_seq_scores = np.array(
                [seq_best_t[k] for k in t_keys] + [seq_best_d[k] for k in d_keys],
                dtype=np.float64,
            )
            all_seq_dec = np.concatenate([np.zeros((n_st,), dtype=bool), np.ones((n_sd,), dtype=bool)])
            all_seq_pep = _estimate_monotonic_pep(all_seq_scores, all_seq_dec)

            pep_cut = 0.15
            neg_ln_cut = -float(np.log(pep_cut))
            ev_t: Dict[str, float] = {}
            max_t: Dict[str, float] = {}
            for pos, (base, _) in enumerate(t_keys):
                sc = all_seq_scores[pos]
                p_prev = max_t.get(base)
                if p_prev is None or sc > p_prev:
                    max_t[base] = sc
                pep_v = all_seq_pep[pos]
                if pep_v < pep_cut:
                    ev_t[base] = ev_t.get(base, 0.0) + (-float(np.log(pep_v)) - neg_ln_cut)
                    npep_t[base] = npep_t.get(base, 0) + 1

            ev_d: Dict[str, float] = {}
            max_d: Dict[str, float] = {}
            for pos, (base, _) in enumerate(d_keys):
                sc = all_seq_scores[n_st + pos]
                p_prev = max_d.get(base)
                if p_prev is None or sc > p_prev:
                    max_d[base] = sc
                pep_v = all_seq_pep[n_st + pos]
                if pep_v < pep_cut:
                    ev_d[base] = ev_d.get(base, 0.0) + (-float(np.log(pep_v)) - neg_ln_cut)
                    npep_d[base] = npep_d.get(base, 0) + 1

            all_pgs = list(set(max_t.keys()) | set(max_d.keys()))
            best_t: Dict[str, float] = {}
            best_d: Dict[str, float] = {}
            for base in all_pgs:
                n_lib_s = max(1, len(pg_lib_seqs.get(base, ())))
                pen = 0.75 * float(np.log(n_lib_s))
                if base in max_t:
                    et = ev_t.get(base, 0.0)
                    best_t[base] = (et - pen) if et > 0.0 else (max_t[base] - 100.0 - pen)
                if base in max_d:
                    ed = ev_d.get(base, 0.0)
                    best_d[base] = (ed - pen) if ed > 0.0 else (max_d[base] - 100.0 - pen)
        else:
            use_multi_pep = False

    if not use_multi_pep:
        best_t = {}
        best_d = {}
        obs_t_seqs: Dict[str, set] = {}
        obs_d_seqs: Dict[str, set] = {}
        for i in idx:
            pg = str(protein_group[i])
            if not pg:
                continue
            sc = float(best_scores[i])
            sq = str(stripped_seq[i]) if stripped_seq is not None else str(i)
            if is_decoy[i]:
                base = pg[6:] if pg.startswith("DECOY_") else pg
                prev = best_d.get(base)
                if prev is None or sc > prev:
                    best_d[base] = sc
                obs_d_seqs.setdefault(base, set()).add(sq)
            else:
                prev = best_t.get(pg)
                if prev is None or sc > prev:
                    best_t[pg] = sc
                obs_t_seqs.setdefault(pg, set()).add(sq)
        npep_t = {k: len(v) for k, v in obs_t_seqs.items()}
        npep_d = {k: len(v) for k, v in obs_d_seqs.items()}

    all_pgs = list(set(best_t.keys()) | set(best_d.keys()))
    if not all_pgs:
        empty_det = {
            "used_multi_pep": use_multi_pep,
            "stratified": False,
            "pg_n_distinct_peps": {},
            "n_t_1pep_1pct": 0,
            "n_d_1pep_1pct": 0,
            "n_t_2plus_1pct": 0,
            "n_d_2plus_1pct": 0,
        }
        return ({}, 0, 0, empty_det) if return_details else ({}, 0, 0)

    picked_scores = np.empty((len(all_pgs),), dtype=np.float64)
    picked_decoy = np.zeros((len(all_pgs),), dtype=np.int32)
    picked_npep = np.zeros((len(all_pgs),), dtype=np.int32)
    for k, base in enumerate(all_pgs):
        st = best_t.get(base, -1e9)
        sd = best_d.get(base, -1e9)
        if st > sd:
            picked_scores[k] = st
            picked_decoy[k] = 0
            picked_npep[k] = int(npep_t.get(base, 0))
        else:
            # Ties go conservatively to Decoy
            picked_scores[k] = sd
            picked_decoy[k] = 1
            picked_npep[k] = int(npep_d.get(base, 0))

    pg_qval_map: Dict[str, float] = {}
    n_t_1pct = 0
    n_d_1pct = 0
    n_t_1pep_1pct = 0
    n_d_1pep_1pct = 0
    n_t_2plus_1pct = 0
    n_d_2plus_1pct = 0

    def _run_tdc_on_indices(sub_idx: np.ndarray) -> None:
        nonlocal n_t_1pct, n_d_1pct, n_t_1pep_1pct, n_d_1pep_1pct, n_t_2plus_1pct, n_d_2plus_1pct
        if len(sub_idx) == 0:
            return
        d_sub = picked_decoy[sub_idx]
        s_sub = picked_scores[sub_idx]
        ord_s = np.lexsort((-d_sub, -s_sub))
        d_o = d_sub[ord_s]
        t_o = 1 - d_o
        cum_d = np.cumsum(d_o, dtype=np.float64)
        cum_t = np.cumsum(t_o, dtype=np.float64)
        fdr_o = (cum_d + 1.0) / np.maximum(cum_t, 1.0)
        q_o = np.minimum(1.0, np.minimum.accumulate(fdr_o[::-1])[::-1])
        for pos, loc_i in enumerate(ord_s):
            orig_k = int(sub_idx[loc_i])
            q = float(q_o[pos])
            is_2p = int(picked_npep[orig_k]) >= 2
            if picked_decoy[orig_k] == 0:
                pg_qval_map[all_pgs[orig_k]] = q
                if q <= 0.01:
                    n_t_1pct += 1
                    if is_2p:
                        n_t_2plus_1pct += 1
                    else:
                        n_t_1pep_1pct += 1
            else:
                if q <= 0.01:
                    n_d_1pct += 1
                    if is_2p:
                        n_d_2plus_1pct += 1
                    else:
                        n_d_1pep_1pct += 1

    do_strat = bool(stratify_by_peptide_count and (stripped_seq is not None))
    if do_strat:
        _run_tdc_on_indices(np.flatnonzero(picked_npep >= 2))
        _run_tdc_on_indices(np.flatnonzero(picked_npep <= 1))
    else:
        _run_tdc_on_indices(np.arange(len(all_pgs), dtype=np.int64))

    if return_details:
        det = {
            "used_multi_pep": bool(use_multi_pep),
            "stratified": do_strat,
            "pg_n_distinct_peps": {pg: int(npep_t.get(pg, 0)) for pg in pg_qval_map},
            "n_t_1pep_1pct": n_t_1pep_1pct,
            "n_d_1pep_1pct": n_d_1pep_1pct,
            "n_t_2plus_1pct": n_t_2plus_1pct,
            "n_d_2plus_1pct": n_d_2plus_1pct,
        }
        return pg_qval_map, n_t_1pct, n_d_1pct, det

    return pg_qval_map, n_t_1pct, n_d_1pct


def _calibrate_fold_decoy_tail(
    s_mat: np.ndarray,
    valid_m: np.ndarray,
    is_dec_m: np.ndarray,
) -> np.ndarray:
    """
    Strictly decoy-only monotonic empirical `-log10(p_decoy)` quantile calibration.

    Maps every CV fold's validation decoy distribution onto identical upper-tail coordinates
    (`q50 -> 0.301`, `q99 -> 2.000`, `q99.5 -> 2.301`, `q99.9 -> 3.000`, `q99.95 -> 3.301`,
    `q99.98 -> 3.699`) with smooth linear tail extrapolation above `q99.98`.
    Guarantees zero target leakage AND mathematically prevents one fold's nonlinear MLP
    decoy tail from wiping out another fold during pooled TDC FDR!
    """
    dec_any = is_dec_m & valid_m.any(axis=1)
    n_dec = int(dec_any.sum())
    if n_dec < 20:
        return s_mat
    dec_best = s_mat[dec_any].max(axis=1)

    if n_dec < 2000:
        mu_d = float(np.median(dec_best))
        sd_d = max(1e-3, float(np.median(np.abs(dec_best - mu_d))) * 1.4826)
        return np.where(valid_m, (s_mat - mu_d) / sd_d, -1e9).astype(np.float32)

    if n_dec >= 100000:
        qs = np.array([0.50, 0.90, 0.99, 0.995, 0.999, 0.9995, 0.9998, 0.9999], dtype=np.float64)
    elif n_dec >= 20000:
        qs = np.array([0.50, 0.90, 0.99, 0.995, 0.999, 0.9995, 0.9998], dtype=np.float64)
    else:
        qs = np.array([0.50, 0.90, 0.98, 0.995, 0.999], dtype=np.float64)
    qx = np.quantile(dec_best, qs)
    qy = -np.log10(1.0 - qs)

    # Ensure strictly increasing knot x-values (collapse flat plateaus safely)
    keep = np.concatenate([[True], np.diff(qx) > 1e-5])
    qx = qx[keep]
    qy = qy[keep]
    if len(qx) < 2:
        mu_d = float(np.median(dec_best))
        sd_d = max(1e-3, float(np.std(dec_best)))
        return np.where(valid_m, (s_mat - mu_d) / sd_d, -1e9).astype(np.float32)

    # Piecewise-linear interpolation inside [qx[0], qx[-1]] + linear extrapolation on both tails
    s_f64 = s_mat.astype(np.float64)
    out = np.interp(s_f64, qx, qy)

    # Upper tail slope anchored cleanly across upper decoy tail (e.g. q99.9 -> q99.99)
    lo_anchor = max(0, len(qx) - 4)
    hi_slope = (qy[-1] - qy[lo_anchor]) / max(1e-4, qx[-1] - qx[lo_anchor])
    hi_mask = s_f64 > qx[-1]
    if np.any(hi_mask):
        out[hi_mask] = qy[-1] + (s_f64[hi_mask] - qx[-1]) * hi_slope

    lo_slope = (qy[1] - qy[0]) / max(1e-4, qx[1] - qx[0])
    lo_mask = s_f64 < qx[0]
    if np.any(lo_mask):
        out[lo_mask] = qy[0] + (s_f64[lo_mask] - qx[0]) * lo_slope

    return np.where(valid_m, out, -1e9).astype(np.float32)


def _train_mlp_epochs(
    x_pos: "torch.Tensor",
    x_neg: "torch.Tensor",
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> "_SmallMlp":
    dev = x_pos.device
    torch.manual_seed(seed)
    model = _SmallMlp(in_dim=x_pos.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)

    x_all = torch.cat([x_pos, x_neg], dim=0)
    y_all = torch.cat(
        [
            torch.ones((x_pos.shape[0],), dtype=torch.float32, device=dev),
            torch.zeros((x_neg.shape[0],), dtype=torch.float32, device=dev),
        ],
        dim=0,
    )
    pos_weight = torch.tensor([float(x_neg.shape[0]) / max(1.0, float(x_pos.shape[0]))], device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n = x_all.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(x_all[idx])
            loss = loss_fn(logits, y_all[idx])
            loss.backward()
            opt.step()

    model.eval()
    return model


def score_3fold_gpu_mlp_fdr(
    features: Union["torch.Tensor", np.ndarray],   # [N, 3, 32] float16/float32 on CUDA or CPU
    valid_apex: Union["torch.Tensor", np.ndarray], # [N, 3] bool on CUDA or CPU
    is_decoy: np.ndarray,                          # [N] bool
    group_keys: np.ndarray,                        # [N] stripped_seq (identical for target & paired decoy!)
    protein_group: np.ndarray,                     # [N] str/object
    proteotypic: np.ndarray,                       # [N] bool
    n_folds: int = 3,
    batch_size: int = 16384,
    seed: int = 2026,
    bootstrap_rt_tol_sec: float = 5.0,
    max_train_neg: int = 200000,
    infer_chunk_size: int = 524288,
    device: Optional[str] = None,
    precomputed_fold_ids: Optional[np.ndarray] = None,
    compute_pg_fdr: bool = True,
) -> Stage1FdrResult:
    """
    Train Sequence-Grouped 3-Fold Semi-Supervised GPU MLP (`< 0.6 s` for 330k; `~4 s`
    for 4M library-free precursors in streaming mode with `< 0.5 GB` VRAM) and compute
    strictly out-of-fold Precursor & Picked-Protein 1% FDR.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for 3-Fold GPU MLP scoring.")

    is_decoy_b = np.asarray(is_decoy, dtype=bool)
    is_np_input = isinstance(features, np.ndarray)
    n = int(features.shape[0])

    if is_np_input:
        dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        valid_np = np.asarray(valid_apex, dtype=bool)
    else:
        dev = features.device if device is None else torch.device(device)
        valid_np = valid_apex.detach().cpu().numpy().astype(bool) if isinstance(valid_apex, torch.Tensor) else np.asarray(valid_apex, dtype=bool)

    # Use streaming CPU->GPU chunking automatically for CPU NumPy arrays or huge libraries (> 500k)
    use_streaming = is_np_input or (n > 500000)
    if use_streaming:
        feats_cpu = features if is_np_input else features.detach().cpu().numpy()
        return _score_3fold_streaming_gpu(
            feats_cpu=feats_cpu,
            valid_np=valid_np,
            is_decoy_b=is_decoy_b,
            group_keys=group_keys,
            protein_group=protein_group,
            proteotypic=proteotypic,
            dev=dev,
            n_folds=n_folds,
            batch_size=max(batch_size, 32768) if n > 500000 else batch_size,
            seed=seed,
            bootstrap_rt_tol_sec=bootstrap_rt_tol_sec,
            max_train_neg=max_train_neg,
            infer_chunk_size=infer_chunk_size,
            precomputed_fold_ids=precomputed_fold_ids,
            compute_pg_fdr=compute_pg_fdr,
        )

    x_f32 = torch.nan_to_num(features.to(dev).float(), nan=0.0, posinf=0.0, neginf=0.0)  # [N, 3, 32]
    valid_t = valid_apex.to(dev) if isinstance(valid_apex, torch.Tensor) else torch.from_numpy(valid_np).to(dev)
    is_decoy_t = torch.from_numpy(is_decoy_b).to(dev)

    # Deterministic sequence-grouped fold assignment (zero target-decoy or charge-state leakage)
    # Cache per unique sequence (halves hash calls since Targets & Decoys share stripped_seq)
    uniq_keys, inv_idx = np.unique(group_keys.astype(str), return_inverse=True)
    uniq_folds = np.fromiter((fnv1a_64(k) % n_folds for k in uniq_keys), dtype=np.int32, count=len(uniq_keys))
    fold_ids = uniq_folds[inv_idx]
    oof_scores = np.full((n, 3), -1e9, dtype=np.float32)

    for k in range(n_folds):
        tr_mask_np = fold_ids != k
        va_mask_np = fold_ids == k
        tr_idx = torch.from_numpy(np.flatnonzero(tr_mask_np)).to(dev)
        va_idx = torch.from_numpy(np.flatnonzero(va_mask_np)).to(dev)
        if tr_idx.numel() == 0 or va_idx.numel() == 0:
            continue

        # Standardize strictly using training-fold valid rank-0 candidates
        tr_r0_valid = valid_t[tr_idx, 0]
        x_tr_r0 = x_f32[tr_idx, 0, :]
        x_fit = x_tr_r0[tr_r0_valid]
        if x_fit.shape[0] < 50:
            continue
        mu = x_fit.mean(dim=0, keepdim=True)
        sd = torch.clamp(x_fit.std(dim=0, keepdim=True), min=1e-4)

        def norm_x(t: torch.Tensor) -> torch.Tensor:
            return torch.clamp((t - mu) / sd, -8.0, 8.0)

        # Round 1 Bootstrap positives: high-confidence rank-0 targets in training fold
        tr_is_dec = is_decoy_t[tr_idx]
        cos_r0 = x_tr_r0[:, int(FeatureIdx.COSINE_RAW)]
        nclean_r0 = x_tr_r0[:, int(FeatureIdx.N_CLEAN_FRAGS)]
        abs_drt_r0 = x_tr_r0[:, int(FeatureIdx.ABS_DELTA_RT_SEC)]
        pos_mask = (~tr_is_dec) & tr_r0_valid & (cos_r0 >= 0.72) & (nclean_r0 >= 3.0) & (abs_drt_r0 <= bootstrap_rt_tol_sec)
        neg_mask = tr_is_dec & tr_r0_valid

        if int(pos_mask.sum().item()) < 200:
            # Fallback for sparse/weak runs: top 15% rank-0 targets by sqrt-cosine * log2_area
            tgt_valid = (~tr_is_dec) & tr_r0_valid
            if int(tgt_valid.sum().item()) < 20 or int(neg_mask.sum().item()) < 20:
                continue
            proxy = x_tr_r0[:, int(FeatureIdx.COSINE_SQRT)] * x_tr_r0[:, int(FeatureIdx.LOG2_RAW_AREA_SUM)]
            thresh = torch.quantile(proxy[tgt_valid], 0.85)
            pos_mask = tgt_valid & (proxy >= thresh)

        model_r1 = _train_mlp_epochs(
            norm_x(x_tr_r0[pos_mask]),
            norm_x(x_tr_r0[neg_mask]),
            epochs=12,
            batch_size=batch_size,
            lr=5e-3,
            seed=seed + k * 10 + 1,
        )

        # Round 2 Percolator-style refinement on training fold ONLY (symmetrically across Top-3 ranks)
        with torch.no_grad():
            x_tr_all = norm_x(x_f32[tr_idx].reshape(-1, 32))
            s_tr_r1 = model_r1(x_tr_all).view(-1, 3)
            s_tr_r1 = torch.where(valid_t[tr_idx], s_tr_r1, torch.full_like(s_tr_r1, -1e9))
            best_s_tr, best_r_tr = s_tr_r1.max(dim=1)
            tr_valid_any = valid_t[tr_idx].any(dim=1)

        q_tr = compute_tdc_qvalues(
            best_s_tr.cpu().numpy(),
            is_decoy_b[tr_mask_np],
            tr_valid_any.cpu().numpy(),
        )
        ref_pos_np = (~is_decoy_b[tr_mask_np]) & tr_valid_any.cpu().numpy() & (q_tr <= 0.01)
        ref_neg_np = is_decoy_b[tr_mask_np] & tr_valid_any.cpu().numpy()

        if int(ref_pos_np.sum()) >= 300 and int(ref_neg_np.sum()) >= 100:
            # Gather winning-rank feature vectors for training positives & negatives
            row_arange = torch.arange(tr_idx.numel(), device=dev)
            x_tr_best = x_f32[tr_idx][row_arange, best_r_tr, :]
            model_final = _train_mlp_epochs(
                norm_x(x_tr_best[torch.from_numpy(ref_pos_np).to(dev)]),
                norm_x(x_tr_best[torch.from_numpy(ref_neg_np).to(dev)]),
                epochs=15,
                batch_size=batch_size,
                lr=4e-3,
                seed=seed + k * 10 + 2,
            )
        else:
            model_final = model_r1

        # Strictly out-of-fold inference on validation fold (ALL 3 ranks)
        with torch.no_grad():
            x_va_all = norm_x(x_f32[va_idx].reshape(-1, 32))
            s_va = model_final(x_va_all).view(-1, 3).cpu().numpy()

        va_valid = valid_np[va_mask_np]
        s_va = np.where(va_valid, s_va, -1e9)
        s_va = _calibrate_fold_decoy_tail(s_va, va_valid, is_decoy_b[va_mask_np])

        oof_scores[va_mask_np] = s_va

    return _finalize_fdr_from_oof(
        oof_scores, valid_np, is_decoy_b, protein_group, proteotypic, stripped_seq=group_keys, compute_pg_fdr=compute_pg_fdr
    )


def _finalize_fdr_from_oof(
    oof_scores: np.ndarray,
    valid_np: np.ndarray,
    is_decoy_b: np.ndarray,
    protein_group: np.ndarray,
    proteotypic: np.ndarray,
    stripped_seq: Optional[np.ndarray] = None,
    compute_pg_fdr: bool = True,
) -> Stage1FdrResult:
    """Compute symmetric Top-3 best-rank selection, TDC Precursor FDR & Picked-Protein FDR."""
    n = len(is_decoy_b)
    valid_any = valid_np.any(axis=1)
    best_rank = np.argmax(oof_scores, axis=1).astype(np.int32)
    best_score = oof_scores[np.arange(n), best_rank].astype(np.float32)

    precursor_qval = compute_tdc_qvalues(best_score, is_decoy_b, valid_any)

    stage1_qval_top3 = np.ones((n, 3), dtype=np.float16)
    v_idx = np.flatnonzero(valid_any)
    if len(v_idx) > 0:
        ord_asc = np.argsort(best_score[v_idx])
        s_grid = best_score[v_idx[ord_asc]]
        q_grid = np.minimum.accumulate(precursor_qval[v_idx[ord_asc]])
        pos = np.clip(np.searchsorted(s_grid, oof_scores, side="left"), 0, len(q_grid) - 1)
        stage1_qval_top3 = np.where(valid_np, q_grid[pos], 1.0).astype(np.float16)

    n_precs_1pct = int(np.sum((~is_decoy_b) & valid_any & (precursor_qval <= 0.01)))
    n_decs_1pct = int(np.sum(is_decoy_b & valid_any & (precursor_qval <= 0.01)))

    if compute_pg_fdr:
        pg_qval_map, n_pg_1pct, n_dpg_1pct = compute_picked_protein_fdr(
            best_score,
            is_decoy_b,
            valid_any,
            protein_group,
            proteotypic,
            stripped_seq=stripped_seq,
        )
    else:
        pg_qval_map, n_pg_1pct, n_dpg_1pct = {}, 0, 0

    return Stage1FdrResult(
        scores_top3=oof_scores,
        best_rank=best_rank,
        best_score=best_score,
        precursor_qval=precursor_qval,
        stage1_qval_top3=stage1_qval_top3,
        pg_qval_map=pg_qval_map,
        n_precursors_1pct=n_precs_1pct,
        n_decoys_1pct=n_decs_1pct,
        n_proteins_1pct=n_pg_1pct,
        n_decoy_proteins_1pct=n_dpg_1pct,
    )


def _score_3fold_streaming_gpu(
    feats_cpu: np.ndarray,      # [N, 3, 32] float16/float32 on CPU
    valid_np: np.ndarray,       # [N, 3] bool on CPU
    is_decoy_b: np.ndarray,     # [N] bool
    group_keys: np.ndarray,     # [N] str/object
    protein_group: np.ndarray,  # [N] str/object
    proteotypic: np.ndarray,    # [N] bool
    dev: "torch.device",
    n_folds: int = 3,
    batch_size: int = 32768,
    seed: int = 2026,
    bootstrap_rt_tol_sec: float = 5.0,
    max_train_neg: int = 200000,
    infer_chunk_size: int = 524288,
    precomputed_fold_ids: Optional[np.ndarray] = None,
    compute_pg_fdr: bool = True,
) -> Stage1FdrResult:
    """
    VRAM-safe streaming 3-Fold GPU MLP for 1.5–5M library-free precursors (`< 0.5 GB` VRAM).
    """
    n = int(feats_cpu.shape[0])
    if precomputed_fold_ids is not None and len(precomputed_fold_ids) == n:
        fold_ids = precomputed_fold_ids
    else:
        half = n // 2
        if (n % 2 == 0) and (not np.any(is_decoy_b[:half])) and np.all(is_decoy_b[half:]):
            uniq_keys, inv_idx = np.unique(group_keys[:half].astype(str), return_inverse=True)
            uniq_folds = np.fromiter((fnv1a_64(k) % n_folds for k in uniq_keys), dtype=np.int32, count=len(uniq_keys))
            f_half = uniq_folds[inv_idx]
            fold_ids = np.concatenate([f_half, f_half])
        else:
            uniq_keys, inv_idx = np.unique(group_keys.astype(str), return_inverse=True)
            uniq_folds = np.fromiter((fnv1a_64(k) % n_folds for k in uniq_keys), dtype=np.int32, count=len(uniq_keys))
            fold_ids = uniq_folds[inv_idx]
    oof_scores = np.full((n, 3), -1e9, dtype=np.float32)

    valid_any_all = valid_np.any(axis=1)

    def _infer_chunks(model: "_SmallMlp", row_indices: np.ndarray, mu_t: "torch.Tensor", sd_t: "torch.Tensor") -> np.ndarray:
        out = np.full((len(row_indices), 3), -1e9, dtype=np.float32)
        active_pos = np.flatnonzero(valid_any_all[row_indices])
        if len(active_pos) == 0:
            return out
        active_rows = row_indices[active_pos]
        model.eval()
        with torch.no_grad():
            for st in range(0, len(active_rows), infer_chunk_size):
                sl = active_rows[st : st + infer_chunk_size]
                pos_sl = active_pos[st : st + infer_chunk_size]
                # Transfer compact float16 directly to GPU & cast to float32 on CUDA (2x less PCIe + zero CPU cast!)
                xb = torch.from_numpy(feats_cpu[sl]).to(dev, non_blocking=True).float()
                xb = torch.nan_to_num(xb, nan=0.0, posinf=0.0, neginf=0.0)
                xb = torch.clamp((xb.reshape(-1, 32) - mu_t) / sd_t, -8.0, 8.0)
                sb = model(xb).view(-1, 3).cpu().numpy()
                vb = valid_np[sl]
                out[pos_sl] = np.where(vb, sb, -1e9)
        return out

    cos_thresh = 0.78 if n > 500000 else 0.72
    nclean_thresh = 4.0 if n > 500000 else 3.0

    for k in range(n_folds):
        tr_idx = np.flatnonzero(fold_ids != k)
        va_idx = np.flatnonzero(fold_ids == k)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue

        tr_r0_valid_idx = tr_idx[valid_np[tr_idx, 0]]
        if len(tr_r0_valid_idx) < 50:
            continue

        # Standardize using up to 500k evenly spaced training rank-0 rows
        step_fit = max(1, len(tr_r0_valid_idx) // 500000)
        fit_rows = feats_cpu[tr_r0_valid_idx[::step_fit], 0, :].astype(np.float32, copy=False)
        fit_rows = np.nan_to_num(fit_rows, nan=0.0, posinf=0.0, neginf=0.0)
        mu_np = fit_rows.mean(axis=0, keepdims=True)
        sd_np = np.maximum(fit_rows.std(axis=0, keepdims=True), 1e-4)
        mu_t = torch.from_numpy(mu_np).to(dev)
        sd_t = torch.from_numpy(sd_np).to(dev)

        def _prep_gpu_2d(arr_2d: np.ndarray) -> "torch.Tensor":
            t = torch.from_numpy(arr_2d).to(dev, non_blocking=True).float()
            t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
            return torch.clamp((t - mu_t) / sd_t, -8.0, 8.0)

        # Round 1 bootstrap positives & subsampled negatives (strictly rank-0 training fold)
        r0_tgt_idx = tr_r0_valid_idx[~is_decoy_b[tr_r0_valid_idx]]
        r0_dec_idx = tr_r0_valid_idx[is_decoy_b[tr_r0_valid_idx]]
        if len(r0_tgt_idx) < 20 or len(r0_dec_idx) < 20:
            continue

        cos_t = feats_cpu[r0_tgt_idx, 0, int(FeatureIdx.COSINE_RAW)].astype(np.float32)
        nc_t = feats_cpu[r0_tgt_idx, 0, int(FeatureIdx.N_CLEAN_FRAGS)].astype(np.float32)
        drt_t = feats_cpu[r0_tgt_idx, 0, int(FeatureIdx.ABS_DELTA_RT_SEC)].astype(np.float32)
        pos_sel = (cos_t >= cos_thresh) & (nc_t >= nclean_thresh) & (drt_t <= bootstrap_rt_tol_sec)
        pos_idx_r1 = r0_tgt_idx[pos_sel]

        if len(pos_idx_r1) < 200:
            pos_sel = (cos_t >= 0.72) & (nc_t >= 3.0) & (drt_t <= max(bootstrap_rt_tol_sec, 10.0))
            pos_idx_r1 = r0_tgt_idx[pos_sel]
        if len(pos_idx_r1) < 200:
            proxy = (
                feats_cpu[r0_tgt_idx, 0, int(FeatureIdx.COSINE_SQRT)].astype(np.float32)
                * feats_cpu[r0_tgt_idx, 0, int(FeatureIdx.LOG2_RAW_AREA_SUM)].astype(np.float32)
            )
            thresh = float(np.quantile(proxy, 0.90 if n > 500000 else 0.85))
            pos_idx_r1 = r0_tgt_idx[proxy >= thresh]

        if len(pos_idx_r1) > max_train_neg:
            pos_idx_r1 = pos_idx_r1[:: max(1, len(pos_idx_r1) // max_train_neg)]
        neg_idx_r1 = r0_dec_idx[:: max(1, len(r0_dec_idx) // max_train_neg)]

        model_r1 = _train_mlp_epochs(
            _prep_gpu_2d(feats_cpu[pos_idx_r1, 0, :]),
            _prep_gpu_2d(feats_cpu[neg_idx_r1, 0, :]),
            epochs=8 if n > 500000 else 12,
            batch_size=batch_size,
            lr=5e-3,
            seed=seed + k * 10 + 1,
        )

        # Round 2 Percolator-style refinement strictly on training fold via chunked GPU inference
        s_tr_r1 = _infer_chunks(model_r1, tr_idx, mu_t, sd_t)
        tr_valid_any = valid_np[tr_idx].any(axis=1)
        best_r_tr = np.argmax(s_tr_r1, axis=1)
        best_s_tr = s_tr_r1[np.arange(len(tr_idx)), best_r_tr]
        q_tr = compute_tdc_qvalues(best_s_tr, is_decoy_b[tr_idx], tr_valid_any)

        ref_pos_loc = np.flatnonzero((~is_decoy_b[tr_idx]) & tr_valid_any & (q_tr <= 0.01))
        ref_neg_loc = np.flatnonzero(is_decoy_b[tr_idx] & tr_valid_any)

        if len(ref_pos_loc) >= 300 and len(ref_neg_loc) >= 100:
            if len(ref_pos_loc) > max_train_neg:
                ref_pos_loc = ref_pos_loc[:: max(1, len(ref_pos_loc) // max_train_neg)]
            if len(ref_neg_loc) > max_train_neg:
                ref_neg_loc = ref_neg_loc[:: max(1, len(ref_neg_loc) // max_train_neg)]
            x_pos_r2 = feats_cpu[tr_idx[ref_pos_loc], best_r_tr[ref_pos_loc], :]
            x_neg_r2 = feats_cpu[tr_idx[ref_neg_loc], best_r_tr[ref_neg_loc], :]
            model_final = _train_mlp_epochs(
                _prep_gpu_2d(x_pos_r2),
                _prep_gpu_2d(x_neg_r2),
                epochs=10 if n > 500000 else 15,
                batch_size=batch_size,
                lr=4e-3,
                seed=seed + k * 10 + 2,
            )
        else:
            model_final = model_r1

        # Strictly out-of-fold validation inference in GPU chunks + exact empirical -log10(p_decoy) calibration!
        s_va = _infer_chunks(model_final, va_idx, mu_t, sd_t)
        va_valid = valid_np[va_idx]
        s_va = _calibrate_fold_decoy_tail(s_va, va_valid, is_decoy_b[va_idx])

        oof_scores[va_idx] = s_va

    return _finalize_fdr_from_oof(
        oof_scores, valid_np, is_decoy_b, protein_group, proteotypic, stripped_seq=group_keys, compute_pg_fdr=compute_pg_fdr
    )
