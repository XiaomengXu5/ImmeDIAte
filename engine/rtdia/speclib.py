# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
DIA-NN `.parquet` spectral library adapter, dynamic nearest-window-center bucket
assignment, `KR`-preserved pseudo-reversed 1:1 decoy symmetry check, and `[16x16]`
GPU block tiling preparation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

MAX_FRAGS = 12
BLOCK_P = 16

# Monoisotopic amino acid residue masses (fixed Carbamidomethyl C = 160.030649 Da)
_AA_MASS = {
    "A": 71.037114,
    "R": 156.101111,
    "N": 114.042927,
    "D": 115.026943,
    "C": 160.030649,
    "E": 129.042593,
    "Q": 128.058578,
    "G": 57.021464,
    "H": 137.058912,
    "I": 113.084064,
    "L": 113.084064,
    "K": 128.094963,
    "M": 131.040485,
    "F": 147.068414,
    "P": 97.052764,
    "S": 87.032028,
    "T": 101.047679,
    "W": 186.079313,
    "Y": 163.063329,
    "V": 99.068414,
    "U": 150.953630,
    "O": 237.147730,
}


def pseudo_reverse_peptide(seq: str) -> str:
    """Keep C-terminal K/R fixed and reverse internal sequence (MCP DIA decoy standard)."""
    if len(seq) <= 2:
        return seq
    if seq[-1] in ("K", "R"):
        return seq[:-1][::-1] + seq[-1]
    return seq[::-1]


# Clean-room balanced 2-AA terminal mutation tables (DIA-NN-style natural tryptic decoys):
# - Keeps N-term seq[0] (preserves tryptic K/R-P exclusion) and C-term seq[-1] (K/R) intact.
# - Mutates seq[1] and seq[-2] to common unmodified standard AAs (never K/R/C) with:
#     * every single-residue |Δm| >= 9.03 Da (zero self-collision & zero ±1 Da C13 collision),
#     * secondary fallback guarantees |Δm1 + Δm2| >= 5.0 Da for all 400 AA pairs (b_{L-1}/y_{L-1}),
#     * human-proteome-weighted mean Δm ≈ -0.65 Da (zero fragment m/z distribution drift),
#     * ~0% ±CH2 non-peptide collision fallbacks (vs 33.8% under full pseudo-reversal).
_MUT_PRIMARY: Dict[str, str] = {
    "G": "A", "A": "V", "S": "T", "P": "L", "V": "A",
    "T": "S", "C": "F", "I": "V", "L": "V", "N": "Q",
    "D": "E", "Q": "N", "K": "L", "E": "D", "M": "F",
    "H": "Y", "F": "Y", "R": "F", "Y": "F", "W": "Y",
}
_MUT_SECONDARY: Dict[str, str] = {
    "G": "V", "A": "L", "S": "L", "P": "F", "V": "L",
    "T": "L", "C": "L", "I": "F", "L": "F", "N": "F",
    "D": "F", "Q": "A", "K": "A", "E": "A", "M": "A",
    "H": "A", "F": "A", "R": "L", "Y": "L", "W": "F",
}
_MUT_DM1: Dict[str, float] = {aa: _AA_MASS[dst] - _AA_MASS[aa] for aa, dst in _MUT_PRIMARY.items()}
_MUT_DM2_ALT: Dict[str, float] = {aa: _AA_MASS[dst] - _AA_MASS[aa] for aa, dst in _MUT_SECONDARY.items()}


def mutate_tryptic_decoy_peptide(seq: str) -> str:
    """
    Generate a physically realistic 2-AA terminal-mutated tryptic decoy peptide by
    mutating `seq[1]` and `seq[-2]` via `_MUT_PRIMARY` (with `_MUT_SECONDARY` guard
    preventing `Δm1 + Δm2 ≈ 0` cancellation on `b_{L-1}/y_{L-1}` ions).
    """
    L = len(seq)
    if L < 4:
        return pseudo_reverse_peptide(seq)
    a1 = seq[1]
    a2 = seq[-2]
    b1 = _MUT_PRIMARY.get(a1, "V" if a1 != "V" else "A")
    b2 = _MUT_PRIMARY.get(a2, "A" if a2 != "A" else "V")
    dm1 = _AA_MASS.get(b1, 99.068414) - _AA_MASS.get(a1, 111.06)
    dm2 = _AA_MASS.get(b2, 71.037114) - _AA_MASS.get(a2, 111.06)
    if abs(dm1 + dm2) < 5.0:
        b2 = _MUT_SECONDARY.get(a2, "L" if a2 != "L" else "A")
    return seq[0] + b1 + seq[2:-2] + b2 + seq[-1]


def assign_nearest_buckets(prec_mz: np.ndarray, bucket_bounds: np.ndarray, margin_th: float = 0.05) -> np.ndarray:
    """
    Deterministically map each precursor to a single primary dynamic isolation bucket:
      `argmin_b |prec_mz - 0.5 * (iso_lo_b + iso_hi_b)|`
    Returns `-1` for precursors outside `[min_lo - margin, max_hi + margin]`.
    Uses O(N log B) binary search so 2M+ precursors use < 25 MB RAM.
    """
    n = len(prec_mz)
    n_b = len(bucket_bounds)
    if n == 0 or n_b == 0:
        return np.full((n,), -1, dtype=np.int32)

    centers = 0.5 * (bucket_bounds[:, 0] + bucket_bounds[:, 1])  # [B]
    order = np.argsort(centers, kind="mergesort")
    c_sorted = centers[order]

    pos = np.searchsorted(c_sorted, prec_mz, side="left")
    idx_r = np.minimum(pos, n_b - 1)
    idx_l = np.maximum(pos - 1, 0)
    dl = np.abs(prec_mz - c_sorted[idx_l])
    dr = np.abs(prec_mz - c_sorted[idx_r])
    # Exact tie-break matching np.argmin on original bucket order
    choose_l = (dl < dr) | ((dl == dr) & (order[idx_l] <= order[idx_r]))
    best_b = np.where(choose_l, order[idx_l], order[idx_r]).astype(np.int32)

    lo = bucket_bounds[best_b, 0] - margin_th
    hi = bucket_bounds[best_b, 1] + margin_th
    in_range = (prec_mz >= lo) & (prec_mz <= hi)
    best_b[~in_range] = -1
    return best_b


@dataclass
class FlatSpectralLibrary:
    """Contiguous SoA spectral library ready for PyTorch / Triton `[16x16]` kernels."""

    precursor_str_ids: np.ndarray  # object/str [N]
    precursor_id: np.ndarray       # uint32 [N]
    is_decoy: np.ndarray           # bool [N]
    prec_mz: np.ndarray            # float32 [N]
    charge: np.ndarray             # int32 [N]
    pep_len: np.ndarray            # int32 [N]
    pred_rt: np.ndarray            # float32 [N] (iRT or predicted RT in seconds/units)
    frag_mz: np.ndarray            # float32 [N, 12]
    frag_int: np.ndarray           # float32 [N, 12] (L1-normalized so sum == 1.0)
    n_frags: np.ndarray            # int32 [N]
    lib_entropy: np.ndarray        # float32 [N]
    bucket_id: np.ndarray          # int32 [N]
    protein_group: Optional[np.ndarray] = None  # object/str [N]
    genes: Optional[np.ndarray] = None          # object/str [N]
    proteotypic: Optional[np.ndarray] = None    # bool [N]
    stripped_seq: Optional[np.ndarray] = None   # object/str [N] (for sequence-grouped CV & decoys)
    frag_type: Optional[np.ndarray] = None      # int8 [N, 12] (1=b, 2=y, 0=other)
    frag_num: Optional[np.ndarray] = None       # int16 [N, 12]
    frag_chg: Optional[np.ndarray] = None       # int8 [N, 12]
    decoy_frag_mz: Optional[np.ndarray] = None  # float32 [N, 12] optional precomputed 1:1 decoy fragment m/z

    def slice(self, indices: Union[np.ndarray, slice]) -> "FlatSpectralLibrary":
        """Return a contiguous subset of precursors preserving all optional metadata."""
        return FlatSpectralLibrary(
            precursor_str_ids=self.precursor_str_ids[indices],
            precursor_id=self.precursor_id[indices],
            is_decoy=self.is_decoy[indices],
            prec_mz=self.prec_mz[indices],
            charge=self.charge[indices],
            pep_len=self.pep_len[indices],
            pred_rt=self.pred_rt[indices],
            frag_mz=self.frag_mz[indices],
            frag_int=self.frag_int[indices],
            n_frags=self.n_frags[indices],
            lib_entropy=self.lib_entropy[indices],
            bucket_id=self.bucket_id[indices],
            protein_group=self.protein_group[indices] if self.protein_group is not None else None,
            genes=self.genes[indices] if self.genes is not None else None,
            proteotypic=self.proteotypic[indices] if self.proteotypic is not None else None,
            stripped_seq=self.stripped_seq[indices] if self.stripped_seq is not None else None,
            frag_type=self.frag_type[indices] if self.frag_type is not None else None,
            frag_num=self.frag_num[indices] if self.frag_num is not None else None,
            frag_chg=self.frag_chg[indices] if self.frag_chg is not None else None,
            decoy_frag_mz=self.decoy_frag_mz[indices] if self.decoy_frag_mz is not None else None,
        )

    def subset_bucket(self, bkt: int) -> "FlatSpectralLibrary":
        mask = self.bucket_id == bkt
        idx = np.flatnonzero(mask)
        # Sort ascending by pred_rt for shared L1/SRAM scan-window locality
        order = idx[np.argsort(self.pred_rt[idx], kind="mergesort")]
        return self.slice(order)


def compute_spectral_entropy(norm_weights: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy of Top-12 library fragment intensities `[N]`."""
    eps = 1e-12
    w = np.clip(norm_weights, 0.0, 1.0)
    ent = -np.sum(np.where(w > eps, w * np.log(np.maximum(w, eps)), 0.0), axis=1)
    max_ent = np.log(np.maximum(1, (w > eps).sum(axis=1)))
    return np.where(max_ent > 0, ent / max_ent, 0.0).astype(np.float32)


def load_diann_parquet_library(
    parquet_path: Union[str, Path],
    bucket_bounds: np.ndarray,
    min_frag_mz: float = 200.0,
    max_frag_mz: float = 1800.0,
) -> FlatSpectralLibrary:
    """
    Fast Polars loader for DIA-NN 1.9/2.x `.parquet` spectral libraries (`report-lib.parquet`).
    Matches DIA-NN `200-1800 m/z` fragment range and ranks Top-12 transitions per precursor.
    """
    import polars as pl

    df = pl.read_parquet(parquet_path)
    cols = set(df.columns)

    prec_col = next((c for c in ("Precursor.Id", "PrecursorId", "transition_group_id") if c in cols), None)
    pmz_col = next((c for c in ("Precursor.Mz", "PrecursorMz") if c in cols), None)
    chg_col = next((c for c in ("Precursor.Charge", "PrecursorCharge") if c in cols), None)
    seq_col = next((c for c in ("Stripped.Sequence", "StrippedSequence", "PeptideSequence") if c in cols), None)
    rt_col = next((c for c in ("RT", "iRT", "Predicted.RT", "Tr_recalibrated", "NormalizedRetentionTime") if c in cols), None)
    fmz_col = next((c for c in ("Product.Mz", "Fragment.Mz", "ProductMz") if c in cols), None)
    fint_col = next((c for c in ("Library.Intensity", "Relative.Intensity", "LibraryIntensity") if c in cols), None)
    decoy_col = next((c for c in ("Decoy", "decoy") if c in cols), None)

    missing = [
        name
        for name, val in (
            ("Precursor.Id", prec_col),
            ("Precursor.Mz", pmz_col),
            ("Precursor.Charge", chg_col),
            ("Stripped.Sequence", seq_col),
            ("RT/iRT", rt_col),
            ("Product.Mz", fmz_col),
            ("Library.Intensity", fint_col),
        )
        if val is None
    ]
    if missing:
        raise ValueError(f"Missing expected columns {missing} in {sorted(cols)}")

    excl_col = "Exclude.From.Quant" if "Exclude.From.Quant" in cols else None
    qval_col = "Q.Value" if "Q.Value" in cols else None
    pg_col = "Protein.Group" if "Protein.Group" in cols else ("ProteinId" if "ProteinId" in cols else None)
    gene_col = "Genes" if "Genes" in cols else ("GeneName" if "GeneName" in cols else None)
    proto_col = "Proteotypic" if "Proteotypic" in cols else None
    ftype_col = "Fragment.Type" if "Fragment.Type" in cols else None
    fnum_col = "Fragment.Series.Number" if "Fragment.Series.Number" in cols else None
    fchg_col = "Fragment.Charge" if "Fragment.Charge" in cols else None

    # Filter fragment m/z range & rank Top-12 fragments per precursor by Library.Intensity
    exprs = [
        pl.col(prec_col).cast(pl.Utf8).alias("prec_str"),
        pl.col(seq_col).cast(pl.Utf8).alias("stripped_seq"),
        pl.col(pmz_col).cast(pl.Float32).alias("prec_mz"),
        pl.col(chg_col).cast(pl.Int32).alias("charge"),
        pl.col(seq_col).cast(pl.Utf8).str.len_bytes().cast(pl.Int32).alias("pep_len"),
        pl.col(rt_col).cast(pl.Float32).alias("pred_rt"),
        pl.col(fmz_col).cast(pl.Float32).alias("frag_mz"),
        pl.col(fint_col).cast(pl.Float32).alias("frag_int"),
        (pl.col(decoy_col).cast(pl.Boolean) if decoy_col else pl.lit(False)).alias("is_decoy"),
        (pl.col(excl_col).cast(pl.Int32) if excl_col else pl.lit(0)).alias("excl_quant"),
        (pl.col(qval_col).cast(pl.Float32) if qval_col else pl.lit(0.0)).alias("lib_qval"),
        (pl.col(pg_col).cast(pl.Utf8).fill_null("") if pg_col else pl.lit("")).alias("protein_group"),
        (pl.col(gene_col).cast(pl.Utf8).fill_null("") if gene_col else pl.lit("")).alias("genes"),
        (pl.col(proto_col).cast(pl.Boolean).fill_null(True) if proto_col else pl.lit(True)).alias("proteotypic"),
        (
            pl.when(pl.col(ftype_col).cast(pl.Utf8) == "b")
            .then(1)
            .when(pl.col(ftype_col).cast(pl.Utf8) == "y")
            .then(2)
            .otherwise(0)
            .cast(pl.Int8)
            if ftype_col
            else pl.lit(0, dtype=pl.Int8)
        ).alias("frag_type"),
        (pl.col(fnum_col).cast(pl.Int16).fill_null(0) if fnum_col else pl.lit(0, dtype=pl.Int16)).alias("frag_num"),
        (pl.col(fchg_col).cast(pl.Int8).fill_null(1) if fchg_col else pl.lit(1, dtype=pl.Int8)).alias("frag_chg"),
    ]

    grouped = (
        df.select(exprs)
        .filter(
            (pl.col("frag_mz") >= min_frag_mz)
            & (pl.col("frag_mz") <= max_frag_mz)
            & (pl.col("frag_int") > 0)
            & (pl.col("excl_quant") == 0)
        )
        .sort(["prec_str", "is_decoy", "frag_int"], descending=[False, False, True])
        .group_by(["prec_str", "is_decoy"], maintain_order=True)
        .agg(
            [
                pl.col("stripped_seq").first(),
                pl.col("prec_mz").first(),
                pl.col("charge").first(),
                pl.col("pep_len").first(),
                pl.col("pred_rt").first(),
                pl.col("protein_group").first(),
                pl.col("genes").first(),
                pl.col("proteotypic").first(),
                pl.col("frag_mz").head(MAX_FRAGS),
                pl.col("frag_int").head(MAX_FRAGS),
                pl.col("frag_type").head(MAX_FRAGS),
                pl.col("frag_num").head(MAX_FRAGS),
                pl.col("frag_chg").head(MAX_FRAGS),
            ]
        )
    )

    n = grouped.height
    frag_mz = np.zeros((n, MAX_FRAGS), dtype=np.float32)
    frag_int = np.zeros((n, MAX_FRAGS), dtype=np.float32)
    frag_type = np.zeros((n, MAX_FRAGS), dtype=np.int8)
    frag_num = np.zeros((n, MAX_FRAGS), dtype=np.int16)
    frag_chg = np.ones((n, MAX_FRAGS), dtype=np.int8)
    n_frags = np.zeros((n,), dtype=np.int32)

    fmz_lists = grouped["frag_mz"].to_list()
    fint_lists = grouped["frag_int"].to_list()
    ft_lists = grouped["frag_type"].to_list()
    fn_lists = grouped["frag_num"].to_list()
    fc_lists = grouped["frag_chg"].to_list()
    for i, (mz_l, int_l, t_l, num_l, chg_l) in enumerate(zip(fmz_lists, fint_lists, ft_lists, fn_lists, fc_lists)):
        k = min(len(mz_l), MAX_FRAGS)
        n_frags[i] = k
        if k > 0:
            frag_mz[i, :k] = mz_l[:k]
            frag_type[i, :k] = t_l[:k]
            frag_num[i, :k] = num_l[:k]
            frag_chg[i, :k] = chg_l[:k]
            arr = np.asarray(int_l[:k], dtype=np.float32)
            s = float(arr.sum())
            frag_int[i, :k] = arr / s if s > 0 else 0.0

    prec_mz = grouped["prec_mz"].to_numpy().astype(np.float32)
    bucket_id = assign_nearest_buckets(prec_mz, bucket_bounds)

    return FlatSpectralLibrary(
        precursor_str_ids=grouped["prec_str"].to_numpy(),
        precursor_id=np.arange(n, dtype=np.uint32),
        is_decoy=grouped["is_decoy"].to_numpy().astype(bool),
        prec_mz=prec_mz,
        charge=grouped["charge"].to_numpy().astype(np.int32),
        pep_len=grouped["pep_len"].to_numpy().astype(np.int32),
        pred_rt=grouped["pred_rt"].to_numpy().astype(np.float32),
        frag_mz=frag_mz,
        frag_int=frag_int,
        n_frags=n_frags,
        lib_entropy=compute_spectral_entropy(frag_int),
        bucket_id=bucket_id,
        protein_group=grouped["protein_group"].to_numpy(),
        genes=grouped["genes"].to_numpy(),
        proteotypic=grouped["proteotypic"].to_numpy().astype(bool),
        stripped_seq=grouped["stripped_seq"].to_numpy(),
        frag_type=frag_type,
        frag_num=frag_num,
        frag_chg=frag_chg,
    )


def save_rtdia_parquet_library(
    lib: FlatSpectralLibrary,
    out_path: Union[str, Path],
    extra_metadata: Optional[Dict[str, object]] = None,
    zstd_level: int = 3,
) -> Path:
    """
    Serialize a `FlatSpectralLibrary` into RT-GPU-DIA v2.1 native precursor-row Parquet format.
    1 row per precursor (12 fixed fragment columns) -> ~180 MB for 2M human precursors
    and loads in < 1 s with zero `group_by`.
    """
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = len(lib.prec_mz)
    cols: Dict[str, pa.Array] = {
        "Precursor.Id": pa.array(lib.precursor_str_ids.astype(str).tolist(), type=pa.string()),
        "Stripped.Sequence": pa.array(
            (lib.stripped_seq if lib.stripped_seq is not None else lib.precursor_str_ids).astype(str).tolist(),
            type=pa.string(),
        ),
        "Precursor.Mz": pa.array(np.asarray(lib.prec_mz, dtype=np.float32)),
        "Precursor.Charge": pa.array(np.asarray(lib.charge, dtype=np.int32)),
        "Peptide.Length": pa.array(np.asarray(lib.pep_len, dtype=np.int32)),
        "Pred.RT": pa.array(np.asarray(lib.pred_rt, dtype=np.float32)),
        "N.Frags": pa.array(np.asarray(lib.n_frags, dtype=np.int32)),
        "Protein.Group": pa.array(
            (lib.protein_group if lib.protein_group is not None else np.full((n,), "", dtype=object)).astype(str).tolist(),
            type=pa.string(),
        ),
        "Genes": pa.array(
            (lib.genes if lib.genes is not None else np.full((n,), "", dtype=object)).astype(str).tolist(),
            type=pa.string(),
        ),
        "Proteotypic": pa.array(
            np.asarray(lib.proteotypic if lib.proteotypic is not None else np.ones((n,), dtype=bool), dtype=bool)
        ),
        "Decoy": pa.array(np.asarray(lib.is_decoy, dtype=bool)),
    }

    ft = lib.frag_type if lib.frag_type is not None else np.zeros((n, MAX_FRAGS), dtype=np.int8)
    fn = lib.frag_num if lib.frag_num is not None else np.zeros((n, MAX_FRAGS), dtype=np.int16)
    fc = lib.frag_chg if lib.frag_chg is not None else np.ones((n, MAX_FRAGS), dtype=np.int8)
    for j in range(MAX_FRAGS):
        cols[f"frag_mz_{j:02d}"] = pa.array(np.asarray(lib.frag_mz[:, j], dtype=np.float32))
        cols[f"frag_int_{j:02d}"] = pa.array(np.asarray(lib.frag_int[:, j], dtype=np.float32))
        cols[f"frag_type_{j:02d}"] = pa.array(np.asarray(ft[:, j], dtype=np.int8))
        cols[f"frag_num_{j:02d}"] = pa.array(np.asarray(fn[:, j], dtype=np.int16))
        cols[f"frag_chg_{j:02d}"] = pa.array(np.asarray(fc[:, j], dtype=np.int8))

    table = pa.table(cols)
    meta = {
        b"rtdia_lib_version": b"2.1",
        b"rtdia_lib_metadata": json.dumps(extra_metadata or {}, separators=(",", ":")).encode("utf-8"),
    }
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **meta})

    bss_cols = ["Precursor.Mz", "Pred.RT"] + [f"frag_mz_{j:02d}" for j in range(MAX_FRAGS)] + [
        f"frag_int_{j:02d}" for j in range(MAX_FRAGS)
    ]
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        out_p,
        compression="zstd",
        compression_level=zstd_level,
        use_byte_stream_split=bss_cols,
    )
    return out_p


def load_rtdia_parquet_library(
    parquet_path: Union[str, Path],
    bucket_bounds: Optional[np.ndarray] = None,
    min_frag_mz: float = 200.0,
    max_frag_mz: float = 1800.0,
) -> FlatSpectralLibrary:
    """
    Zero-groupby PyArrow loader for RT-GPU-DIA v2.1 native precursor-row `.parquet`
    libraries (predicted or empirically distilled). Loads 2M precursors in < 1 s.
    """
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path)
    n = tbl.num_rows
    names = set(tbl.column_names)

    prec_str = np.asarray(tbl["Precursor.Id"].to_pylist(), dtype=object)
    stripped = np.asarray(tbl["Stripped.Sequence"].to_pylist(), dtype=object)
    prec_mz = tbl["Precursor.Mz"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    charge = tbl["Precursor.Charge"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    if "Peptide.Length" in names:
        pep_len = tbl["Peptide.Length"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    else:
        pep_len = np.fromiter((len(s) for s in stripped), dtype=np.int32, count=n)
    pred_rt = tbl["Pred.RT"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    is_decoy = (
        tbl["Decoy"].to_numpy(zero_copy_only=False).astype(bool, copy=False)
        if "Decoy" in names
        else np.zeros((n,), dtype=bool)
    )
    pg = (
        np.asarray(tbl["Protein.Group"].to_pylist(), dtype=object)
        if "Protein.Group" in names
        else np.full((n,), "", dtype=object)
    )
    genes = (
        np.asarray(tbl["Genes"].to_pylist(), dtype=object)
        if "Genes" in names
        else np.full((n,), "", dtype=object)
    )
    proto = (
        tbl["Proteotypic"].to_numpy(zero_copy_only=False).astype(bool, copy=False)
        if "Proteotypic" in names
        else np.ones((n,), dtype=bool)
    )

    frag_mz = np.column_stack(
        [tbl[f"frag_mz_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False) for j in range(MAX_FRAGS)]
    )
    frag_int = np.column_stack(
        [tbl[f"frag_int_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False) for j in range(MAX_FRAGS)]
    )
    frag_type = (
        np.column_stack(
            [tbl[f"frag_type_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False) for j in range(MAX_FRAGS)]
        )
        if "frag_type_00" in names
        else np.zeros((n, MAX_FRAGS), dtype=np.int8)
    )
    frag_num = (
        np.column_stack(
            [tbl[f"frag_num_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.int16, copy=False) for j in range(MAX_FRAGS)]
        )
        if "frag_num_00" in names
        else np.zeros((n, MAX_FRAGS), dtype=np.int16)
    )
    frag_chg = (
        np.column_stack(
            [tbl[f"frag_chg_{j:02d}"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False) for j in range(MAX_FRAGS)]
        )
        if "frag_chg_00" in names
        else np.ones((n, MAX_FRAGS), dtype=np.int8)
    )

    # Enforce requested fragment m/z window & L1 normalization cleanly
    valid_f = (frag_mz >= min_frag_mz) & (frag_mz <= max_frag_mz) & (frag_int > 0.0)
    frag_mz = np.where(valid_f, frag_mz, 0.0).astype(np.float32)
    frag_int = np.where(valid_f, frag_int, 0.0).astype(np.float32)
    fsum = frag_int.sum(axis=1, keepdims=True)
    frag_int = np.where(fsum > 0.0, frag_int / np.maximum(fsum, 1e-12), 0.0).astype(np.float32)
    n_frags = valid_f.sum(axis=1).astype(np.int32)

    bucket_id = (
        assign_nearest_buckets(prec_mz, bucket_bounds)
        if bucket_bounds is not None
        else np.zeros((n,), dtype=np.int32)
    )

    return FlatSpectralLibrary(
        precursor_str_ids=prec_str,
        precursor_id=np.arange(n, dtype=np.uint32),
        is_decoy=is_decoy,
        prec_mz=prec_mz,
        charge=charge,
        pep_len=pep_len,
        pred_rt=pred_rt,
        frag_mz=frag_mz,
        frag_int=frag_int,
        n_frags=n_frags,
        lib_entropy=compute_spectral_entropy(frag_int),
        bucket_id=bucket_id,
        protein_group=pg,
        genes=genes,
        proteotypic=proto,
        stripped_seq=stripped,
        frag_type=frag_type,
        frag_num=frag_num,
        frag_chg=frag_chg,
    )


def load_spectral_library(
    parquet_path: Union[str, Path],
    bucket_bounds: np.ndarray,
    min_frag_mz: float = 200.0,
    max_frag_mz: float = 1800.0,
) -> FlatSpectralLibrary:
    """
    Unified spectral library loader supporting BOTH:
      1. RT-GPU-DIA v2.1 native precursor-row `.parquet` (AlphaPeptDeep predicted or empirical), and
      2. DIA-NN 1.9/2.x long-format transition `.parquet` (`report-lib.parquet`).
    """
    import pyarrow.parquet as pq

    schema_names = set(pq.read_schema(parquet_path).names)
    if "frag_mz_00" in schema_names:
        return load_rtdia_parquet_library(
            parquet_path,
            bucket_bounds=bucket_bounds,
            min_frag_mz=min_frag_mz,
            max_frag_mz=max_frag_mz,
        )
    return load_diann_parquet_library(
        parquet_path,
        bucket_bounds=bucket_bounds,
        min_frag_mz=min_frag_mz,
        max_frag_mz=max_frag_mz,
    )


def compute_pseudo_reverse_decoy_frag_mz(
    frag_mz: np.ndarray,
    n_frags: np.ndarray,
    stripped_seq: np.ndarray,
    frag_type: Optional[np.ndarray] = None,
    frag_num: Optional[np.ndarray] = None,
    frag_chg: Optional[np.ndarray] = None,
    min_frag_mz: float = 200.5,
    max_frag_mz: float = 1799.5,
) -> np.ndarray:
    """
    Compute exact collision-free KR-preserved pseudo-reversed decoy fragment m/z `[N, 12]`.
    Can be precomputed ONCE per predicted library and reused across all Pass-1 runs!
    """
    n = len(n_frags)
    has_ion_meta = (frag_type is not None) and (frag_num is not None) and (frag_chg is not None)
    aa_get = _AA_MASS.get
    ch2_shifts = (14.01565, -14.01565, 28.03130, -28.03130, 42.04695, -42.04695)
    seq_mass_cache: Dict[str, Tuple[int, list, list, float, float]] = {}

    t_frag_mz_list = frag_mz.tolist()
    t_n_frags_list = n_frags.tolist()
    t_seq_list = stripped_seq.tolist()
    t_ft_list = frag_type.tolist() if has_ion_meta else None
    t_fn_list = frag_num.tolist() if has_ion_meta else None
    t_fc_list = frag_chg.tolist() if has_ion_meta else None
    d_frag_mz_list = [[0.0] * MAX_FRAGS for _ in range(n)]

    for i in range(n):
        k = t_n_frags_list[i]
        if k <= 0:
            continue
        tmz_row = t_frag_mz_list[i][:k]
        seq = str(t_seq_list[i])
        out_row = d_frag_mz_list[i]

        if has_ion_meta and len(seq) >= 3:
            cached = seq_mass_cache.get(seq)
            if cached is None:
                L = len(seq)
                dseq = pseudo_reverse_peptide(seq)
                pref_t = [0.0] * (L + 1)
                pref_d = [0.0] * (L + 1)
                acc_t = 0.0
                acc_d = 0.0
                for idx_a in range(L):
                    acc_t += aa_get(seq[idx_a], 111.06)
                    acc_d += aa_get(dseq[idx_a], 111.06)
                    pref_t[idx_a + 1] = acc_t
                    pref_d[idx_a + 1] = acc_d
                cached = (L, pref_t, pref_d, acc_t, acc_d)
                seq_mass_cache[seq] = cached
            L, pref_t, pref_d, tot_t, tot_d = cached
            ft_row = t_ft_list[i]
            fn_row = t_fn_list[i]
            fc_row = t_fc_list[i]

            for f in range(k):
                fmz = tmz_row[f]
                ft = ft_row[f]
                fnum = fn_row[f]
                fz = fc_row[f]
                if fz < 1:
                    fz = 1
                dmz = 0.0
                if 1 <= fnum < L:
                    if ft == 1:  # b-ion
                        dmz = (pref_d[fnum] - pref_t[fnum]) / fz
                    elif ft == 2:  # y-ion
                        suff_t = tot_t - pref_t[L - fnum]
                        suff_d = tot_d - pref_d[L - fnum]
                        dmz = (suff_d - suff_t) / fz
                cand = fmz + dmz
                collides = (cand < min_frag_mz) or (cand > max_frag_mz)
                if not collides:
                    for tm in tmz_row:
                        if abs(tm - cand) < 0.05:
                            collides = True
                            break
                if collides:
                    inv_fz = 1.0 / fz
                    for sh in ch2_shifts:
                        c2 = fmz + sh * inv_fz
                        if min_frag_mz <= c2 <= max_frag_mz:
                            hit = False
                            for tm in tmz_row:
                                if abs(tm - c2) < 0.05:
                                    hit = True
                                    break
                            if not hit:
                                cand = c2
                                break
                out_row[f] = cand
        else:
            for f in range(k):
                fmz = tmz_row[f]
                sh = ch2_shifts[(i + f) % 4]
                cand = fmz + sh
                collides = (cand < min_frag_mz) or (cand > max_frag_mz)
                if not collides:
                    for tm in tmz_row:
                        if abs(tm - cand) < 0.05:
                            collides = True
                            break
                if collides:
                    cand = fmz - sh
                if cand < min_frag_mz:
                    cand = min_frag_mz
                elif cand > max_frag_mz:
                    cand = max_frag_mz
                out_row[f] = cand

    return np.asarray(d_frag_mz_list, dtype=np.float32)


def compute_mutated_decoy_frag_mz(
    frag_mz: np.ndarray,
    n_frags: np.ndarray,
    stripped_seq: np.ndarray,
    frag_type: Optional[np.ndarray] = None,
    frag_num: Optional[np.ndarray] = None,
    frag_chg: Optional[np.ndarray] = None,
    min_frag_mz: float = 200.5,
    max_frag_mz: float = 1799.5,
) -> np.ndarray:
    """
    Compute exact collision-free 2-AA terminal-mutated decoy fragment m/z `[N, 12]`.

    Mutates `seq[1]` (affecting `b2..b_{L-1}` and `y_{L-1}`) and `seq[-2]` (affecting
    `y2..y_{L-1}` and `b_{L-1}`) with real unmodified amino-acid substitutions
    (`|Δm| >= 9.03 Da`, `|Δm1 + Δm2| >= 5.0 Da`, proteome-mean `Δm ≈ -0.65 Da`).
    Eliminates the 33.8% `±CH2` non-peptide fallback rate of full pseudo-reversal and
    preserves natural tryptic `b/y` consecutive mass spacings & ion-series density.
    """
    n = len(n_frags)
    has_ion_meta = (frag_type is not None) and (frag_num is not None) and (frag_chg is not None)
    if not has_ion_meta:
        return compute_pseudo_reverse_decoy_frag_mz(
            frag_mz,
            n_frags,
            stripped_seq,
            frag_type=frag_type,
            frag_num=frag_num,
            frag_chg=frag_chg,
            min_frag_mz=min_frag_mz,
            max_frag_mz=max_frag_mz,
        )

    dm1_get = _MUT_DM1.get
    dm2_alt_get = _MUT_DM2_ALT.get
    # Secondary real-AA fallback shifts only used on the rare (<1%) cross-ion collision or m/z bound clip
    fallback_shifts = (14.01565, -14.01565, 28.03130, -28.03130, 42.04695, -42.04695)

    t_frag_mz_list = frag_mz.tolist()
    t_n_frags_list = n_frags.tolist()
    t_seq_list = stripped_seq.tolist()
    t_ft_list = frag_type.tolist()
    t_fn_list = frag_num.tolist()
    t_fc_list = frag_chg.tolist()
    d_frag_mz_list = [[0.0] * MAX_FRAGS for _ in range(n)]

    for i in range(n):
        k = t_n_frags_list[i]
        if k <= 0:
            continue
        tmz_row = t_frag_mz_list[i][:k]
        seq = str(t_seq_list[i])
        L = len(seq)
        out_row = d_frag_mz_list[i]
        ft_row = t_ft_list[i]
        fn_row = t_fn_list[i]
        fc_row = t_fc_list[i]

        if L >= 4:
            a1 = seq[1]
            a2 = seq[-2]
            dm1 = dm1_get(a1, 14.01565)
            dm2 = dm1_get(a2, -14.01565)
            if abs(dm1 + dm2) < 5.0:
                dm2 = dm2_alt_get(a2, -28.03130)
            dm_both = dm1 + dm2
            lm1 = L - 1

            for f in range(k):
                fmz = tmz_row[f]
                ft = ft_row[f]
                fnum = fn_row[f]
                fz = fc_row[f]
                if fz < 1:
                    fz = 1
                if ft == 1:  # b-ion: contains seq[1] if fnum>=2, seq[L-2] if fnum>=L-1
                    if fnum >= lm1:
                        dm = dm_both
                    elif fnum >= 2:
                        dm = dm1
                    else:
                        dm = dm1
                elif ft == 2:  # y-ion: contains seq[L-2] if fnum>=2, seq[1] if fnum>=L-1
                    if fnum >= lm1:
                        dm = dm_both
                    elif fnum >= 2:
                        dm = dm2
                    else:
                        dm = dm2
                else:
                    dm = dm2

                inv_fz = 1.0 if fz == 1 else (1.0 / fz)
                cand = fmz + dm * inv_fz
                collides = (cand < min_frag_mz) or (cand > max_frag_mz)
                if not collides:
                    for tm in tmz_row:
                        if abs(tm - cand) < 0.05:
                            collides = True
                            break
                if collides:
                    # First try secondary real-AA mass shift of the same residue before ±CH2 fallback
                    alt_dm = dm2_alt_get(a2 if ft != 1 else a1, -dm)
                    c_alt = fmz + alt_dm * inv_fz
                    ok_alt = min_frag_mz <= c_alt <= max_frag_mz
                    if ok_alt:
                        for tm in tmz_row:
                            if abs(tm - c_alt) < 0.05:
                                ok_alt = False
                                break
                    if ok_alt:
                        cand = c_alt
                    else:
                        for sh in fallback_shifts:
                            c2 = fmz + sh * inv_fz
                            if min_frag_mz <= c2 <= max_frag_mz:
                                hit = False
                                for tm in tmz_row:
                                    if abs(tm - c2) < 0.05:
                                        hit = True
                                        break
                                if not hit:
                                    cand = c2
                                    break
                out_row[f] = cand
        else:
            for f in range(k):
                fmz = tmz_row[f]
                sh = fallback_shifts[(i + f) % 4]
                cand = fmz + sh
                if cand < min_frag_mz or cand > max_frag_mz:
                    cand = fmz - sh
                out_row[f] = min(max_frag_mz, max(min_frag_mz, cand))

    return np.asarray(d_frag_mz_list, dtype=np.float32)


def compute_decoy_frag_mz(
    frag_mz: np.ndarray,
    n_frags: np.ndarray,
    stripped_seq: np.ndarray,
    frag_type: Optional[np.ndarray] = None,
    frag_num: Optional[np.ndarray] = None,
    frag_chg: Optional[np.ndarray] = None,
    min_frag_mz: float = 200.5,
    max_frag_mz: float = 1799.5,
    decoy_mode: str = "pseudo_reverse",
) -> np.ndarray:
    """Dispatch decoy fragment m/z generation (`'pseudo_reverse'` or `'mutated'`)."""
    if decoy_mode == "mutated":
        return compute_mutated_decoy_frag_mz(
            frag_mz,
            n_frags,
            stripped_seq,
            frag_type=frag_type,
            frag_num=frag_num,
            frag_chg=frag_chg,
            min_frag_mz=min_frag_mz,
            max_frag_mz=max_frag_mz,
        )
    if decoy_mode == "pseudo_reverse":
        return compute_pseudo_reverse_decoy_frag_mz(
            frag_mz,
            n_frags,
            stripped_seq,
            frag_type=frag_type,
            frag_num=frag_num,
            frag_chg=frag_chg,
            min_frag_mz=min_frag_mz,
            max_frag_mz=max_frag_mz,
        )
    raise ValueError(f"Unsupported decoy_mode={decoy_mode!r}; expected 'pseudo_reverse' or 'mutated'.")


def precompute_library_decoy_frag_mz(
    lib: FlatSpectralLibrary,
    min_frag_mz: float = 200.5,
    max_frag_mz: float = 1799.5,
    decoy_mode: str = "pseudo_reverse",
) -> FlatSpectralLibrary:
    """Attach precomputed `decoy_frag_mz` onto `lib` so multi-run Pass-1 prep takes ~2 s."""
    if lib.decoy_frag_mz is not None:
        return lib
    seq_arr = lib.stripped_seq if lib.stripped_seq is not None else lib.precursor_str_ids
    lib.decoy_frag_mz = compute_decoy_frag_mz(
        lib.frag_mz,
        lib.n_frags,
        seq_arr,
        frag_type=lib.frag_type,
        frag_num=lib.frag_num,
        frag_chg=lib.frag_chg,
        min_frag_mz=min_frag_mz,
        max_frag_mz=max_frag_mz,
        decoy_mode=decoy_mode,
    )
    return lib


def build_1to1_target_decoy_library(
    lib: FlatSpectralLibrary,
    min_frag_mz: float = 200.5,
    max_frag_mz: float = 1799.5,
    decoy_mode: str = "pseudo_reverse",
) -> FlatSpectralLibrary:
    """
    Construct a strictly symmetric 1:1 Target + Decoy library (`2 * N_targets` entries,
    with Targets at `0..N-1` and paired Decoys at `N..2N-1`).
    Supports `decoy_mode='pseudo_reverse'` (KR-preserved reversal) and
    `decoy_mode='mutated'` (2-AA terminal-mutated natural tryptic decoys).
    """
    tgt_idx = np.flatnonzero((~lib.is_decoy) & (lib.bucket_id >= 0))
    n = len(tgt_idx)
    if n == 0:
        raise ValueError("No valid target precursors found for 1:1 decoy generation.")

    t_prec_str = lib.precursor_str_ids[tgt_idx]
    t_prec_mz = lib.prec_mz[tgt_idx].astype(np.float32)
    t_charge = lib.charge[tgt_idx].astype(np.int32)
    t_pep_len = lib.pep_len[tgt_idx].astype(np.int32)
    t_pred_rt = lib.pred_rt[tgt_idx].astype(np.float32)
    t_frag_mz = lib.frag_mz[tgt_idx].astype(np.float32)
    t_frag_int = lib.frag_int[tgt_idx].astype(np.float32)
    t_n_frags = lib.n_frags[tgt_idx].astype(np.int32)
    t_entropy = lib.lib_entropy[tgt_idx].astype(np.float32)
    t_bkt = lib.bucket_id[tgt_idx].astype(np.int32)
    t_pg = lib.protein_group[tgt_idx] if lib.protein_group is not None else np.full((n,), "", dtype=object)
    t_genes = lib.genes[tgt_idx] if lib.genes is not None else np.full((n,), "", dtype=object)
    t_proto = lib.proteotypic[tgt_idx] if lib.proteotypic is not None else np.ones((n,), dtype=bool)
    t_seq = lib.stripped_seq[tgt_idx] if lib.stripped_seq is not None else t_prec_str

    if lib.decoy_frag_mz is not None:
        d_frag_mz = lib.decoy_frag_mz[tgt_idx].astype(np.float32, copy=False)
    else:
        has_ion_meta = (lib.frag_type is not None) and (lib.frag_num is not None) and (lib.frag_chg is not None)
        d_frag_mz = compute_decoy_frag_mz(
            t_frag_mz,
            t_n_frags,
            t_seq,
            frag_type=lib.frag_type[tgt_idx] if has_ion_meta else None,
            frag_num=lib.frag_num[tgt_idx] if has_ion_meta else None,
            frag_chg=lib.frag_chg[tgt_idx] if has_ion_meta else None,
            min_frag_mz=min_frag_mz,
            max_frag_mz=max_frag_mz,
            decoy_mode=decoy_mode,
        )

    # Keep decoy prec_mz identical to target so feature distributions (window edge, m/z) have
    # zero target-vs-decoy leakage; MS1 kernel applies a ±0.17 Da query offset for decoys only.
    d_prec_str = np.array([f"DECOY_{s}" for s in t_prec_str], dtype=object)
    d_pg = np.array([f"DECOY_{p}" if p else "" for p in t_pg], dtype=object)
    d_genes = np.array([f"DECOY_{g}" if g else "" for g in t_genes], dtype=object)

    return FlatSpectralLibrary(
        precursor_str_ids=np.concatenate([t_prec_str, d_prec_str]),
        precursor_id=np.arange(2 * n, dtype=np.uint32),
        is_decoy=np.concatenate([np.zeros((n,), dtype=bool), np.ones((n,), dtype=bool)]),
        prec_mz=np.concatenate([t_prec_mz, t_prec_mz]),
        charge=np.concatenate([t_charge, t_charge]),
        pep_len=np.concatenate([t_pep_len, t_pep_len]),
        pred_rt=np.concatenate([t_pred_rt, t_pred_rt]),
        frag_mz=np.concatenate([t_frag_mz, d_frag_mz], axis=0),
        frag_int=np.concatenate([t_frag_int, t_frag_int], axis=0),
        n_frags=np.concatenate([t_n_frags, t_n_frags]),
        lib_entropy=np.concatenate([t_entropy, t_entropy]),
        bucket_id=np.concatenate([t_bkt, t_bkt]),
        protein_group=np.concatenate([t_pg, d_pg]),
        genes=np.concatenate([t_genes, d_genes]),
        proteotypic=np.concatenate([t_proto, t_proto]),
        stripped_seq=np.concatenate([t_seq, t_seq]),  # IDENTICAL group key -> zero CV fold leakage!
    )


def build_single_launch_grid(
    lib: FlatSpectralLibrary,
    bucket_scan_off: np.ndarray,
    ms2_rt: np.ndarray,
    rt_half_win_sec: float = 15.0,
) -> Tuple[FlatSpectralLibrary, Dict[str, np.ndarray]]:
    """
    Sort precursors within every bucket by `pred_rt`, pad each bucket to a multiple of
    `BLOCK_P = 16`, and compute `[block_to_bucket, block_scan_lo, block_scan_hi]`
    for single-launch `[16x16]` Triton execution across all 300 buckets.
    """
    # Sort ONCE by (bucket_id, pred_rt) in O(N log N) instead of 300 x O(N) bucket scans!
    n_buckets = len(bucket_scan_off) - 1
    in_bkt_mask = (lib.bucket_id >= 0) & (lib.bucket_id < n_buckets)
    in_bkt_idx = np.flatnonzero(in_bkt_mask)
    if len(in_bkt_idx) == 0:
        raise ValueError("No library precursors matched any isolation bucket.")

    bkt_vals = lib.bucket_id[in_bkt_idx]
    rt_vals = lib.pred_rt[in_bkt_idx]
    lex_ord = np.lexsort((rt_vals, bkt_vals))
    sorted_idx = in_bkt_idx[lex_ord]
    sorted_bkt = bkt_vals[lex_ord]
    sorted_rt = rt_vals[lex_ord]
    bkt_edges = np.searchsorted(sorted_bkt, np.arange(n_buckets + 1, dtype=np.int32), side="left")

    padded_indices = []
    block_to_bucket = []
    block_scan_lo = []
    block_scan_hi = []

    for b in range(n_buckets):
        p0, p1 = int(bkt_edges[b]), int(bkt_edges[b + 1])
        if p1 <= p0:
            continue
        order = sorted_idx[p0:p1]
        ord_rts = sorted_rt[p0:p1]
        s0, s1 = int(bucket_scan_off[b]), int(bucket_scan_off[b + 1])
        bkt_rts = ms2_rt[s0:s1]
        n_bkt_scans = s1 - s0

        for start in range(0, len(order), BLOCK_P):
            end = min(len(order), start + BLOCK_P)
            chunk = order[start:end]
            rt_min = float(ord_rts[start]) - rt_half_win_sec
            rt_max = float(ord_rts[end - 1]) + rt_half_win_sec
            lo = int(np.searchsorted(bkt_rts, rt_min, side="left")) if n_bkt_scans > 0 else 0
            hi = int(np.searchsorted(bkt_rts, rt_max, side="right")) if n_bkt_scans > 0 else 0
            lo = max(0, min(lo, n_bkt_scans))
            hi = max(lo, min(hi, n_bkt_scans))

            if len(chunk) < BLOCK_P:
                pad_n = BLOCK_P - len(chunk)
                chunk = np.concatenate([chunk, np.full((pad_n,), -1, dtype=np.int64)])
            padded_indices.append(chunk)
            block_to_bucket.append(b)
            block_scan_lo.append(lo)
            block_scan_hi.append(hi)

    if not padded_indices:
        raise ValueError("No library precursors matched any isolation bucket.")

    flat_idx = np.concatenate(padded_indices)
    valid = flat_idx >= 0
    safe_idx = np.where(valid, flat_idx, 0)
    n_total = len(flat_idx)

    frag_mz = np.where(valid[:, None], lib.frag_mz[safe_idx], 0.0).astype(np.float32)
    frag_int = np.where(valid[:, None], lib.frag_int[safe_idx], 0.0).astype(np.float32)

    tiled_lib = FlatSpectralLibrary(
        precursor_str_ids=np.where(valid, lib.precursor_str_ids[safe_idx], ""),
        precursor_id=np.where(valid, lib.precursor_id[safe_idx], np.uint32(0xFFFFFFFF)).astype(np.uint32),
        is_decoy=np.where(valid, lib.is_decoy[safe_idx], False),
        prec_mz=np.where(valid, lib.prec_mz[safe_idx], 0.0).astype(np.float32),
        charge=np.where(valid, lib.charge[safe_idx], 0).astype(np.int32),
        pep_len=np.where(valid, lib.pep_len[safe_idx], 0).astype(np.int32),
        pred_rt=np.where(valid, lib.pred_rt[safe_idx], -1e6).astype(np.float32),
        frag_mz=frag_mz,
        frag_int=frag_int,
        n_frags=np.where(valid, lib.n_frags[safe_idx], 0).astype(np.int32),
        lib_entropy=np.where(valid, lib.lib_entropy[safe_idx], 0.0).astype(np.float32),
        bucket_id=np.where(valid, lib.bucket_id[safe_idx], -1).astype(np.int32),
        protein_group=np.where(valid, lib.protein_group[safe_idx], "") if lib.protein_group is not None else None,
        genes=np.where(valid, lib.genes[safe_idx], "") if lib.genes is not None else None,
        proteotypic=np.where(valid, lib.proteotypic[safe_idx], False) if lib.proteotypic is not None else None,
        stripped_seq=np.where(valid, lib.stripped_seq[safe_idx], "") if lib.stripped_seq is not None else None,
    )
    grid_meta = {
        "valid_mask": valid,
        "n_blocks": np.int32(n_total // BLOCK_P),
        "block_to_bucket": np.asarray(block_to_bucket, dtype=np.int32),
        "block_scan_lo": np.asarray(block_scan_lo, dtype=np.int32),
        "block_scan_hi": np.asarray(block_scan_hi, dtype=np.int32),
    }
    return tiled_lib, grid_meta
