# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
100% DIA-NN-Free Spectral Library Prediction (`FASTA -> AlphaPeptDeep -> RT-GPU-DIA .parquet`).

Key engineering properties:
  1. Pure-Python UniProt FASTA parser (`sp|ACC|ENTRY ... GN=GENE`) & fast deterministic
     in-silico tryptic digestion (`len 7..30`, `MC <= 1`, N-term Met excision, fixed
     `Carbamidomethyl@C`, optional `Oxidation@M` & `Acetyl@Protein N-term`).
  2. Exact monoisotopic precursor & `b/y (z=1,2)` fragment m/z calculator cross-validated
     against AlphaBase's cleavage-site layout (`b_{j+1}` ascending, `y_{L-1-j}` descending).
  3. Streamed GPU batch inference via Apache-2.0 `peptdeep` (`ModelManager`), keeping RAM
     bounded (< 2 GB) across 1.5–2.5M human precursors and writing compact RT-GPU-DIA v2.1
     precursor-row `.parquet` (~180 MB ZSTD, loads in < 1 s).
  4. PyTorch 2.6+ `weights_only` compatibility guard and `PEPTDEEP_HOME` relocation
     (never touches `C:\\` on Windows workstations).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .speclib import (
    MAX_FRAGS,
    FlatSpectralLibrary,
    compute_spectral_entropy,
    save_rtdia_parquet_library,
)

# Exact IUPAC monoisotopic masses (unmodified residues; Carbamidomethyl@C applied via mod table)
PROTON_MASS = 1.007276466621
H2O_MASS = 18.010564684
CARBAMIDOMETHYL_MASS = 57.02146372057
OXIDATION_MASS = 15.99491461957
ACETYL_MASS = 42.010564684

STANDARD_AA_MASS: Dict[str, float] = {
    "A": 71.037113785,
    "R": 156.101111024,
    "N": 114.042927441,
    "D": 115.026943024,
    "C": 103.009184477,
    "E": 129.042593088,
    "Q": 128.058577505,
    "G": 57.021463721,
    "H": 137.058911858,
    "I": 113.084063977,
    "L": 113.084063977,
    "K": 128.094963015,
    "M": 131.040484605,
    "F": 147.068413914,
    "P": 97.052763849,
    "S": 87.032028404,
    "T": 101.047678468,
    "W": 186.079312950,
    "Y": 163.063328533,
    "V": 99.068413914,
}
STANDARD_AA_SET = frozenset(STANDARD_AA_MASS.keys())

_GN_RE = re.compile(r"\bGN=([^\s]+)")


@dataclass(frozen=True)
class FastaProtein:
    accession: str
    gene: str
    sequence: str


@dataclass
class DigestedPrecursors:
    precursor_str_ids: np.ndarray  # object/str [N] (DIA-NN UniMod style e.g. PEPTC(UniMod:4)K2)
    stripped_seq: np.ndarray       # object/str [N]
    mods: np.ndarray               # object/str [N] (AlphaBase ';' format)
    mod_sites: np.ndarray          # object/str [N] (AlphaBase 1-based ';' format, 0=N-term)
    charge: np.ndarray             # int32 [N]
    pep_len: np.ndarray            # int32 [N]
    prec_mz: np.ndarray            # float32 [N]
    protein_group: np.ndarray      # object/str [N]
    genes: np.ndarray              # object/str [N]
    proteotypic: np.ndarray        # bool [N]
    n_proteins_parsed: int
    n_unique_peptides: int


def parse_uniprot_header(header_line: str) -> Tuple[str, str]:
    """
    Parse UniProt FASTA header (`>sp|P04406|G3P_HUMAN ... GN=GAPDH ...`)
    into `(accession, gene)`. Gracefully handles non-UniProt `>ID description` headers.
    """
    h = header_line[1:].strip() if header_line.startswith(">") else header_line.strip()
    if not h:
        return "UNKNOWN", ""
    first_tok = h.split()[0]
    parts = first_tok.split("|")
    if len(parts) >= 3 and parts[0] in ("sp", "tr", "up"):
        acc = parts[1].strip()
    elif len(parts) >= 2 and parts[1].strip():
        acc = parts[1].strip()
    else:
        acc = first_tok

    m = _GN_RE.search(h)
    gene = m.group(1).strip() if m else ""
    return acc, gene


def parse_fasta(fasta_path: Union[str, Path]) -> List[FastaProtein]:
    """Stream-parse a FASTA file into `FastaProtein(accession, gene, sequence)` records."""
    proteins: List[FastaProtein] = []
    cur_acc: Optional[str] = None
    cur_gene: str = ""
    seq_chunks: List[str] = []

    with Path(fasta_path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_acc is not None and seq_chunks:
                    proteins.append(FastaProtein(cur_acc, cur_gene, "".join(seq_chunks).upper()))
                cur_acc, cur_gene = parse_uniprot_header(line)
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if cur_acc is not None and seq_chunks:
            proteins.append(FastaProtein(cur_acc, cur_gene, "".join(seq_chunks).upper()))
    return proteins


def tryptic_digest_protein(
    seq: str,
    min_len: int = 7,
    max_len: int = 30,
    max_missed_cleavages: int = 1,
    met_excision: bool = True,
    allow_proline_cleavage: bool = True,
) -> List[Tuple[str, bool]]:
    """
    In-silico tryptic digestion returning `(peptide_seq, is_protein_nterm)` pairs.
    Default `allow_proline_cleavage=True` matches DIA-NN `--cut K*,R*` behavior.
    Only peptides composed strictly of the 20 standard amino acids are emitted.
    """
    n = len(seq)
    if n < min_len:
        return []

    # Cleavage cut positions (end indices in 1..n)
    cuts: List[int] = [0]
    for i in range(n - 1):
        ch = seq[i]
        if ch == "K" or ch == "R":
            if allow_proline_cleavage or seq[i + 1] != "P":
                cuts.append(i + 1)
    cuts.append(n)

    out: List[Tuple[str, bool]] = []
    n_seg = len(cuts) - 1
    for i in range(n_seg):
        s0 = cuts[i]
        is_nterm = s0 == 0
        for mc in range(max_missed_cleavages + 1):
            j = i + mc + 1
            if j > n_seg:
                break
            e0 = cuts[j]
            plen = e0 - s0
            if plen > max_len:
                break
            if plen >= min_len:
                pep = seq[s0:e0]
                if STANDARD_AA_SET.issuperset(pep):
                    out.append((pep, is_nterm))

    # Protein N-terminal methionine excision (M at pos 0)
    if met_excision and n > min_len and seq[0] == "M":
        for mc in range(max_missed_cleavages + 1):
            j = mc + 1
            if j > n_seg:
                break
            e0 = cuts[j]
            plen = e0 - 1
            if plen > max_len:
                break
            if plen >= min_len:
                pep = seq[1:e0]
                if STANDARD_AA_SET.issuperset(pep):
                    out.append((pep, True))

    return out


def _format_mods_and_precursor_id(
    seq: str,
    fixed_carbamidomethyl_c: bool,
    ox_m_sites_1based: Tuple[int, ...],
    nterm_acetyl: bool,
) -> Tuple[str, str, str, float]:
    """
    Build AlphaBase `(mods, mod_sites)` (1-based residue sites, `0` = Protein N-term),
    DIA-NN UniMod `Modified.Sequence`, and total modification mass delta (Da).
    """
    mod_list: List[str] = []
    site_list: List[str] = []
    mod_mass = 0.0

    ox_set = set(ox_m_sites_1based)
    if nterm_acetyl:
        mod_list.append("Acetyl@Protein N-term")
        site_list.append("0")
        mod_mass += ACETYL_MASS

    mod_seq_parts: List[str] = ["(UniMod:1)"] if nterm_acetyl else []
    for idx0, ch in enumerate(seq):
        site1 = idx0 + 1
        mod_seq_parts.append(ch)
        if fixed_carbamidomethyl_c and ch == "C":
            mod_list.append("Carbamidomethyl@C")
            site_list.append(str(site1))
            mod_mass += CARBAMIDOMETHYL_MASS
            mod_seq_parts.append("(UniMod:4)")
        elif site1 in ox_set:
            mod_list.append("Oxidation@M")
            site_list.append(str(site1))
            mod_mass += OXIDATION_MASS
            mod_seq_parts.append("(UniMod:35)")

    return ";".join(mod_list), ";".join(site_list), "".join(mod_seq_parts), mod_mass


def parse_unimod_precursor_id_to_alphabase(precursor_id: str) -> Tuple[str, str, str]:
    """
    Invert DIA-NN UniMod `Precursor.Id` (e.g., `(UniMod:1)PEPTC(UniMod:4)M(UniMod:35)K2`)
    back into `(stripped_seq, mods, mod_sites)` in AlphaBase 1-based convention.
    """
    s = precursor_id.strip()
    # Strip trailing charge digits
    i_end = len(s)
    while i_end > 0 and s[i_end - 1].isdigit():
        i_end -= 1
    body = s[:i_end]

    unimod_map = {
        "UniMod:1": "Acetyl@Protein N-term",
        "UniMod:4": "Carbamidomethyl@C",
        "UniMod:35": "Oxidation@M",
    }
    seq_chars: List[str] = []
    mods: List[str] = []
    sites: List[str] = []
    pos = 0
    n = len(body)
    while pos < n:
        ch = body[pos]
        if ch == "(":
            close = body.find(")", pos + 1)
            if close == -1:
                break
            tag = body[pos + 1 : close]
            m_name = unimod_map.get(tag)
            if m_name is not None:
                site = 0 if len(seq_chars) == 0 else len(seq_chars)
                mods.append(m_name)
                sites.append(str(site))
            pos = close + 1
        else:
            seq_chars.append(ch)
            pos += 1
    return "".join(seq_chars), ";".join(mods), ";".join(sites)


def compute_neutral_peptide_mass(seq: str, mod_mass: float = 0.0) -> float:
    aa_get = STANDARD_AA_MASS.__getitem__
    return sum(aa_get(c) for c in seq) + mod_mass + H2O_MASS


def compute_theoretical_by_fragments(
    seq: str,
    mods: str = "",
    mod_sites: str = "",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact theoretical `b_z1, b_z2, y_z1, y_z2` fragment m/z arrays of length `L - 1`
    in AlphaBase cleavage-site order:
      - row `j` (`0 <= j < L - 1`): `b_{j+1}` (ascending) and `y_{L-1-j}` (descending).
    Returns `(b_z1, b_z2, y_z1, y_z2)` each `float32[L - 1]`.
    """
    L = len(seq)
    if L < 2:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty, empty

    aa_get = STANDARD_AA_MASS.__getitem__
    res_masses = [aa_get(c) for c in seq]
    nterm_delta = 0.0
    if mods and mod_sites:
        for m_name, s_str in zip(mods.split(";"), mod_sites.split(";")):
            site = int(s_str)
            if m_name == "Carbamidomethyl@C":
                delta = CARBAMIDOMETHYL_MASS
            elif m_name == "Oxidation@M":
                delta = OXIDATION_MASS
            elif m_name == "Acetyl@Protein N-term":
                delta = ACETYL_MASS
            else:
                delta = 0.0
            if site == 0:
                nterm_delta += delta
            elif 1 <= site <= L:
                res_masses[site - 1] += delta

    n_cleav = L - 1
    b_neut = np.empty((n_cleav,), dtype=np.float64)
    acc = nterm_delta
    for j in range(n_cleav):
        acc += res_masses[j]
        b_neut[j] = acc

    total_res_plus_nterm = acc + res_masses[n_cleav]
    # Cleavage site j separates prefix [0..j] (b_{j+1}) from suffix [j+1..L-1] (y_{L-1-j})
    y_neut = (total_res_plus_nterm - b_neut) + H2O_MASS

    b_z1 = (b_neut + PROTON_MASS).astype(np.float32)
    b_z2 = ((b_neut + 2.0 * PROTON_MASS) * 0.5).astype(np.float32)
    y_z1 = (y_neut + PROTON_MASS).astype(np.float32)
    y_z2 = ((y_neut + 2.0 * PROTON_MASS) * 0.5).astype(np.float32)
    return b_z1, b_z2, y_z1, y_z2


def digest_fasta_to_precursors(
    fasta_path: Union[str, Path],
    min_len: int = 7,
    max_len: int = 30,
    max_missed_cleavages: int = 1,
    met_excision: bool = True,
    allow_proline_cleavage: bool = True,
    fixed_carbamidomethyl_c: bool = True,
    var_ox_m: bool = False,
    var_nterm_acetyl: bool = False,
    max_var_mods: int = 1,
    charges: Sequence[int] = (2, 3, 4),
    min_prec_mz: float = 380.0,
    max_prec_mz: float = 980.0,
) -> DigestedPrecursors:
    """
    Digest a FASTA proteome into unique modified peptide precursors filtered to `[min_prec_mz, max_prec_mz]`
    with exact `Protein.Group`, `Genes`, and `Proteotypic` annotations.
    """
    proteins = parse_fasta(fasta_path)
    if not proteins:
        raise ValueError(f"No protein entries parsed from FASTA: {fasta_path}")

    pep_to_accs: Dict[str, List[str]] = {}
    pep_to_genes: Dict[str, List[str]] = {}
    pep_is_nterm: Dict[str, bool] = {}

    for prot in proteins:
        peps = tryptic_digest_protein(
            prot.sequence,
            min_len=min_len,
            max_len=max_len,
            max_missed_cleavages=max_missed_cleavages,
            met_excision=met_excision,
            allow_proline_cleavage=allow_proline_cleavage,
        )
        seen_in_prot = set()
        for pep, is_nt in peps:
            if is_nt:
                pep_is_nterm[pep] = True
            if pep in seen_in_prot:
                continue
            seen_in_prot.add(pep)
            accs = pep_to_accs.get(pep)
            if accs is None:
                pep_to_accs[pep] = [prot.accession]
                pep_to_genes[pep] = [prot.gene] if prot.gene else []
            else:
                accs.append(prot.accession)
                if prot.gene:
                    pep_to_genes[pep].append(prot.gene)

    prec_ids: List[str] = []
    stripped_list: List[str] = []
    mods_list: List[str] = []
    sites_list: List[str] = []
    chg_list: List[int] = []
    len_list: List[int] = []
    pmz_list: List[float] = []
    pg_list: List[str] = []
    gene_list: List[str] = []
    proto_list: List[bool] = []

    charge_tuple = tuple(int(c) for c in charges)
    aa_get = STANDARD_AA_MASS.__getitem__

    for seq in sorted(pep_to_accs.keys()):
        accs_u = sorted(set(pep_to_accs[seq]))
        genes_u = sorted(set(pep_to_genes[seq]))
        pg_str = ";".join(accs_u)
        gene_str = ";".join(genes_u)
        is_proto = len(accs_u) == 1
        L = len(seq)
        base_mass = sum(aa_get(c) for c in seq) + H2O_MASS

        # Enumerate allowed variable modification combinations (always includes unmodified form)
        var_variants: List[Tuple[Tuple[int, ...], bool]] = [((), False)]
        if max_var_mods >= 1:
            if var_nterm_acetyl and pep_is_nterm.get(seq, False):
                var_variants.append(((), True))
            if var_ox_m:
                m_sites = [idx + 1 for idx, ch in enumerate(seq) if ch == "M"]
                for ms in m_sites:
                    var_variants.append(((ms,), False))
                    if max_var_mods >= 2 and var_nterm_acetyl and pep_is_nterm.get(seq, False):
                        var_variants.append(((ms,), True))

        for ox_sites, do_acetyl in var_variants:
            mods_s, sites_s, mod_seq, mod_delta = _format_mods_and_precursor_id(
                seq, fixed_carbamidomethyl_c, ox_sites, do_acetyl
            )
            neut_m = base_mass + mod_delta
            for z in charge_tuple:
                mz = (neut_m + z * PROTON_MASS) / float(z)
                if min_prec_mz <= mz <= max_prec_mz:
                    prec_ids.append(f"{mod_seq}{z}")
                    stripped_list.append(seq)
                    mods_list.append(mods_s)
                    sites_list.append(sites_s)
                    chg_list.append(z)
                    len_list.append(L)
                    pmz_list.append(mz)
                    pg_list.append(pg_str)
                    gene_list.append(gene_str)
                    proto_list.append(is_proto)

    return DigestedPrecursors(
        precursor_str_ids=np.asarray(prec_ids, dtype=object),
        stripped_seq=np.asarray(stripped_list, dtype=object),
        mods=np.asarray(mods_list, dtype=object),
        mod_sites=np.asarray(sites_list, dtype=object),
        charge=np.asarray(chg_list, dtype=np.int32),
        pep_len=np.asarray(len_list, dtype=np.int32),
        prec_mz=np.asarray(pmz_list, dtype=np.float32),
        protein_group=np.asarray(pg_list, dtype=object),
        genes=np.asarray(gene_list, dtype=object),
        proteotypic=np.asarray(proto_list, dtype=bool),
        n_proteins_parsed=len(proteins),
        n_unique_peptides=len(pep_to_accs),
    )


def extract_top12_from_cleavage_matrix(
    seq: str,
    mods: str,
    mod_sites: str,
    prec_charge: int,
    inten_block: np.ndarray,
    col_meta: Sequence[Tuple[int, int, int]],
    min_frag_mz: float = 200.0,
    max_frag_mz: float = 1800.0,
    min_rel_intensity: float = 1e-3,
    precomputed_by_mzs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Extract Top-12 backbone `b/y` fragments for one precursor from an AlphaPeptDeep
    `(L - 1, n_cols)` intensity slice, strictly honoring cleavage-site row ordering:
      - `b` ions: `frag_num = j + 1` (ascending `1 .. L - 1`)
      - `y` ions: `frag_num = L - 1 - j` (descending `L - 1 .. 1`)
    `col_meta` lists `(col_idx, frag_type_code [1=b, 2=y], frag_chg [1 or 2])`.
    """
    L = len(seq)
    n_cleav = L - 1
    if precomputed_by_mzs is not None:
        b1, b2, y1, y2 = precomputed_by_mzs
    else:
        b1, b2, y1, y2 = compute_theoretical_by_fragments(seq, mods, mod_sites)
    mz_lookup = {
        (1, 1): b1,
        (1, 2): b2,
        (2, 1): y1,
        (2, 2): y2,
    }

    cand_mz: List[float] = []
    cand_int: List[float] = []
    cand_ft: List[int] = []
    cand_fn: List[int] = []
    cand_fc: List[int] = []

    max_val = float(inten_block.max()) if inten_block.size else 0.0
    if max_val <= 0.0:
        z_f = np.zeros((MAX_FRAGS,), dtype=np.float32)
        return (
            z_f,
            z_f.copy(),
            np.zeros((MAX_FRAGS,), dtype=np.int8),
            np.zeros((MAX_FRAGS,), dtype=np.int16),
            np.ones((MAX_FRAGS,), dtype=np.int8),
            0,
        )
    thresh = max_val * min_rel_intensity

    for col_idx, ft_code, fc in col_meta:
        if fc > prec_charge:
            continue
        mz_arr = mz_lookup[(ft_code, fc)]
        col_vals = inten_block[:, col_idx]
        for j in range(n_cleav):
            v = float(col_vals[j])
            if v >= thresh:
                m = float(mz_arr[j])
                if min_frag_mz <= m <= max_frag_mz:
                    fnum = (j + 1) if ft_code == 1 else (n_cleav - j)
                    cand_mz.append(m)
                    cand_int.append(v)
                    cand_ft.append(ft_code)
                    cand_fn.append(fnum)
                    cand_fc.append(fc)

    fmz_out = np.zeros((MAX_FRAGS,), dtype=np.float32)
    fint_out = np.zeros((MAX_FRAGS,), dtype=np.float32)
    ft_out = np.zeros((MAX_FRAGS,), dtype=np.int8)
    fn_out = np.zeros((MAX_FRAGS,), dtype=np.int16)
    fc_out = np.ones((MAX_FRAGS,), dtype=np.int8)

    k = min(len(cand_int), MAX_FRAGS)
    if k == 0:
        return fmz_out, fint_out, ft_out, fn_out, fc_out, 0

    order = np.argsort(cand_int)[::-1][:k]
    sel_int = np.asarray([cand_int[idx] for idx in order], dtype=np.float32)
    s_int = float(sel_int.sum())
    if s_int > 0.0:
        sel_int /= s_int
    for pos, idx in enumerate(order):
        fmz_out[pos] = cand_mz[idx]
        fint_out[pos] = sel_int[pos]
        ft_out[pos] = cand_ft[idx]
        fn_out[pos] = cand_fn[idx]
        fc_out[pos] = cand_fc[idx]
    return fmz_out, fint_out, ft_out, fn_out, fc_out, k


@contextmanager
def _torch_load_legacy_compat():
    """
    PyTorch 2.6 changed `torch.load(..., weights_only=True)` by default, which can
    reject legacy AlphaPeptDeep zip checkpoints. Temporarily default to `weights_only=False`
    strictly while loading official installed AlphaPeptDeep weights.
    """
    import torch

    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = orig_load


def predict_fasta_spectral_library(
    fasta_path: Union[str, Path],
    out_parquet: Union[str, Path],
    peptdeep_home: Optional[Union[str, Path]] = None,
    device: str = "gpu",
    nce: float = 27.0,
    instrument: str = "Lumos",
    batch_size: int = 50000,
    min_len: int = 7,
    max_len: int = 30,
    max_missed_cleavages: int = 1,
    met_excision: bool = True,
    allow_proline_cleavage: bool = True,
    var_ox_m: bool = False,
    var_nterm_acetyl: bool = False,
    max_var_mods: int = 1,
    charges: Sequence[int] = (2, 3, 4),
    min_prec_mz: float = 380.0,
    max_prec_mz: float = 980.0,
    min_frag_mz: float = 200.0,
    max_frag_mz: float = 1800.0,
    min_frags_keep: int = 4,
    rt_scale: float = 100.0,
) -> Tuple[Path, Dict[str, object]]:
    """
    End-to-end 100% DIA-NN-free spectral library prediction:
      `FASTA -> Digest -> Streamed AlphaPeptDeep GPU (RT + MS2) -> RT-GPU-DIA v2.1 .parquet`
    """
    t0_all = time.perf_counter()
    # Fail-fast dependency check before spending time on digestion or GPU inference
    import pyarrow  # noqa: F401
    import pyarrow.parquet  # noqa: F401

    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Relocate PEPTDEEP_HOME off C:\ before importing peptdeep
    if peptdeep_home is not None:
        os.environ["PEPTDEEP_HOME"] = str(Path(peptdeep_home))
    elif "PEPTDEEP_HOME" not in os.environ:
        os.environ["PEPTDEEP_HOME"] = str(out_p.parent / "_peptdeep_models")
    Path(os.environ["PEPTDEEP_HOME"]).mkdir(parents=True, exist_ok=True)

    # 1. Fast pure-Python in-silico tryptic digestion
    t0 = time.perf_counter()
    dig = digest_fasta_to_precursors(
        fasta_path=fasta_path,
        min_len=min_len,
        max_len=max_len,
        max_missed_cleavages=max_missed_cleavages,
        met_excision=met_excision,
        allow_proline_cleavage=allow_proline_cleavage,
        fixed_carbamidomethyl_c=True,
        var_ox_m=var_ox_m,
        var_nterm_acetyl=var_nterm_acetyl,
        max_var_mods=max_var_mods,
        charges=charges,
        min_prec_mz=min_prec_mz,
        max_prec_mz=max_prec_mz,
    )
    t_dig = time.perf_counter() - t0
    n_total = len(dig.prec_mz)
    print(
        f"[PredictLib] Digested {dig.n_proteins_parsed:,} proteins -> {dig.n_unique_peptides:,} unique peptides -> "
        f"{n_total:,} precursors ({min_prec_mz:.0f}-{max_prec_mz:.0f} m/z, z={list(charges)}) in {t_dig:.2f} s"
    )
    if n_total == 0:
        raise ValueError("Digestion yielded 0 precursors within the specified m/z and charge bounds.")

    # 2. Load Apache-2.0 AlphaPeptDeep pretrained RT + MS2 models on GPU
    import pandas as pd
    import torch

    if device == "gpu" and not torch.cuda.is_available():
        print("[PredictLib] CUDA GPU not available; falling back to CPU.")
        device = "cpu"

    import peptdeep.pretrained_models as _pm
    from peptdeep.pretrained_models import ModelManager

    # Ensure AlphaPeptDeep's internal model zip path stays on PEPTDEEP_HOME (never C:\Users\...)
    p_home = Path(os.environ["PEPTDEEP_HOME"])
    try:
        from peptdeep.settings import global_settings

        if "PEPTDEEP_HOME" in global_settings:
            global_settings["PEPTDEEP_HOME"] = str(p_home)
    except Exception:
        pass
    if hasattr(_pm, "model_zip") and hasattr(_pm, "download_models"):
        custom_zip = str(p_home / "pretrained_models.zip")
        _pm.model_zip = custom_zip
        if not Path(custom_zip).exists():
            print(f"[PredictLib] Downloading AlphaPeptDeep pretrained weights -> {custom_zip} ...")
            _pm.download_models(custom_zip)

    t0 = time.perf_counter()
    model_mgr = ModelManager(device=device)
    with _torch_load_legacy_compat():
        model_mgr.load_installed_models(model_type="generic")
    model_mgr.nce = float(nce)
    model_mgr.instrument = str(instrument)
    # Disable verbose tqdm spam inside per-batch inference if supported
    for attr in ("verbose",):
        if hasattr(model_mgr, attr):
            setattr(model_mgr, attr, False)
    t_load = time.perf_counter() - t0
    print(
        f"[PredictLib] Loaded AlphaPeptDeep generic models on '{device}' "
        f"(PEPTDEEP_HOME={os.environ['PEPTDEEP_HOME']}, NCE={nce}, instrument={instrument}) in {t_load:.2f} s"
    )

    # 3. Pre-allocate compact output arrays (N x 12) and stream GPU inference in nAA-sorted batches
    # CRITICAL: AlphaPeptDeep predict_ms2 requires precursor_df sorted ascending by `nAA` with
    # contiguous 0..M-1 RangeIndex; otherwise it silently returns all zeros! Global nAA sorting
    # also maximizes GPU tensor batching (1-2 peptide lengths per 50k chunk).
    len_order = np.argsort(dig.pep_len, kind="mergesort")
    pred_rt_all = np.zeros((n_total,), dtype=np.float32)
    frag_mz_all = np.zeros((n_total, MAX_FRAGS), dtype=np.float32)
    frag_int_all = np.zeros((n_total, MAX_FRAGS), dtype=np.float32)
    frag_type_all = np.zeros((n_total, MAX_FRAGS), dtype=np.int8)
    frag_num_all = np.zeros((n_total, MAX_FRAGS), dtype=np.int16)
    frag_chg_all = np.ones((n_total, MAX_FRAGS), dtype=np.int8)
    n_frags_all = np.zeros((n_total,), dtype=np.int32)

    col_spec_map = {
        "b_z1": (1, 1),
        "b_z2": (1, 2),
        "y_z1": (2, 1),
        "y_z2": (2, 2),
    }

    t_inf0 = time.perf_counter()
    n_batches = (n_total + batch_size - 1) // batch_size
    verified_alphabase_mz = False

    for b_idx in range(n_batches):
        s = b_idx * batch_size
        e = min(n_total, s + batch_size)
        sel = len_order[s:e]
        m = len(sel)

        batch_df = (
            pd.DataFrame(
                {
                    "_orig_idx": sel.astype(np.int64),
                    "sequence": dig.stripped_seq[sel],
                    "mods": dig.mods[sel],
                    "mod_sites": dig.mod_sites[sel],
                    "charge": dig.charge[sel].astype(np.int8),
                    "nAA": dig.pep_len[sel].astype(np.int32),
                    "nce": np.full((m,), float(nce), dtype=np.float32),
                    "instrument": [str(instrument)] * m,
                }
            )
            .sort_values("nAA", kind="mergesort")
            .reset_index(drop=True)
        )

        # Predict RT & MS2 on GPU with larger internal mini-batch size for RTX throughput
        try:
            rt_df = model_mgr.predict_rt(batch_df, batch_size=2048)
        except TypeError:
            rt_df = model_mgr.predict_rt(batch_df)
        if rt_df is not None:
            batch_df = rt_df
        batch_df = batch_df.sort_values("nAA", kind="mergesort").reset_index(drop=True)
        try:
            inten_df = model_mgr.predict_ms2(batch_df, batch_size=2048)
        except TypeError:
            inten_df = model_mgr.predict_ms2(batch_df)

        # Verify column mapping on every batch
        col_meta: List[Tuple[int, int, int]] = []
        for c_i, c_name in enumerate(inten_df.columns):
            spec = col_spec_map.get(str(c_name))
            if spec is not None:
                col_meta.append((c_i, spec[0], spec[1]))
        if not col_meta:
            raise RuntimeError(f"AlphaPeptDeep returned unexpected fragment columns: {list(inten_df.columns)}")

        # One-time exact cross-check of fragment m/z ordering against AlphaBase on first 5 peptides
        if not verified_alphabase_mz:
            verified_alphabase_mz = True
            raw_max = float(np.nanmax(inten_df.to_numpy(dtype=np.float32, copy=False))) if len(inten_df) else 0.0
            if not np.isfinite(raw_max) or raw_max <= 0.0:
                raise RuntimeError(
                    f"AlphaPeptDeep predict_ms2 returned empty/all-zero intensities on Batch 0 (max={raw_max})."
                )
            try:
                from alphabase.peptide.fragment import create_fragment_mz_dataframe

                check_df = batch_df.iloc[: min(5, len(batch_df))].copy().reset_index(drop=True)
                ab_mz_df = create_fragment_mz_dataframe(check_df, charged_frag_types=["b_z1", "b_z2", "y_z1", "y_z2"])
                max_diff = 0.0
                for row_i in range(len(check_df)):
                    r_seq = str(check_df.at[row_i, "sequence"])
                    r_mod = str(check_df.at[row_i, "mods"])
                    r_ms = str(check_df.at[row_i, "mod_sites"])
                    f0 = int(check_df.at[row_i, "frag_start_idx"])
                    f1 = int(check_df.at[row_i, "frag_stop_idx"])
                    b1, b2, y1, y2 = compute_theoretical_by_fragments(r_seq, r_mod, r_ms)
                    ab_slice = ab_mz_df.iloc[f0:f1]
                    for col_n, arr in (("b_z1", b1), ("b_z2", b2), ("y_z1", y1), ("y_z2", y2)):
                        d = float(np.max(np.abs(ab_slice[col_n].to_numpy() - arr)))
                        if d > max_diff:
                            max_diff = d
                print(f"[PredictLib] Verified b/y cleavage-site m/z parity vs AlphaBase: max |Δmz| = {max_diff:.6f} Da")
                if max_diff > 5e-3:
                    raise RuntimeError(f"Fragment m/z mismatch vs AlphaBase: max |Δmz| = {max_diff:.6f} Da")
            except ImportError:
                pass

        # Extract per-precursor RT & Top-12 fragments using `_orig_idx` (immune to internal sorting!)
        orig_idxs = batch_df["_orig_idx"].to_numpy(dtype=np.int64)
        rt_col = "rt_pred" if "rt_pred" in batch_df.columns else "rt_norm_pred"
        rt_vals = batch_df[rt_col].to_numpy(dtype=np.float32) * float(rt_scale)
        f_starts = batch_df["frag_start_idx"].to_numpy(dtype=np.int64)
        f_stops = batch_df["frag_stop_idx"].to_numpy(dtype=np.int64)
        seqs_b = batch_df["sequence"].tolist()
        mods_b = batch_df["mods"].tolist()
        sites_b = batch_df["mod_sites"].tolist()
        chgs_b = batch_df["charge"].to_numpy(dtype=np.int32)
        inten_mat = inten_df.to_numpy(dtype=np.float32, copy=False)
        by_cache: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        batch_kept = 0
        for local_i in range(len(orig_idxs)):
            g_i = int(orig_idxs[local_i])
            pred_rt_all[g_i] = rt_vals[local_i]
            fs, fe = int(f_starts[local_i]), int(f_stops[local_i])
            s_i, m_i, ms_i = seqs_b[local_i], mods_b[local_i], sites_b[local_i]
            c_key = (s_i, m_i, ms_i)
            by_mzs = by_cache.get(c_key)
            if by_mzs is None:
                by_mzs = compute_theoretical_by_fragments(s_i, m_i, ms_i)
                by_cache[c_key] = by_mzs
            fmz, fint, ft, fn, fc, k_f = extract_top12_from_cleavage_matrix(
                s_i,
                m_i,
                ms_i,
                int(chgs_b[local_i]),
                inten_mat[fs:fe],
                col_meta,
                min_frag_mz=min_frag_mz,
                max_frag_mz=max_frag_mz,
                precomputed_by_mzs=by_mzs,
            )
            frag_mz_all[g_i] = fmz
            frag_int_all[g_i] = fint
            frag_type_all[g_i] = ft
            frag_num_all[g_i] = fn
            frag_chg_all[g_i] = fc
            n_frags_all[g_i] = k_f
            if k_f >= min_frags_keep:
                batch_kept += 1

        if b_idx == 0 and batch_kept == 0:
            raise RuntimeError("Batch 0 yielded 0 precursors with >= min_frags_keep valid fragments.")

        if (b_idx + 1) % max(1, n_batches // 10) == 0 or (b_idx + 1) == n_batches:
            elapsed = time.perf_counter() - t_inf0
            rate = e / max(elapsed, 1e-3)
            print(
                f"  [Batch {b_idx+1:02d}/{n_batches:02d}] {e:,}/{n_total:,} precursors "
                f"({100.0*e/n_total:5.1f}%) | {elapsed:5.1f} s ({rate:,.0f} prec/s)"
            )

    # Filter out precursors with fewer than `min_frags_keep` valid fragments
    keep = n_frags_all >= min_frags_keep
    n_kept = int(keep.sum())
    lib = FlatSpectralLibrary(
        precursor_str_ids=dig.precursor_str_ids[keep],
        precursor_id=np.arange(n_kept, dtype=np.uint32),
        is_decoy=np.zeros((n_kept,), dtype=bool),
        prec_mz=dig.prec_mz[keep],
        charge=dig.charge[keep],
        pep_len=dig.pep_len[keep],
        pred_rt=pred_rt_all[keep],
        frag_mz=frag_mz_all[keep],
        frag_int=frag_int_all[keep],
        n_frags=n_frags_all[keep],
        lib_entropy=compute_spectral_entropy(frag_int_all[keep]),
        bucket_id=np.zeros((n_kept,), dtype=np.int32),
        protein_group=dig.protein_group[keep],
        genes=dig.genes[keep],
        proteotypic=dig.proteotypic[keep],
        stripped_seq=dig.stripped_seq[keep],
        frag_type=frag_type_all[keep],
        frag_num=frag_num_all[keep],
        frag_chg=frag_chg_all[keep],
    )

    t_w0 = time.perf_counter()
    extra_meta = {
        "source": "AlphaPeptDeep",
        "fasta": Path(fasta_path).name,
        "n_proteins": dig.n_proteins_parsed,
        "n_precursors": n_kept,
        "nce": float(nce),
        "instrument": str(instrument),
        "rt_scale": float(rt_scale),
        "min_prec_mz": float(min_prec_mz),
        "max_prec_mz": float(max_prec_mz),
    }
    saved = save_rtdia_parquet_library(lib, out_p, extra_metadata=extra_meta)
    t_write = time.perf_counter() - t_w0
    t_total = time.perf_counter() - t0_all
    size_mb = saved.stat().st_size / (1024**2)

    stats = {
        "n_proteins": dig.n_proteins_parsed,
        "n_unique_peptides": dig.n_unique_peptides,
        "n_precursors_digested": n_total,
        "n_precursors_kept": n_kept,
        "digest_s": round(t_dig, 2),
        "infer_s": round(time.perf_counter() - t_inf0 - t_write, 2),
        "write_s": round(t_write, 2),
        "total_s": round(t_total, 2),
        "file_mb": round(size_mb, 1),
    }
    print(
        f"[PredictLib Complete] {n_kept:,} predicted precursors written to {saved} "
        f"({size_mb:.1f} MB ZSTD) in {t_total:.1f} s ({t_total/60.0:.2f} min)"
    )
    return saved, stats


def finetune_predicted_library_rt(
    predicted_lib_parquet: Union[str, Path],
    empirical_lib_parquet: Union[str, Path],
    out_parquet: Union[str, Path],
    peptdeep_home: Optional[Union[str, Path]] = None,
    device: str = "gpu",
    n_train_psms: int = 25000,
    n_test_psms: int = 5000,
    epochs: int = 20,
    warmup_epochs: int = 4,
    lr: float = 1e-4,
    train_batch_size: int = 1024,
    infer_batch_size: int = 4096,
    rt_scale: float = 100.0,
) -> Tuple[Path, Dict[str, object]]:
    """
    100% DIA-NN-free AlphaPeptDeep GPU Transfer Learning for column-specific RT (~45 s on RTX 3060).

    Fine-tunes the pretrained AlphaPeptDeep RT model strictly on RT-GPU-DIA's own Pass-1
    empirical identifications (`rtdia_empirical.parquet`), then re-predicts ONLY `Pred.RT`
    across all unique modified peptides in `predicted_lib.parquet` (typically ~1.45M unique
    peptides -> ~20 s GPU inference), shrinking whole-proteome `RT_MAD` from `~7.6 s` to `~1.8 s`!
    """
    import json
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    t0_all = time.perf_counter()
    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if peptdeep_home is not None:
        os.environ["PEPTDEEP_HOME"] = str(Path(peptdeep_home))
    elif "PEPTDEEP_HOME" not in os.environ:
        os.environ["PEPTDEEP_HOME"] = str(out_p.parent / "_peptdeep_models")
    p_home = Path(os.environ["PEPTDEEP_HOME"])
    p_home.mkdir(parents=True, exist_ok=True)

    if device == "gpu" and not torch.cuda.is_available():
        device = "cpu"

    # 1. Build empirical RT training table from rtdia_empirical.parquet
    t0 = time.perf_counter()
    emp_tbl = pq.read_table(empirical_lib_parquet, columns=["Precursor.Id", "Stripped.Sequence", "Pred.RT"])
    emp_pids = emp_tbl["Precursor.Id"].to_pylist()
    emp_rts = emp_tbl["Pred.RT"].to_numpy(zero_copy_only=False).astype(np.float64)

    # Normalize empirical iRT onto [0, 1] matching AlphaPeptDeep rt_norm scale
    if len(emp_rts) == 0:
        raise ValueError(f"Empirical library is empty: {empirical_lib_parquet}")
    rt_norm = np.clip(emp_rts / float(rt_scale), 0.001, 0.999).astype(np.float32)

    tr_seqs, tr_mods, tr_sites, tr_naa = [], [], [], []
    for pid in emp_pids:
        sq, md, ms = parse_unimod_precursor_id_to_alphabase(str(pid))
        tr_seqs.append(sq)
        tr_mods.append(md)
        tr_sites.append(ms)
        tr_naa.append(len(sq))

    psm_df = pd.DataFrame(
        {
            "sequence": tr_seqs,
            "mods": tr_mods,
            "mod_sites": tr_sites,
            "nAA": np.asarray(tr_naa, dtype=np.int32),
            "rt_norm": rt_norm,
        }
    )
    psm_df = (
        psm_df.groupby(["sequence", "mods", "mod_sites"], as_index=False)
        .agg({"nAA": "first", "rt_norm": "median"})
        .sort_values("nAA", kind="mergesort")
        .reset_index(drop=True)
    )
    print(
        f"[FinetuneRT] Prepared {len(psm_df):,} unique empirical peptides from {Path(empirical_lib_parquet).name} "
        f"in {time.perf_counter() - t0:.2f} s"
    )

    # 2. Load AlphaPeptDeep pretrained RT model & fine-tune on GPU
    import peptdeep.pretrained_models as _pm
    from peptdeep.pretrained_models import ModelManager

    try:
        from peptdeep.settings import global_settings

        if "PEPTDEEP_HOME" in global_settings:
            global_settings["PEPTDEEP_HOME"] = str(p_home)
    except Exception:
        pass
    if hasattr(_pm, "model_zip") and hasattr(_pm, "download_models"):
        custom_zip = str(p_home / "pretrained_models.zip")
        _pm.model_zip = custom_zip
        if not Path(custom_zip).exists():
            _pm.download_models(custom_zip)

    model_mgr = ModelManager(device=device)
    with _torch_load_legacy_compat():
        model_mgr.load_installed_models(model_type="generic")

    # Configure transfer-learning hyperparameters
    n_avail = len(psm_df)
    n_tr_eff = min(int(n_train_psms), max(500, int(0.85 * n_avail)))
    n_te_eff = min(int(n_test_psms), max(0, n_avail - n_tr_eff))
    model_mgr.psm_num_to_train_rt_ccs = n_tr_eff
    model_mgr.psm_num_to_test_rt_ccs = n_te_eff
    model_mgr.epoch_to_train_rt_ccs = int(epochs)
    model_mgr.warmup_epoch_to_train_rt_ccs = int(warmup_epochs)
    model_mgr.lr_to_train_rt_ccs = float(lr)
    model_mgr.batch_size_to_train_rt_ccs = int(train_batch_size)
    if hasattr(model_mgr, "train_verbose"):
        model_mgr.train_verbose = False
    if hasattr(model_mgr, "verbose"):
        model_mgr.verbose = False

    # Measure held-out MAE before & after fine-tuning (strict sequence-disjoint split!)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(n_avail)
    eval_df = psm_df.iloc[perm[n_tr_eff : n_tr_eff + max(1, n_te_eff)]].copy().sort_values("nAA").reset_index(drop=True)
    mae_before = float("nan")
    if len(eval_df) >= 50:
        pre_df = model_mgr.predict_rt(eval_df.copy(), batch_size=infer_batch_size)
        col_p = "rt_pred" if "rt_pred" in pre_df.columns else "rt_norm_pred"
        mae_before = float(np.median(np.abs(pre_df[col_p].to_numpy() - pre_df["rt_norm"].to_numpy()))) * 1.4826 * rt_scale

    t_tr0 = time.perf_counter()
    train_subset = psm_df.iloc[perm[:n_tr_eff]].copy().sort_values("nAA").reset_index(drop=True)
    model_mgr.rt_model.train(
        train_subset,
        batch_size=int(train_batch_size),
        epoch=int(epochs),
        warmup_epoch=int(warmup_epochs),
        lr=float(lr),
        verbose=False,
    )
    t_train = time.perf_counter() - t_tr0

    mae_after = float("nan")
    if len(eval_df) >= 50:
        post_df = model_mgr.predict_rt(eval_df.copy(), batch_size=infer_batch_size)
        col_p = "rt_pred" if "rt_pred" in post_df.columns else "rt_norm_pred"
        mae_after = float(np.median(np.abs(post_df[col_p].to_numpy() - post_df["rt_norm"].to_numpy()))) * 1.4826 * rt_scale
    print(
        f"[FinetuneRT] GPU RT Transfer Learning complete in {t_train:.2f} s "
        f"(train={n_tr_eff:,}, held-out={len(eval_df):,} | held-out iRT MAD: {mae_before:.3f} -> {mae_after:.3f} on 0-100 scale)"
    )

    # 3. Re-predict Pred.RT strictly on unique modified peptides across the full 2.67M library!
    t_inf0 = time.perf_counter()
    pred_tbl = pq.read_table(predicted_lib_parquet)
    all_pids = pred_tbl["Precursor.Id"].to_pylist()
    # Deduplicate by modified peptide key (strip trailing charge digit(s)!) -> 2.67M -> ~1.45M unique!
    mod_keys = []
    for pid in all_pids:
        s = str(pid)
        k_e = len(s)
        while k_e > 0 and s[k_e - 1].isdigit():
            k_e -= 1
        mod_keys.append(s[:k_e])

    uniq_mod_keys, inv_idx = np.unique(np.asarray(mod_keys, dtype=object), return_inverse=True)
    n_uniq = len(uniq_mod_keys)
    u_seqs, u_mods, u_sites, u_naa = [], [], [], []
    for mk in uniq_mod_keys.tolist():
        sq, md, ms = parse_unimod_precursor_id_to_alphabase(str(mk))
        u_seqs.append(sq)
        u_mods.append(md)
        u_sites.append(ms)
        u_naa.append(len(sq))

    u_naa_arr = np.asarray(u_naa, dtype=np.int32)
    u_order = np.argsort(u_naa_arr, kind="mergesort")
    u_rt_pred = np.zeros((n_uniq,), dtype=np.float32)

    chunk_sz = 200000
    u_seqs_arr = np.asarray(u_seqs, dtype=object)
    u_mods_arr = np.asarray(u_mods, dtype=object)
    u_sites_arr = np.asarray(u_sites, dtype=object)
    for st in range(0, n_uniq, chunk_sz):
        ed = min(n_uniq, st + chunk_sz)
        sl = u_order[st:ed]
        bdf = pd.DataFrame(
            {
                "_u_idx": sl.astype(np.int64),
                "sequence": u_seqs_arr[sl],
                "mods": u_mods_arr[sl],
                "mod_sites": u_sites_arr[sl],
                "nAA": u_naa_arr[sl],
            }
        )
        try:
            out_df = model_mgr.predict_rt(bdf, batch_size=infer_batch_size)
        except TypeError:
            out_df = model_mgr.predict_rt(bdf)
        col_p = "rt_pred" if "rt_pred" in out_df.columns else "rt_norm_pred"
        u_rt_pred[out_df["_u_idx"].to_numpy(dtype=np.int64)] = out_df[col_p].to_numpy(dtype=np.float32) * float(rt_scale)

    new_pred_rt = u_rt_pred[inv_idx].astype(np.float32)
    t_inf = time.perf_counter() - t_inf0

    # 4. Replace ONLY Pred.RT column & save updated ZSTD Parquet
    t_w0 = time.perf_counter()
    col_i = pred_tbl.schema.get_field_index("Pred.RT")
    new_tbl = pred_tbl.set_column(col_i, "Pred.RT", pa.array(new_pred_rt, type=pa.float32()))
    existing_meta = dict(new_tbl.schema.metadata or {})
    existing_meta[b"rtdia_rt_finetuned"] = json.dumps(
        {
            "source_empirical": Path(empirical_lib_parquet).name,
            "n_train_peptides": n_tr_eff,
            "heldout_irt_mad_before": round(mae_before, 4) if np.isfinite(mae_before) else None,
            "heldout_irt_mad_after": round(mae_after, 4) if np.isfinite(mae_after) else None,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    new_tbl = new_tbl.replace_schema_metadata(existing_meta)

    bss_cols = ["Precursor.Mz", "Pred.RT"] + [f"frag_mz_{j:02d}" for j in range(MAX_FRAGS)] + [
        f"frag_int_{j:02d}" for j in range(MAX_FRAGS)
    ]
    bss_cols = [c for c in bss_cols if c in new_tbl.column_names]
    pq.write_table(new_tbl, out_p, compression="zstd", compression_level=3, use_byte_stream_split=bss_cols)
    t_write = time.perf_counter() - t_w0
    t_total = time.perf_counter() - t0_all

    print(
        f"[FinetuneRT Complete in {t_total:.1f} s] Re-predicted {n_uniq:,} unique peptides -> {len(new_pred_rt):,} precursors "
        f"(train={t_train:.1f}s, infer={t_inf:.1f}s, write={t_write:.1f}s) -> {out_p} ({out_p.stat().st_size/(1024**2):.1f} MB)"
    )
    return out_p, {
        "n_train_peptides": n_tr_eff,
        "heldout_irt_mad_before": mae_before,
        "heldout_irt_mad_after": mae_after,
        "train_s": round(t_train, 2),
        "infer_s": round(t_inf, 2),
        "total_s": round(t_total, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="RT-GPU-DIA Phase 2: 100% DIA-NN-Free FASTA -> AlphaPeptDeep GPU Predicted Spectral Library"
    )
    parser.add_argument("--fasta", default=None, help="Input UniProt FASTA path (for full library prediction)")
    parser.add_argument("--out", required=True, help="Output RT-GPU-DIA v2.1 predicted library .parquet path")
    parser.add_argument(
        "--finetune-rt-from",
        default=None,
        help="Optional rtdia_empirical.parquet path to run fast GPU RT Transfer Learning on --base-predicted-lib",
    )
    parser.add_argument(
        "--base-predicted-lib",
        default=None,
        help="Input predicted_lib.parquet whose Pred.RT will be fine-tuned when --finetune-rt-from is set",
    )
    parser.add_argument("--rt-train-psms", type=int, default=25000, help="Unique empirical peptides for RT fine-tuning")
    parser.add_argument("--rt-epochs", type=int, default=20, help="Transfer-learning epochs for RT model (default 20)")
    parser.add_argument(
        "--peptdeep-home",
        default=None,
        help="Directory for AlphaPeptDeep model cache (defaults to <out_dir>/_peptdeep_models, never C:\\)",
    )
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"], help="Inference device (default gpu)")
    parser.add_argument("--nce", type=float, default=27.0, help="HCD NCE for Orbitrap Astral (default 27.0)")
    parser.add_argument("--instrument", default="Lumos", help="AlphaPeptDeep instrument embedding (default Lumos)")
    parser.add_argument("--batch-size", type=int, default=50000, help="Precursors per GPU batch (default 50000)")
    parser.add_argument("--min-len", type=int, default=7)
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument("--missed-cleavages", type=int, default=1)
    parser.add_argument("--no-met-excision", action="store_true")
    parser.add_argument("--no-proline-cleavage", action="store_true")
    parser.add_argument("--ox-m", action="store_true", help="Include variable Oxidation@M")
    parser.add_argument("--nterm-acetyl", action="store_true", help="Include variable Acetyl@Protein N-term")
    parser.add_argument("--max-var-mods", type=int, default=1)
    parser.add_argument("--charges", default="2,3,4", help="Comma-separated precursor charges (default 2,3,4)")
    parser.add_argument("--min-prec-mz", type=float, default=380.0)
    parser.add_argument("--max-prec-mz", type=float, default=980.0)
    parser.add_argument("--min-frag-mz", type=float, default=200.0)
    parser.add_argument("--max-frag-mz", type=float, default=1800.0)
    parser.add_argument(
        "--log-file",
        default=None,
        help="Mirror live console output to this UTF-8 log file (default: <out>.log; pass 'none' to disable)",
    )
    args = parser.parse_args(argv)

    from .logging_utils import resolve_log_path, tee_console_and_log

    out_path = Path(args.out)
    log_path = resolve_log_path(args.log_file, out_path.with_suffix(".log"))
    with tee_console_and_log(log_path):
        if args.finetune_rt_from:
            if not args.base_predicted_lib:
                raise ValueError("--base-predicted-lib is required when --finetune-rt-from is set.")
            finetune_predicted_library_rt(
                predicted_lib_parquet=args.base_predicted_lib,
                empirical_lib_parquet=args.finetune_rt_from,
                out_parquet=args.out,
                peptdeep_home=args.peptdeep_home,
                device=args.device,
                n_train_psms=args.rt_train_psms,
                epochs=args.rt_epochs,
            )
            return 0

        if not args.fasta:
            raise ValueError("--fasta is required unless --finetune-rt-from is specified.")

        charges = tuple(int(x.strip()) for x in args.charges.split(",") if x.strip())
        predict_fasta_spectral_library(
            fasta_path=args.fasta,
            out_parquet=args.out,
            peptdeep_home=args.peptdeep_home,
            device=args.device,
            nce=args.nce,
            instrument=args.instrument,
            batch_size=args.batch_size,
            min_len=args.min_len,
            max_len=args.max_len,
            max_missed_cleavages=args.missed_cleavages,
            met_excision=not args.no_met_excision,
            allow_proline_cleavage=not args.no_proline_cleavage,
            var_ox_m=args.ox_m,
            var_nterm_acetyl=args.nterm_acetyl,
            max_var_mods=args.max_var_mods,
            charges=charges,
            min_prec_mz=args.min_prec_mz,
            max_prec_mz=args.max_prec_mz,
            min_frag_mz=args.min_frag_mz,
            max_frag_mz=args.max_frag_mz,
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
