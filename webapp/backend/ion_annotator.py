# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Lightweight proteomics fragment ion annotator & theoretical MS1 isotope envelope helper.

Matches observed/library fragment m/z values against theoretical b/y (+1, +2) ions from
a peptide sequence (including Carbamidomethyl-C, Oxidation-M, and N-term Acetylation) so
chromatographic mirror plots and XIC traces display crisp scientific labels like `y7+`, `b4+`.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

PROTON_MASS = 1.007276466621
H2O_MASS = 18.010564684
C13_DELTA = 1.0033548378

# Standard monoisotopic residue masses (unmodified C = 103.009185; fixed CAM-C adds +57.021464)
AA_MASS_BASE: Dict[str, float] = {
    "A": 71.037114,
    "R": 156.101111,
    "N": 114.042927,
    "D": 115.026943,
    "C": 103.009185,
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

MOD_MASS: Dict[str, float] = {
    "unimod:4": 57.021464,   # Carbamidomethyl
    "unimod:35": 15.994915,  # Oxidation
    "unimod:1": 42.010565,   # Acetyl (N-term)
    "unimod:21": 79.966331,  # Phospho
    "ox": 15.994915,
    "cam": 57.021464,
    "ac": 42.010565,
}

_MOD_TOKEN_RE = re.compile(r"\(([^)]+)\)|\[([^\]]+)\]")


def parse_precursor_id(precursor_id: str) -> Tuple[str, int, List[float], float]:
    """
    Parse a DIA-NN / RT-GPU-DIA `Precursor.Id` (e.g. `AAVC(UniMod:4)ELK2` or `(UniMod:1)M(UniMod:35)ELK3`).
    Returns `(stripped_seq, charge, per_residue_masses, nterm_mod_mass)`.
    """
    s = (precursor_id or "").strip()
    m_chg = re.search(r"(\d+)$", s)
    if m_chg:
        charge = int(m_chg.group(1))
        body = s[: m_chg.start()]
    else:
        charge = 2
        body = s

    # Walk body extracting letters and parenthesized/bracketed modifications
    residues: List[str] = []
    masses: List[float] = []
    nterm_mass = 0.0
    has_explicit_cam = "unimod:4" in body.lower() or "cam" in body.lower()

    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch in ("(", "["):
            end_ch = ")" if ch == "(" else "]"
            j = body.find(end_ch, i + 1)
            if j == -1:
                break
            mod_key = body[i + 1 : j].strip().lower()
            dm = MOD_MASS.get(mod_key, 0.0)
            if dm == 0.0:
                try:
                    dm = float(mod_key)
                except ValueError:
                    dm = 0.0
            if not residues:
                nterm_mass += dm
            else:
                masses[-1] += dm
            i = j + 1
        elif ch.isalpha():
            aa = ch.upper()
            base = AA_MASS_BASE.get(aa, 111.06)
            # Default fixed Carbamidomethyl on C if stripped sequence had no explicit mod tags
            if aa == "C" and not has_explicit_cam and "(" not in body and "[" not in body:
                base += 57.021464
            residues.append(aa)
            masses.append(base)
            i += 1
        else:
            i += 1

    return "".join(residues), max(1, charge), masses, nterm_mass


def theoretical_by_ions(precursor_id: str) -> List[Tuple[str, float]]:
    """Generate theoretical `(ion_label, mz)` for b/y ions (+1 and +2)."""
    seq, charge, masses, nterm_mass = parse_precursor_id(precursor_id)
    L = len(masses)
    if L < 2:
        return []

    ions: List[Tuple[str, float]] = []
    # b-ions: prefix sum 1 .. L-1
    prefix = nterm_mass
    for k in range(1, L):
        prefix += masses[k - 1]
        ions.append((f"b{k}+", prefix + PROTON_MASS))
        if charge >= 3 or k >= 5:
            ions.append((f"b{k}++", (prefix + 2.0 * PROTON_MASS) / 2.0))

    # y-ions: suffix sum 1 .. L-1
    suffix = H2O_MASS
    for k in range(1, L):
        suffix += masses[L - k]
        ions.append((f"y{k}+", suffix + PROTON_MASS))
        if charge >= 3 or k >= 5:
            ions.append((f"y{k}++", (suffix + 2.0 * PROTON_MASS) / 2.0))

    return ions


def annotate_fragment_mzs(
    precursor_id: str,
    frag_mzs: List[float],
    existing_labels: Optional[List[Optional[str]]] = None,
    tol_ppm: float = 30.0,
) -> List[str]:
    """
    Match each fragment m/z to its closest theoretical b/y ion within `tol_ppm`.
    Falls back cleanly to `F1..F12` when a fragment is unannotated or missing.
    """
    theo = theoretical_by_ions(precursor_id)
    theo_mz = np.array([m for _, m in theo], dtype=np.float64) if theo else np.empty((0,), dtype=np.float64)

    out: List[str] = []
    for idx, mz in enumerate(frag_mzs):
        if existing_labels and idx < len(existing_labels) and existing_labels[idx]:
            out.append(str(existing_labels[idx]))
            continue
        if mz <= 0.0 or len(theo_mz) == 0:
            out.append(f"F{idx + 1}")
            continue
        ppm = np.abs(theo_mz - mz) / mz * 1e6
        best_i = int(np.argmin(ppm))
        if ppm[best_i] <= tol_ppm:
            out.append(theo[best_i][0])
        else:
            out.append(f"F{idx + 1} ({mz:.1f})")
    return out


def compute_precursor_mz(precursor_id: str) -> Tuple[float, int]:
    """Compute theoretical monoisotopic precursor m/z and charge from Precursor.Id."""
    _, charge, masses, nterm_mass = parse_precursor_id(precursor_id)
    if not masses:
        return 0.0, charge
    neutral = sum(masses) + nterm_mass + H2O_MASS
    return float((neutral + charge * PROTON_MASS) / charge), charge


def theoretical_averagine_envelope(neutral_mass: float) -> Tuple[float, float, float]:
    """
    Fast Averagine Poisson approximation for relative intensities of `(M0, M+1, M+2)`
    matching the formula used in RT-GPU-DIA Triton MS1 verification.
    """
    # ~0.000535 C13 atoms per Da of neutral peptide mass (Averagine C4.9384 per 111.1254 Da * 0.01109)
    lam = max(0.05, neutral_mass * 0.000535)
    p0 = 1.0
    p1 = lam
    p2 = 0.5 * lam * lam
    s = p0 + p1 + p2
    return (p0 / s, p1 / s, p2 / s)
