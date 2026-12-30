# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Realistic offline Demo Cohort builder for ImmeDIAte Web.

Generates a genuine, byte-exact RT-GPU-DIA v2.2 output cohort (`demo_thermal_12runs`) using
the real `RTDIAV21` binary `.csrbin` writer (`rtdia.protocol.write_csrbin_from_arrays`) and
real `.gpuquant` v2.1 ZSTD Parquet schema (`rtdia.gpuquant`), including:
  - 12 runs across 3 PISA/thermal conditions: `Ctrl_46C_R1..R4`, `Heat_56C_R1..R4`, `Drug_56C_R1..R4`
  - Realistic FAIMS-safe Causal QC states (10 NORMAL, 1 COLUMN_AGING_DRIFT, 1 MISSED_INJECTION_EMPTY_VIAL)
  - 96 curated human proteins (~288 precursors) with realistic fold changes for PCA & Volcano Plot
  - Top-3 candidate apex sketches with competing local peaks, MBR rescues, and realistic
    chimeric fragment interference (`r_LOO < 0.70`) alongside clean co-eluting fragments
  - 3 real `RTDIAV21` `.csrbin` files (1 per condition) with true scan-by-scan MS2 fragment peaks
    and MS1 isotope envelopes (`M-1`, `M0`, `M+1`, `M+2`) to demonstrate Tier-2 raw XIC extraction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from rtdia.protocol import (
    FeatureIdx,
    RtDiaTelemetryHeader,
    write_csrbin_from_arrays,
)

from .ion_annotator import (
    C13_DELTA,
    compute_precursor_mz,
    theoretical_averagine_envelope,
    theoretical_by_ions,
)

DEMO_COHORT_NAME = "demo_thermal_12runs"

# Curated human proteins with realistic thermal-stability / drug-engagement biology
_CURATED_PROTEINS: List[Tuple[str, str, float, float]] = [
    # (UniProt, Gene, log2FC Heat_vs_Ctrl, log2FC Drug_vs_Heat)
    ("P07900", "HSP90AA1", -0.15, +1.85),
    ("P08238", "HSP90AB1", -0.10, +1.62),
    ("P0DMV8", "HSPA1A", +0.25, +1.45),
    ("P11142", "HSPA8", -0.20, +0.95),
    ("P04637", "TP53", -1.45, +1.92),
    ("P00533", "EGFR", -0.85, +1.55),
    ("P09874", "PARP1", -0.60, +2.10),
    ("O60885", "BRD4", -0.92, +2.35),
    ("P24941", "CDK2", -0.55, +1.78),
    ("P40763", "STAT3", -0.78, +1.15),
    ("P01106", "MYC", -1.30, +0.85),
    ("P60709", "ACTB", -0.05, +0.02),
    ("P04406", "GAPDH", -0.08, -0.04),
    ("P14618", "PKM", -0.35, +0.10),
    ("P06733", "ENO1", -0.22, +0.06),
    ("P00338", "LDHA", -0.18, -0.08),
    ("P08670", "VIM", -0.12, +0.05),
    ("P07437", "TUBB", -0.65, -0.90),
    ("P68363", "TUBA1B", -0.58, -0.82),
    ("P06748", "NPM1", +0.18, +0.42),
    ("P07355", "ANXA2", -0.10, +0.04),
    ("P02545", "LMNA", +0.12, -0.06),
    ("P68104", "EEF1A1", -0.28, -0.12),
    ("P13639", "EEF2", -0.44, +0.15),
    ("P10809", "HSPD1", -0.05, +0.62),
    ("P38646", "HSPA9", -0.14, +0.48),
    ("P11021", "HSPA5", +0.08, +0.35),
    ("P22626", "HNRNPA2B1", -0.52, -0.18),
    ("P09651", "HNRNPA1", -0.48, -0.22),
    ("P23246", "SFPQ", -0.66, +0.25),
    ("P62258", "YWHAE", -0.15, +0.08),
    ("P63104", "YWHAZ", -0.12, +0.04),
    ("P31946", "YWHAB", -0.09, -0.05),
    ("P62937", "PPIA", +0.06, +0.03),
    ("P07737", "PFN1", +0.04, -0.02),
    ("P23528", "CFL1", -0.08, +0.05),
    ("P18206", "VCL", -0.40, +0.12),
    ("P21333", "FLNA", -0.55, -0.10),
    ("P35579", "MYH9", -0.72, -0.15),
    ("P12814", "ACTN1", -0.30, +0.08),
    ("P06753", "TPM3", +0.15, -0.04),
    ("P60174", "TPI1", -0.10, +0.02),
    ("P04075", "ALDOA", -0.25, -0.06),
    ("P00558", "PGK1", -0.20, +0.07),
    ("P06744", "GPI", -0.34, +0.04),
    ("P29401", "TKT", -0.42, -0.12),
    ("P37837", "TALDO1", -0.16, +0.05),
    ("P40926", "MDH2", -0.22, +0.18),
    ("P07954", "FH", -0.38, -0.09),
    ("O75390", "CS", -0.30, +0.11),
    ("P25705", "ATP5F1A", -0.14, +0.22),
    ("P06576", "ATP5F1B", -0.12, +0.19),
    ("P12236", "SLC25A6", -0.45, -0.25),
    ("P05141", "SLC25A5", -0.42, -0.20),
    ("P21796", "VDAC1", -0.18, +0.14),
    ("P45880", "VDAC2", -0.22, +0.10),
    ("Q99714", "HSD17B10", -0.15, +0.35),
    ("P07195", "LDHB", -0.14, -0.05),
    ("P15121", "AKR1B1", -0.05, +0.92),
    ("P09211", "GSTP1", +0.08, +0.28),
    ("P30041", "PRDX6", -0.04, +0.15),
    ("Q06830", "PRDX1", -0.06, +0.08),
    ("P32119", "PRDX2", -0.09, +0.06),
    ("P10599", "TXN", +0.12, +0.04),
    ("Q16881", "TXNRD1", -0.32, -1.15),
    ("P00441", "SOD1", +0.20, +0.05),
    ("P04179", "SOD2", +0.14, +0.08),
    ("P04040", "CAT", -0.25, +0.10),
    ("P62805", "H4C1", +0.05, -0.03),
    ("P68431", "H3C1", +0.08, -0.05),
    ("P04908", "H2AC4", +0.04, +0.02),
    ("P62807", "H2BC4", +0.06, +0.01),
    ("P16403", "H1-2", +0.18, -0.08),
    ("P07910", "HNRNPC", -0.35, +0.12),
    ("Q00839", "HNRNPU", -0.48, +0.09),
    ("P61978", "HNRNPK", -0.40, -0.06),
    ("P14866", "HNRNPL", -0.52, -0.14),
    ("P52272", "HNRNPM", -0.60, +0.15),
    ("P38159", "RBMX", -0.55, -0.22),
    ("Q07955", "SRSF1", -0.42, +0.18),
    ("Q01130", "SRSF2", -0.38, +0.20),
    ("P84103", "SRSF3", -0.30, +0.14),
    ("P26368", "U2AF2", -0.58, -0.12),
    ("Q9Y3I0", "RTCB", -0.28, +0.08),
    ("P49327", "FASN", -0.82, -1.28),
    ("Q13085", "ACACA", -0.75, -1.05),
    ("P53396", "ACLY", -0.48, -0.72),
    ("P11413", "G6PD", -0.35, +0.15),
    ("P52209", "PGD", -0.28, +0.12),
    ("P08758", "ANXA5", -0.04, +0.03),
    ("P04083", "ANXA1", -0.08, +0.05),
    ("P08133", "ANXA6", -0.15, +0.07),
    ("P27797", "CALR", +0.10, +0.14),
    ("P27824", "CANX", -0.12, +0.16),
    ("P07237", "P4HB", +0.05, +0.22),
    ("P30101", "PDIA3", +0.04, +0.18),
]

_DEMO_PEPTIDE_POOL: List[str] = [
    "ELISNSSDALDK", "GVVDSEDLPLNISR", "YHTSQSGDEMTSLSEYVSR", "IDIIPNPQER",
    "TTPSYVAFTDTER", "DAGTIAGLNVLR", "IINEPTAAAIAYGLDK", "NQVAMNPQNTVFDAK",
    "ALPNNTSSSPQPK", "TYQGSYGFRLGFLHSGTAK", "RPILTIITLEDSSGNLLGR", "ELNEALELK",
    "IPLENLQIIR", "GDSFTHTPPLDPQELDILK", "ELVEPLTPSGEAPNQALLR", "VLGPGELQGK",
    "VVSEDFLQDVSASTK", "TLGDFAAEYAK", "EELGFRPEYSASQLK", "AEPVEVVAPR",
    "QFSQELVDFVK", "LLELVDQAR", "AGFAGDDAPR", "SYELPDGQVITIGNER",
    "VAPEEHPVLLTEAPLNPK", "GYSFTTTAER", "DLYANTVLSGGTTMYPGIADR", "QEYDESGPSIVHR",
    "GALQNIIPASTGAAK", "VIHDNFGIVEGLMTTVHAITATQK", "LISWYDNEFGYSNR", "VGVNGFGR",
    "LDIDSPPITAR", "IYVDDGLISLQVK", "FGVEQDVDMVFASFIR", "APIIAVTR",
    "GNPTVEVDLFTSK", "AVPSGASTGIYEALELR", "LAMQEFMILPVGAANFR", "VNQIGSVTESLQACK",
    "VTLTSEEEAR", "LVIITAGAR", "DQLIYNLLK", "SADTLWGIQK",
    "FADLSEAANR", "LLQDSVDFSLADAINTEFK", "ILLAELEQLK", "SLYASSPGGVYATR",
    "ISVYYNEATGGK", "LAVNMVPFPR", "GHYTEGAELVDSVLDVVR", "FPGQLNADLR",
    "DVNAAIATIK", "TIGGGDDSFNTFFSETGAGK", "NLDIERPTYTNLNR", "FDGALNVDLTEFQTNLVPYPR",
    "DELHIVEAEAMNYEGSPIK", "VDNDENEHQLSLR", "MSVQPTVSLGGFEITPPVVLR", "MTDQEAIQDLWQWR",
    "GVDEVTIVNILTNR", "TNQELQEINR", "DALNIETAIK", "GLGTDEDSLIEIICSR",
    "LALDMEIHAYR", "TALINSTGEEVAMR", "SGAQASSTPLSPTR", "NIYSEELR",
    "IGGIGTVPVGR", "LPLQDVYK", "STTTGHLIYK", "YYVTIIDAPGHR",
]


def _make_peptide_sequence(rng: np.random.Generator, idx: int) -> str:
    if idx < len(_DEMO_PEPTIDE_POOL):
        return _DEMO_PEPTIDE_POOL[idx]
    aas = list("ADEFGHILNPQSTVY")
    length = int(rng.integers(9, 15))
    body = "".join(rng.choice(aas, size=length - 1).tolist())
    term = "K" if (idx % 2 == 0) else "R"
    return body + term


def ensure_demo_cohort(demo_root: Path, force: bool = False) -> Path:
    """
    Create (or reuse) a complete, genuine-format 12-run demo cohort with:
      - `demo_cohort.pg_matrix.tsv`, `demo_cohort.pr_matrix.tsv`, `demo_cohort.qc_summary.tsv`
      - `library_index.parquet`, `rtdia_empirical.parquet`
      - `gpuquant/<run>.gpuquant` (v2.1 Parquet with Top-3 apexes, 32 features, 12 fragments + footer)
      - `csrbin/<run>.csrbin` (3 representative runs in canonical `RTDIAV21` binary layout)
    """
    cohort_dir = demo_root / DEMO_COHORT_NAME
    marker = cohort_dir / ".demo_ready_v1"
    if marker.exists() and not force:
        return cohort_dir

    cohort_dir.mkdir(parents=True, exist_ok=True)
    gq_dir = cohort_dir / "gpuquant"
    csr_dir = cohort_dir / "csrbin"
    gq_dir.mkdir(parents=True, exist_ok=True)
    csr_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261229)

    runs_spec = [
        # (run_name, group, scale_factor, rt_shift_s, ms2_ppm_bias, ms1_ppm_bias, fwhm_mult, qc_mode)
        ("Demo_Ctrl_46C_R1", "Ctrl_46C", 1.00, 0.0, +0.5, +4.2, 1.00, "NORMAL"),
        ("Demo_Ctrl_46C_R2", "Ctrl_46C", 1.03, +0.4, +0.7, +4.5, 1.02, "NORMAL"),
        ("Demo_Ctrl_46C_R3", "Ctrl_46C", 0.97, -0.3, +0.4, +4.1, 0.99, "NORMAL"),
        ("Demo_Ctrl_46C_R4", "Ctrl_46C", 1.01, +0.6, +0.8, +4.8, 1.04, "NORMAL"),
        ("Demo_Heat_56C_R1", "Heat_56C", 0.98, +0.9, +0.9, +5.1, 1.05, "NORMAL"),
        ("Demo_Heat_56C_R2", "Heat_56C", 1.02, +1.1, +1.0, +5.0, 1.06, "NORMAL"),
        ("Demo_Heat_56C_R3", "Heat_56C", 0.96, +1.4, +1.1, +5.4, 1.10, "NORMAL"),
        ("Demo_Heat_56C_R4", "Heat_56C", 0.99, +2.6, +1.4, +6.2, 1.58, "COLUMN_AGING_DRIFT"),
        ("Demo_Drug_56C_R1", "Drug_56C", 1.01, +1.0, +0.6, +4.7, 1.03, "NORMAL"),
        ("Demo_Drug_56C_R2", "Drug_56C", 0.99, +1.2, +0.8, +4.9, 1.04, "NORMAL"),
        ("Demo_Drug_56C_R3", "Drug_56C", 1.04, +1.5, +0.9, +5.2, 1.07, "NORMAL"),
        ("Demo_Drug_56C_R4", "Drug_56C", 0.14, +1.8, +1.2, +5.5, 1.08, "MISSED_INJECTION_EMPTY_VIAL"),
    ]
    run_names = [r[0] for r in runs_spec]
    n_runs = len(runs_spec)

    # 1. Build 96 proteins x 3 precursors = 288 target precursors with real b/y fragment m/z
    precursors: List[Dict[str, Any]] = []
    # Dynamic 16 buckets covering 400..960 m/z (35 Th wide in tiny demo csrbin so file stays ~1 MB)
    n_buckets = 16
    b_edges = np.linspace(400.0, 960.0, n_buckets + 1, dtype=np.float32)
    bucket_bounds = np.column_stack([b_edges[:-1], b_edges[1:]]).astype(np.float32)

    pid = 0
    for p_i, (uniprot, gene, fc_heat, fc_drug) in enumerate(_CURATED_PROTEINS):
        base_log2_ab = float(rng.uniform(16.5, 22.5))
        for k in range(3):
            seq = _make_peptide_sequence(rng, pid)
            charge = 2 if (k < 2) else 3
            prec_str = f"{seq}{charge}"
            prec_mz, _ = compute_precursor_mz(prec_str)
            # Keep precursor inside 405..955 m/z for clean bucket assignment
            while prec_mz < 405.0 or prec_mz > 955.0:
                charge = 3 if prec_mz > 955.0 else 2
                prec_str = f"{seq}{charge}"
                prec_mz, _ = compute_precursor_mz(prec_str)
                if prec_mz < 405.0:
                    seq = seq + "LV"
                elif prec_mz > 955.0:
                    seq = seq[:9] + "K"

            theo_ions = theoretical_by_ions(prec_str)
            # Filter ions into 250..1350 m/z and pick top 10-12 realistic y/b fragments
            cand_ions = [(lbl, mz) for lbl, mz in theo_ions if 250.0 <= mz <= 1350.0]
            # Prioritize y+ then b+ then ++
            cand_ions.sort(key=lambda x: (0 if x[0].startswith("y") and x[0].endswith("+") and not x[0].endswith("++") else 1, -x[1]))
            chosen = cand_ions[:12]
            frag_mzs = np.zeros((12,), dtype=np.float32)
            frag_ints = np.zeros((12,), dtype=np.float32)
            raw_w = np.exp(-0.22 * np.arange(len(chosen))) * rng.uniform(0.75, 1.25, size=len(chosen))
            raw_w = raw_w / max(raw_w.max(), 1e-6)
            order_w = np.argsort(raw_w)[::-1]
            for j, oi in enumerate(order_w):
                frag_mzs[j] = float(chosen[int(oi)][1])
                frag_ints[j] = float(raw_w[int(oi)])
            if frag_ints.sum() > 0:
                frag_ints /= frag_ints.sum()

            pred_rt = float(65.0 + (pid * 37 % 350) + rng.uniform(-2.0, 2.0))
            b_centers = 0.5 * (bucket_bounds[:, 0] + bucket_bounds[:, 1])
            bucket_id = int(np.argmin(np.abs(b_centers - prec_mz)))

            # Flag ~35% of precursors to have one chimeric interfered fragment (frag index 3 or 4)
            chimeric_frag = int(3 + (pid % 2)) if (pid % 3 == 0) else -1
            # Flag ~20% of precursors to also have a subtle M-1 co-isolated precursor
            has_m_minus1 = (pid % 5 == 0)

            precursors.append(
                {
                    "precursor_id": pid,
                    "Precursor.Id": prec_str,
                    "Stripped.Sequence": seq,
                    "Precursor.Mz": float(prec_mz),
                    "Precursor.Charge": int(charge),
                    "Peptide.Length": len(seq),
                    "Pred.RT": pred_rt,
                    "Protein.Group": uniprot,
                    "Genes": gene,
                    "Proteotypic": True,
                    "bucket_id": bucket_id,
                    "frag_mz": frag_mzs,
                    "frag_int": frag_ints,
                    "n_frags": len(chosen),
                    "base_log2_ab": base_log2_ab + float(rng.uniform(-1.2, 0.8)),
                    "fc_heat": fc_heat,
                    "fc_drug": fc_drug,
                    "chimeric_frag": chimeric_frag,
                    "has_m_minus1": has_m_minus1,
                }
            )
            pid += 1

    n_prec = len(precursors)

    # Write `rtdia_empirical.parquet` and `library_index.parquet`
    emp_cols: Dict[str, Any] = {
        "Precursor.Id": [p["Precursor.Id"] for p in precursors],
        "Stripped.Sequence": [p["Stripped.Sequence"] for p in precursors],
        "Precursor.Mz": np.array([p["Precursor.Mz"] for p in precursors], dtype=np.float32),
        "Precursor.Charge": np.array([p["Precursor.Charge"] for p in precursors], dtype=np.int32),
        "Peptide.Length": np.array([p["Peptide.Length"] for p in precursors], dtype=np.int32),
        "Pred.RT": np.array([p["Pred.RT"] for p in precursors], dtype=np.float32),
        "Decoy": np.zeros((n_prec,), dtype=bool),
        "Protein.Group": [p["Protein.Group"] for p in precursors],
        "Genes": [p["Genes"] for p in precursors],
        "Proteotypic": np.ones((n_prec,), dtype=bool),
    }
    for j in range(12):
        emp_cols[f"frag_mz_{j:02d}"] = np.array([p["frag_mz"][j] for p in precursors], dtype=np.float32)
        emp_cols[f"frag_int_{j:02d}"] = np.array([p["frag_int"][j] for p in precursors], dtype=np.float32)
    pq.write_table(pa.table(emp_cols), cohort_dir / "rtdia_empirical.parquet", compression="zstd")

    pl.DataFrame(
        {
            "precursor_id": np.arange(n_prec, dtype=np.uint32),
            "Precursor.Id": [p["Precursor.Id"] for p in precursors],
            "is_decoy": np.zeros((n_prec,), dtype=bool),
            "Protein.Group": [p["Protein.Group"] for p in precursors],
            "Genes": [p["Genes"] for p in precursors],
            "Proteotypic": np.ones((n_prec,), dtype=bool),
            "lib_pred_rt": np.array([p["Pred.RT"] for p in precursors], dtype=np.float32),
            "lib_w0": np.array([p["frag_int"][0] for p in precursors], dtype=np.float32),
            "lib_w1": np.array([p["frag_int"][1] for p in precursors], dtype=np.float32),
            "lib_w2": np.array([p["frag_int"][2] for p in precursors], dtype=np.float32),
        }
    ).write_parquet(cohort_dir / "library_index.parquet")

    # 2. Simulate per-run quantitative matrices, .gpuquant v2.1 files, and QC summary
    pr_mat = np.full((n_prec, n_runs), np.nan, dtype=np.float64)
    pg_mat = np.full((len(_CURATED_PROTEINS), n_runs), np.nan, dtype=np.float64)
    qc_rows: List[Dict[str, Any]] = []

    # Runs for which we also emit true binary `.csrbin` files (one per condition!)
    csr_run_indices = {0, 4, 8}

    for r_idx, (rname, grp, scale, rt_shift, ms2_ppm, ms1_ppm, fwhm_mult, qc_mode) in enumerate(runs_spec):
        is_missed = qc_mode == "MISSED_INJECTION_EMPTY_VIAL"
        is_aging = qc_mode == "COLUMN_AGING_DRIFT"

        row_pid: List[int] = []
        row_dec: List[bool] = []
        row_rank: List[int] = []
        row_rt: List[float] = []
        row_rt_cal: List[float] = []
        row_ms1: List[float] = []
        row_qval: List[float] = []
        row_score: List[float] = []
        row_feats: List[np.ndarray] = []
        row_fareas: List[np.ndarray] = []
        row_fcorrs: List[np.ndarray] = []

        # Track per-run apex realizations for optional .csrbin synthesis
        csr_realizations: List[Dict[str, Any]] = []
        n_prec_1pct = 0
        id_pgs = set()

        for p in precursors:
            log2_ab = p["base_log2_ab"]
            if grp == "Heat_56C":
                log2_ab += p["fc_heat"]
            elif grp == "Drug_56C":
                log2_ab += p["fc_heat"] + p["fc_drug"]
            # Realistic biological/technical replicate variance (~5-7% CV => sigma ~ 0.085 log2)
            log2_ab += float(rng.normal(0.0, 0.095))
            lin_ab = float(np.exp2(log2_ab) * scale)

            # Determine detection state: Stage-1 ID, Stage-2 MBR rescued, or missing
            if is_missed:
                drop_p = 0.78
                mbr_p = 0.08
            else:
                drop_p = 0.025
                mbr_p = 0.075

            u = float(rng.random())
            if u < drop_p:
                continue  # completely absent

            is_mbr = u < (drop_p + mbr_p)
            obs_rt = float(p["Pred.RT"] + rt_shift + rng.normal(0.0, 0.75 if not is_aging else 1.8))
            rt_cal = float(p["Pred.RT"] + rng.normal(0.0, 0.65 if not is_aging else 1.5))
            delta_rt = rt_cal - p["Pred.RT"]

            # Store precursor quant
            pr_mat[p["precursor_id"], r_idx] = lin_ab
            if not is_mbr:
                n_prec_1pct += 1
                id_pgs.add(p["Protein.Group"])

            # True apex = Rank 0 normally, OR Rank 1 on 30% of MBR rescues to showcase Top-3 MBR rescue!
            true_is_rank1 = is_mbr and (p["precursor_id"] % 3 == 0)

            # Build Top-3 candidate apexes for this precursor
            for rank in range(3):
                is_true_apex = (rank == 1) if true_is_rank1 else (rank == 0)
                if is_true_apex:
                    a_rt = obs_rt
                    a_rt_cal = rt_cal
                    a_drt = delta_rt
                    qval = float(rng.uniform(0.015, 0.075)) if is_mbr else float(rng.uniform(0.0001, 0.007))
                    score = float(rng.uniform(1.6, 3.0)) if is_mbr else float(rng.uniform(4.2, 8.8))
                    # Fragment areas and LOO co-elution correlations
                    f_areas = p["frag_int"] * lin_ab * rng.uniform(0.86, 1.14, size=12)
                    f_corrs = np.where(p["frag_int"] > 0, rng.uniform(0.84, 0.99, size=12), 0.0)
                    # Inject chimeric interference on designated fragment
                    cf = p["chimeric_frag"]
                    if cf >= 0 and p["frag_int"][cf] > 0:
                        f_areas[cf] *= float(rng.uniform(2.4, 4.5))
                        f_corrs[cf] = float(rng.uniform(0.18, 0.56))
                    ms1_a = float(lin_ab * rng.uniform(0.45, 1.25))
                    cos_raw = float(rng.uniform(0.86, 0.98) if cf < 0 else rng.uniform(0.74, 0.89))
                    cos_sqrt = float(min(0.99, cos_raw + 0.04))
                    spec_ang = float(max(0.0, 1.0 - 2.0 * np.arccos(np.clip(cos_raw, -1.0, 1.0)) / np.pi))
                    clean_mask = (p["frag_int"] > 0) & (f_corrs >= 0.70)
                    n_matched = int((p["frag_int"] > 0).sum())
                    n_clean = int(clean_mask.sum())
                    clean_lib_frac = float(p["frag_int"][clean_mask].sum())
                    coel_mean = float(f_corrs[p["frag_int"] > 0].mean()) if n_matched else 0.0
                    coel_max = float(np.sort(f_corrs)[::-1][:3].mean())
                    ms1_iso_cos = float(rng.uniform(0.92, 0.995))
                    ms1_m1_rat = float(rng.uniform(0.18, 0.34)) if p["has_m_minus1"] else float(rng.uniform(0.005, 0.04))
                    ms1_ms2_r = float(rng.uniform(0.82, 0.99))
                    ms2_err = float(rng.normal(0.0, 1.8))
                    ms1_err = float(rng.normal(0.0, 1.2))
                    snr = float(rng.uniform(14.0, 85.0)) if not is_mbr else float(rng.uniform(5.0, 18.0))
                    fwhm_s = float(rng.uniform(2.8, 4.2) * fwhm_mult)
                    asym = float(rng.uniform(0.85, 1.22))
                    chim_bg = float(rng.uniform(0.04, 0.14) if cf < 0 else rng.uniform(0.18, 0.35))
                    sec_rat = float(rng.uniform(0.22, 0.58) if not true_is_rank1 else rng.uniform(0.88, 1.06))
                else:
                    # Competing neighbor / chimeric background apex
                    offset_s = float(rng.choice([-1.0, 1.0]) * rng.uniform(6.5, 17.5))
                    a_rt = max(15.0, obs_rt + offset_s)
                    a_rt_cal = rt_cal + offset_s
                    a_drt = a_rt_cal - p["Pred.RT"]
                    qval = float(rng.uniform(0.12, 0.72))
                    score = float(rng.uniform(-2.2, 2.4))
                    f_areas = p["frag_int"] * lin_ab * rng.uniform(0.05, 0.32, size=12)
                    f_corrs = np.where(p["frag_int"] > 0, rng.uniform(0.15, 0.68, size=12), 0.0)
                    ms1_a = float(lin_ab * rng.uniform(0.02, 0.25))
                    cos_raw = float(rng.uniform(0.32, 0.68))
                    cos_sqrt = float(min(0.82, cos_raw + 0.08))
                    spec_ang = float(max(0.0, 1.0 - 2.0 * np.arccos(np.clip(cos_raw, -1.0, 1.0)) / np.pi))
                    n_matched = int(max(2, p["n_frags"] - rng.integers(2, 6)))
                    n_clean = int(max(0, rng.integers(1, 5)))
                    clean_lib_frac = float(rng.uniform(0.12, 0.48))
                    coel_mean = float(rng.uniform(0.25, 0.58))
                    coel_max = float(rng.uniform(0.45, 0.75))
                    ms1_iso_cos = float(rng.uniform(0.42, 0.80))
                    ms1_m1_rat = float(rng.uniform(0.15, 0.55))
                    ms1_ms2_r = float(rng.uniform(0.10, 0.62))
                    ms2_err = float(rng.normal(0.0, 5.5))
                    ms1_err = float(rng.normal(0.0, 4.5))
                    snr = float(rng.uniform(2.0, 9.0))
                    fwhm_s = float(rng.uniform(1.8, 6.5) * fwhm_mult)
                    asym = float(rng.uniform(0.45, 1.85))
                    chim_bg = float(rng.uniform(0.35, 0.75))
                    sec_rat = float(rng.uniform(0.75, 1.35))

                feats = np.zeros((32,), dtype=np.float32)
                feats[FeatureIdx.COSINE_RAW] = cos_raw
                feats[FeatureIdx.SPECTRAL_ANGLE] = spec_ang
                feats[FeatureIdx.COSINE_SQRT] = cos_sqrt
                feats[FeatureIdx.COELUTION_MEAN_R] = coel_mean
                feats[FeatureIdx.COELUTION_MAX_R] = coel_max
                feats[FeatureIdx.N_MATCHED_FRAGS] = float(n_matched)
                feats[FeatureIdx.N_CLEAN_FRAGS] = float(n_clean)
                feats[FeatureIdx.CLEAN_LIB_FRACTION] = clean_lib_frac
                raw_sum = float(f_areas.sum())
                feats[FeatureIdx.LOG2_RAW_AREA_SUM] = float(np.log2(1.0 + raw_sum))
                feats[FeatureIdx.LOG2_COMPENSATED_QUANT] = float(np.log2(1.0 + lin_ab))
                feats[FeatureIdx.APEX_SNR] = snr
                feats[FeatureIdx.APEX_FWHM_SCANS] = fwhm_s
                feats[FeatureIdx.APEX_ASYMMETRY] = asym
                feats[FeatureIdx.DELTA_RT_SEC] = a_drt
                feats[FeatureIdx.ABS_DELTA_RT_SEC] = abs(a_drt)
                feats[FeatureIdx.MS2_PPM_MEDIAN] = ms2_err
                feats[FeatureIdx.MS2_PPM_ABS_MAD] = abs(ms2_err) * 0.6 + 0.8
                feats[FeatureIdx.TOP1_FRAG_FRAC_ERR] = float(rng.uniform(0.01, 0.09) if is_true_apex else rng.uniform(0.15, 0.42))
                feats[FeatureIdx.CHIMERIC_BG_RATIO] = chim_bg
                feats[FeatureIdx.SECOND_APEX_RATIO] = sec_rat
                b_lo, b_hi = bucket_bounds[p["bucket_id"]]
                feats[FeatureIdx.DIST_TO_WINDOW_EDGE_TH] = float(min(p["Precursor.Mz"] - b_lo, b_hi - p["Precursor.Mz"]))
                feats[FeatureIdx.MS1_ISO_COSINE] = ms1_iso_cos
                feats[FeatureIdx.MS1_MINUS1_RATIO] = ms1_m1_rat
                feats[FeatureIdx.MS1_PPM_ERR] = ms1_err
                feats[FeatureIdx.MS1_MS2_COELUTION_R] = ms1_ms2_r
                feats[FeatureIdx.LOG2_MS1_M0_AREA] = float(np.log2(1.0 + ms1_a))
                feats[FeatureIdx.MS1_TO_MS2_LOG_RATIO] = float(np.log2((ms1_a + 1.0) / (raw_sum + 1.0)))
                feats[FeatureIdx.PRECURSOR_CHARGE] = float(p["Precursor.Charge"])
                feats[FeatureIdx.PRECURSOR_MZ_NORM] = (p["Precursor.Mz"] - 380.0) / 600.0
                feats[FeatureIdx.PEPTIDE_LEN_NORM] = p["Peptide.Length"] / 30.0
                w_pos = p["frag_int"][p["frag_int"] > 0]
                feats[FeatureIdx.LIB_ENTROPY] = float(-(w_pos * np.log2(w_pos + 1e-9)).sum())
                feats[FeatureIdx.N_LIB_FRAGS] = float(p["n_frags"])

                row_pid.append(p["precursor_id"])
                row_dec.append(False)
                row_rank.append(rank)
                row_rt.append(a_rt)
                row_rt_cal.append(a_rt_cal)
                row_ms1.append(ms1_a)
                row_qval.append(qval)
                row_score.append(score)
                row_feats.append(feats)
                row_fareas.append(f_areas.astype(np.float32))
                row_fcorrs.append(f_corrs.astype(np.float32))

                if r_idx in csr_run_indices and is_true_apex:
                    csr_realizations.append(
                        {
                            "p": p,
                            "apex_rt": a_rt,
                            "f_areas": f_areas,
                            "ms1_a": ms1_a,
                            "fwhm_s": max(2.2, fwhm_s),
                            "ms2_ppm_err": ms2_err,
                            "ms1_ppm_err": ms1_err,
                        }
                    )

        # Write `.gpuquant` v2.1 Parquet file with full JSON calibration & telemetry footer
        feats_arr = np.vstack(row_feats).astype(np.float16) if row_feats else np.zeros((0, 32), dtype=np.float16)
        fa_arr = np.vstack(row_fareas).astype(np.float32) if row_fareas else np.zeros((0, 12), dtype=np.float32)
        fc_arr = np.vstack(row_fcorrs).astype(np.float16) if row_fcorrs else np.zeros((0, 12), dtype=np.float16)

        cols: Dict[str, pa.Array] = {
            "precursor_id": pa.array(np.asarray(row_pid, dtype=np.uint32)),
            "is_decoy": pa.array(np.asarray(row_dec, dtype=bool)),
            "apex_rank": pa.array(np.asarray(row_rank, dtype=np.uint8)),
            "rt_sec": pa.array(np.asarray(row_rt, dtype=np.float32)),
            "rt_calibrated": pa.array(np.asarray(row_rt_cal, dtype=np.float32)),
            "ms1_area_m0": pa.array(np.asarray(row_ms1, dtype=np.float32)),
            "stage1_qval": pa.array(np.asarray(row_qval, dtype=np.float16)),
            "stage1_score": pa.array(np.asarray(row_score, dtype=np.float32)),
        }
        for j in range(32):
            cols[f"feat_{j:02d}"] = pa.array(feats_arr[:, j])
        for j in range(12):
            cols[f"frag_area_{j:02d}"] = pa.array(fa_arr[:, j])
            cols[f"frag_corr_{j:02d}"] = pa.array(fc_arr[:, j])

        rt_mad = round(float(1.12 * fwhm_mult + rng.uniform(-0.1, 0.15)), 3)
        peg_score = round(float(rng.uniform(0.031, 0.048)), 4)
        pre_bg_tic = float(rng.uniform(4.2e6, 4.9e6))
        grad_tic = float(rng.uniform(2.8e7, 3.4e7) if not is_missed else rng.uniform(5.2e6, 6.5e6))
        pct_max_iit = round(float(rng.uniform(0.08, 0.19) if not is_missed else 0.42), 3)

        run_meta = {
            "run_stem": rname,
            "calibration": {
                "rt_mad_sec": rt_mad,
                "ms2_ppm_bias": ms2_ppm,
                "ms2_tol_ppm": 12.0,
                "ms1_ppm_bias": ms1_ppm,
                "ms1_tol_ppm": 8.0,
                "auto_half_scans": 2 if is_aging else 1,
                "empirical_fwhm_sec": round(3.4 * fwhm_mult, 2),
                "is_short_circuit": False,
                "n_anchors_used": 480 if not is_missed else 142,
            },
            "telemetry": {
                "faims_cv_volt": -45.0,
                "ms1_max_iit_ms": 50.0,
                "ms2_max_iit_ms": 3.0,
                "pre_grad_bg_tic_mean": pre_bg_tic,
                "grad_tic_mean": grad_tic,
                "pct_ms1_at_max_iit": pct_max_iit,
                "peg_comb_score": peg_score,
                "n_buckets": n_buckets,
                "n_ms1_scans": 320,
                "n_ms2_scans": 320 * n_buckets,
            },
        }

        tbl = pa.table(cols)
        tbl = tbl.replace_schema_metadata(
            {
                b"rtdia_schema_version": b"2.1",
                b"rtdia_run_metadata": json.dumps(run_meta, separators=(",", ":")).encode("utf-8"),
            }
        )
        gq_path = gq_dir / f"{rname}.gpuquant"
        pq.write_table(tbl, gq_path, compression="zstd", compression_level=3)

        qc_action = (
            "YELLOW_REQUEUE_TAIL_ONCE"
            if is_missed
            else ("BLUE_ATTRIBUTION_REPORT" if is_aging else "GREEN_CONTINUE")
        )
        qc_rows.append(
            {
                "run_stem": rname,
                "decode_s": round(float(rng.uniform(3.4, 4.3)), 2),
                "stage1_total_s": round(float(rng.uniform(14.8, 17.6)), 2),
                "ms2_kernel_ms": round(float(rng.uniform(24.5, 31.2)), 1),
                "ms1_detail_ms": round(float(rng.uniform(165.0, 210.0)), 1),
                "mlp_fdr_ms": round(float(rng.uniform(4100.0, 5200.0)), 1),
                "n_precursors_1pct": n_prec_1pct,
                "n_proteins_1pct": len(id_pgs),
                "rt_mad_sec": rt_mad,
                "ms2_ppm_bias": ms2_ppm,
                "ms1_ppm_bias": ms1_ppm,
                "peg_comb_score": peg_score,
                "gpuquant_mb": round(gq_path.stat().st_size / (1024 * 1024), 2),
                "qc_fault": qc_mode,
                "qc_action": qc_action,
            }
        )

        # Synthesize true RTDIAV21 `.csrbin` binary file for selected showcase runs!
        if r_idx in csr_run_indices:
            _write_demo_csrbin(
                out_path=csr_dir / f"{rname}.csrbin",
                run_name=rname,
                bucket_bounds=bucket_bounds,
                realizations=csr_realizations,
                ms2_ppm_bias=ms2_ppm,
                ms1_ppm_bias=ms1_ppm,
                telemetry_meta=run_meta["telemetry"],
                rng=rng,
            )

    # 3. Aggregate protein group matrix (robust median of precursor profiles per protein)
    for p_i in range(len(_CURATED_PROTEINS)):
        rows = [p_i * 3, p_i * 3 + 1, p_i * 3 + 2]
        sub = pr_mat[rows, :]
        for r_idx in range(n_runs):
            vals = sub[:, r_idx]
            ok = np.isfinite(vals) & (vals > 0)
            if ok.any():
                pg_mat[p_i, r_idx] = float(np.median(vals[ok]) * 2.2)

    # Write `demo_cohort.pg_matrix.tsv`, `demo_cohort.pr_matrix.tsv`, `demo_cohort.qc_summary.tsv`
    pg_cols: Dict[str, Any] = {
        "Protein.Group": [c[0] for c in _CURATED_PROTEINS],
        "Genes": [c[1] for c in _CURATED_PROTEINS],
    }
    for r_idx, rname in enumerate(run_names):
        pg_cols[rname] = pg_mat[:, r_idx]
    pl.DataFrame(pg_cols).write_csv(cohort_dir / "demo_cohort.pg_matrix.tsv", separator="\t")

    pr_cols: Dict[str, Any] = {
        "Precursor.Id": [p["Precursor.Id"] for p in precursors],
        "Protein.Group": [p["Protein.Group"] for p in precursors],
        "Genes": [p["Genes"] for p in precursors],
    }
    for r_idx, rname in enumerate(run_names):
        pr_cols[rname] = pr_mat[:, r_idx]
    pl.DataFrame(pr_cols).write_csv(cohort_dir / "demo_cohort.pr_matrix.tsv", separator="\t")

    pl.DataFrame(qc_rows).write_csv(cohort_dir / "demo_cohort.qc_summary.tsv", separator="\t")
    marker.write_text("ok\n", encoding="utf-8")
    return cohort_dir


def _write_demo_csrbin(
    out_path: Path,
    run_name: str,
    bucket_bounds: np.ndarray,
    realizations: List[Dict[str, Any]],
    ms2_ppm_bias: float,
    ms1_ppm_bias: float,
    telemetry_meta: Dict[str, Any],
    rng: np.random.Generator,
) -> None:
    """Synthesize a compact (~1.5 MB), authentic `RTDIAV21` `.csrbin` with MS1 & MS2 chromatographic peaks."""
    n_buckets = bucket_bounds.shape[0]
    # 300 cycles spanning 30s..450s (1.4 s cycle time — authentic Astral 8-min nDIA cadence!)
    n_cycles = 300
    ms1_rt = np.linspace(30.0, 450.0, n_cycles, dtype=np.float32)

    # Group realizations by bucket
    by_bucket: Dict[int, List[Dict[str, Any]]] = {b: [] for b in range(n_buckets)}
    for item in realizations:
        by_bucket[item["p"]["bucket_id"]].append(item)

    # Build MS1 scans (M0, M+1, M+2, and occasional M-1 co-isolation)
    ms1_off = np.zeros((n_cycles + 1,), dtype=np.int32)
    ms1_mz_chunks: List[np.ndarray] = []
    ms1_int_chunks: List[np.ndarray] = []
    ms1_tic = np.zeros((n_cycles,), dtype=np.float32)

    for c in range(n_cycles):
        t = float(ms1_rt[c])
        mzs: List[float] = []
        ints: List[float] = []
        for item in realizations:
            dt = t - item["apex_rt"]
            sigma = max(1.1, item["fwhm_s"] / 2.355)
            if abs(dt) > 4.2 * sigma:
                continue
            env = float(np.exp(-0.5 * (dt / sigma) ** 2))
            p = item["p"]
            z = float(p["Precursor.Charge"])
            pmz = float(p["Precursor.Mz"])
            neutral = pmz * z - z * 1.007276
            w0, w1, w2 = theoretical_averagine_envelope(neutral)
            base_i = item["ms1_a"] * env * 0.28
            if base_i < 20.0:
                continue
            ppm_shift = (ms1_ppm_bias + item["ms1_ppm_err"]) * 1e-6
            for iso_k, w_iso in ((0, w0), (1, w1), (2, w2)):
                mzs.append(pmz + iso_k * (C13_DELTA / z) * (1.0 + ppm_shift) + pmz * ppm_shift)
                ints.append(base_i * (w_iso / max(w0, 1e-6)))
            if p["has_m_minus1"]:
                # Co-eluting M-1 chimeric precursor slightly shifted by +1.8 s
                dt_m1 = t - (item["apex_rt"] + 1.8)
                env_m1 = float(np.exp(-0.5 * (dt_m1 / (sigma * 1.15)) ** 2))
                if env_m1 > 0.05:
                    mzs.append(pmz - (C13_DELTA / z) + pmz * ppm_shift)
                    ints.append(item["ms1_a"] * env_m1 * 0.085)

        if mzs:
            arr_mz = np.asarray(mzs, dtype=np.float32)
            arr_int = np.asarray(ints, dtype=np.float32)
            ord_i = np.argsort(arr_mz)
            arr_mz = arr_mz[ord_i]
            arr_int = arr_int[ord_i]
            ms1_mz_chunks.append(arr_mz)
            ms1_int_chunks.append(arr_int)
            ms1_off[c + 1] = ms1_off[c] + len(arr_mz)
            ms1_tic[c] = float(arr_int.sum()) + float(telemetry_meta["pre_grad_bg_tic_mean"])
        else:
            ms1_off[c + 1] = ms1_off[c]
            ms1_tic[c] = float(telemetry_meta["pre_grad_bg_tic_mean"])

    ms1_mz = np.concatenate(ms1_mz_chunks) if ms1_mz_chunks else np.zeros((0,), dtype=np.float32)
    ms1_int = np.concatenate(ms1_int_chunks) if ms1_int_chunks else np.zeros((0,), dtype=np.float32)

    # Build MS2 scans bucket-by-bucket (each bucket has `n_cycles` scans)
    n_ms2_scans = n_buckets * n_cycles
    bucket_scan_off = np.arange(0, n_ms2_scans + 1, n_cycles, dtype=np.int32)
    ms2_off = np.zeros((n_ms2_scans + 1,), dtype=np.int32)
    ms2_rt = np.zeros((n_ms2_scans,), dtype=np.float32)
    ms1_map = np.zeros((n_ms2_scans,), dtype=np.int32)
    ms2_mz_chunks: List[np.ndarray] = []
    ms2_int_chunks: List[np.ndarray] = []

    scan_cursor = 0
    for b in range(n_buckets):
        b_items = by_bucket[b]
        rt_off = (b / max(1, n_buckets)) * 1.1
        for c in range(n_cycles):
            t = float(ms1_rt[c] + rt_off)
            ms2_rt[scan_cursor] = t
            ms1_map[scan_cursor] = c

            mzs_s: List[float] = []
            ints_s: List[float] = []
            for item in b_items:
                p = item["p"]
                dt = t - item["apex_rt"]
                sigma = max(1.1, item["fwhm_s"] / 2.355)
                in_main = abs(dt) <= 4.5 * sigma
                # Also inject a realistic smaller neighbor peak at +9.5s on top-3 fragments!
                dt_nbr = t - (item["apex_rt"] + 9.5)
                in_nbr = abs(dt_nbr) <= 3.5 * sigma
                # Chimeric shifted interference on designated fragment
                cf = p["chimeric_frag"]
                dt_chim = t - (item["apex_rt"] + 3.4)
                in_chim = (cf >= 0) and (abs(dt_chim) <= 4.2 * (sigma * 1.25))

                if not (in_main or in_nbr or in_chim):
                    continue

                env_main = float(np.exp(-0.5 * (dt / sigma) ** 2)) if in_main else 0.0
                env_nbr = float(np.exp(-0.5 * (dt_nbr / (sigma * 1.05)) ** 2)) if in_nbr else 0.0
                env_chim = float(np.exp(-0.5 * (dt_chim / (sigma * 1.35)) ** 2)) if in_chim else 0.0

                for j in range(p["n_frags"]):
                    fmz = float(p["frag_mz"][j])
                    if fmz <= 200.0:
                        continue
                    sig = item["f_areas"][j] * 0.25 * env_main
                    if j < 3 and env_nbr > 0.02:
                        sig += item["f_areas"][j] * 0.09 * env_nbr
                    if j == cf and env_chim > 0.02:
                        # Strong off-center chimeric interferent that ruins LOO correlation!
                        sig += item["f_areas"][j] * 0.42 * env_chim
                    if sig < 15.0:
                        continue
                    ppm_j = (ms2_ppm_bias + item["ms2_ppm_err"] + float(rng.normal(0.0, 0.9))) * 1e-6
                    mzs_s.append(fmz * (1.0 + ppm_j))
                    ints_s.append(sig)

            if mzs_s:
                arr_mz = np.asarray(mzs_s, dtype=np.float32)
                arr_int = np.asarray(ints_s, dtype=np.float32)
                ord_i = np.argsort(arr_mz)
                arr_mz = arr_mz[ord_i]
                arr_int = arr_int[ord_i]
                ms2_mz_chunks.append(arr_mz)
                ms2_int_chunks.append(arr_int)
                ms2_off[scan_cursor + 1] = ms2_off[scan_cursor] + len(arr_mz)
            else:
                ms2_off[scan_cursor + 1] = ms2_off[scan_cursor]

            scan_cursor += 1

    ms2_mz = np.concatenate(ms2_mz_chunks) if ms2_mz_chunks else np.zeros((0,), dtype=np.float32)
    ms2_int = np.concatenate(ms2_int_chunks) if ms2_int_chunks else np.zeros((0,), dtype=np.float32)

    tel = RtDiaTelemetryHeader(
        faims_cv_volt=float(telemetry_meta.get("faims_cv_volt", -45.0)),
        ms1_max_iit_ms=float(telemetry_meta.get("ms1_max_iit_ms", 50.0)),
        ms2_max_iit_ms=float(telemetry_meta.get("ms2_max_iit_ms", 3.0)),
        pre_grad_bg_tic_mean=float(telemetry_meta.get("pre_grad_bg_tic_mean", 4.5e6)),
        grad_tic_mean=float(telemetry_meta.get("grad_tic_mean", 3.0e7)),
        pct_ms1_at_max_iit=float(telemetry_meta.get("pct_ms1_at_max_iit", 0.12)),
        lc_pressure_max_bar=640.0,
        lc_inject_delta_bar=42.0,
        peg_comb_score=float(telemetry_meta.get("peg_comb_score", 0.038)),
        n_lc_points=0,
    )
    ms1_iit = np.full((n_cycles,), 8.5, dtype=np.float32)

    write_csrbin_from_arrays(
        out_path=out_path,
        run_name=run_name,
        bucket_bounds=bucket_bounds,
        ms1_off=ms1_off,
        ms1_rt=ms1_rt,
        ms1_mz=ms1_mz,
        ms1_int=ms1_int,
        bucket_scan_off=bucket_scan_off,
        ms2_off=ms2_off,
        ms2_rt=ms2_rt,
        ms2_mz=ms2_mz,
        ms2_int=ms2_int,
        ms1_map=ms1_map,
        telemetry=tel,
        ms1_iit_ms=ms1_iit,
        ms1_tic=ms1_tic,
    )
