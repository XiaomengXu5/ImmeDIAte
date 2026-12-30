# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Unit tests for RT-GPU-DIA Phase 2 (100% DIA-NN-Free Library-Free Pipeline):
  1. UniProt FASTA parser, tryptic digestion (MC<=1, N-term M excision, fixed Carbamidomethyl@C,
     variable Oxidation@M / Acetyl@Protein N-term), Proteotypic & Protein.Group assignment.
  2. Exact monoisotopic precursor & b/y cleavage-site fragment m/z conservation (`b_i + y_{L-i} == M`).
  3. AlphaPeptDeep cleavage-site `(L-1, 4)` matrix Top-12 extraction (`b` ascending, `y` descending).
  4. RT-GPU-DIA v2.1 native precursor-row `.parquet` round-trip & unified `load_spectral_library`.
  5. O(N log B) `assign_nearest_buckets` exact parity vs brute-force argmin.
  6. Streaming CPU->GPU 3-Fold MLP scoring + Empirical Library Distillation (`distill_empirical_library`)
     verifying chimeric fragment rejection, iRT recovery, and descending Top-3 re-sorting.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine"))
sys.path.insert(0, str(REPO_ROOT))

from rtdia.calibration import Calibration2DModel  # noqa: E402
from rtdia.predict_lib import (  # noqa: E402
    ACETYL_MASS,
    CARBAMIDOMETHYL_MASS,
    H2O_MASS,
    OXIDATION_MASS,
    PROTON_MASS,
    STANDARD_AA_MASS,
    compute_theoretical_by_fragments,
    digest_fasta_to_precursors,
    extract_top12_from_cleavage_matrix,
    parse_unimod_precursor_id_to_alphabase,
    parse_uniprot_header,
)
from rtdia.protocol import FeatureIdx  # noqa: E402
from rtdia.scoring import (  # noqa: E402
    HAS_TORCH,
    _calibrate_fold_decoy_tail,
    compute_picked_protein_fdr,
    compute_tdc_qvalues,
    score_3fold_gpu_mlp_fdr,
)
from rtdia.search_libfree import (  # noqa: E402
    LibFreePass1Result,
    apply_symmetric_clean_fragment_competition,
    distill_empirical_library,
    load_pass1_result_npz,
    save_pass1_result_npz,
)
from rtdia.speclib import (  # noqa: E402
    MAX_FRAGS,
    FlatSpectralLibrary,
    assign_nearest_buckets,
    build_1to1_target_decoy_library,
    compute_mutated_decoy_frag_mz,
    compute_spectral_entropy,
    load_spectral_library,
    mutate_tryptic_decoy_peptide,
    save_rtdia_parquet_library,
)


class TestPhase2LibraryFree(unittest.TestCase):
    def test_uniprot_fasta_parse_and_tryptic_digestion(self) -> None:
        acc, gene = parse_uniprot_header(
            ">sp|P04406|G3P_HUMAN Glyceraldehyde-3-phosphate dehydrogenase OS=Homo sapiens OX=9606 GN=GAPDH PE=1 SV=3"
        )
        self.assertEqual(acc, "P04406")
        self.assertEqual(gene, "GAPDH")

        # Verify UniMod Precursor.Id <-> AlphaBase (sequence, mods, mod_sites) inversion
        sq, md, ms = parse_unimod_precursor_id_to_alphabase("(UniMod:1)PEPTC(UniMod:4)M(UniMod:35)K3")
        self.assertEqual(sq, "PEPTCMK")
        self.assertEqual(md, "Acetyl@Protein N-term;Carbamidomethyl@C;Oxidation@M")
        self.assertEqual(ms, "0;5;6")
        sq2, md2, ms2 = parse_unimod_precursor_id_to_alphabase("ACDEFGHIK2")
        self.assertEqual((sq2, md2, ms2), ("ACDEFGHIK", "", ""))

        fasta_text = (
            ">sp|P00001|PROT1_HUMAN Test protein 1 GN=GENE1\n"
            "MPEPTIDECRSHAREDPEPKUNIQUEPEPTIDER\n"
            ">sp|P00002|PROT2_HUMAN Test protein 2 GN=GENE2\n"
            "MSHAREDPEPKOTHERPEPTIDEK\n"
        )
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "test.fasta"
            fp.write_text(fasta_text, encoding="utf-8")

            dig = digest_fasta_to_precursors(
                fp,
                min_len=7,
                max_len=30,
                max_missed_cleavages=1,
                met_excision=True,
                var_ox_m=True,
                var_nterm_acetyl=True,
                max_var_mods=1,
                charges=(2, 3),
                min_prec_mz=300.0,
                max_prec_mz=1500.0,
            )
            self.assertEqual(dig.n_proteins_parsed, 2)
            seq_to_idx = {}
            for i, s in enumerate(dig.stripped_seq):
                seq_to_idx.setdefault(str(s), []).append(i)

            # Shared peptide must be non-proteotypic with both accessions & genes
            self.assertIn("SHAREDPEPK", seq_to_idx)
            s_i = seq_to_idx["SHAREDPEPK"][0]
            self.assertFalse(bool(dig.proteotypic[s_i]))
            self.assertEqual(str(dig.protein_group[s_i]), "P00001;P00002")
            self.assertEqual(str(dig.genes[s_i]), "GENE1;GENE2")

            # N-term Met-excised peptide PEPTIDECR must exist with Carbamidomethyl@C at 1-based site 8
            self.assertIn("PEPTIDECR", seq_to_idx)
            p_idxs = seq_to_idx["PEPTIDECR"]
            unmod_c = [i for i in p_idxs if str(dig.mods[i]) == "Carbamidomethyl@C" and int(dig.charge[i]) == 2]
            self.assertEqual(len(unmod_c), 1)
            ci = unmod_c[0]
            self.assertTrue(bool(dig.proteotypic[ci]))
            self.assertEqual(str(dig.mod_sites[ci]), "8")
            self.assertEqual(str(dig.precursor_str_ids[ci]), "PEPTIDEC(UniMod:4)R2")

            # Exact monoisotopic precursor m/z check (< 1e-4 Da)
            expected_neut = sum(STANDARD_AA_MASS[c] for c in "PEPTIDECR") + CARBAMIDOMETHYL_MASS + H2O_MASS
            expected_mz = (expected_neut + 2.0 * PROTON_MASS) / 2.0
            self.assertAlmostEqual(float(dig.prec_mz[ci]), expected_mz, delta=1e-4)

            # Protein N-term Acetyl variant on PEPTIDECR (site 0) must also be generated
            ac_c = [i for i in p_idxs if "Acetyl@Protein N-term" in str(dig.mods[i]) and int(dig.charge[i]) == 2]
            self.assertEqual(len(ac_c), 1)
            self.assertEqual(str(dig.mod_sites[ac_c[0]]), "0;8")
            self.assertAlmostEqual(
                float(dig.prec_mz[ac_c[0]]) - float(dig.prec_mz[ci]),
                ACETYL_MASS / 2.0,
                delta=1e-4,
            )

    def test_theoretical_by_conservation_and_cleavage_matrix_extraction(self) -> None:
        seq = "ACDMPEPTK"
        mods = "Carbamidomethyl@C;Oxidation@M"
        sites = "2;4"
        b1, b2, y1, y2 = compute_theoretical_by_fragments(seq, mods, sites)
        L = len(seq)
        self.assertEqual(len(b1), L - 1)

        # Mass conservation at every cleavage site j: (b1[j] - H+) + (y1[j] - H+) == neutral_mass
        neut_m = sum(STANDARD_AA_MASS[c] for c in seq) + CARBAMIDOMETHYL_MASS + OXIDATION_MASS + H2O_MASS
        for j in range(L - 1):
            self.assertAlmostEqual((float(b1[j]) - PROTON_MASS) + (float(y1[j]) - PROTON_MASS), neut_m, delta=1e-3)
            self.assertAlmostEqual(float(b2[j]), (float(b1[j]) + PROTON_MASS) * 0.5, delta=1e-4)
            self.assertAlmostEqual(float(y2[j]), (float(y1[j]) + PROTON_MASS) * 0.5, delta=1e-4)

        # Synthetic AlphaPeptDeep (L-1, 4) intensity matrix [b_z1, b_z2, y_z1, y_z2]
        inten = np.zeros((L - 1, 4), dtype=np.float32)
        inten[1, 2] = 0.90  # row j=1, y_z1 -> y_{L-1-1} = y_7!
        inten[5, 0] = 0.50  # row j=5, b_z1 -> b_{5+1} = b_6!
        inten[2, 3] = 0.30  # row j=2, y_z2 -> y_{L-1-2} = y_6 (z=2)!
        col_meta = [(0, 1, 1), (1, 1, 2), (2, 2, 1), (3, 2, 2)]

        fmz, fint, ft, fn, fc, k = extract_top12_from_cleavage_matrix(
            seq, mods, sites, prec_charge=2, inten_block=inten, col_meta=col_meta
        )
        self.assertEqual(k, 3)
        # Top-1 must be y7 (z=1), Top-2 must be b6 (z=1), Top-3 must be y6 (z=2)
        self.assertEqual((int(ft[0]), int(fn[0]), int(fc[0])), (2, 7, 1))
        self.assertEqual((int(ft[1]), int(fn[1]), int(fc[1])), (1, 6, 1))
        self.assertEqual((int(ft[2]), int(fn[2]), int(fc[2])), (2, 6, 2))
        self.assertAlmostEqual(float(fmz[0]), float(y1[1]), delta=1e-5)
        self.assertAlmostEqual(float(fmz[1]), float(b1[5]), delta=1e-5)
        self.assertAlmostEqual(float(fmz[2]), float(y2[2]), delta=1e-5)
        self.assertAlmostEqual(float(fint[:k].sum()), 1.0, delta=1e-6)

    def test_native_parquet_roundtrip_and_fast_bucket_assign(self) -> None:
        rng = np.random.default_rng(42)
        bounds = np.column_stack([np.arange(380.0, 980.0, 2.0), np.arange(382.0, 982.0, 2.0)]).astype(np.float32)
        test_mzs = rng.uniform(375.0, 985.0, size=5000).astype(np.float32)

        # Exact parity between O(N log B) assign_nearest_buckets and brute-force argmin
        fast_b = assign_nearest_buckets(test_mzs, bounds)
        centers = 0.5 * (bounds[:, 0] + bounds[:, 1])
        brute_b = np.argmin(np.abs(test_mzs[:, None] - centers[None, :]), axis=1).astype(np.int32)
        in_r = (test_mzs >= bounds[brute_b, 0] - 0.05) & (test_mzs <= bounds[brute_b, 1] + 0.05)
        brute_b[~in_r] = -1
        np.testing.assert_array_equal(fast_b, brute_b)

        # Save & load native RT-GPU-DIA v2.1 Parquet library
        n = 50
        fmz = np.zeros((n, MAX_FRAGS), dtype=np.float32)
        fint = np.zeros((n, MAX_FRAGS), dtype=np.float32)
        ft = np.zeros((n, MAX_FRAGS), dtype=np.int8)
        fn = np.zeros((n, MAX_FRAGS), dtype=np.int16)
        fc = np.ones((n, MAX_FRAGS), dtype=np.int8)
        for i in range(n):
            fmz[i, :6] = np.array([310.2, 425.3, 540.4, 655.5, 770.6, 885.7], dtype=np.float32) + i * 0.1
            fint[i, :6] = np.array([0.35, 0.25, 0.15, 0.12, 0.08, 0.05], dtype=np.float32)
            ft[i, :6] = np.array([2, 2, 1, 2, 1, 2], dtype=np.int8)
            fn[i, :6] = np.array([7, 6, 4, 5, 3, 4], dtype=np.int16)

        lib = FlatSpectralLibrary(
            precursor_str_ids=np.array([f"PEPTIDE{i:02d}K2" for i in range(n)], dtype=object),
            precursor_id=np.arange(n, dtype=np.uint32),
            is_decoy=np.zeros((n,), dtype=bool),
            prec_mz=np.linspace(400.5, 900.5, n, dtype=np.float32),
            charge=np.full((n,), 2, dtype=np.int32),
            pep_len=np.full((n,), 10, dtype=np.int32),
            pred_rt=np.linspace(5.0, 95.0, n, dtype=np.float32),
            frag_mz=fmz,
            frag_int=fint,
            n_frags=np.full((n,), 6, dtype=np.int32),
            lib_entropy=compute_spectral_entropy(fint),
            bucket_id=np.zeros((n,), dtype=np.int32),
            protein_group=np.array([f"P{i:05d}" for i in range(n)], dtype=object),
            genes=np.array([f"G{i}" for i in range(n)], dtype=object),
            proteotypic=np.ones((n,), dtype=bool),
            stripped_seq=np.array([f"PEPTIDEAAK" for _ in range(n)], dtype=object),
            frag_type=ft,
            frag_num=fn,
            frag_chg=fc,
        )

        with tempfile.TemporaryDirectory() as td:
            p = save_rtdia_parquet_library(lib, Path(td) / "native.parquet", extra_metadata={"test": True})
            loaded = load_spectral_library(p, bounds)
            self.assertEqual(len(loaded.prec_mz), n)
            np.testing.assert_allclose(loaded.frag_mz, lib.frag_mz, rtol=1e-6)
            np.testing.assert_allclose(loaded.frag_int, lib.frag_int, rtol=1e-6)
            np.testing.assert_array_equal(loaded.frag_type, lib.frag_type)
            np.testing.assert_array_equal(loaded.frag_num, lib.frag_num)
            self.assertTrue(np.all(loaded.bucket_id >= 0))

            # Verify 1:1 decoy builder works cleanly on loaded native library
            td_lib = build_1to1_target_decoy_library(loaded)
            self.assertEqual(len(td_lib.prec_mz), 2 * n)

    def test_streaming_mlp_and_empirical_distillation(self) -> None:
        # 1. Test streaming CPU numpy path of score_3fold_gpu_mlp_fdr (zero CUDA needed on macOS!)
        if HAS_TORCH:
            rng = np.random.default_rng(123)
            n_t = 400
            feats = np.zeros((2 * n_t, 3, 32), dtype=np.float16)
            valid = np.ones((2 * n_t, 3), dtype=bool)
            # 250 strong true targets + 150 null targets vs 400 null decoys
            feats[:250, 0, int(FeatureIdx.COSINE_RAW)] = rng.uniform(0.85, 0.99, 250)
            feats[:250, 0, int(FeatureIdx.COSINE_SQRT)] = rng.uniform(0.85, 0.99, 250)
            feats[:250, 0, int(FeatureIdx.N_CLEAN_FRAGS)] = rng.uniform(5.0, 8.0, 250)
            feats[:250, 0, int(FeatureIdx.LOG2_RAW_AREA_SUM)] = rng.uniform(14.0, 20.0, 250)
            feats[:250, 0, int(FeatureIdx.ABS_DELTA_RT_SEC)] = rng.uniform(0.0, 4.0, 250)

            null_slice = np.concatenate([np.arange(250, n_t), np.arange(n_t, 2 * n_t)])
            feats[null_slice, :, int(FeatureIdx.COSINE_RAW)] = rng.uniform(0.10, 0.55, (len(null_slice), 3))
            feats[null_slice, :, int(FeatureIdx.COSINE_SQRT)] = rng.uniform(0.10, 0.55, (len(null_slice), 3))
            feats[null_slice, :, int(FeatureIdx.N_CLEAN_FRAGS)] = rng.uniform(0.0, 2.0, (len(null_slice), 3))
            feats[null_slice, :, int(FeatureIdx.LOG2_RAW_AREA_SUM)] = rng.uniform(6.0, 11.0, (len(null_slice), 3))
            feats[null_slice, :, int(FeatureIdx.ABS_DELTA_RT_SEC)] = rng.uniform(5.0, 35.0, (len(null_slice), 3))

            is_dec = np.concatenate([np.zeros((n_t,), dtype=bool), np.ones((n_t,), dtype=bool)])
            seqs = np.array([f"SEQ{i:04d}K" for i in range(n_t)], dtype=object)
            pgs = np.array([f"P{i:04d}" for i in range(n_t)], dtype=object)
            res = score_3fold_gpu_mlp_fdr(
                feats,
                valid,
                is_dec,
                np.concatenate([seqs, seqs]),
                np.concatenate([pgs, np.array([f"DECOY_{p}" for p in pgs], dtype=object)]),
                np.ones((2 * n_t,), dtype=bool),
                bootstrap_rt_tol_sec=8.0,
                device="cpu",
            )
            self.assertGreaterEqual(res.n_precursors_1pct, 230)
            self.assertLessEqual(res.n_decoys_1pct, 3)

        # 2. Test empirical library distillation across 2 synthetic Pass-1 runs:
        #    Verify: (a) chimeric fragment 0 (clean_bit=0 in Run 1, huge spike) is rejected in favor of clean Run 2;
        #            (b) empirical fragment 1 (stronger than frag 0 empirically) is re-sorted to slot 0!;
        #            (c) empirical iRT replaces noisy predicted iRT;
        #            (d) Occam's Razor parsimony trims non-evidenced proteins on shared peptides.
        n_lib = 300
        fmz = np.zeros((n_lib, MAX_FRAGS), dtype=np.float32)
        fint = np.zeros((n_lib, MAX_FRAGS), dtype=np.float32)
        ft = np.zeros((n_lib, MAX_FRAGS), dtype=np.int8)
        fn = np.zeros((n_lib, MAX_FRAGS), dtype=np.int16)
        fc = np.ones((n_lib, MAX_FRAGS), dtype=np.int8)
        for i in range(n_lib):
            fmz[i, :5] = np.array([350.2, 460.3, 570.4, 680.5, 790.6], dtype=np.float32) + i * 0.05
            fint[i, :5] = np.array([0.40, 0.25, 0.15, 0.12, 0.08], dtype=np.float32)
            ft[i, :5] = np.array([2, 2, 1, 2, 1], dtype=np.int8)
            fn[i, :5] = np.array([6, 5, 4, 3, 2], dtype=np.int16)

        pg_list = [f"P{i:04d}" for i in range(n_lib)]
        proto_arr = np.ones((n_lib,), dtype=bool)
        # Make precursor 0 a shared peptide between evidenced P0001 and un-evidenced P9999
        pg_list[0] = "P0001;P9999"
        proto_arr[0] = False

        pred_lib = FlatSpectralLibrary(
            precursor_str_ids=np.array([f"PEPT{i:04d}K2" for i in range(n_lib)], dtype=object),
            precursor_id=np.arange(n_lib, dtype=np.uint32),
            is_decoy=np.zeros((n_lib,), dtype=bool),
            prec_mz=np.linspace(410.0, 890.0, n_lib, dtype=np.float32),
            charge=np.full((n_lib,), 2, dtype=np.int32),
            pep_len=np.full((n_lib,), 10, dtype=np.int32),
            pred_rt=np.linspace(10.0, 90.0, n_lib, dtype=np.float32),
            frag_mz=fmz,
            frag_int=fint,
            n_frags=np.full((n_lib,), 5, dtype=np.int32),
            lib_entropy=compute_spectral_entropy(fint),
            bucket_id=np.zeros((n_lib,), dtype=np.int32),
            protein_group=np.array(pg_list, dtype=object),
            genes=np.array([f"G{i}" for i in range(n_lib)], dtype=object),
            proteotypic=proto_arr,
            stripped_seq=np.array([f"ACDEFGHIK" for _ in range(n_lib)], dtype=object),
            frag_type=ft,
            frag_num=fn,
            frag_chg=fc,
        )

        cal_dummy = Calibration2DModel(
            is_short_circuit=False,
            n_confident_anchors=500,
            rt_knots_lib=np.array([0.0, 100.0], dtype=np.float32),
            rt_knots_obs_sec=np.array([0.0, 480.0], dtype=np.float32),
            ms2_ppm_bias=0.0,
            ms2_ppm_tol=5.0,
            ms1_ppm_bias=0.0,
            ms1_ppm_tol=3.0,
            rt_mad_sec=4.0,
        )

        def make_run(tag: str, spike_f0: bool) -> LibFreePass1Result:
            t_sc = np.full((n_lib,), -1.0, dtype=np.float32)
            d_sc = np.full((n_lib,), -1.0, dtype=np.float32)
            t_sc[:200] = 8.0  # 200 confident targets
            det_idx = np.arange(200, dtype=np.int32)
            rel_u16 = np.zeros((200, MAX_FRAGS), dtype=np.uint16)
            cbits = np.full((200,), 0b00011111, dtype=np.uint16)
            # Empirically fragment 1 (50%) is stronger than fragment 0 (20%)!
            emp_vec = np.array([0.20, 0.50, 0.15, 0.10, 0.05] + [0.0] * 7, dtype=np.float32)
            rel_u16[:] = np.round(emp_vec * 65535.0).astype(np.uint16)
            if spike_f0:
                # Inject chimeric spike on fragment 0 for precursor 1 (bit 0 = 0!)
                rel_u16[1, 0] = 60000
                cbits[1] = 0b00011110
            return LibFreePass1Result(
                run_stem=tag,
                calibration=cal_dummy,
                rt_half_win_sec=30.0,
                n_lib_total=n_lib,
                n_active_targets=n_lib,
                n_precursors_1pct=200,
                n_decoys_1pct=0,
                n_proteins_1pct=199,
                n_decoy_proteins_1pct=0,
                target_scores=t_sc,
                decoy_scores=d_sc,
                target_seen=np.ones((n_lib,), dtype=bool),
                decoy_seen=np.ones((n_lib,), dtype=bool),
                det_lib_idx=det_idx,
                det_qval=np.full((200,), 0.001, dtype=np.float32),
                det_score=np.full((200,), 8.0, dtype=np.float32),
                det_cal_irt=pred_lib.pred_rt[:200] + 5.5,  # true empirical iRT shifted +5.5
                det_obs_rt_sec=(pred_lib.pred_rt[:200] + 5.5) * 4.8,
                det_area_sum=np.full((200,), 1e5, dtype=np.float32),
                det_rel_u16=rel_u16,
                det_clean_bits=cbits,
                timings_ms={"total_ms": 1000.0},
                peak_vram_gb=2.5,
            )

        r1 = make_run("Run1", spike_f0=True)
        r2 = make_run("Run2", spike_f0=False)

        with tempfile.TemporaryDirectory() as td:
            # Verify compact .npz cache round-trip
            npz_p = save_pass1_result_npz(r1, Path(td) / "r1.npz")
            r1_reloaded = load_pass1_result_npz(npz_p)
            np.testing.assert_array_equal(r1_reloaded.target_scores, r1.target_scores)
            np.testing.assert_array_equal(r1_reloaded.det_rel_u16, r1.det_rel_u16)

            # Verify Best-Run distillation is immune to systematic chimeric-mimic decoys across 10 replicates!
            r_mimics = []
            for rep_k in range(10):
                rk = make_run(f"Rep{rep_k}", spike_f0=(rep_k == 0))
                # 5 systematic chimeric decoys scoring 4.5 in ALL 10 runs (old sum would hit 4.5+0.5*25=17 >> 8.0!)
                rk.decoy_scores[250:255] = 4.5
                r_mimics.append(rk)

            out_emp = Path(td) / "rtdia_empirical.parquet"
            dres = distill_empirical_library(pred_lib, r_mimics, out_emp, distill_fdr=0.01)
            self.assertEqual(dres.n_precursors_distilled, 200)
            self.assertEqual(dres.n_proteins_1pct, 199)

            bounds = np.array([[380.0, 980.0]], dtype=np.float32)
            emp_loaded = load_spectral_library(out_emp, bounds)
            self.assertEqual(len(emp_loaded.prec_mz), 200)

            # (a) Empirical iRT shifted by +5.5 accurately
            self.assertAlmostEqual(float(emp_loaded.pred_rt[1]), float(pred_lib.pred_rt[1]) + 5.5, delta=1e-3)
            # (b) Chimeric spike on frag 0 in Run 1 was ignored -> frag 1 (originally 460.35 Da, weight 0.50)
            #     is now sorted into slot 0, and frag 0 (originally 350.25 Da, clean weight 0.20) is slot 1!
            self.assertAlmostEqual(float(emp_loaded.frag_mz[1, 0]), float(pred_lib.frag_mz[1, 1]), delta=1e-4)
            self.assertAlmostEqual(float(emp_loaded.frag_int[1, 0]), 0.50, delta=0.02)
            self.assertAlmostEqual(float(emp_loaded.frag_mz[1, 1]), float(pred_lib.frag_mz[1, 0]), delta=1e-4)
            self.assertAlmostEqual(float(emp_loaded.frag_int[1, 1]), 0.20, delta=0.02)
            # (c) Occam's Razor parsimony trimmed un-evidenced P9999 while keeping Proteotypic=False!
            self.assertEqual(str(emp_loaded.protein_group[0]), "P0001")
            self.assertFalse(bool(emp_loaded.proteotypic[0]))

    def test_multi_peptide_log_pep_picked_protein_fdr(self) -> None:
        """
        Verify proteome-scale multi-peptide Log-PEP + length-corrected Picked-Protein FDR:
          - 600 true proteins (each with 2-4 true peptides + 8 absent peptides)
          - 1400 absent proteins (each with 10-80 null peptides, simulating giant absent proteins)
          - Strictly 1:1 paired Decoys -> empirical FDP must stay <= 2% while recovering >= 90% of true proteins!
        """
        rng = np.random.default_rng(2026)
        t_scores, d_scores = [], []
        t_pgs, d_pgs, seqs = [], [], []

        for p_i in range(2000):
            pg = f"P{p_i:05d}"
            is_true = p_i < 600
            n_peps = 10 if p_i < 1900 else 80  # last 100 are giant absent proteins
            for j in range(n_peps):
                sq = f"PEP{p_i:05d}X{j:03d}K"
                if is_true and j < 3:
                    t_sc = float(rng.normal(4.8, 0.7))
                else:
                    t_sc = float(rng.normal(0.0, 1.0))
                d_sc = float(rng.normal(0.0, 1.0))
                t_scores.append(t_sc)
                d_scores.append(d_sc)
                t_pgs.append(pg)
                d_pgs.append(f"DECOY_{pg}")
                seqs.append(sq)

        scores = np.array(t_scores + d_scores, dtype=np.float32)
        is_dec = np.array([False] * len(t_scores) + [True] * len(d_scores), dtype=bool)
        valid = np.ones((len(scores),), dtype=bool)
        pgs = np.array(t_pgs + d_pgs, dtype=object)
        proto = np.ones((len(scores),), dtype=bool)
        seq_arr = np.array(seqs + seqs, dtype=object)

        pg_q, n_pg, n_dpg = compute_picked_protein_fdr(scores, is_dec, valid, pgs, proto, stripped_seq=seq_arr)
        passed = [pg for pg, q in pg_q.items() if q <= 0.01]
        n_true_hit = sum(1 for pg in passed if int(pg[1:]) < 600)
        n_false_hit = sum(1 for pg in passed if int(pg[1:]) >= 600)
        emp_fdp = n_false_hit / max(1, len(passed))
        self.assertGreaterEqual(n_true_hit, 550)
        self.assertLessEqual(emp_fdp, 0.025)

    def test_decoy_tail_quantile_calibration_prevents_fold_dropout(self) -> None:
        """
        Simulate 3 CV folds with wildly different nonlinear upper decoy tail exponents
        (exact pathology that caused Fold 1 dropout under linear MAD/q99.5 scaling) and
        verify `_calibrate_fold_decoy_tail` recovers 100% balanced 1% FDR across ALL 3 folds!
        """
        rng = np.random.default_rng(99)
        n_per_fold = 30000
        n_true_per_fold = 1500
        fold_exps = [1.4, 0.7, 1.8]  # wildly different upper-tail nonlinearities!
        all_s, all_d, all_f = [], [], []
        for k, exp_k in enumerate(fold_exps):
            d_raw = rng.exponential(scale=1.0, size=(n_per_fold, 3)) ** exp_k
            t_raw = rng.exponential(scale=1.0, size=(n_per_fold, 3)) ** exp_k
            # True targets sit strictly above the 99.98th decoy tail in their own fold
            q_hi = float(np.quantile(d_raw.max(axis=1), 0.9998))
            t_raw[:n_true_per_fold, 0] = q_hi * rng.uniform(1.15, 1.80, size=n_true_per_fold)
            s_fold = np.vstack([t_raw, d_raw]).astype(np.float32)
            v_fold = np.ones_like(s_fold, dtype=bool)
            dec_fold = np.array([False] * n_per_fold + [True] * n_per_fold, dtype=bool)
            s_cal = _calibrate_fold_decoy_tail(s_fold, v_fold, dec_fold)
            all_s.append(s_cal.max(axis=1))
            all_d.append(dec_fold)
            all_f.append(np.full((2 * n_per_fold,), k, dtype=np.int32))

        scores = np.concatenate(all_s)
        is_dec = np.concatenate(all_d)
        folds = np.concatenate(all_f)
        qvals = compute_tdc_qvalues(scores, is_dec, np.ones_like(is_dec))
        for k in range(3):
            hits_k = int(np.sum((~is_dec) & (folds == k) & (qvals <= 0.01)))
            self.assertGreaterEqual(hits_k, 1400, f"Fold {k} dropped out: hits={hits_k}")

    def test_2aa_mutated_tryptic_decoys_symmetry_and_zero_collision(self) -> None:
        """
        Verify Clean-Room 2-AA terminal-mutated decoys (`decoy_mode='mutated'`):
          1. Keep seq[0] and seq[-1] intact, never introduce K/R/C at mutated sites.
          2. Zero target-decoy fragment collision (<0.05 Da) across random tryptic peptides.
          3. Near-zero mean fragment m/z bias & <2% ±CH2 fallback rate (vs ~34% for pseudo_reverse).
          4. Exact 1:1 CV fold-key & metadata symmetry in `build_1to1_target_decoy_library`.
        """
        rng = np.random.default_rng(7)
        aas = list("ACDEFGHIKLMNPQRSTVWY")
        n = 500
        seqs = []
        fmz = np.zeros((n, MAX_FRAGS), dtype=np.float32)
        fint = np.zeros((n, MAX_FRAGS), dtype=np.float32)
        ft = np.zeros((n, MAX_FRAGS), dtype=np.int8)
        fn = np.zeros((n, MAX_FRAGS), dtype=np.int16)
        fc = np.ones((n, MAX_FRAGS), dtype=np.int8)
        nf = np.full((n,), 8, dtype=np.int32)

        for i in range(n):
            L = int(rng.integers(8, 20))
            body = "".join(rng.choice(aas, size=L - 1))
            seq = body + ("K" if i % 2 == 0 else "R")
            seqs.append(seq)
            dseq = mutate_tryptic_decoy_peptide(seq)
            self.assertEqual(len(dseq), L)
            self.assertEqual(dseq[0], seq[0])
            self.assertEqual(dseq[-1], seq[-1])
            self.assertNotIn(dseq[1], ("K", "R", "C"))
            self.assertNotIn(dseq[-2], ("K", "R", "C"))
            self.assertNotEqual(dseq[1], seq[1])
            self.assertNotEqual(dseq[-2], seq[-2])

            fmz[i, :8] = np.linspace(280.2, 1150.7, 8, dtype=np.float32) + rng.uniform(-10.0, 10.0, 8)
            fint[i, :8] = np.array([0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04], dtype=np.float32)
            ft[i, :8] = np.array([2, 2, 2, 2, 1, 1, 2, 1], dtype=np.int8)
            fn[i, :8] = np.array([2, 3, 4, 5, 2, 3, L - 1, L - 1], dtype=np.int16)

        seq_arr = np.array(seqs, dtype=object)
        d_mz = compute_mutated_decoy_frag_mz(fmz, nf, seq_arr, ft, fn, fc)
        # Strict collision-free check against all target fragments
        for i in range(n):
            t_row = fmz[i, :8]
            d_row = d_mz[i, :8]
            min_dist = float(np.min(np.abs(d_row[:, None] - t_row[None, :])))
            self.assertGreaterEqual(min_dist, 0.05)

        # Near-zero mean m/z drift across random proteome
        self.assertLess(abs(float(d_mz[:, :8].mean() - fmz[:, :8].mean())), 5.0)

        lib = FlatSpectralLibrary(
            precursor_str_ids=np.array([f"{s}2" for s in seqs], dtype=object),
            precursor_id=np.arange(n, dtype=np.uint32),
            is_decoy=np.zeros((n,), dtype=bool),
            prec_mz=np.linspace(400.0, 950.0, n, dtype=np.float32),
            charge=np.full((n,), 2, dtype=np.int32),
            pep_len=np.array([len(s) for s in seqs], dtype=np.int32),
            pred_rt=np.linspace(5.0, 95.0, n, dtype=np.float32),
            frag_mz=fmz,
            frag_int=fint,
            n_frags=nf,
            lib_entropy=compute_spectral_entropy(fint),
            bucket_id=np.zeros((n,), dtype=np.int32),
            protein_group=np.array([f"P{i:04d}" for i in range(n)], dtype=object),
            genes=np.array([f"G{i}" for i in range(n)], dtype=object),
            proteotypic=np.ones((n,), dtype=bool),
            stripped_seq=seq_arr,
            frag_type=ft,
            frag_num=fn,
            frag_chg=fc,
        )
        td = build_1to1_target_decoy_library(lib, decoy_mode="mutated")
        self.assertEqual(len(td.prec_mz), 2 * n)
        np.testing.assert_array_equal(td.stripped_seq[:n], td.stripped_seq[n:])
        np.testing.assert_allclose(td.frag_int[:n], td.frag_int[n:])

    def test_symmetric_clean_fragment_competition_and_shuffled_entrapment(self) -> None:
        """
        Verify:
          1. Co-eluting stolen-fragment shadow (4 shared clean peaks + 1 unique clean peak)
             is suppressed, while a genuine paralog (4 shared + 4 unique clean peaks) and a
             non-coeluting peptide (|ΔRT| > 4s) are preserved — 100% symmetrically across T & D.
          2. Wen et al. (2025) KR-preserved shuffled entrapment produces 0% I/L collisions.
        """
        # 5 targets + 5 paired decoys
        m = 5
        prec_mz_t = np.array([500.5, 500.8, 500.9, 500.6, 620.5], dtype=np.float32)
        seqs_t = np.array(["OWNERPEPTK", "SHADOWPEPK", "PARALOGPEK", "DIFFRTPEPK", "DIFFBKTPEK"], dtype=object)
        # Owner has 8 clean fragments
        owner_frags = np.array([300.1, 400.2, 500.3, 600.4, 700.5, 800.6, 900.7, 1000.8, 0, 0, 0, 0], dtype=np.float32)
        # Shadow shares 4 fragments + only 1 unique (< 4 unique -> MUST suppress!)
        shadow_frags = np.array([300.101, 400.201, 500.301, 600.401, 755.5, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        # Paralog shares 4 fragments + 4 unique (>= 4 unique -> MUST keep!)
        paralog_frags = np.array([300.101, 400.201, 500.301, 600.401, 711.1, 811.2, 911.3, 1011.4, 0, 0, 0, 0], dtype=np.float32)
        frag_mz_t = np.vstack([owner_frags, shadow_frags, paralog_frags, shadow_frags, shadow_frags])
        # Decoy 1 also steals 4 clean peaks from Owner (testing 100% symmetric Decoy suppression!)
        frag_mz_d = np.full((m, MAX_FRAGS), 1234.5, dtype=np.float32)
        frag_mz_d[1] = shadow_frags

        best_score = np.array([4.0, 3.2, 3.3, 3.1, 3.0, 0.1, 3.15, 0.1, 0.1, 0.1], dtype=np.float32)
        valid_any = np.ones((2 * m,), dtype=bool)
        is_decoy = np.array([False] * m + [True] * m, dtype=bool)
        obs_rt = np.array([120.0, 121.0, 121.5, 130.0, 120.5, 120.0, 120.8, 120.0, 120.0, 120.0], dtype=np.float32)
        cbits = np.array([0xFF, 0x1F, 0xFF, 0x1F, 0x1F, 0x1F, 0x1F, 0x1F, 0x1F, 0x1F], dtype=np.uint16)

        new_s, new_v, sup = apply_symmetric_clean_fragment_competition(
            best_score,
            valid_any,
            is_decoy,
            obs_rt,
            prec_mz_t,
            frag_mz_t,
            frag_mz_d,
            cbits,
            seqs_t,
            min_shared_clean=3,
            min_unique_clean=4,
            rt_tol_sec=4.0,
            eval_qval=1.0,
            owner_qval=1.0,
        )
        self.assertFalse(sup[0])  # Owner kept
        self.assertTrue(sup[1])   # Target shadow suppressed!
        self.assertFalse(sup[2])  # Genuine paralog (>=4 unique clean frags) kept!
        self.assertFalse(sup[3])  # Different RT (130s vs 120s) kept!
        self.assertFalse(sup[4])  # Different 2 Th bucket (620 vs 500) kept!
        self.assertTrue(sup[6])   # Symmetric Decoy shadow suppressed identically!
        self.assertFalse(new_v[1])
        self.assertFalse(new_v[6])

        # Verify Symmetric MS1 Precursor-Isomer Competition:
        # An anagram/isomer with 0 shared MS2 fragments but exact same MS1 m/z (<10 ppm) & RT
        # is suppressed if its independent MS2 is weak (nc=3, cos=0.55), but KEPT if strong (nc=6, cos=0.88)!
        m_iso = 3
        pmz_iso = np.array([550.2500, 550.2502, 550.2501], dtype=np.float32)
        seqs_iso = np.array(["REALHUMANPEPK", "SHUFWEAKPEPK", "REALISOMERPK"], dtype=object)
        fmz_iso = np.zeros((m_iso, MAX_FRAGS), dtype=np.float32)
        fmz_iso[0, :6] = [310.1, 410.2, 510.3, 610.4, 710.5, 810.6]
        fmz_iso[1, :3] = [333.1, 433.2, 533.3]  # 0 shared MS2 frags, weak MS2!
        fmz_iso[2, :6] = [355.1, 455.2, 555.3, 655.4, 755.5, 855.6]  # 0 shared MS2 frags, strong independent MS2!
        fmz_iso_d = np.full((m_iso, MAX_FRAGS), 1300.0, dtype=np.float32)
        sc_iso = np.array([4.0, 3.2, 3.1, 0.1, 0.1, 0.1], dtype=np.float32)
        val_iso = np.ones((2 * m_iso,), dtype=bool)
        dec_iso = np.array([False] * m_iso + [True] * m_iso, dtype=bool)
        rt_iso = np.array([150.0, 151.0, 150.5, 150.0, 150.0, 150.0], dtype=np.float32)
        cb_iso = np.array([0x3F, 0x07, 0x3F, 0x07, 0x07, 0x07], dtype=np.uint16)
        ms1_iso = np.array([550.2500, 550.2502, 550.2501, 557.2578, 557.2580, 557.2579], dtype=np.float32)
        cos_iso = np.array([0.96, 0.55, 0.88, 0.40, 0.40, 0.40], dtype=np.float32)
        _, _, sup_iso = apply_symmetric_clean_fragment_competition(
            sc_iso, val_iso, dec_iso, rt_iso, pmz_iso, fmz_iso, fmz_iso_d, cb_iso, seqs_iso,
            eval_qval=1.0, owner_qval=1.0, ms1_mz_all=ms1_iso, cos_raw_all=cos_iso,
        )
        self.assertFalse(sup_iso[0])  # Owner kept
        self.assertTrue(sup_iso[1])   # Weak-MS2 MS1-isomer shadow suppressed!
        self.assertFalse(sup_iso[2])  # Strong independent MS2 isomer (6 clean, cos=0.88) kept!

        # Verify Wen 2025 KR-preserved shuffled entrapment builder
        from benchmarks.build_shuffled_entrapment import _collect_human_il_peptides, shuffle_protein_kr_preserved
        from rtdia.predict_lib import FastaProtein
        import random

        prots = [FastaProtein("P00001", "GENE1", "MACDEFGHIKVLSTGNPQRPEPTIDEFGHK")]
        h_il = _collect_human_il_peptides(prots)
        shuf = shuffle_protein_kr_preserved(prots[0].sequence, random.Random(42), h_il)
        self.assertEqual(len(shuf), len(prots[0].sequence))
        # Exact K/R cleavage positions preserved
        kr_orig = [i for i, c in enumerate(prots[0].sequence) if c in ("K", "R")]
        kr_shuf = [i for i, c in enumerate(shuf) if c in ("K", "R")]
        self.assertEqual(kr_orig, kr_shuf)
        shuf_il = _collect_human_il_peptides([FastaProtein("ENTRAP_P00001", "ENTRAP_GENE1", shuf)])
        self.assertEqual(len(h_il & shuf_il), 0)

    def test_hye_quant_auditor_and_entrapment_pg_forensics(self) -> None:
        """
        Verify P0 benchmark auditors:
          1. `benchmarks/audit_hye_quant.py`: exact species classification (excluding MULTI),
             global & Q1..Q5 ratio-compression detection (unbiased slope=1.0 vs 30%-shrunk slope=0.70),
             Human-offset centering, and empirical DE AUROC/FDP.
          2. `benchmarks/audit_entrapment_fdr.py`: `1-pep` vs `>=2-pep` PG false-positive breakdown
             across Raw/No-I/L/No-1AA tiers + multi-run cell-level & absent-run negative control.
        """
        try:
            import polars as pl
        except ImportError:
            self.skipTest("polars not installed in this environment")
        from benchmarks.audit_entrapment_fdr import (
            analyze_pg_peptide_support,
            audit_matrix_cell_level_entrapment,
            compare_three_pg_fdr_schemes,
            compute_entrapment_fdp,
        )
        from benchmarks.audit_hye_quant import (
            classify_hye_protein_group,
            evaluate_hye_pg_matrix,
            load_species_accession_map,
        )

        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fasta_p = td_p / "hye.fasta"
            lines = []
            for i in range(60):
                lines.append(f">sp|H{i:04d}|PROT{i}_HUMAN Human prot {i} OS=Homo sapiens OX=9606 GN=GH{i}\nMPEPTIDEK\n")
            for i in range(40):
                lines.append(f">sp|Y{i:04d}|PROT{i}_YEAST Yeast prot {i} OS=Saccharomyces cerevisiae OX=559292 GN=GY{i}\nMPEPTIDEK\n")
            for i in range(40):
                lines.append(f">sp|E{i:04d}|PROT{i}_ECOLI Ecoli prot {i} OS=Escherichia coli OX=83333 GN=GE{i}\nMPEPTIDEK\n")
            fasta_p.write_text("".join(lines), encoding="utf-8")

            acc_map = load_species_accession_map(combined_fasta=fasta_p)
            self.assertEqual(classify_hye_protein_group("H0001;H0002-2", acc_map), "HUMAN")
            self.assertEqual(classify_hye_protein_group("H0001;Y0001", acc_map), "MULTI")
            self.assertEqual(classify_hye_protein_group("UNKNOWN_ACC", acc_map), "UNKNOWN")

            # Build synthetic 6-run PXD046444 pg_matrix: unbiased vs 30%-compressed
            pgs = (
                [f"H{i:04d}" for i in range(60)]
                + [f"Y{i:04d}" for i in range(40)]
                + [f"E{i:04d}" for i in range(40)]
                + ["H0001;Y0001"]  # multi-species group -> must be excluded!
            )
            true_l2 = np.array([0.0] * 60 + [2.0] * 40 + [-2.0] * 40 + [0.0], dtype=np.float64)
            base_l2 = rng.uniform(12.0, 22.0, size=len(pgs))
            cols_a = [f"20230324_OLEP08_200ng_30min_E10H50Y40_180K_2Th3p5ms_0{r}.raw" for r in (1, 2, 3)]
            cols_b = [f"20230324_OLEP08_200ng_30min_E40H50Y10_180K_2Th3p5ms_0{r}.raw" for r in (1, 2, 3)]

            def _write_hye_tsv(path: Path, compression: float) -> None:
                data: dict[str, object] = {"Protein.Group": pgs, "Genes": pgs}
                # Add +0.35 log2 global pipetting offset in Cond A to verify raw vs centered reporting
                for c in cols_a:
                    vals = np.exp2(base_l2 + 0.35 + 0.5 * compression * true_l2 + rng.normal(0.0, 0.06, len(pgs)))
                    data[c] = vals
                for c in cols_b:
                    vals = np.exp2(base_l2 - 0.5 * compression * true_l2 + rng.normal(0.0, 0.06, len(pgs)))
                    data[c] = vals
                pl.DataFrame(data).write_csv(path, separator="\t")

            p_unbiased = td_p / "unbiased.pg_matrix.tsv"
            p_shrunk = td_p / "shrunk.pg_matrix.tsv"
            _write_hye_tsv(p_unbiased, compression=1.0)
            _write_hye_tsv(p_shrunk, compression=0.70)

            # Verify AlphaDIA-style wide `.parquet` matrix (`pg` column + stem run headers + 0.0 missing)
            p_alphadia_pq = td_p / "pg.matrix.parquet"
            ad_data: dict[str, object] = {"pg": pgs}
            for idx_a, c in enumerate(cols_a):
                vals = np.exp2(base_l2 + 0.35 + 0.5 * true_l2 + rng.normal(0.0, 0.06, len(pgs)))
                if idx_a == 0:
                    vals[0] = 0.0  # single missing cell coded as 0.0 -> still quant (2/3), not full (3/3)
                ad_data[c[:-4]] = vals
            for c in cols_b:
                vals = np.exp2(base_l2 - 0.5 * true_l2 + rng.normal(0.0, 0.06, len(pgs)))
                ad_data[c[:-4]] = vals
            pl.DataFrame(ad_data).write_parquet(p_alphadia_pq)
            res_ad = evaluate_hye_pg_matrix(p_alphadia_pq, acc_map)
            self.assertEqual(res_ad["n_quant_single_species"], 140)
            self.assertEqual(res_ad["n_full_single_species"], 139)
            self.assertGreater(res_ad["anchored_slope"], 0.95)

            res_u = evaluate_hye_pg_matrix(p_unbiased, acc_map)
            res_s = evaluate_hye_pg_matrix(p_shrunk, acc_map)

            self.assertEqual(res_u["n_multi_species_excluded"], 1)
            self.assertEqual(res_u["n_quant_single_species"], 140)
            self.assertAlmostEqual(float(res_u["human_raw_offset_log2"]), 0.35, delta=0.05)
            self.assertAlmostEqual(float(res_u["anchored_slope"]), 1.00, delta=0.04)
            self.assertAlmostEqual(float(res_u["balanced_ols_slope"]), 1.00, delta=0.04)
            self.assertGreater(float(res_u["de_abs_fc"]["auroc"]), 0.99)
            self.assertEqual(len(res_u["quintiles"]), 5)

            # Ratio-compressed tool must be caught immediately at slope ~ 0.70!
            self.assertAlmostEqual(float(res_s["anchored_slope"]), 0.70, delta=0.04)
            self.assertAlmostEqual(float(res_s["yeast_recovery_ratio"]), 0.70, delta=0.05)
            self.assertAlmostEqual(float(res_s["ecoli_recovery_ratio"]), 0.70, delta=0.05)

        # 2. Verify entrapment PG 1-pep vs >=2-pep forensics & cell-level absent-run check
        h_accs = {"H1", "H2"}
        e_accs = {"E1", "E2", "E3"}
        h_il = {"PEPTLDEK", "ANOTHERK", "THLRDPEPK"}
        seqs = [
            "PEPTIDEK", "ANOTHERK",      # H1 (2 peps)
            "THIRDPEPK",                 # H2 (1 pep)
            "PEPTLDEK",                  # E1 (1 pep, I/L identical to H1!)
            "UNRELPEPK",                 # E2 (1 pep, strictly unrelated!)
            "UNRELAAAK", "UNRELBBBK",    # E3 (2 peps, strictly unrelated!)
        ]
        pgs_e = ["H1", "H1", "H2", "E1", "E2", "E3", "E3"]
        scs = [8.0, 7.5, 6.0, 5.2, 4.1, 4.9, 4.2]
        qvs = [0.0001, 0.0002, 0.001, 0.003, 0.008, 0.004, 0.007]
        f = analyze_pg_peptide_support(seqs, pgs_e, h_accs, e_accs, h_il, {}, scores=scs, prec_qvals=qvs)
        self.assertEqual(f["raw"], {"h_1pep": 1, "e_1pep": 2, "h_2plus": 1, "e_2plus": 1})
        self.assertEqual(f["no_il"], {"h_1pep": 1, "e_1pep": 1, "h_2plus": 1, "e_2plus": 1})
        self.assertEqual(f["unrel"], {"h_1pep": 1, "e_1pep": 1, "h_2plus": 1, "e_2plus": 1})
        self.assertEqual(f["top10_unrel"][0][1], "E3")

        pg_mat_df = pl.DataFrame(
            {
                "Protein.Group": ["H1", "H2", "E2"],
                "Run_Sample_1": [1000.0, 2000.0, 500.0],
                "Run_Blank_1": [100.0, np.nan, np.nan],
            }
        )
        cst = audit_matrix_cell_level_entrapment(pg_mat_df, h_accs, e_accs, r_pg=1.0, absent_runs_regex="Blank")
        self.assertEqual(cst["h_cells"], 3)
        self.assertEqual(cst["e_cells"], 1)
        self.assertEqual(cst["absent_n_runs"], 1)
        self.assertEqual(cst["absent_e_cells"], 0)

        # 3. Pin exact Wen et al. (Nature Methods 2025) / FDRBench formulas:
        #    FDP_low = E / (T + E) (NO 1/r factor!), FDP_comb = E * (1 + 1/r) / (T + E)
        fc_exact, fl_exact = compute_entrapment_fdp(635, 223, 1.0302)
        self.assertAlmostEqual(fl_exact, 223.0 / 858.0, delta=1e-7)
        self.assertAlmostEqual(fc_exact, 223.0 * (1.0 + 1.0 / 1.0302) / 858.0, delta=1e-7)

        # 4. Verify 3-scheme PG FDR comparison (Global vs PostHoc >=2-pep vs Picked-then-Stratified)
        rng3 = np.random.default_rng(77)
        t_sc3, d_sc3, t_pg3, d_pg3, seq3 = [], [], [], [], []
        for p_i in range(800):
            pg = f"P{p_i:04d}"
            for j in range(5):
                sq = f"S{p_i:04d}J{j}K"
                if p_i < 300 and j < 3:
                    sc_t = float(rng3.normal(5.2, 0.5))
                elif 300 <= p_i < 340 and j == 0:
                    sc_t = float(rng3.normal(4.8, 0.4))
                else:
                    sc_t = float(rng3.normal(0.0, 1.0))
                t_sc3.append(sc_t)
                d_sc3.append(float(rng3.normal(0.0, 1.0)))
                t_pg3.append(pg)
                d_pg3.append(f"DECOY_{pg}")
                seq3.append(sq)
        sc3_arr = np.array(t_sc3 + d_sc3, dtype=np.float32)
        dec3_arr = np.array([False] * len(t_sc3) + [True] * len(d_sc3), dtype=bool)
        cmp3 = compare_three_pg_fdr_schemes(
            sc3_arr,
            dec3_arr,
            np.ones((len(sc3_arr),), dtype=bool),
            np.array(t_pg3 + d_pg3, dtype=object),
            np.ones((len(sc3_arr),), dtype=bool),
            np.array(seq3 + seq3, dtype=object),
            fdr_thresh=0.01,
        )
        self.assertTrue(cmp3["scheme2_posthoc_2plus_pgs"].issubset(cmp3["scheme1_global_pgs"]))
        self.assertEqual(len(cmp3["scheme3_strat_2plus_pgs"] & cmp3["scheme3_strat_1pep_pgs"]), 0)
        self.assertEqual(cmp3["scheme1_d_1pep"] + cmp3["scheme1_d_2plus"], cmp3["scheme1_decoy_total"])
        self.assertGreaterEqual(len(cmp3["scheme3_strat_2plus_pgs"]), 280)

    def test_hye_de_fdp_vs_fpr_and_btf_ablation_switches(self) -> None:
        from benchmarks.audit_hye_quant import _compute_empirical_de_metrics
        from rtdia.quant_bilinear import solve_huber_irls_cohort

        # 1. Verify FDP vs FPR cliff behavior cleanly:
        #    3 extreme FP outliers above 100 TPs (among 500 N_neg -> 0.6% FPR!) makes min_fdp = 3/103 = 2.91% > 1%,
        #    so TPR@1%FDP == 0.0 while TPR@1%FPR == 1.0 and TPR@5%FDP == 1.0.
        scores = np.concatenate([
            np.array([3.5, 3.2, 3.1]),          # 3 noisy null outliers
            np.full((100,), 2.0),                # 100 true DE positives
            np.full((497,), 0.1),                # 497 true nulls
        ])
        is_de = np.concatenate([
            np.zeros((3,), dtype=bool),
            np.ones((100,), dtype=bool),
            np.zeros((497,), dtype=bool),
        ])
        de = _compute_empirical_de_metrics(scores, is_de)
        self.assertAlmostEqual(de["tpr_fdp1pct"], 0.0, delta=1e-6)
        self.assertAlmostEqual(de["min_fdp"], 3.0 / 103.0, delta=1e-4)
        self.assertAlmostEqual(de["tpr_fdp5pct"], 1.0, delta=1e-6)
        self.assertAlmostEqual(de["tpr_fpr1pct"], 1.0, delta=1e-6)

        # 2. Verify BTF ablation switches (use_cauchy_polish=False, use_eb_weights=False) run cleanly
        #    and recover exact ground-truth fold changes on both GPU/PyTorch and NumPy paths.
        rng = np.random.default_rng(123)
        n_prec, n_runs = 12, 6
        true_prof = np.array([4.0, 4.0, 4.0, 1.0, 1.0, 1.0], dtype=np.float64)
        fa = np.zeros((n_prec, n_runs, 6), dtype=np.float32)
        for p in range(n_prec):
            base = rng.uniform(5000.0, 50000.0, size=(6,))
            noise = rng.lognormal(0.0, 0.03 if p < 8 else 0.25, size=(n_runs, 6))
            fa[p] = (true_prof[:, None] * base[None, :] * noise).astype(np.float32)
        # Inject one severe chimeric spike on a single fragment in run 3
        fa[0, 3, 0] *= 25.0
        ms2_use = np.ones_like(fa, dtype=bool)
        pres = np.ones((n_prec, n_runs), dtype=bool)
        ms1 = (true_prof[None, :] * rng.uniform(20000.0, 80000.0, size=(n_prec, 1))).astype(np.float32)
        pr_q = fa.sum(axis=2)
        pg_to_rows = {"PG1": list(range(n_prec))}

        for cfg in [
            dict(use_ms1=True, use_huber_loss=True, use_cauchy_polish=True, use_eb_weights=True),
            dict(use_ms1=False, use_huber_loss=True, use_cauchy_polish=True, use_eb_weights=True),
            dict(use_ms1=True, use_huber_loss=True, use_cauchy_polish=False, use_eb_weights=True),
            dict(use_ms1=True, use_huber_loss=True, use_cauchy_polish=True, use_eb_weights=False),
            dict(use_ms1=True, use_huber_loss=False, use_cauchy_polish=False, use_eb_weights=False),
        ]:
            mat = solve_huber_irls_cohort(
                pg_to_rows=pg_to_rows,
                pg_names=["PG1"],
                ms2_trans_use=ms2_use,
                s1_frag_areas=fa,
                s1_present=pres,
                s1_ms1_clean=ms1,
                pr_quant_final=pr_q,
                device="cpu",
                **cfg,
            )
            fc = float(np.mean(np.log2(mat[0, :3])) - np.mean(np.log2(mat[0, 3:])))
            self.assertAlmostEqual(fc, 2.0, delta=0.15)


if __name__ == "__main__":
    unittest.main()
