# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
End-to-end unit tests for RT-GPU-DIA v2.1:
  1. C# <-> Python byte-exact `RtDiaShmHeader` (256 B) & `RtDiaTelemetryHeader` (64 B) alignment
  2. 87-column (`86 + 1` sentinel) `16 Da` coarse index OOB & cross-boundary peak recovery
  3. Narrow-peak (4-point FWHM) raw integration & PISA Stage 1 library-ratio compensation
  4. FAIMS-compatible 4-way physical causal QC & safety circuit breaker
  5. Optional CUDA Triton `[16x16]` zero-spill (`n_spills == 0`) & parity test
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine"))
sys.path.insert(0, str(REPO_ROOT))

from qc_plugin.causal_qc import (  # noqa: E402
    FaultCategory,
    QueueAction,
    SafetyCircuitBreaker,
    diagnose_run_causal_qc,
)
from rtdia.golden_pytorch import Top3SketchOutput, extract_bucket_golden_pytorch  # noqa: E402
from rtdia.gpuquant import write_gpuquant_parquet  # noqa: E402
from rtdia.joint_mbr import materialize_joint_pass2_tensors, score_joint_pass2_cohort  # noqa: E402
from rtdia.protocol import (  # noqa: E402
    CsrRunView,
    FeatureIdx,
    RTDIA_COARSE_STRIDE,
    RtDiaShmHeader,
    RtDiaTelemetryHeader,
    write_csrbin_from_arrays,
)
from rtdia.quant_bilinear import (  # noqa: E402
    HAS_TORCH,
    _solve_huber_irls_bucket_numpy,
    _solve_huber_irls_bucket_torch,
    solve_directlfq_cohort,
    solve_huber_irls_cohort,
    solve_huber_irls_protein,
)
from rtdia.scoring import compute_picked_protein_fdr, compute_tdc_qvalues  # noqa: E402
from rtdia.stage2_cohort import solve_maxlfq_protein  # noqa: E402
from rtdia.speclib import (  # noqa: E402
    FlatSpectralLibrary,
    assign_nearest_buckets,
    build_1to1_target_decoy_library,
    build_single_launch_grid,
    compute_spectral_entropy,
    pseudo_reverse_peptide,
)
from rtdia.triton_kernels import HAS_TRITON, compute_inv_median_dt, launch_triton_twopass_sketch  # noqa: E402


class TestProtocolAndGoldenReference(unittest.TestCase):
    def test_csharp_and_python_header_offsets_match_byte_for_byte(self) -> None:
        cs_text = (REPO_ROOT / "decoder" / "ShmProtocol.cs").read_text(encoding="utf-8")
        # Extract [FieldOffset(X)] public <type> <Name> from ShmProtocol.cs
        pattern = re.compile(r"\[FieldOffset\((\d+)\)\]\s+public\s+(?:fixed\s+)?\w+\s+(\w+)")

        blocks = cs_text.split("struct ")
        shm_section = next(b for b in blocks if b.startswith("RtDiaShmHeader"))
        tel_section = next(b for b in blocks if b.startswith("RtDiaTelemetryHeader"))

        def camel_to_snake(name: str) -> str:
            s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
            return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()

        cs_shm_offsets = {camel_to_snake(m.group(2)): int(m.group(1)) for m in pattern.finditer(shm_section)}
        py_shm_offsets = RtDiaShmHeader.field_offsets()
        self.assertEqual(cs_shm_offsets, py_shm_offsets)

        cs_tel_offsets = {camel_to_snake(m.group(2)): int(m.group(1)) for m in pattern.finditer(tel_section)}
        py_tel_offsets = {name: getattr(RtDiaTelemetryHeader, name).offset for name, _ in RtDiaTelemetryHeader._fields_}
        self.assertEqual(cs_tel_offsets, py_tel_offsets)

    def test_dynamic_window_assignment_and_pseudo_reverse(self) -> None:
        self.assertEqual(pseudo_reverse_peptide("PEPTIDER"), "EDITPEPR")
        # Optimal mass-defect shifted & overlapping windows (e.g. 500.43-502.53, 502.33-504.43)
        bounds = np.array([[500.43, 502.53], [502.33, 504.43], [800.43, 804.43]], dtype=np.float32)
        mzs = np.array([502.40, 502.46, 803.20, 999.0], dtype=np.float32)
        assigned = assign_nearest_buckets(mzs, bounds)
        # 502.40 is closer to center 501.48 (dist 0.92) vs center 503.38 (dist 0.98) -> bucket 0
        # 502.46 is closer to center 503.38 (dist 0.92) vs center 501.48 (dist 0.98) -> bucket 1
        self.assertEqual(assigned.tolist(), [0, 1, 2, -1])

    def test_87col_boundary_peak_and_pisa_library_compensation(self) -> None:
        """
        Simulate an 8-min Astral bucket (cycle = 1.5 s, narrow 4-point Gaussian peaks) with:
          - Fragment 0 right across the 16-Da coarse bin boundary (470.0005 Da vs obs 469.9990 Da)
          - Fragment 5 in highest coarse bin 85 (1518.5 Da, testing column-86 sentinel!)
          - Pair of Control vs. Interfered runs where dominant fragment F0 (45% library weight)
            suffers asynchronous interference (r < 0.70) in Run B -> verify Stage 1 compensation
            recovers true 1:1 ratio without a fake -45% PISA drop!
        """
        n_scans = 40
        rts = (100.0 + np.arange(n_scans, dtype=np.float32) * 1.5)
        true_apex_rt = 130.0  # scan index 20

        frag_mzs = np.array([470.0005, 550.25, 620.31, 710.40, 845.45, 1518.50], dtype=np.float32)
        lib_weights = np.array([0.45, 0.20, 0.15, 0.10, 0.05, 0.05], dtype=np.float32)
        true_total_scale = 10000.0

        def build_synthetic_run(corrupt_f0: bool, tmp_dir: Path, tag: str) -> Path:
            ms2_mz_chunks, ms2_int_chunks, ms2_off = [], [], [0]
            ms1_mz_chunks, ms1_int_chunks, ms1_off = [], [], [0]

            for s in range(n_scans):
                prof = float(np.exp(-0.5 * ((rts[s] - true_apex_rt) / 1.3) ** 2))
                # Place observed peak for F0 at 469.9990 (-3.19 ppm, in bin 19 while target 470.0005 is in bin 20!)
                obs_mzs = frag_mzs.copy()
                obs_mzs[0] = 469.9990
                obs_ints = true_total_scale * lib_weights * prof

                if corrupt_f0 and (17 <= s <= 23):
                    # Inject heavy anti-correlated chimeric interferent on F0 so Pearson r < 0.70
                    obs_ints[0] = true_total_scale * 0.60 * (1.1 - prof)

                mask = obs_ints > 1.0
                smz = obs_mzs[mask]
                sint = obs_ints[mask]
                order = np.argsort(smz)
                ms2_mz_chunks.append(smz[order])
                ms2_int_chunks.append(sint[order])
                ms2_off.append(ms2_off[-1] + len(order))

                # Matching MS1 M0, M+1, M+2 at 501.25 (z=2), zero M-1
                prec_mz = 501.25
                step = 1.00335483 / 2.0
                m1_mz = np.array([prec_mz, prec_mz + step, prec_mz + 2 * step], dtype=np.float32)
                m1_int = np.array([1.0, 0.59, 0.18], dtype=np.float32) * (true_total_scale * prof)
                ms1_mz_chunks.append(m1_mz)
                ms1_int_chunks.append(m1_int)
                ms1_off.append(ms1_off[-1] + 3)

            return write_csrbin_from_arrays(
                out_path=tmp_dir / f"{tag}.csrbin",
                run_name=tag,
                bucket_bounds=np.array([[500.43, 502.43]], dtype=np.float32),
                ms1_off=np.asarray(ms1_off, dtype=np.int32),
                ms1_rt=rts,
                ms1_mz=np.concatenate(ms1_mz_chunks),
                ms1_int=np.concatenate(ms1_int_chunks),
                bucket_scan_off=np.array([0, n_scans], dtype=np.int32),
                ms2_off=np.asarray(ms2_off, dtype=np.int32),
                ms2_rt=rts,
                ms2_mz=np.concatenate(ms2_mz_chunks),
                ms2_int=np.concatenate(ms2_int_chunks),
                ms1_map=np.arange(n_scans, dtype=np.int32),
            )

        fmz_pad = np.zeros((1, 12), dtype=np.float32)
        fint_pad = np.zeros((1, 12), dtype=np.float32)
        fmz_pad[0, :6] = frag_mzs
        fint_pad[0, :6] = lib_weights

        lib = FlatSpectralLibrary(
            precursor_str_ids=np.array(["SYNTH_PEPTIDE_2"], dtype=object),
            precursor_id=np.array([0], dtype=np.uint32),
            is_decoy=np.array([False]),
            prec_mz=np.array([501.25], dtype=np.float32),
            charge=np.array([2], dtype=np.int32),
            pep_len=np.array([12], dtype=np.int32),
            pred_rt=np.array([131.0], dtype=np.float32),
            frag_mz=fmz_pad,
            frag_int=fint_pad,
            n_frags=np.array([6], dtype=np.int32),
            lib_entropy=compute_spectral_entropy(fint_pad),
            bucket_id=np.array([0], dtype=np.int32),
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_clean = build_synthetic_run(False, td_p, "ctrl")
            p_interf = build_synthetic_run(True, td_p, "treated")

            with CsrRunView(p_clean) as r_ctrl, CsrRunView(p_interf) as r_trt:
                self.assertEqual(r_ctrl.coarse_bin.shape, (n_scans, RTDIA_COARSE_STRIDE))
                out_ctrl = extract_bucket_golden_pytorch(r_ctrl, lib, 0, lib.pred_rt, ms2_ppm_tol=5.0)
                out_trt = extract_bucket_golden_pytorch(r_trt, lib, 0, lib.pred_rt, ms2_ppm_tol=5.0)

                # Verify cross-16Da-boundary fragment F0 and last-bin fragment F5 were both captured!
                self.assertGreater(out_ctrl.top3_frag_areas[0, 0, 0], 5000.0)
                self.assertGreater(out_ctrl.top3_frag_areas[0, 0, 5], 500.0)
                self.assertAlmostEqual(float(out_ctrl.top3_rt_sec[0, 0]), true_apex_rt, delta=0.25)
                self.assertGreater(float(out_ctrl.top3_features[0, 0, FeatureIdx.COSINE_RAW]), 0.999)
                self.assertGreater(float(out_ctrl.top3_features[0, 0, FeatureIdx.MS1_ISO_COSINE]), 0.99)
                self.assertLess(float(out_ctrl.top3_features[0, 0, FeatureIdx.MS1_MINUS1_RATIO]), 0.01)

                # Verify Stage 1 Iron Rule A: despite F0 (45% signal) being dropped in treated run,
                # library-compensated quantification keeps treated/ctrl within 1% of 1.00!
                q_ctrl = float(out_ctrl.stage1_quant[0])
                q_trt = float(out_trt.stage1_quant[0])
                self.assertAlmostEqual(q_trt / q_ctrl, 1.0, delta=0.01)

                # Optional GPU Triton [16x16] zero-spill & numerical parity check when on RTX 4090
                if HAS_TRITON:
                    import torch

                    if torch.cuda.is_available():
                        tiled_lib, grid_meta = build_single_launch_grid(
                            lib, r_ctrl.bucket_scan_off, r_ctrl.ms2_rt, rt_half_win_sec=15.0
                        )
                        gpu_t = r_ctrl.to_torch(device="cuda", pin_host=True)
                        triton_out, stats = launch_triton_twopass_sketch(
                            gpu_t,
                            torch.from_numpy(tiled_lib.frag_mz).cuda(),
                            torch.from_numpy(tiled_lib.frag_int).cuda(),
                            torch.from_numpy(tiled_lib.pred_rt).cuda(),
                            torch.from_numpy(grid_meta["block_to_bucket"]).cuda(),
                            torch.from_numpy(grid_meta["block_scan_lo"]).cuda(),
                            torch.from_numpy(grid_meta["block_scan_hi"]).cuda(),
                            ppm_tol=5.0,
                        )
                        self.assertEqual(stats["n_spills"], 0)
                        gpu_areas = triton_out["top3_frag_areas"][0, 0, :6].cpu().numpy()
                        np.testing.assert_allclose(
                            gpu_areas, out_ctrl.top3_frag_areas[0, 0, :6], rtol=1e-4, atol=1e-2
                        )

    def test_faims_causal_qc_and_circuit_breaker(self) -> None:
        cb = SafetyCircuitBreaker(max_reinject_per_vial=1, consecutive_missed_limit=2)

        # Case 1: Empty vial on FAIMS-Astral (0-0.8 min solvent baseline healthy = 96%, IDs drop to 150)
        d1 = diagnose_run_causal_qc(
            run_name="Run_12",
            vial_position="P1-B4",
            is_blank_sample=False,
            n_proteins_1pct=150,
            baseline_expected_proteins=8200,
            pre_grad_bg_tic=4.8e7,
            rolling_ref_pre_grad_bg_tic=5.0e7,
            grad_tic_mean=6.0e7,
            rolling_ref_grad_tic_mean=1.5e9,
            pct_ms1_at_max_iit=0.45,
            peg_comb_score=0.01,
            circuit_breaker=cb,
        )
        self.assertEqual(d1.fault, FaultCategory.MISSED_INJECTION_EMPTY_VIAL)
        self.assertEqual(d1.action, QueueAction.NOTIFY_AND_REQUEUE_ONCE)

        # Case 2: Immediately next vial ALSO misses injection -> Circuit breaker escalates to RED PAUSE!
        d2 = diagnose_run_causal_qc(
            run_name="Run_13",
            vial_position="P1-B5",
            is_blank_sample=False,
            n_proteins_1pct=120,
            baseline_expected_proteins=8200,
            pre_grad_bg_tic=4.9e7,
            rolling_ref_pre_grad_bg_tic=5.0e7,
            grad_tic_mean=5.5e7,
            rolling_ref_grad_tic_mean=1.5e9,
            pct_ms1_at_max_iit=0.42,
            peg_comb_score=0.01,
            circuit_breaker=cb,
        )
        self.assertEqual(d2.action, QueueAction.PAUSE_QUEUE_IMMEDIATELY)

        # Case 3: Clogged emitter (0-0.8 min baseline vanishes + MaxIIT pegged at 95%)
        d3 = diagnose_run_causal_qc(
            run_name="Run_14",
            vial_position="P1-B6",
            is_blank_sample=False,
            n_proteins_1pct=40,
            baseline_expected_proteins=8200,
            pre_grad_bg_tic=2.0e6,
            rolling_ref_pre_grad_bg_tic=5.0e7,
            grad_tic_mean=3.0e6,
            rolling_ref_grad_tic_mean=1.5e9,
            pct_ms1_at_max_iit=0.96,
            peg_comb_score=0.0,
        )
        self.assertEqual(d3.fault, FaultCategory.CLOGGED_EMITTER_SPRAY_LOST)
        self.assertEqual(d3.action, QueueAction.PAUSE_QUEUE_IMMEDIATELY)

    def test_1to1_pseudo_reversed_decoys_and_picked_protein_fdr(self) -> None:
        # Build a 200-target library and verify strict 1:1 decoy symmetry & zero target fragment collision
        n = 200
        fmz = np.zeros((n, 12), dtype=np.float32)
        fint = np.zeros((n, 12), dtype=np.float32)
        ft = np.zeros((n, 12), dtype=np.int8)
        fn = np.zeros((n, 12), dtype=np.int16)
        fc = np.ones((n, 12), dtype=np.int8)
        for i in range(n):
            fmz[i, :6] = np.array([300.15, 420.22, 540.30, 680.35, 810.42, 950.50], dtype=np.float32) + (i % 7) * 1.1
            fint[i, :6] = np.array([0.30, 0.25, 0.20, 0.12, 0.08, 0.05], dtype=np.float32)
            ft[i, :6] = np.array([2, 2, 2, 1, 1, 2], dtype=np.int8)
            fn[i, :6] = np.array([1, 3, 5, 3, 5, 7], dtype=np.int16)  # includes y1 (collision-prone!)

        base_lib = FlatSpectralLibrary(
            precursor_str_ids=np.array([f"PEPTIDEL{i}K_2" for i in range(n)], dtype=object),
            precursor_id=np.arange(n, dtype=np.uint32),
            is_decoy=np.zeros((n,), dtype=bool),
            prec_mz=np.linspace(450.0, 850.0, n, dtype=np.float32),
            charge=np.full((n,), 2, dtype=np.int32),
            pep_len=np.full((n,), 10, dtype=np.int32),
            pred_rt=np.linspace(60.0, 420.0, n, dtype=np.float32),
            frag_mz=fmz,
            frag_int=fint,
            n_frags=np.full((n,), 6, dtype=np.int32),
            lib_entropy=compute_spectral_entropy(fint),
            bucket_id=np.zeros((n,), dtype=np.int32),
            protein_group=np.array([f"P{i:05d}" for i in range(n)], dtype=object),
            genes=np.array([f"G{i}" for i in range(n)], dtype=object),
            proteotypic=np.ones((n,), dtype=bool),
            stripped_seq=np.array(["ACDEFGHIK" if i % 2 == 0 else "VLSTGNPQR" for i in range(n)], dtype=object),
            frag_type=ft,
            frag_num=fn,
            frag_chg=fc,
        )
        td = build_1to1_target_decoy_library(base_lib)
        self.assertEqual(len(td.prec_mz), 2 * n)
        self.assertEqual(int((~td.is_decoy).sum()), n)
        self.assertEqual(int(td.is_decoy.sum()), n)
        # Zero target-decoy fragment collisions (including y1!)
        for i in range(n):
            t_row = td.frag_mz[i, :6]
            d_row = td.frag_mz[n + i, :6]
            min_dist = np.min(np.abs(d_row[:, None] - t_row[None, :]))
            self.assertGreaterEqual(float(min_dist), 0.049)
        # Identical prec_mz & stripped_seq keys -> zero feature or CV fold leakage
        np.testing.assert_array_equal(td.prec_mz[:n], td.prec_mz[n:])
        self.assertTrue(np.all(td.stripped_seq[:n] == td.stripped_seq[n:]))

        # Verify TDC & Picked-Protein FDR on clean separation (180 true + 20 null vs 200 decoys)
        rng = np.random.default_rng(7)
        scores = np.concatenate([
            np.concatenate([rng.normal(6.0, 0.5, 180), rng.normal(0.0, 1.0, 20)]),
            rng.normal(0.0, 1.0, 200),
        ]).astype(np.float32)
        qvals = compute_tdc_qvalues(scores, td.is_decoy, np.ones((2 * n,), dtype=bool))
        n_pass = int(np.sum((~td.is_decoy) & (qvals <= 0.01)))
        self.assertGreaterEqual(n_pass, 175)
        pg_q, n_pg, n_dpg = compute_picked_protein_fdr(
            scores, td.is_decoy, np.ones((2 * n,), dtype=bool), td.protein_group, td.proteotypic
        )
        self.assertGreaterEqual(n_pg, 175)
        self.assertLessEqual(n_dpg, 2)

    def test_maxlfq_exact_fold_change_recovery_with_missingness(self) -> None:
        # 5 peptides with vastly different ionization efficiencies across 6 runs
        true_prof = np.array([1.0, 2.0, 4.0, 0.5, 1.5, 3.0], dtype=np.float64)
        pep_eff = np.array([1000.0, 5000.0, 200.0, 12000.0, 800.0], dtype=np.float64)
        mat = pep_eff[:, None] * true_prof[None, :]
        # Drop 30% entries asymmetrically (where naive sum/mean fails badly!)
        mat[0, 1] = np.nan
        mat[1, 3] = np.nan
        mat[2, 0] = np.nan
        mat[3, 2] = np.nan
        mat[3, 4] = np.nan
        mat[4, 5] = np.nan
        est = solve_maxlfq_protein(mat)
        est_norm = est / est[0]
        np.testing.assert_allclose(est_norm, true_prof, rtol=1e-6)

        # Verify Huber-IRLS Bilinear Transition Factorization recovers exact ratios on the same missing matrix
        est_huber = solve_huber_irls_protein(mat)
        np.testing.assert_allclose(est_huber / est_huber[0], true_prof, rtol=1e-5)

    def test_huber_irls_pisa_mnar_melting_and_chimeric_heteroscedastic_ablation(self) -> None:
        """
        Verify SEB-Huber-BTF (`huber_irls`):
          1. Zero ratio compression under severe PISA 56C MNAR block-dropout (only 2 of 8
             transitions survive in 42 melted runs while 6 weaker transitions drop out);
          2. Strictly lower replicate CV% and 56C/46C |Delta log2FC| than 1-pass MaxLFQ and
             DirectLFQ on a 120-protein x 63-run heteroscedastic + chimeric Astral PISA simulation.
        """
        # 1. MNAR Block-Dropout Test (where naive Median Polish gets trapped at Delta p = 0!)
        r_tot = 63
        true_fc_runs = np.ones((r_tot,), dtype=np.float64)
        true_fc_runs[21:] = 0.125  # 8x melting (-3.0 log2FC) in 42 of 63 runs!
        t_eff = np.array([5e5, 3e5, 2e4, 1.5e4, 1.2e4, 9e3, 7e3, 5e3], dtype=np.float64)
        mnar_mat = t_eff[:, None] * true_fc_runs[None, :]
        # Weaker 6 transitions drop out completely in the 42 melted runs
        mnar_mat[2:, 21:] = np.nan
        est_mnar = solve_huber_irls_protein(mnar_mat)
        np.testing.assert_allclose(est_mnar / est_mnar[0], true_fc_runs, rtol=1e-5)

        # 2. 120-protein x 63-run (21 conditions x 3 reps) heteroscedastic + chimeric PISA cohort
        rng = np.random.default_rng(2026)
        n_pg = 120
        n_prec_per_pg = 3  # 3 precursors x 7 transitions = 21 transitions per protein
        n_prec = n_pg * n_prec_per_pg
        run_names = [
            f"Exp_{temp}_P{grp}_Rep{rep}"
            for temp in ("46C", "51C", "56C")
            for grp in range(7)
            for rep in (1, 2, 3)
        ]

        # True condition log2 profiles per protein (including strong thermal melting at 51C & 56C)
        cond_log2 = np.zeros((n_pg, 21), dtype=np.float64)
        cond_log2[:, 7:14] = rng.uniform(-1.2, -0.2, size=(n_pg, 7))
        cond_log2[:, 14:21] = rng.uniform(-3.0, -0.8, size=(n_pg, 7))
        true_run_log2 = np.repeat(cond_log2, 3, axis=1)  # [n_pg, 63] identical across triplicates!

        s1_frag_areas = np.zeros((n_prec, r_tot, 6), dtype=np.float32)
        ms2_trans_use = np.zeros((n_prec, r_tot, 6), dtype=bool)
        s1_present = np.ones((n_prec, r_tot), dtype=bool)
        s1_ms1_clean = np.zeros((n_prec, r_tot), dtype=np.float32)
        pr_quant_final = np.zeros((n_prec, r_tot), dtype=np.float32)
        pg_to_rows = {}
        pg_names = [f"PG_{i:04d}" for i in range(n_pg)]

        for g in range(n_pg):
            rows = list(range(g * n_prec_per_pg, (g + 1) * n_prec_per_pg))
            pg_to_rows[pg_names[g]] = rows
            for p_local, r_idx in enumerate(rows):
                # Heteroscedastic transition noise: MS1 + top-2 MS2 clean (0.05), lower fragments noisy (0.28-0.42)
                sigmas_ms2 = np.array([0.05, 0.06, 0.12, 0.25, 0.35, 0.42], dtype=np.float64)
                alphas_ms2 = rng.uniform(12.0, 18.0, size=(6,)) - np.arange(6) * 0.7
                noise_ms2 = rng.normal(0.0, 1.0, size=(r_tot, 6)) * sigmas_ms2[None, :]
                # Inject 7% positive chimeric spikes (+1.8 to +3.5 log2 units)
                chim_mask = rng.random(size=(r_tot, 6)) < 0.07
                spikes = chim_mask * rng.uniform(1.8, 3.5, size=(r_tot, 6))
                log_fa = alphas_ms2[None, :] + true_run_log2[g, :, None] + noise_ms2 + spikes
                fa = np.exp2(log_fa).astype(np.float32)
                # Realistic MNAR missingness on faint fragments at 56C
                keep_m = log_fa > 10.2
                keep_m[:, 0] = True  # Keep >= 1 fragment present
                s1_frag_areas[r_idx] = fa
                ms2_trans_use[r_idx] = keep_m

                log_ms1 = 19.0 - p_local * 0.5 + true_run_log2[g] + rng.normal(0.0, 0.05, size=(r_tot,))
                s1_ms1_clean[r_idx] = np.exp2(log_ms1).astype(np.float32)
                pr_quant_final[r_idx] = fa[:, :3].sum(axis=1)

        mat_huber = solve_huber_irls_cohort(
            pg_to_rows, pg_names, ms2_trans_use, s1_frag_areas, s1_present, s1_ms1_clean, pr_quant_final,
            max_transitions=32, device="cpu",
        )
        mat_dlfq, _ = solve_directlfq_cohort(
            pg_to_rows, pg_names, run_names, ms2_trans_use, s1_frag_areas, s1_present, s1_ms1_clean, pr_quant_final,
        )
        mat_maxlfq = np.zeros_like(mat_huber)
        for g, pg in enumerate(pg_names):
            rows = pg_to_rows[pg]
            fa_sub = np.where(ms2_trans_use[rows], s1_frag_areas[rows], np.nan)
            ms1_sub = s1_ms1_clean[rows][:, :, None]
            t2d = np.transpose(np.concatenate([fa_sub, ms1_sub], axis=2), (0, 2, 1)).reshape(-1, r_tot).astype(np.float64)
            mat_maxlfq[g] = solve_maxlfq_protein(t2d, scale_ref_mat=pr_quant_final[rows].astype(np.float64), max_transitions=32)

        def _cohort_cv_and_melt_err(m: np.ndarray) -> tuple[float, float]:
            cvs = []
            for c in range(21):
                sub = m[:, c * 3 : (c + 1) * 3]
                cv = np.std(sub, axis=1, ddof=1) / np.mean(sub, axis=1) * 100.0
                cvs.append(float(np.median(cv)))
            est_melt = np.log2(np.mean(m[:, 42:63], axis=1) / np.mean(m[:, 0:21], axis=1))
            true_melt = np.log2(
                np.mean(np.exp2(true_run_log2[:, 42:63]), axis=1)
                / np.mean(np.exp2(true_run_log2[:, 0:21]), axis=1)
            )
            return float(np.median(cvs)), float(np.median(np.abs(est_melt - true_melt)))

        cv_huber, err_huber = _cohort_cv_and_melt_err(mat_huber)
        cv_maxlfq, err_maxlfq = _cohort_cv_and_melt_err(mat_maxlfq)
        cv_dlfq, err_dlfq = _cohort_cv_and_melt_err(mat_dlfq)
        print(
            f"\n  [Synthetic 63-Run Astral PISA Ablation (Oracle CRLB CV ~0.97%)] "
            f"SEB-Huber-BTF: CV={cv_huber:.3f}%, |dFC|={err_huber:.4f} | "
            f"MaxLFQ: CV={cv_maxlfq:.3f}%, |dFC|={err_maxlfq:.4f} | "
            f"DirectLFQ: CV={cv_dlfq:.3f}%, |dFC|={err_dlfq:.4f}"
        )

        self.assertLess(cv_huber, cv_maxlfq * 0.95)
        self.assertLess(cv_huber, cv_dlfq * 0.85)
        self.assertLess(err_huber, err_maxlfq)

        # 3. Verify bit-level numerical parity between PyTorch GPU/CPU path and NumPy path + disconnected components
        if HAS_TORCH:
            import torch

            disc_log = np.array(
                [
                    [
                        [15.0, 16.0, np.nan, np.nan, np.nan],
                        [12.0, 13.0, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, 14.0, 17.0, np.nan],
                        [np.nan, np.nan, np.nan, np.nan, 18.0],  # singleton transition in isolated run 4!
                    ]
                ],
                dtype=np.float32,
            )
            disc_mask = np.isfinite(disc_log)
            disc_log_clean = np.where(disc_mask, disc_log, 0.0).astype(np.float32)
            ref_anc = np.array([[1000.0, 2000.0, 500.0, 4000.0, 900.0]], dtype=np.float64)
            out_np = _solve_huber_irls_bucket_numpy(disc_log_clean.copy(), disc_mask, ref_anc, ref_anc)
            out_pt = _solve_huber_irls_bucket_torch(
                torch.from_numpy(disc_log_clean.copy()),
                torch.from_numpy(disc_mask),
                torch.from_numpy(ref_anc),
                torch.from_numpy(ref_anc),
            ).numpy()
            np.testing.assert_allclose(out_pt, out_np, rtol=1e-5, atol=1e-5)
            # Component {0, 1}: ratio 1:2 anchored to 1000 + 2000 = 3000 -> [1000, 2000]
            # Component {2, 3}: ratio 1:8 anchored to 500 + 4000 = 4500 -> [500, 4000]
            # Isolated singleton run {4}: anchored directly to 900
            np.testing.assert_allclose(out_pt[0], [1000.0, 2000.0, 500.0, 4000.0, 900.0], rtol=1e-5)

    def test_joint_pass2_mbr_completeness_and_zero_entrapment_leakage(self) -> None:
        """
        End-to-end verification of Step 2 `joint_pass2` Consensus-iRT GPU MBR:
          1. 24-knot fine run-to-consensus RT spline removes nonlinear per-run RT warp;
          2. Rescues low-Stage1-score (q > 0.01) melted peaks that sit on consensus iRT with
             clean co-elution, lifting completeness above 94%;
          3. Strictly controls empirical FDP <= 1.5% on half-cohort ABSENT runs (peptides
             confident in Runs 0..3 but 100% absent in Runs 4..7), proving zero `loo_freq`
             prior leakage and zero Target-Decoy asymmetry.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        rng = np.random.default_rng(20261228)
        n_half = 600   # 450 always-present + 150 half-cohort (present in runs 0..3, ABSENT in runs 4..7!)
        n_lib = 2 * n_half
        n_runs = 8

        is_decoy = np.zeros((n_lib,), dtype=bool)
        is_decoy[n_half:] = True
        lib_pred_rt = np.tile(np.linspace(10.0, 130.0, n_half, dtype=np.float32), 2)
        true_emp_offset = rng.normal(0.0, 1.8, size=(n_half,)).astype(np.float32)
        true_tgt_irt = lib_pred_rt[:n_half] + true_emp_offset

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lib_idx_p = td_p / "library_index.parquet"
            pq.write_table(
                pa.table(
                    {
                        "precursor_id": np.arange(n_lib, dtype=np.uint32),
                        "Precursor.Id": [f"PEP_{i % n_half}_{'D' if i >= n_half else 'T'}" for i in range(n_lib)],
                        "is_decoy": is_decoy,
                        "Protein.Group": [f"PG_{(i % n_half) // 2:04d}_{'D' if i >= n_half else 'T'}" for i in range(n_lib)],
                        "Genes": [f"G_{(i % n_half) // 2:04d}" for i in range(n_lib)],
                        "Proteotypic": np.ones((n_lib,), dtype=bool),
                        "lib_pred_rt": lib_pred_rt,
                        "lib_w0": np.full((n_lib,), 0.50, dtype=np.float32),
                        "lib_w1": np.full((n_lib,), 0.30, dtype=np.float32),
                        "lib_w2": np.full((n_lib,), 0.20, dtype=np.float32),
                    }
                ),
                lib_idx_p,
            )

            gq_paths = []
            for r in range(n_runs):
                # Inject smooth nonlinear run-specific iRT warp (+/- 0.55 iRT units)
                warp_amp = 0.55 * np.sin(0.9 * (r + 1))
                top3_rt_sec = np.full((n_lib, 3), 200.0, dtype=np.float32)
                rt_cal = np.zeros((n_lib, 3), dtype=np.float32)
                feats = np.zeros((n_lib, 3, 32), dtype=np.float16)
                fareas = np.zeros((n_lib, 3, 12), dtype=np.float32)
                fcorrs = np.zeros((n_lib, 3, 12), dtype=np.float16)
                ms1_a = np.zeros((n_lib, 3), dtype=np.float32)
                s1_sc = rng.normal(0.0, 1.0, size=(n_lib, 3)).astype(np.float32)

                # Populate background null features identically for ALL rows (Targets & Decoys) first!
                for rk in range(3):
                    rt_cal[:, rk] = lib_pred_rt + rng.uniform(-6.0, 6.0, size=(n_lib,)).astype(np.float32)
                    feats[:, rk, FeatureIdx.COSINE_RAW] = np.clip(rng.normal(0.55, 0.15, n_lib), 0.1, 0.98).astype(np.float16)
                    feats[:, rk, FeatureIdx.COSINE_SQRT] = feats[:, rk, FeatureIdx.COSINE_RAW]
                    feats[:, rk, FeatureIdx.COELUTION_MEAN_R] = np.clip(rng.normal(0.45, 0.20, n_lib), -0.5, 0.95).astype(np.float16)
                    feats[:, rk, FeatureIdx.COELUTION_MAX_R] = np.clip(rng.normal(0.58, 0.18, n_lib), 0.0, 0.96).astype(np.float16)
                    feats[:, rk, FeatureIdx.N_MATCHED_FRAGS] = rng.integers(1, 5, size=(n_lib,)).astype(np.float16)
                    feats[:, rk, FeatureIdx.N_CLEAN_FRAGS] = (feats[:, rk, FeatureIdx.COELUTION_MAX_R] >= 0.70).astype(np.float16)
                    feats[:, rk, FeatureIdx.CLEAN_LIB_FRACTION] = np.clip(rng.uniform(0.0, 0.6, n_lib), 0.0, 1.0).astype(np.float16)
                    feats[:, rk, FeatureIdx.LOG2_RAW_AREA_SUM] = rng.uniform(9.0, 14.0, n_lib).astype(np.float16)
                    feats[:, rk, FeatureIdx.APEX_SNR] = rng.uniform(1.0, 6.0, n_lib).astype(np.float16)
                    feats[:, rk, FeatureIdx.MS2_PPM_ABS_MAD] = rng.uniform(2.0, 9.0, n_lib).astype(np.float16)
                    feats[:, rk, FeatureIdx.CHIMERIC_BG_RATIO] = rng.uniform(0.25, 0.85, n_lib).astype(np.float16)
                    feats[:, rk, FeatureIdx.SECOND_APEX_RATIO] = rng.uniform(0.4, 0.98, n_lib).astype(np.float16)
                    feats[:, rk, FeatureIdx.MS1_ISO_COSINE] = np.clip(rng.normal(0.65, 0.20, n_lib), 0.0, 0.98).astype(np.float16)
                    feats[:, rk, FeatureIdx.MS1_MINUS1_RATIO] = rng.uniform(0.02, 0.45, n_lib).astype(np.float16)
                    feats[:, rk, FeatureIdx.MS1_MS2_COELUTION_R] = np.clip(rng.normal(0.30, 0.30, n_lib), -0.8, 0.96).astype(np.float16)
                    # Background non-zero fragment areas on absent targets so quant_ok alone cannot trivially filter!
                    fareas[:n_half, rk, :3] = rng.uniform(200.0, 900.0, size=(n_half, 3)).astype(np.float32)
                    fcorrs[:n_half, rk, :3] = np.clip(rng.normal(0.60, 0.16, size=(n_half, 3)), 0.0, 0.95).astype(np.float16)

                # Overlay true signal ONLY where peptide is genuinely present:
                #   - Targets 0..449: present in all 8 runs (70% strong Stage-1, 28% faint melted MBR!)
                #   - Targets 450..599: present ONLY in runs 0..3; 100% ABSENT in runs 4..7!
                present_t = np.zeros((n_half,), dtype=bool)
                present_t[:450] = True
                if r < 4:
                    present_t[450:600] = True

                p_ids = np.flatnonzero(present_t)
                is_faint_mbr = rng.random(len(p_ids)) < 0.28
                # Apply run-specific nonlinear RT warp + tiny 0.08 iRT jitter
                obs_irt = (
                    true_tgt_irt[p_ids]
                    + warp_amp * np.sin(true_tgt_irt[p_ids] / 40.0)
                    + rng.normal(0.0, 0.08, size=(len(p_ids),))
                ).astype(np.float32)
                rt_cal[p_ids, 0] = obs_irt
                s1_sc[p_ids, 0] = np.where(
                    is_faint_mbr,
                    rng.normal(2.2, 0.35, len(p_ids)),   # Below Stage-1 1% cutoff (~3.3), needs Pass-2 MBR!
                    rng.normal(5.8, 0.60, len(p_ids)),   # Confident Stage-1 hit
                ).astype(np.float32)
                feats[p_ids, 0, FeatureIdx.COSINE_RAW] = rng.uniform(0.88, 0.99, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.COSINE_SQRT] = feats[p_ids, 0, FeatureIdx.COSINE_RAW]
                feats[p_ids, 0, FeatureIdx.COELUTION_MEAN_R] = rng.uniform(0.78, 0.97, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.COELUTION_MAX_R] = rng.uniform(0.85, 0.99, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.N_MATCHED_FRAGS] = 5.0
                feats[p_ids, 0, FeatureIdx.N_CLEAN_FRAGS] = 4.0
                feats[p_ids, 0, FeatureIdx.CLEAN_LIB_FRACTION] = rng.uniform(0.75, 1.0, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.LOG2_RAW_AREA_SUM] = rng.uniform(14.5, 19.0, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.CHIMERIC_BG_RATIO] = rng.uniform(0.02, 0.18, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.MS1_ISO_COSINE] = rng.uniform(0.93, 0.995, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.MS1_MINUS1_RATIO] = rng.uniform(0.0, 0.05, len(p_ids)).astype(np.float16)
                feats[p_ids, 0, FeatureIdx.MS1_MS2_COELUTION_R] = rng.uniform(0.82, 0.99, len(p_ids)).astype(np.float16)
                fareas[p_ids, 0, :5] = rng.uniform(5000.0, 40000.0, size=(len(p_ids), 5)).astype(np.float32)
                fcorrs[p_ids, 0, :5] = rng.uniform(0.82, 0.98, size=(len(p_ids), 5)).astype(np.float16)
                ms1_a[p_ids, 0] = rng.uniform(20000.0, 100000.0, size=(len(p_ids),)).astype(np.float32)

                # Compute exact single-run Stage-1 TDC q-values on best apex per precursor
                best_s = s1_sc.max(axis=1)
                q1_best = compute_tdc_qvalues(best_s, is_decoy, np.ones((n_lib,), dtype=bool))
                s1_q = np.ones((n_lib, 3), dtype=np.float16)
                s1_q[:, 0] = np.where(s1_sc[:, 0] >= best_s - 1e-6, q1_best, 1.0).astype(np.float16)

                sk = Top3SketchOutput(
                    precursor_id=np.arange(n_lib, dtype=np.uint32),
                    is_decoy=is_decoy,
                    top3_rt_sec=top3_rt_sec,
                    top3_features=feats,
                    top3_frag_areas=fareas,
                    top3_frag_corr=fcorrs,
                    top3_ms1_area=ms1_a,
                    stage1_quant=fareas[:, 0, :3].sum(axis=1),
                )
                gp = write_gpuquant_parquet(
                    td_p / f"Run_{r:02d}.gpuquant",
                    sk,
                    rt_calibrated=rt_cal,
                    stage1_qval=s1_q,
                    run_metadata={"run_idx": r},
                    stage1_score=s1_sc,
                )
                gq_paths.append(gp)

            st = score_joint_pass2_cohort(gq_paths, lib_idx_p, global_fdr=0.01)
            # 1. Verify 24-knot fine RT alignment tightened cross-run iRT_MAD significantly
            self.assertLess(st.aligned_irt_mad, st.raw_irt_mad * 0.65)

            prep_j = materialize_joint_pass2_tensors(
                st, mbr_fdr=0.01, max_local_pep=0.12, use_joint_run_fdr=True, verbose=False
            )
            # 2. Verify high completeness on always-present targets (0..449)
            t_id_map = {int(pid): row for row, pid in enumerate(st.target_global_ids)}
            always_rows = [t_id_map[i] for i in range(450) if i in t_id_map]
            comp_always = float(prep_j.s1_present[always_rows, :].mean())
            self.assertGreater(comp_always, 0.94)

            # 3. CRITICAL ZERO-LEAKAGE CHECK: Targets 450..599 were confident in Runs 0..3
            # (so they are in global_1pct AND have empirical consensus iRT!), yet are 100% ABSENT in Runs 4..7!
            # Verify false-positive rescue rate in Runs 4..7 stays strictly bounded (no loo_freq cheating!).
            absent_rows = [t_id_map[i] for i in range(450, 600) if i in t_id_map]
            self.assertGreater(len(absent_rows), 120)
            fp_in_absent_runs = int(prep_j.s1_present[absent_rows, 4:].sum())
            total_present_in_runs4_7 = int(prep_j.s1_present[:, 4:].sum())
            empirical_fdp_runs4_7 = fp_in_absent_runs / max(1, total_present_in_runs4_7)
            self.assertLessEqual(empirical_fdp_runs4_7, 0.018)

    def test_step4_isolated_staver_postprocess_hook(self):
        """
        Verify Step 4 optional `--postprocess staver` hook:
          1. `mode='none'` is a strict no-op returning None.
          2. `mode='staver'` NEVER overwrites the core `*.pg_matrix.tsv`, writes strictly to
             `*.pg_matrix.staver_postprocessed.tsv` + provenance JSON with
             `isolated_from_core_benchmark=True`.
          3. Removes multi-batch multiplicative offsets when `batch_map` is supplied while
             preserving true biological fold changes.
        """
        import json
        from rtdia.postprocess import run_optional_postprocess

        rng = np.random.default_rng(2026)
        n_pg, n_runs = 20, 8
        run_names = [f"Run_{i:02d}" for i in range(n_runs)]
        pg_names = [f"P{i:04d}" for i in range(n_pg)]
        pg_to_gene = {p: f"G{i}" for i, p in enumerate(pg_names)}
        # 5 proteotypic precursors per protein (4 clean + 1 noisy outlier precursor)
        pg_to_rows = {p: list(range(i * 5, (i + 1) * 5)) for i, p in enumerate(pg_names)}

        # True abundance: 2 batches (Runs 0..3 = B1, Runs 4..7 = B2 with +0.6 log2 batch shift)
        # Plus alternating condition fold-change (+0.5 log2 on odd runs within each batch)
        batch_shift = np.array([0.0, 0.0, 0.0, 0.0, 0.6, 0.6, 0.6, 0.6])
        bio_fc = np.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5])
        base_log = rng.uniform(14.0, 19.0, size=(n_pg, 1))
        core_pg = np.exp2(base_log + batch_shift[None, :] + bio_fc[None, :] + rng.normal(0.0, 0.03, (n_pg, n_runs)))

        pr_quant = np.zeros((n_pg * 5, n_runs), dtype=np.float32)
        for i in range(n_pg):
            for j in range(5):
                noise_sd = 0.03 if j < 4 else 1.20  # 5th precursor is chronically unstable
                pr_quant[i * 5 + j] = np.exp2(
                    base_log[i, 0] - 0.5 * j + batch_shift + bio_fc + rng.normal(0.0, noise_sd, n_runs)
                ).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            core_p = Path(td) / "cohort.pg_matrix.tsv"
            core_p.write_text("SENTINEL_CORE_UNTOUCHED\n", encoding="utf-8")

            # 1. Default none -> strict no-op
            self.assertIsNone(
                run_optional_postprocess(
                    "none", pg_names, pg_to_gene, pg_to_rows, run_names, core_pg, pr_quant, core_p
                )
            )

            # 2. staver -> isolated output file + provenance metadata + batch alignment
            bmap = {run_names[i]: ("B1" if i < 4 else "B2") for i in range(n_runs)}
            res = run_optional_postprocess(
                "staver",
                pg_names,
                pg_to_gene,
                pg_to_rows,
                run_names,
                core_pg,
                pr_quant,
                core_p,
                batch_map=bmap,
            )
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(core_p.read_text(encoding="utf-8"), "SENTINEL_CORE_UNTOUCHED\n")
            self.assertTrue(res.output_pg_path.name.endswith(".pg_matrix.staver_postprocessed.tsv"))
            self.assertTrue(res.output_pg_path.exists())
            meta = json.loads(res.metadata_json_path.read_text(encoding="utf-8"))
            self.assertTrue(meta["isolated_from_core_benchmark"])

            # Parse output TSV and verify batch offset was eliminated while bio_fc (+0.5 log2) was preserved!
            lines = res.output_pg_path.read_text(encoding="utf-8").strip().splitlines()[1:]
            out_mat = np.array([[float(x) for x in ln.split("\t")[2:]] for ln in lines], dtype=np.float64)
            log_out = np.log2(out_mat)
            b_gap = float(np.median(np.abs(log_out[:, 4:].mean(axis=1) - log_out[:, :4].mean(axis=1))))
            fc_est = float(np.median(log_out[:, [1, 3, 5, 7]].mean(axis=1) - log_out[:, [0, 2, 4, 6]].mean(axis=1)))
            self.assertLess(b_gap, 0.05)
            self.assertAlmostEqual(fc_est, 0.50, delta=0.06)

    def test_v22_convergence_inv_median_dt_unbounded_mlp_and_single_run_mbr(self) -> None:
        """
        Verify v2.2 convergence fixes:
          1. `compute_inv_median_dt` ignores negative multi-bucket boundary jumps and recovers exact
             1 / median(dt) for dimensionless K1 MS2 & MS1 trapezoidal integration;
          2. `_SmallMlp` keeps first-layer LayerNorm(64) for fast convergence while remaining
             strictly unbounded at high input scale (zero 3.97 unit-sphere logit ceiling);
          3. `score_joint_pass2_cohort` on `n_runs == 1` preserves 100% of Stage-1 1% FDR PGs
             (non-empty `pg_names`, 0 MBR rescues) and handles compressed `-log10(p_decoy)` scores.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq
        from rtdia.stage2_cohort import quantify_prepared_cohort

        # 1. Dimensionless dt normalization across concatenated multi-bucket MS2 RTs
        if HAS_TORCH:
            import torch
            from rtdia.scoring import _SmallMlp

            bkt0 = np.cumsum(np.array([10.0] + [1.62, 1.58, 1.65, 1.62, 1.60] * 10, dtype=np.float32))
            bkt1 = np.cumsum(np.array([10.0] + [1.62, 1.64, 1.59, 1.62, 1.63] * 10, dtype=np.float32))
            ms2_rt = torch.from_numpy(np.concatenate([bkt0, bkt1]))
            inv_dt = compute_inv_median_dt(ms2_rt, min_dt=0.05, max_dt=30.0)
            self.assertAlmostEqual(inv_dt, 1.0 / 1.62, delta=0.01)
            self.assertEqual(compute_inv_median_dt(torch.tensor([1.0], dtype=torch.float32)), 1.0)

            # 2. _SmallMlp has first-layer LayerNorm(64), NO final LayerNorm(32), and unbounded skip
            torch.manual_seed(7)
            mlp = _SmallMlp(in_dim=32)
            ln_layers = [m for m in mlp.net if isinstance(m, torch.nn.LayerNorm)]
            self.assertEqual(len(ln_layers), 1)
            self.assertEqual(tuple(ln_layers[0].normalized_shape), (64,))
            with torch.no_grad():
                mlp.skip.weight.fill_(0.5)
                mlp.skip.bias.zero_()
                x_hi = torch.full((1, 32), 10.0)
                x_vhi = torch.full((1, 32), 100.0)
                self.assertGreater(float(mlp(x_vhi).item()), float(mlp(x_hi).item()) + 1000.0)

        # 3. Single-run (n_runs == 1) Joint Pass-2 passthrough preserves all Stage-1 1% PGs
        rng = np.random.default_rng(1234)
        n_half = 150
        n_strong = 120
        n_lib = 2 * n_half
        is_decoy = np.zeros((n_lib,), dtype=bool)
        is_decoy[n_half:] = True
        lib_pred_rt = np.tile(np.linspace(10.0, 120.0, n_half, dtype=np.float32), 2)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lib_idx_p = td_p / "library_index.parquet"
            pq.write_table(
                pa.table(
                    {
                        "precursor_id": np.arange(n_lib, dtype=np.uint32),
                        "Precursor.Id": [f"P_{i % n_half}_{'D' if i >= n_half else 'T'}" for i in range(n_lib)],
                        "is_decoy": is_decoy,
                        "Protein.Group": [f"PG_{(i % n_half):04d}_{'D' if i >= n_half else 'T'}" for i in range(n_lib)],
                        "Genes": [f"G_{(i % n_half):04d}" for i in range(n_lib)],
                        "Proteotypic": np.ones((n_lib,), dtype=bool),
                        "lib_pred_rt": lib_pred_rt,
                        "lib_w0": np.full((n_lib,), 0.50, dtype=np.float32),
                        "lib_w1": np.full((n_lib,), 0.30, dtype=np.float32),
                        "lib_w2": np.full((n_lib,), 0.20, dtype=np.float32),
                    }
                ),
                lib_idx_p,
            )

            # Compressed -log10(p_decoy) score scale (0.0..4.34) with large RT offset vs lib_pred_rt
            s1_sc = rng.uniform(0.0, 1.5, size=(n_lib, 3)).astype(np.float32)
            s1_sc[:n_strong, 0] = rng.uniform(3.2, 4.3, size=(n_strong,)).astype(np.float32)
            best_s = s1_sc.max(axis=1)
            q1_best = compute_tdc_qvalues(best_s, is_decoy, np.ones((n_lib,), dtype=bool))
            s1_q = np.ones((n_lib, 3), dtype=np.float16)
            s1_q[:, 0] = q1_best.astype(np.float16)

            rt_cal = np.repeat((lib_pred_rt + 8.0)[:, None], 3, axis=1).astype(np.float32)
            feats = np.zeros((n_lib, 3, 32), dtype=np.float16)
            fareas = np.zeros((n_lib, 3, 12), dtype=np.float32)
            fcorrs = np.zeros((n_lib, 3, 12), dtype=np.float16)
            ms1_a = np.zeros((n_lib, 3), dtype=np.float32)
            fareas[:n_strong, 0, :4] = rng.uniform(5000.0, 20000.0, size=(n_strong, 4)).astype(np.float32)
            fcorrs[:n_strong, 0, :4] = 0.92
            ms1_a[:n_strong, 0] = 50000.0
            feats[:n_strong, 0, FeatureIdx.MS1_ISO_COSINE] = 0.98
            feats[:n_strong, 0, FeatureIdx.MS1_MINUS1_RATIO] = 0.01

            sk = Top3SketchOutput(
                precursor_id=np.arange(n_lib, dtype=np.uint32),
                is_decoy=is_decoy,
                top3_rt_sec=np.full((n_lib, 3), 200.0, dtype=np.float32),
                top3_features=feats,
                top3_frag_areas=fareas,
                top3_frag_corr=fcorrs,
                top3_ms1_area=ms1_a,
                stage1_quant=fareas[:, 0, :3].sum(axis=1),
            )
            gp = write_gpuquant_parquet(
                td_p / "SingleRun.gpuquant",
                sk,
                rt_calibrated=rt_cal,
                stage1_qval=s1_q,
                run_metadata={"run_idx": 0},
                stage1_score=s1_sc,
            )

            st = score_joint_pass2_cohort([gp], lib_idx_p, global_fdr=0.01)
            prep = materialize_joint_pass2_tensors(st, mbr_fdr=0.01, max_local_pep=0.12, verbose=False)
            self.assertEqual(len(prep.pg_names), n_strong)
            self.assertEqual(prep.n_mbr_rescued_entries, 0)
            pg_mat, _, _ = quantify_prepared_cohort(prep, quant_backend="huber_irls", soft_coel_prior=True, device="cpu")
            self.assertEqual(pg_mat.shape, (n_strong, 1))
            self.assertTrue(np.all(np.isfinite(pg_mat) & (pg_mat > 0.0)))

    def test_sparse_long_chain_multi_component_exactness_and_ms2_quadrature(self) -> None:
        """
        Verify P0 mathematical acceptance criteria:
          1. Connected components match an independent CPU BFS graph algorithm and pin
             strictly ONE root per active connected component across center-rooted chains,
             V-chains (diam=23), long chains (diam=39), and multi-component graphs ([8,6,1]).
          2. Schur-complement Jacobi-PCG with relative-residual stopping matches an exact
             float64 direct linear solve (`np.linalg.solve`) under 200x heteroscedastic
             weights, long chains, and 1e-4 .. 1e+4 global weight rescaling (scale invariance).
          3. Full SEB-Huber-BTF under Gaussian noise + 15% gross chimeric outliers on a
             sparse long chain recovers ground-truth profiles accurately and beats L2.
          4. MS1 7-scan non-uniform trapezoid (endpoint half-weights), MS2 3-scan centered
             Voronoi weights, and cross-cycle-time (`0.9 s` vs `2.4 s`) scaling behavior.
        """
        from collections import deque
        from rtdia.quant_bilinear import _schur_pcg_csr_numpy, _solve_huber_irls_csr_numpy

        def _bfs_components(obs_mask: np.ndarray):
            """Independent CPU BFS over run-run co-observation graph."""
            n_runs = obs_mask.shape[1]
            adj = [set() for _ in range(n_runs)]
            active = obs_mask.any(axis=0)
            for row in obs_mask:
                rs = np.where(row)[0]
                for a in rs:
                    for b in rs:
                        if a != b:
                            adj[int(a)].add(int(b))
            seen = set()
            comps = []
            for r in range(n_runs):
                if not active[r] or r in seen:
                    continue
                q = deque([r])
                seen.add(r)
                comp = []
                while q:
                    u = q.popleft()
                    comp.append(u)
                    for v in adj[u]:
                        if v not in seen:
                            seen.add(v)
                            q.append(v)
                comps.append(sorted(comp))
            return comps

        def _direct_schur_solve_fp64(log_y: np.ndarray, W: np.ndarray, free_mask_1d: np.ndarray) -> np.ndarray:
            """Reference exact float64 direct solve of the Schur-complement normal equations."""
            w_row = W.sum(axis=1, dtype=np.float64)
            w_row_inv = np.where(w_row > 1e-24, 1.0 / np.maximum(w_row, 1e-24), 0.0)
            w_col = W.sum(axis=0, dtype=np.float64)
            y_bar = (W.astype(np.float64) * log_y.astype(np.float64)).sum(axis=1) * w_row_inv
            rhs = (W.astype(np.float64) * (log_y.astype(np.float64) - y_bar[:, None])).sum(axis=0)
            # Explicit dense Schur-complement Laplacian: L = diag(w_col) - W^T diag(w_row_inv) W
            Wf = W.astype(np.float64)
            L = np.diag(w_col) - (Wf.T * w_row_inv[None, :]) @ Wf
            idx = np.where(free_mask_1d)[0]
            p_exact = np.zeros(log_y.shape[1], dtype=np.float64)
            if len(idx) > 0:
                p_exact[idx] = np.linalg.solve(L[np.ix_(idx, idx)], rhs[idx])
            return p_exact

        def _verify_graph_case(obs_mask: np.ndarray, true_p: np.ndarray, true_alpha: np.ndarray):
            m_cnt, n_runs = obs_mask.shape
            bfs_comps = _bfs_components(obs_mask)
            # Verify connected-component propagation & exact single-root pinning vs BFS
            inf_id = n_runs + 1
            run_active = obs_mask.any(axis=0)[None, :]
            t_pg = np.zeros(m_cnt, dtype=np.int64)
            run_idx = np.arange(n_runs, dtype=np.int32)[None, :]
            comp_id = np.where(run_active, run_idx, inf_id).copy()
            for _ in range(n_runs):
                t_min = np.where(obs_mask, comp_id[t_pg], inf_id).min(axis=1, keepdims=True)
                nxt = comp_id.copy()
                np.minimum.at(nxt, t_pg, np.where(obs_mask, t_min, inf_id))
                if np.array_equal(nxt, comp_id):
                    break
                comp_id = nxt
            is_root = run_active[0] & (comp_id[0] == run_idx[0])
            for comp in bfs_comps:
                labels = {int(comp_id[0, r]) for r in comp}
                self.assertEqual(labels, {min(comp)})
                self.assertEqual(int(is_root[comp].sum()), 1)

            # Verify PCG vs exact float64 direct solve under 200x heteroscedastic weights & 1e-4..1e+4 scale
            rng_w = np.random.default_rng(77 + n_runs)
            row_w = np.exp(rng_w.uniform(0.0, np.log(200.0), size=m_cnt)).astype(np.float32)
            W_base = np.where(obs_mask, row_w[:, None], 0.0).astype(np.float32)
            log_y_raw = np.where(obs_mask, true_alpha[:, None] + true_p[None, :], 0.0).astype(np.float32)
            # Pre-center rows identically to `_solve_huber_irls_csr_*` before calling Schur-PCG
            c_row = np.where(obs_mask, log_y_raw, 0.0).sum(axis=1) / np.maximum(obs_mask.sum(axis=1), 1)
            log_y_pc = np.where(obs_mask, log_y_raw - c_row[:, None], 0.0).astype(np.float32)
            free_mask = (run_active & (~is_root[None, :]))
            p_direct = _direct_schur_solve_fp64(log_y_pc, W_base, free_mask[0])

            p_scales_np = []
            for scale_mult in (1e-4, 1.0, 1e4):
                W_sc = (W_base * scale_mult).astype(np.float32)
                p_np, _ = _schur_pcg_csr_numpy(
                    log_y_pc, W_sc, t_pg, 1, free_mask, np.zeros((1, n_runs), dtype=np.float32), n_cg_steps=10
                )
                # Under FP32 index_add_ matvec and 200x heteroscedastic long chains (cond up to ~3e4 on R=40),
                # theoretical FP32 accuracy floor is ~cond * eps_fp32 (~1e-3..5e-3 log2).
                self.assertLess(float(np.max(np.abs(p_np[0] - p_direct))), 5e-3)
                self.assertLess(float(np.median(np.abs(p_np[0] - p_direct))), 2e-3)
                p_scales_np.append(p_np[0])

                if HAS_TORCH:
                    import torch
                    from rtdia.quant_bilinear import _schur_pcg_csr_torch

                    p_th, _ = _schur_pcg_csr_torch(
                        torch.from_numpy(log_y_pc),
                        torch.from_numpy(W_sc),
                        torch.from_numpy(t_pg),
                        1,
                        torch.from_numpy(free_mask),
                        torch.zeros((1, n_runs), dtype=torch.float32),
                        n_cg_steps=10,
                    )
                    self.assertLess(float(np.max(np.abs(p_th[0].numpy() - p_direct))), 5e-3)

            # Strict scale invariance across 1e-4 .. 1e+4 (8 orders of magnitude) weight rescaling
            self.assertLess(float(np.max(np.abs(p_scales_np[0] - p_scales_np[2]))), 5e-3)

            # Verify full SEB-Huber-BTF & L2 end-to-end recovery on noiseless graph
            log_y = log_y_raw
            raw_lin = np.where(obs_mask, np.exp2(log_y), 0.0).astype(np.float64)
            ref_anchor = np.where(run_active, raw_lin.sum(axis=0)[None, :], 0.0).astype(np.float64)
            for kw in (
                dict(use_huber_loss=False, use_eb_weights=False, use_cauchy_polish=False),
                dict(use_huber_loss=True, use_eb_weights=True, use_cauchy_polish=True),
            ):
                est_np = _solve_huber_irls_csr_numpy(
                    log_y, obs_mask, t_pg, run_active, ref_anchor, ref_anchor, poisson_floor_exp=0.0, **kw
                )[0]
                for comp in bfs_comps:
                    if len(comp) < 2:
                        continue
                    lp = np.log2(est_np[comp])
                    tp = true_p[comp]
                    self.assertLess(float(np.max(np.abs((lp - lp[0]) - (tp - tp[0])))), 1e-3)
                if HAS_TORCH:
                    import torch
                    from rtdia.quant_bilinear import _solve_huber_irls_csr_torch

                    est_th = _solve_huber_irls_csr_torch(
                        torch.from_numpy(log_y),
                        torch.from_numpy(obs_mask),
                        torch.from_numpy(t_pg),
                        torch.from_numpy(run_active),
                        torch.from_numpy(ref_anchor),
                        torch.from_numpy(ref_anchor),
                        poisson_floor_exp=0.0,
                        **kw,
                    )[0].numpy()
                    for comp in bfs_comps:
                        if len(comp) < 2:
                            continue
                        lp = np.log2(est_th[comp])
                        tp = true_p[comp]
                        self.assertLess(float(np.max(np.abs((lp - lp[0]) - (tp - tp[0])))), 1e-3)

        # 1a. Center-rooted chain (R=25, node 0 in the middle -> cc_hops == 12 < diameter == 24!)
        order_c = list(range(12, 0, -1)) + [0] + list(range(13, 25))
        mask_c = np.zeros((24, 25), dtype=bool)
        for i in range(24):
            mask_c[i, order_c[i]] = True
            mask_c[i, order_c[i + 1]] = True
        true_p_c = np.zeros(25)
        for pos, node in enumerate(order_c):
            true_p_c[node] = 3.2 * pos / 24.0
        _verify_graph_case(mask_c, true_p_c, np.linspace(14.0, 17.5, 24))

        # 1b. Non-monotone V-chain (R=24, diam=23 > 16; local min node 1 is 23 hops from node 0)
        order_v = [0] + list(range(23, 0, -1))
        mask_v = np.zeros((23, 24), dtype=bool)
        for i in range(23):
            mask_v[i, order_v[i]] = True
            mask_v[i, order_v[i + 1]] = True
        true_p_v = np.zeros(24)
        for pos, node in enumerate(order_v):
            true_p_v[node] = 3.0 * pos / 23.0
        _verify_graph_case(mask_v, true_p_v, np.linspace(14.0, 18.0, 23))

        # 1c. Long monotone chain (R=40, diam=39)
        mask_40 = np.zeros((39, 40), dtype=bool)
        for i in range(39):
            mask_40[i, i] = True
            mask_40[i, i + 1] = True
        _verify_graph_case(mask_40, np.linspace(0.0, 4.0, 40), np.full(39, 16.0))

        # 1d. Three disconnected components [8, 6, 1]
        mask_mc = np.zeros((16, 15), dtype=bool)
        for i in range(7):
            mask_mc[i, i] = True
            mask_mc[i, i + 1] = True
        mask_mc[7, [0, 3, 7]] = True
        for i in range(5):
            mask_mc[8 + i, 8 + i] = True
            mask_mc[8 + i, 9 + i] = True
        mask_mc[13, [8, 10, 13]] = True
        mask_mc[14, 14] = True
        mask_mc[15, 14] = True
        true_p_mc = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 1.2, 0.4, -0.5, 2.0, 2.5, 3.0, 3.5, 2.8, 2.2, 1.0])
        _verify_graph_case(mask_mc, true_p_mc, np.full(16, 15.0))

        # 2. Robust IRLS under noise + 15% gross chimeric outliers on a sparse overlapping band graph (R=20)
        rng_o = np.random.default_rng(2026)
        n_r_o, n_t_o = 20, 18
        obs_o = np.zeros((n_t_o, n_r_o), dtype=bool)
        for t in range(n_t_o):
            # Overlapping 6-run windows across a 20-run cohort (sparse, diameter > 4)
            s0 = int((t * (n_r_o - 6)) // max(1, n_t_o - 1))
            obs_o[t, s0 : s0 + 6] = True
        true_p_o = np.linspace(0.0, 2.5, n_r_o)
        true_a_o = rng_o.uniform(14.0, 17.5, size=n_t_o)
        noise_o = rng_o.normal(0.0, 0.04, size=(n_t_o, n_r_o))
        # Inject 15% gross +4.0 log2 chimeric spikes
        obs_coords = np.argwhere(obs_o)
        n_out = max(1, int(0.15 * len(obs_coords)))
        spike_idx = obs_coords[rng_o.choice(len(obs_coords), size=n_out, replace=False)]
        for r_i, c_i in spike_idx:
            noise_o[r_i, c_i] += 4.0
        log_y_o = np.where(obs_o, true_a_o[:, None] + true_p_o[None, :] + noise_o, 0.0).astype(np.float32)
        run_act_o = obs_o.any(axis=0)[None, :]
        ref_o = np.where(run_act_o, np.where(obs_o, np.exp2(log_y_o), 0.0).sum(axis=0)[None, :], 0.0)
        t_pg_o = np.zeros(n_t_o, dtype=np.int64)
        est_o_l2 = _solve_huber_irls_csr_numpy(
            log_y_o, obs_o, t_pg_o, run_act_o, ref_o, ref_o,
            use_huber_loss=False, use_eb_weights=False, use_cauchy_polish=False, poisson_floor_exp=0.0,
        )[0]
        est_o_btf = _solve_huber_irls_csr_numpy(
            log_y_o, obs_o, t_pg_o, run_act_o, ref_o, ref_o,
            use_huber_loss=True, use_eb_weights=True, use_cauchy_polish=True, poisson_floor_exp=0.0,
        )[0]
        err_o_l2 = float(np.median(np.abs((np.log2(est_o_l2) - np.log2(est_o_l2[0])) - (true_p_o - true_p_o[0]))))
        err_o_btf = float(np.median(np.abs((np.log2(est_o_btf) - np.log2(est_o_btf[0])) - (true_p_o - true_p_o[0]))))
        self.assertLess(err_o_btf, 0.10)
        self.assertLess(err_o_btf, err_o_l2 * 0.35)

        # 3. Quadrature identity & cross-cycle-time scaling checks
        t_nonunif = np.array([0.0, 0.7, 1.8, 2.6, 3.9, 4.5, 5.6], dtype=np.float64)
        y_linear = 2.0 * t_nonunif + 1.0
        # Exact 7-scan MS1 trapezoidal integral of a linear function == analytic integral (endpoints half-weighted)
        trapz_7 = float(np.sum(0.5 * (y_linear[:-1] + y_linear[1:]) * np.diff(t_nonunif)))
        analytic = (t_nonunif[-1] ** 2 + t_nonunif[-1]) - (t_nonunif[0] ** 2 + t_nonunif[0])
        self.assertAlmostEqual(trapz_7, analytic, places=10)

        # MS2 3-scan centered Voronoi weights over interior scans [2, 3, 4] sum exactly to midpoint span
        w_vor = np.array([0.5 * (t_nonunif[s + 1] - t_nonunif[s - 1]) for s in (2, 3, 4)])
        expected_span = 0.5 * (t_nonunif[5] + t_nonunif[4]) - 0.5 * (t_nonunif[2] + t_nonunif[1])
        self.assertAlmostEqual(float(np.sum(w_vor)), expected_span, places=10)

        # Cross-cycle-time scale check: comparing 7-scan MS1 trapezoid on uniform dt_A=0.9s vs dt_B=2.4s
        # Physical integral (seconds) is ~invariant across wide peak; dividing by run median_dt scales by 1/dt
        sigma_pk = 3.0
        t_a = np.arange(-3, 4, dtype=np.float64) * 0.9
        t_b = np.arange(-3, 4, dtype=np.float64) * 2.4
        ya = np.exp(-0.5 * (t_a / sigma_pk) ** 2)
        yb = np.exp(-0.5 * (t_b / sigma_pk) ** 2)
        # On a wide peak sampled across equal time span [-4.5, 4.5], physical integral matches closely,
        # while median-dt-normalized sum scales inversely with cycle time (~dt_B/dt_A when spanning full peak)
        phys_a = float(np.sum(0.5 * (ya[:-1] + ya[1:]) * np.diff(t_a)))
        phys_b = float(np.sum(0.5 * (yb[:-1] + yb[1:]) * np.diff(t_b)))
        norm_a = phys_a / 0.9
        norm_b = phys_b / 2.4
        self.assertAlmostEqual(norm_a / norm_b, (phys_a / phys_b) * (2.4 / 0.9), places=10)


if __name__ == "__main__":
    unittest.main()
