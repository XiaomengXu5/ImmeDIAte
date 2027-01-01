# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Unit tests for Milestone A statistical fixes (A1–A5):
  - A1: Canonical stripped-sequence extraction (Target/Decoy & multi-charge symmetry)
  - A2: Picked-then-Stratified 1% Protein-Group TDC (`>=2-pep` vs `<=1-pep`)
  - A3: Sequence-grouped 3-fold CV in Stage-2 Joint Pass-2 MBR (zero cross-charge leakage)
  - A4: Separate existing-PG reinforcement vs brand-new PG x run cell MBR gating
  - A5: Standard Smyth (2004) arithmetic variance shrinkage sensitivity switch
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "engine"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rtdia.joint_mbr import (  # noqa: E402
    JointPass2ScoredState,
    materialize_joint_pass2_tensors,
    score_joint_pass2_cohort,
)
from rtdia.protocol import fnv1a_64  # noqa: E402
from rtdia.quant_bilinear import (  # noqa: E402
    _solve_huber_irls_csr_numpy,
    solve_huber_irls_cohort,
)
from rtdia.scoring import (  # noqa: E402
    canonical_stripped_sequence,
    compute_picked_protein_fdr,
    extract_canonical_stripped_seqs,
)


class TestMilestoneAStatisticalFixes(unittest.TestCase):
    def test_a1_canonical_stripped_sequence_symmetry(self) -> None:
        samples = [
            ("PEPTIDEC(UniMod:4)K2", "PEPTIDECK"),
            ("DECOY_PEPTIDEC(UniMod:4)K2", "PEPTIDECK"),
            ("PEPTIDEC(UniMod:4)K3", "PEPTIDECK"),
            ("(UniMod:1)M(UniMod:35)AAA[Carbamidomethyl]R4", "MAAA" + "R"),
            ("DECOY_(UniMod:1)M(UniMod:35)AAA[Carbamidomethyl]R2", "MAAAR"),
            ("ACDEFGHIK_2", "ACDEFGHIK"),
            ("ACDEFGHIK.3", "ACDEFGHIK"),
        ]
        for raw, expected in samples:
            self.assertEqual(canonical_stripped_sequence(raw), expected)

        arr = np.array([s[0] for s in samples], dtype=object)
        out = extract_canonical_stripped_seqs(arr)
        self.assertEqual(out.tolist(), [s[1] for s in samples])

        # Target & paired Decoy & different charges map to identical CV fold
        f_t2 = fnv1a_64(canonical_stripped_sequence("PEPTIDEC(UniMod:4)K2")) % 3
        f_t3 = fnv1a_64(canonical_stripped_sequence("PEPTIDEC(UniMod:4)K3")) % 3
        f_d2 = fnv1a_64(canonical_stripped_sequence("DECOY_PEPTIDEC(UniMod:4)K2")) % 3
        self.assertEqual(f_t2, f_t3)
        self.assertEqual(f_t2, f_d2)

    def test_a2_picked_then_stratified_pg_fdr_controls_1pep_tail(self) -> None:
        rng = np.random.default_rng(2026)
        # Build proteome-scale synthetic search:
        #   - 800 true multi-peptide human proteins (3 peptides each, strong signal)
        #   - 200 true single-peptide human proteins (1 peptide each, strong signal)
        #   - 1,000 absent/null proteins (3 peptides each, pure null N(0, 1))
        # Paired 1:1 with symmetric decoys.
        scores_t, scores_d = [], []
        pgs_t, pgs_d = [], []
        seqs_t, seqs_d = [], []

        for i in range(800):
            pg = f"P_MULTI_{i:04d}"
            for j in range(3):
                sq = f"SEQM{i:04d}P{j}"
                scores_t.append(float(rng.normal(6.5, 0.8)))
                scores_d.append(float(rng.normal(0.0, 1.0)))
                pgs_t.append(pg)
                pgs_d.append(f"DECOY_{pg}")
                seqs_t.append(sq)
                seqs_d.append(sq)

        for i in range(200):
            pg = f"P_SINGLE_{i:04d}"
            sq = f"SEQS{i:04d}P0"
            scores_t.append(float(rng.normal(5.8, 0.8)))
            scores_d.append(float(rng.normal(0.0, 1.0)))
            pgs_t.append(pg)
            pgs_d.append(f"DECOY_{pg}")
            seqs_t.append(sq)
            seqs_d.append(sq)

        for i in range(1000):
            pg = f"P_NULL_{i:04d}"
            for j in range(3):
                sq = f"SEQN{i:04d}P{j}"
                scores_t.append(float(rng.normal(0.0, 1.0)))
                scores_d.append(float(rng.normal(0.0, 1.0)))
                pgs_t.append(pg)
                pgs_d.append(f"DECOY_{pg}")
                seqs_t.append(sq)
                seqs_d.append(sq)

        sc = np.array(scores_t + scores_d, dtype=np.float64)
        is_d = np.array([False] * len(scores_t) + [True] * len(scores_d), dtype=bool)
        valid = np.ones((len(sc),), dtype=bool)
        pg_arr = np.array(pgs_t + pgs_d, dtype=object)
        proto = np.ones((len(sc),), dtype=bool)
        seq_arr = np.array(seqs_t + seqs_d, dtype=object)

        q_glob, nt_g, nd_g, det_g = compute_picked_protein_fdr(
            sc, is_d, valid, pg_arr, proto, stripped_seq=seq_arr, stratify_by_peptide_count=False, return_details=True
        )
        q_strat, nt_s, nd_s, det_s = compute_picked_protein_fdr(
            sc, is_d, valid, pg_arr, proto, stripped_seq=seq_arr, stratify_by_peptide_count=True, return_details=True
        )
        self.assertTrue(det_g["used_multi_pep"])
        self.assertFalse(det_g["stratified"])
        self.assertTrue(det_s["used_multi_pep"])
        self.assertTrue(det_s["stratified"])

        # Both pooled and stratified recover nearly all 800 true multi-peptide proteins
        pass_2p_strat = {pg for pg, q in q_strat.items() if q <= 0.01 and det_s["pg_n_distinct_peps"].get(pg, 0) >= 2}
        true_2p_hits = sum(1 for pg in pass_2p_strat if pg.startswith("P_MULTI_"))
        null_2p_hits = sum(1 for pg in pass_2p_strat if pg.startswith("P_NULL_"))
        self.assertGreater(true_2p_hits, 780)
        self.assertLessEqual(null_2p_hits / max(1, len(pass_2p_strat)), 0.015)

        # Stratified 1-pep false-positive count must be <= global 1-pep false-positive count (strictly tighter on 1-pep)
        null_1p_glob = sum(
            1 for pg, q in q_glob.items() if q <= 0.01 and pg.startswith("P_NULL_") and det_g["pg_n_distinct_peps"].get(pg, 0) <= 1
        )
        null_1p_strat = sum(
            1 for pg, q in q_strat.items() if q <= 0.01 and pg.startswith("P_NULL_") and det_s["pg_n_distinct_peps"].get(pg, 0) <= 1
        )
        self.assertLessEqual(null_1p_strat, null_1p_glob)
        self.assertLessEqual(null_1p_strat, 6)

    def test_a4_new_pg_cell_gate_separates_existing_vs_new_pg_cells(self) -> None:
        # 2 proteins x 3 runs:
        #   - PG_EXIST has 2 precursors (row 0, row 1); row 0 is present in all 3 runs in Stage-1,
        #     row 1 is missing in run 2 -> rescuing row 1 in run 2 reinforces an EXISTING PG x run cell.
        #   - PG_NEW has 1 precursor (row 2), present in runs 0 & 1 in Stage-1, missing in run 2 ->
        #     rescuing row 2 in run 2 creates a BRAND-NEW PG x run cell!
        # Candidate 0 (row 1, run 2, existing PG): joint_q=0.005, marginal_q=0.04, local_pep=0.05
        # Candidate 1 (row 2, run 2, NEW PG cell): joint_q=0.005, marginal_q=0.04, local_pep=0.05  (fails marginal<=0.01!)
        # Candidate 2 (row 3, run 2, NEW PG cell for PG_STRONG): joint_q=0.002, marginal_q=0.006, local_pep=0.02 (passes marginal<=0.01!)
        n_t, n_r = 4, 3
        base_present = np.array(
            [
                [True, True, True],   # row 0 (PG_EXIST)
                [True, True, False],  # row 1 (PG_EXIST -> run 2 is existing PG cell)
                [True, True, False],  # row 2 (PG_NEW_WEAK -> run 2 is NEW PG cell)
                [True, True, False],  # row 3 (PG_NEW_STRONG -> run 2 is NEW PG cell)
            ],
            dtype=bool,
        )
        base_fa = np.repeat(np.where(base_present[:, :, None], 1000.0, 0.0).astype(np.float32), 6, axis=2)
        base_fc = np.repeat(base_present[:, :, None], 6, axis=2)
        base_ms1 = np.where(base_present, 5000.0, 0.0).astype(np.float32)

        cand_fa = np.full((3, 6), 500.0, dtype=np.float32)
        cand_fc = np.ones((3, 6), dtype=bool)
        state = JointPass2ScoredState(
            run_names=["r0", "r1", "r2"],
            pg_names=["PG_EXIST", "PG_NEW_STRONG", "PG_NEW_WEAK"],
            pg_to_rows={"PG_EXIST": [0, 1], "PG_NEW_STRONG": [3], "PG_NEW_WEAK": [2]},
            pg_to_gene={"PG_EXIST": "G1", "PG_NEW_STRONG": "G3", "PG_NEW_WEAK": "G2"},
            target_global_ids=np.arange(n_t, dtype=np.int64),
            target_prec_ids_str=np.array(["AAA2", "BBB2", "CCC2", "DDD2"], dtype=object),
            target_pgs=np.array(["PG_EXIST", "PG_EXIST", "PG_NEW_WEAK", "PG_NEW_STRONG"], dtype=object),
            target_genes=np.array(["G1", "G1", "G2", "G3"], dtype=object),
            tgt_w3=np.full((n_t, 3), 1.0 / 3.0, dtype=np.float64),
            n_global_precursors_1pct=n_t,
            base_frag_areas=base_fa,
            base_frag_clean=base_fc,
            base_ms1_clean=base_ms1,
            base_present=base_present,
            n_s1_targets_on_rt=int(base_present.sum()),
            n_s1_paired_decoys_on_rt=0,
            null_scale_missing=0.1,
            irt_span=100.0,
            raw_irt_mad=0.2,
            aligned_irt_mad=0.1,
            irt_gate=0.5,
            cand_scores=np.array([2.5, 2.4, 4.0], dtype=np.float32),
            cand_is_decoy=np.array([False, False, False], dtype=bool),
            cand_trow=np.array([1, 2, 3], dtype=np.int32),
            cand_run=np.array([2, 2, 2], dtype=np.int32),
            cand_farea=cand_fa,
            cand_fclean=cand_fc,
            cand_fclean_soft=cand_fc,
            cand_ms1=np.array([1000.0, 1000.0, 1000.0], dtype=np.float32),
            marginal_qvals=np.array([0.04, 0.04, 0.006], dtype=np.float32),
            joint_qvals=np.array([0.005, 0.005, 0.002], dtype=np.float32),
            local_pep=np.array([0.05, 0.05, 0.02], dtype=np.float32),
            timings_sec={},
        )

        # 1. "joint" accepts all 3 (1 existing-PG prec + 2 new PG x run cells)
        p_joint = materialize_joint_pass2_tensors(state, new_pg_cell_gate="joint", verbose=False)
        self.assertEqual(p_joint.n_mbr_rescued_entries, 3)
        self.assertEqual(p_joint.n_mbr_existing_pg_precs, 1)
        self.assertEqual(p_joint.n_mbr_new_pg_precs, 2)
        self.assertEqual(p_joint.n_mbr_new_pg_cells, 2)

        # 2. "marginal" keeps existing-PG prec (row 1) AND strong new PG cell (row 3), rejects weak new PG cell (row 2)
        p_marg = materialize_joint_pass2_tensors(state, new_pg_cell_gate="marginal", verbose=False)
        self.assertEqual(p_marg.n_mbr_rescued_entries, 2)
        self.assertEqual(p_marg.n_mbr_existing_pg_precs, 1)
        self.assertEqual(p_marg.n_mbr_new_pg_cells, 1)
        self.assertTrue(p_marg.s1_present[1, 2])
        self.assertFalse(p_marg.s1_present[2, 2])
        self.assertTrue(p_marg.s1_present[3, 2])

        # 3. "block" keeps existing-PG prec (row 1) ONLY, creates 0 new PG x run cells
        p_blk = materialize_joint_pass2_tensors(state, new_pg_cell_gate="block", verbose=False)
        self.assertEqual(p_blk.n_mbr_rescued_entries, 1)
        self.assertEqual(p_blk.n_mbr_existing_pg_precs, 1)
        self.assertEqual(p_blk.n_mbr_new_pg_cells, 0)
        self.assertTrue(p_blk.s1_present[1, 2])
        self.assertFalse(p_blk.s1_present[2, 2])
        self.assertFalse(p_blk.s1_present[3, 2])

    def test_a5_arithmetic_vs_geometric_eb_shrinkage_switch(self) -> None:
        rng = np.random.default_rng(42)
        n_runs = 8
        true_p = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
        # 6 clean low-noise transitions + 6 noisy transitions -> arithmetic vs geometric EB shrink differently
        m_cnt = 12
        sds = np.array([0.04] * 6 + [0.40] * 6, dtype=np.float64)
        alpha = np.linspace(12.0, 16.0, m_cnt)
        log_y = (alpha[:, None] + true_p[None, :] + rng.normal(0.0, sds[:, None], size=(m_cnt, n_runs))).astype(np.float32)
        m_rel = np.ones((m_cnt, n_runs), dtype=bool)
        t_pg = np.zeros((m_cnt,), dtype=np.int64)
        run_active = np.ones((1, n_runs), dtype=bool)
        ref_anc = np.full((1, n_runs), 1e5, dtype=np.float64)

        out_geom = _solve_huber_irls_csr_numpy(
            log_y, m_rel, t_pg, run_active, ref_anc, ref_anc, eb_shrinkage_mode="geometric"
        )
        out_arith = _solve_huber_irls_csr_numpy(
            log_y, m_rel, t_pg, run_active, ref_anc, ref_anc, eb_shrinkage_mode="arithmetic"
        )
        self.assertTrue(np.all(np.isfinite(out_geom)))
        self.assertTrue(np.all(np.isfinite(out_arith)))

        fc_geom = float(np.mean(np.log2(out_geom[0, 4:])) - np.mean(np.log2(out_geom[0, :4])))
        fc_arith = float(np.mean(np.log2(out_arith[0, 4:])) - np.mean(np.log2(out_arith[0, :4])))
        # Both accurately recover the true +2.0 log2 fold change
        self.assertLess(abs(fc_geom - 2.0), 0.10)
        self.assertLess(abs(fc_arith - 2.0), 0.10)
        # And the two shrinkage formulas produce measurably distinct numerical estimates
        self.assertGreater(float(np.max(np.abs(np.log2(out_geom) - np.log2(out_arith)))), 1e-4)

        # Invalid mode raises cleanly
        with self.assertRaises(ValueError):
            _solve_huber_irls_csr_numpy(
                log_y, m_rel, t_pg, run_active, ref_anc, ref_anc, eb_shrinkage_mode="invalid_mode"
            )

    def test_milestone_b_consensus_quintiles_paired_ci_and_bh_welch(self) -> None:
        import polars as pl
        from benchmarks.audit_hye_quant import (
            _compute_real_user_bh_welch,
            build_consensus_abundance_quintiles,
            compute_paired_bootstrap_diff,
            evaluate_hye_pg_matrix,
        )

        rng = np.random.default_rng(1234)
        n_h, n_y, n_e = 120, 60, 40
        n_tot = n_h + n_y + n_e
        pg_ids = (
            [f"P_H_{i:04d}" for i in range(n_h)]
            + [f"P_Y_{i:04d}" for i in range(n_y)]
            + [f"P_E_{i:04d}" for i in range(n_e)]
        )
        acc_to_sp = {
            **{f"P_H_{i:04d}": "HUMAN" for i in range(n_h)},
            **{f"P_Y_{i:04d}": "YEAST" for i in range(n_y)},
            **{f"P_E_{i:04d}": "ECOLI" for i in range(n_e)},
        }
        true_fc = np.array([0.0] * n_h + [2.0] * n_y + [-2.0] * n_e, dtype=np.float64)
        base_log = rng.uniform(12.0, 22.0, size=(n_tot,))

        # Method A: slope ~ 0.95, low noise; Method B: slope ~ 0.80, 10x arbitrary global scale offset
        def _make_df(slope: float, sd: float, scale_mult: float) -> pl.DataFrame:
            la = base_log[:, None] + 0.5 * slope * true_fc[:, None] + rng.normal(0.0, sd, size=(n_tot, 3))
            lb = base_log[:, None] - 0.5 * slope * true_fc[:, None] + rng.normal(0.0, sd, size=(n_tot, 3))
            data = {"Protein.Group": pg_ids}
            for r in range(3):
                data[f"E10H50Y40_0{r+1}.raw"] = np.exp2(la[:, r]) * scale_mult
                data[f"E40H50Y10_0{r+1}.raw"] = np.exp2(lb[:, r]) * scale_mult
            return pl.DataFrame(data)

        with tempfile.TemporaryDirectory() as tmp:
            p_a = Path(tmp) / "m_a.pg_matrix.tsv"
            p_b = Path(tmp) / "m_b.pg_matrix.tsv"
            _make_df(0.95, 0.08, 1.0).write_csv(p_a, separator="\t")
            _make_df(0.80, 0.14, 10.0).write_csv(p_b, separator="\t")

            shared = set(pg_ids)
            q_map = build_consensus_abundance_quintiles([("A", p_a), ("B", p_b)], shared, acc_to_sp)
            self.assertEqual(len(q_map), n_tot)
            self.assertEqual(set(q_map.values()), {1, 2, 3, 4, 5})

            res_a = evaluate_hye_pg_matrix(p_a, acc_to_sp, restrict_pg_set=shared, fixed_quintile_map=q_map)
            res_b = evaluate_hye_pg_matrix(p_b, acc_to_sp, restrict_pg_set=shared, fixed_quintile_map=q_map)
            self.assertEqual(res_a["quintile_mode"], "consensus")
            self.assertEqual(res_b["quintile_mode"], "consensus")
            self.assertEqual(
                [q["n_quant"] for q in res_a["quintiles"]],
                [q["n_quant"] for q in res_b["quintiles"]],
            )

            # Real-user BH-Welch recovers true DE proteins cleanly with controlled empirical FDP
            bh_a = res_a["de_bh_welch"]
            self.assertGreater(bh_a["bh05_tpr"], 0.90)
            self.assertLessEqual(bh_a["bh05_fdp"], 0.08)

            # Paired bootstrap 95% CI detects the +0.15 slope gain of Method A over Method B
            pd = compute_paired_bootstrap_diff(p_a, p_b, shared, acc_to_sp, n_boot=300)
            self.assertEqual(pd["n_paired"], n_tot)
            self.assertGreater(pd["d_slope_lo"], 0.08)
            self.assertLess(pd["d_hmae_hi"], 0.0)

    def test_v23_promoted_defaults_and_n_sequences_compat(self) -> None:
        import inspect
        from rtdia.search_libfree import distill_empirical_library
        from rtdia.stage2_cohort import (
            prepare_stage2_cohort_tensors,
            quantify_prepared_cohort,
            run_stage2_cohort,
        )

        # Verify promoted Milestone A defaults across the entire engine stack
        s_jm = inspect.signature(score_joint_pass2_cohort).parameters
        self.assertTrue(s_jm["use_stripped_seq_pg_fdr"].default)
        self.assertTrue(s_jm["stratify_pg_fdr"].default)
        self.assertEqual(s_jm["cv_fold_mode"].default, "sequence")

        s_mat = inspect.signature(materialize_joint_pass2_tensors).parameters
        self.assertEqual(s_mat["new_pg_cell_gate"].default, "marginal")

        s_prep = inspect.signature(prepare_stage2_cohort_tensors).parameters
        self.assertTrue(s_prep["use_stripped_seq_pg_fdr"].default)
        self.assertTrue(s_prep["stratify_pg_fdr"].default)
        self.assertEqual(s_prep["cv_fold_mode"].default, "sequence")
        self.assertEqual(s_prep["new_pg_cell_gate"].default, "marginal")

        s_q = inspect.signature(quantify_prepared_cohort).parameters
        self.assertFalse(s_q["use_cauchy_polish"].default)
        self.assertEqual(s_q["eb_shrinkage_mode"].default, "arithmetic")

        s_r = inspect.signature(run_stage2_cohort).parameters
        self.assertFalse(s_r["use_cauchy_polish"].default)
        self.assertEqual(s_r["eb_shrinkage_mode"].default, "arithmetic")
        self.assertEqual(s_r["cv_fold_mode"].default, "sequence")
        self.assertEqual(s_r["new_pg_cell_gate"].default, "marginal")

        s_btf = inspect.signature(solve_huber_irls_cohort).parameters
        self.assertFalse(s_btf["use_cauchy_polish"].default)
        self.assertEqual(s_btf["eb_shrinkage_mode"].default, "arithmetic")

        s_dist = inspect.signature(distill_empirical_library).parameters
        self.assertTrue(s_dist["stratify_pg_fdr"].default)

    def test_v231_solve_maxlfq_max_transitions_zero_uses_all_transitions(self) -> None:
        from rtdia.stage2_cohort import solve_maxlfq_protein

        mat = np.array(
            [
                [100.0, 200.0, 400.0, 800.0],
                [50.0, 100.0, 200.0, 400.0],
                [25.0, 50.0, 100.0, 200.0],
                [10.0, 20.0, 40.0, 80.0],
            ],
            dtype=np.float64,
        )
        ref = solve_maxlfq_protein(mat, mat, max_transitions=4)
        out_zero = solve_maxlfq_protein(mat, mat, max_transitions=0)
        out_neg = solve_maxlfq_protein(mat, mat, max_transitions=-1)

        self.assertTrue(np.all(np.isfinite(out_zero)))
        self.assertTrue(np.all(np.isfinite(out_neg)))
        np.testing.assert_allclose(out_zero, ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_neg, ref, rtol=1e-6, atol=1e-6)
        # Adjacent runs double in abundance -> exact +1.0 log2 step
        diffs = np.diff(np.log2(out_zero))
        np.testing.assert_allclose(diffs, np.ones(3), rtol=1e-5, atol=1e-5)

    def test_v231_reporting_tier_primary_export_and_loader_compat(self) -> None:
        import polars as pl
        from benchmarks.audit_hye_quant import load_pg_matrix_for_hye
        from rtdia.stage2_cohort import Stage2CohortResult
        from webapp.backend.cohort_loader import CohortArtifactPaths, LoadedCohort
        from webapp.backend.config import LocalStateStore

        # Stage2CohortResult exposes primary-tier fields
        self.assertTrue(hasattr(Stage2CohortResult, "__dataclass_fields__"))
        self.assertIn("n_primary_proteins_2plus_pep", Stage2CohortResult.__dataclass_fields__)
        self.assertIn("primary_pg_matrix_path", Stage2CohortResult.__dataclass_fields__)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pg_tsv = td_p / "demo.pg_matrix.tsv"
            pl.DataFrame(
                {
                    "Protein.Group": ["P1", "P2"],
                    "Genes": ["G1", "G2"],
                    "N.Sequences": [3, 1],
                    "Reporting.Tier": ["primary_2plus_pep", "exploratory_1pep"],
                    "E10H50Y40_01": [1000.0, 500.0],
                    "E40H50Y10_01": [1050.0, 480.0],
                }
            ).write_csv(pg_tsv, separator="\t")

            # audit_hye_quant loader must exclude Reporting.Tier from run columns
            _, _, _, cols_a, cols_b = load_pg_matrix_for_hye(pg_tsv, "E10H50Y40", "E40H50Y10")
            self.assertEqual(cols_a, ["E10H50Y40_01"])
            self.assertEqual(cols_b, ["E40H50Y10_01"])

            # LoadedCohort must exclude Reporting.Tier and N.Sequences from run names
            paths = CohortArtifactPaths(
                cohort_id="demo",
                root_dir=td_p,
                label="demo",
                pg_matrix_path=pg_tsv,
                pr_matrix_path=None,
                qc_summary_path=None,
                staver_pg_path=None,
                library_index_path=None,
                speclib_path=None,
                gpuquant_map={},
                csrbin_map={},
            )
            loaded = LoadedCohort(paths, LocalStateStore(td_p / "state.db"))
            self.assertEqual(loaded.run_names, ["E10H50Y40_01", "E40H50Y10_01"])

    def test_v231_paired_bootstrap_six_metrics_with_fixed_quintiles(self) -> None:
        import polars as pl
        from benchmarks.audit_hye_quant import (
            build_consensus_abundance_quintiles,
            compute_paired_bootstrap_diff,
        )

        rng = np.random.default_rng(7)
        n_h, n_y, n_e = 180, 90, 45
        pgs = [f"H{i:04d}" for i in range(n_h)] + [f"Y{i:04d}" for i in range(n_y)] + [f"E{i:04d}" for i in range(n_e)]
        acc_to_sp = {p: ("HUMAN" if p.startswith("H") else ("YEAST" if p.startswith("Y") else "ECOLI")) for p in pgs}
        true_fc = np.array([0.0] * n_h + [2.0] * n_y + [-2.0] * n_e)
        base = rng.uniform(13.0, 21.0, size=len(pgs))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_a, p_b = td_p / "a.tsv", td_p / "b.tsv"
            for path, slope, sd in ((p_a, 0.94, 0.05), (p_b, 0.80, 0.09)):
                cols = {"Protein.Group": pgs, "Genes": pgs, "N.Sequences": [3] * len(pgs), "Reporting.Tier": ["primary_2plus_pep"] * len(pgs)}
                for r in range(3):
                    cols[f"E10H50Y40_0{r+1}"] = np.power(2.0, base + slope * true_fc + rng.normal(0.0, sd, len(pgs)))
                    cols[f"E40H50Y10_0{r+1}"] = np.power(2.0, base + rng.normal(0.0, sd, len(pgs)))
                pl.DataFrame(cols).write_csv(path, separator="\t")

            q_map = build_consensus_abundance_quintiles([("A", p_a), ("B", p_b)], set(pgs), acc_to_sp)
            pd = compute_paired_bootstrap_diff(p_a, p_b, set(pgs), acc_to_sp, n_boot=200, fixed_quintile_map=q_map)
            for k, lo, hi in (
                ("d_slope", "d_slope_lo", "d_slope_hi"),
                ("d_q1_slope", "d_q1_slope_lo", "d_q1_slope_hi"),
                ("d_cv_pp", "d_cv_lo", "d_cv_hi"),
                ("d_hmae", "d_hmae_lo", "d_hmae_hi"),
                ("d_ymae", "d_ymae_lo", "d_ymae_hi"),
                ("d_emae", "d_emae_lo", "d_emae_hi"),
            ):
                self.assertIn(k, pd)
                self.assertIn(lo, pd)
                self.assertIn(hi, pd)
                self.assertTrue(np.isfinite(pd[k]))
            self.assertGreater(pd["d_slope_lo"], 0.08)
            self.assertGreater(pd["d_q1_slope_lo"], 0.05)
            self.assertLess(pd["d_ymae_hi"], 0.0)
            self.assertLess(pd["d_emae_hi"], 0.0)


if __name__ == "__main__":
    unittest.main()
