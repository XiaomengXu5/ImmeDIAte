# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""Unit & API integration tests for ImmeDIAte Web v1 backend (Result Explorer + Two-Tier XIC)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestIonAnnotator(unittest.TestCase):
    def test_parse_and_annotate_by_ions(self) -> None:
        from webapp.backend.ion_annotator import (
            annotate_fragment_mzs,
            compute_precursor_mz,
            theoretical_by_ions,
        )

        prec = "ELISNSSDALDK2"
        pmz, chg = compute_precursor_mz(prec)
        self.assertEqual(chg, 2)
        self.assertGreater(pmz, 600.0)
        self.assertLess(pmz, 700.0)

        ions = theoretical_by_ions(prec)
        ion_map = dict(ions)
        self.assertIn("y5+", ion_map)
        self.assertIn("b4+", ion_map)

        # Exact + 3 ppm perturbed fragments should resolve back to y5+ and b4+
        test_mzs = [ion_map["y5+"] * (1.0 + 3e-6), ion_map["b4+"] * (1.0 - 4e-6), 0.0]
        labels = annotate_fragment_mzs(prec, test_mzs)
        self.assertEqual(labels[0], "y5+")
        self.assertEqual(labels[1], "b4+")
        self.assertEqual(labels[2], "F3")


try:
    import fastapi  # noqa: F401
    import httpx  # noqa: F401

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(
    HAS_FASTAPI,
    "Optional web dependencies (fastapi/httpx) not installed; install webapp/requirements-web.txt to run Web API tests",
)
class TestWebAppBackendEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        from webapp.backend.app import create_app
        from webapp.backend.config import AppConfig

        cls._tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls._tmpdir.name)
        cls.cfg = AppConfig(
            demo_root_dir=root / "demo",
            state_file=root / "state.json",
            allowed_roots=[root],
        )
        cls.app = create_app(cls.cfg)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_demo_cohort_full_workflow(self) -> None:
        # 1. Health endpoint
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["product"], "ImmeDIAte")

        # 2. Load built-in authentic Demo Cohort (.gpuquant + .csrbin + TSV)
        r = self.client.post("/api/cohorts/demo")
        self.assertEqual(r.status_code, 200, r.text)
        ov = r.json()
        cid = ov["cohort_id"]
        self.assertEqual(ov["kpis"]["n_runs"], 12)
        self.assertEqual(ov["kpis"]["n_proteins"], 96)
        self.assertTrue(ov["artifacts"]["tier1_explain_ready"])
        self.assertTrue(ov["artifacts"]["tier2_xic_ready"])
        self.assertEqual(ov["artifacts"]["n_gpuquant"], 12)
        self.assertEqual(ov["artifacts"]["n_csrbin"], 3)

        # Verify QC fault states include NORMAL, COLUMN_AGING_DRIFT, and MISSED_INJECTION_EMPTY_VIAL
        faults = {run["qc_fault"] for run in ov["runs"]}
        self.assertIn("NORMAL", faults)
        self.assertIn("COLUMN_AGING_DRIFT", faults)
        self.assertIn("MISSED_INJECTION_EMPTY_VIAL", faults)

        # 3. Matrix analytics (correlation heatmap, PCA, CV%)
        r = self.client.get(f"/api/cohorts/{cid}/analytics")
        self.assertEqual(r.status_code, 200, r.text)
        an = r.json()
        self.assertEqual(len(an["correlation_matrix"]), 12)
        self.assertEqual(len(an["pca"]["points"]), 12)
        self.assertGreater(an["pca"]["explained_variance_pct"][0], 0.0)
        self.assertGreater(len(an["cv"]["groups"]), 0)

        # 4. Two-group Volcano plot (Demo_Drug_56C vs Demo_Heat_56C)
        r = self.client.get(
            f"/api/cohorts/{cid}/volcano",
            params={"group_a": "Demo_Heat_56C", "group_b": "Demo_Drug_56C"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        vol = r.json()
        self.assertGreater(len(vol["points"]), 50)
        self.assertGreater(vol["n_up"], 0)  # Drug-stabilized targets (HSP90/BRD4/PARP1/TP53)

        # 5. Protein search + protein detail
        r = self.client.get(f"/api/cohorts/{cid}/proteins", params={"q": "HSP90"})
        self.assertEqual(r.status_code, 200)
        plist = r.json()
        self.assertGreaterEqual(plist["total"], 2)
        pg = plist["items"][0]["protein_group"]

        r = self.client.get(f"/api/cohorts/{cid}/proteins/{pg}")
        self.assertEqual(r.status_code, 200)
        pdet = r.json()
        self.assertEqual(len(pdet["profile"]), 12)
        self.assertGreaterEqual(len(pdet["precursors"]), 1)
        prec_str = pdet["precursors"][0]["precursor_str"]

        # 6. Tier-1 Zero-Reread Explainability (.gpuquant)
        csr_run = next(run["run_name"] for run in ov["runs"] if run["has_csrbin"])
        r = self.client.get(
            f"/api/cohorts/{cid}/explain",
            params={"precursor": prec_str, "run": csr_run},
        )
        self.assertEqual(r.status_code, 200, r.text)
        exp = r.json()
        self.assertTrue(exp["available"])
        self.assertEqual(len(exp["top3_apexes"]), 3)
        self.assertGreaterEqual(len(exp["fragments"]), 6)
        self.assertEqual(len(exp["feature_pillars"]), 4)
        self.assertEqual(len(exp["radar"]), 6)

        # 7. Cross-run MBR provenance
        r = self.client.get(
            f"/api/cohorts/{cid}/provenance",
            params={"precursor": prec_str},
        )
        self.assertEqual(r.status_code, 200, r.text)
        prov = r.json()
        self.assertEqual(len(prov["runs"]), 12)

        # 8. Tier-2 True Scan-by-Scan XIC extraction from `.csrbin`
        r = self.client.get(
            f"/api/cohorts/{cid}/xic",
            params={"precursor": prec_str, "run": csr_run, "half_win": 20.0},
        )
        self.assertEqual(r.status_code, 200, r.text)
        xic = r.json()
        self.assertTrue(xic["available"], xic.get("reason"))
        self.assertGreater(len(xic["rt_axis_ms2"]), 10)
        self.assertGreaterEqual(len(xic["ms2_traces"]), 6)
        self.assertEqual(len(xic["ms1_traces"]), 4)  # M-1, M0, M+1, M+2
        # Confirm real non-zero chromatographic peak extracted!
        max_ms2 = max(max(tr["intensities"]) for tr in xic["ms2_traces"])
        self.assertGreater(max_ms2, 100.0)
        m0_trace = next(tr for tr in xic["ms1_traces"] if tr["label"] == "M0")
        self.assertGreater(max(m0_trace["intensities"]), 50.0)

        # 9. Download pg_matrix artifact
        r = self.client.get(f"/api/cohorts/{cid}/download/pg_matrix")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Protein.Group", r.text)

        # 10. Allowed-roots security check
        r = self.client.get("/api/fs/browse", params={"path": "/etc"})
        self.assertEqual(r.status_code, 403)

        # 11. /api/cohorts must never 500 even on restricted macOS roots
        r = self.client.get("/api/cohorts")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertGreaterEqual(len(r.json()["cohorts"]), 1)

        # 12. Search capabilities & CLI preview for Stage-2 Re-Quant
        r = self.client.get("/api/search/capabilities")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["can_run_stage2_cpu"])

        r = self.client.post(
            "/api/search/preview",
            json={
                "mode": "stage2",
                "cohort_dir": ov["root_dir"],
                "out_dir": ov["root_dir"],
                "out_prefix": "test_requant",
                "quant_backend": "huber_irls",
            },
        )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["n_matched_files"], 12)
        self.assertIn("run_stage2_cli.py", r.json()["cli_preview"])


if __name__ == "__main__":
    unittest.main()
