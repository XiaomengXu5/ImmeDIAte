# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""Unit tests for the unified `immediate` CLI entry point (`rtdia.cli`)."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rtdia.cli import build_dispatch_plan, find_repo_root, main as cli_main  # noqa: E402


class TestImmediateCLI(unittest.TestCase):
    def test_find_repo_root(self) -> None:
        root = find_repo_root()
        self.assertTrue((root / "benchmarks" / "run_cohort_stage1.py").is_file())
        self.assertTrue((root / "benchmarks" / "run_libfree_pipeline.py").is_file())
        self.assertTrue((root / "webapp" / "start_immediate_web.py").is_file())

    def test_dispatch_plan_commands(self) -> None:
        self.assertEqual(build_dispatch_plan([]), ("help", []))
        self.assertEqual(build_dispatch_plan(["--help"]), ("help", []))
        self.assertEqual(build_dispatch_plan(["--version"]), ("version", []))

        # `build-lib` automatically appends --stop-after-distill for real runs, but not for --help
        cmd, rest = build_dispatch_plan(
            ["build-lib", "--predicted-lib", "human.parquet", "--raw-dir", "raw", "--out-dir", "out"]
        )
        self.assertEqual(cmd, "build-lib")
        self.assertIn("--stop-after-distill", rest)

        cmd_h, rest_h = build_dispatch_plan(["build-lib", "--help"])
        self.assertEqual(cmd_h, "build-lib")
        self.assertNotIn("--stop-after-distill", rest_h)

        # `app` and its alias `desktop` both dispatch to `app`
        self.assertEqual(build_dispatch_plan(["app", "--demo"]), ("app", ["--demo"]))
        self.assertEqual(build_dispatch_plan(["desktop", "--demo"]), ("app", ["--demo"]))

        # Unknown command raises ValueError
        with self.assertRaises(ValueError):
            build_dispatch_plan(["nonexistent"])

    def test_cli_help_and_version_exit_zero(self) -> None:
        self.assertEqual(cli_main(["--help"]), 0)
        self.assertEqual(cli_main(["--version"]), 0)
        self.assertEqual(cli_main(["bad-cmd"]), 2)

    def test_predict_lib_help_via_module(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{REPO_ROOT / 'engine'}{os.pathsep}{REPO_ROOT}"
        proc = subprocess.run(
            [sys.executable, "-m", "rtdia.cli", "predict-lib", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(REPO_ROOT),
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--fasta", proc.stdout)
        self.assertIn("--out", proc.stdout)
        self.assertIn("--log-file", proc.stdout)

    def test_live_console_and_utf8_log_tee_handles_gbk_and_restores_streams(self) -> None:
        import io
        import tempfile
        from rtdia.logging_utils import resolve_log_path, tee_console_and_log

        class _GbkConsole(io.StringIO):
            encoding = "gbk"

            def write(self, s: str) -> int:
                s.encode("gbk")  # raises UnicodeEncodeError on non-GBK glyphs
                return super().write(s)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            self.assertIsNone(resolve_log_path("none", td_p / "a.log"))
            log_p = resolve_log_path(None, td_p / "run.log")
            self.assertEqual(log_p, td_p / "run.log")

            orig_out, orig_err = sys.stdout, sys.stderr
            fake_out, fake_err = _GbkConsole(), _GbkConsole()
            sys.stdout, sys.stderr = fake_out, fake_err
            try:
                with tee_console_and_log(log_p):
                    print("Pass-1 Δmz=0.000 ±0.05 ✓")
                    print("warn line", file=sys.stderr)
            finally:
                cur_out, cur_err = sys.stdout, sys.stderr
                sys.stdout, sys.stderr = orig_out, orig_err

            self.assertIs(cur_out, fake_out)
            self.assertIs(cur_err, fake_err)
            # Console received GBK-safe output without crashing; UTF-8 file keeps exact glyphs
            self.assertIn("Pass-1", fake_out.getvalue())
            self.assertIn("warn line", fake_err.getvalue())
            logged = log_p.read_text(encoding="utf-8")
            self.assertIn("Pass-1 Δmz=0.000 ±0.05 ✓", logged)
            self.assertIn("warn line", logged)


if __name__ == "__main__":
    unittest.main()
