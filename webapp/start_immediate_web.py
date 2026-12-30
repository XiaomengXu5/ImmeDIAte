#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
One-command cross-platform launcher for ImmeDIAte Web (Windows GPU Workstation & macOS/Linux).

Usage:
    python webapp/start_immediate_web.py --port 8080 --cohort /path/to/cohort_dir
    python webapp/start_immediate_web.py --demo
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys

WEBAPP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = WEBAPP_ROOT.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch ImmeDIAte — Result Explorer & Chromatographic Explainability Web App"
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    parser.add_argument("--cohort", default=None, help="Optional cohort output directory to pre-pin on startup")
    parser.add_argument("--demo", action="store_true", help="Pre-generate and pin the built-in 12-run demo cohort")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload (development)")
    args = parser.parse_args()

    from webapp.backend.cohort_loader import CohortRegistry
    from webapp.backend.config import AppConfig, LocalStateStore
    from webapp.backend.demo_data import ensure_demo_cohort

    cfg = AppConfig(host=args.host, port=args.port)
    store = LocalStateStore(cfg.state_file)
    reg = CohortRegistry(cfg, store)

    if args.demo:
        demo_dir = ensure_demo_cohort(cfg.demo_root_dir)
        reg.open_cohort(demo_dir, pin=True)
        print(f"[ImmeDIAte] Demo cohort ready at: {demo_dir}")

    if args.cohort:
        c_path = Path(args.cohort).expanduser().resolve()
        cohort = reg.open_cohort(c_path, pin=True)
        print(f"[ImmeDIAte] Pre-loaded cohort '{cohort.paths.label}' ({len(cohort.run_names)} runs)")

    lan_ip = _detect_lan_ip()
    print("")
    print("  ==============================================================")
    print("    ImmeDIAte v1 — DIA Result Explorer & XIC Explainability")
    print("  ==============================================================")
    print(f"    Local URL :  http://127.0.0.1:{args.port}")
    if args.host in ("0.0.0.0", "::"):
        print(f"    LAN URL   :  http://{lan_ip}:{args.port}")
    print(f"    API Docs  :  http://127.0.0.1:{args.port}/docs")
    print("  ==============================================================")
    print("")

    import uvicorn

    uvicorn.run(
        "webapp.backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
