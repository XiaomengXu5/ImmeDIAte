# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Lightweight Subprocess Search Launcher & Single-GPU FIFO Queue for ImmeDIAte Web.

Keeps `engine/rtdia/` 100% independent by invoking existing CLI pipelines in isolated
child processes (guaranteeing clean CUDA VRAM release on completion or cancellation):
  - `libfree`: `benchmarks/run_libfree_pipeline.py` (FASTA + .raw folder -> empirical -> cohort)
  - `library`: `benchmarks/run_cohort_stage1.py` (.parquet library + .raw folder -> cohort)
  - `stage2`:  `webapp/backend/run_stage2_cli.py` (zero-reread re-quant on existing .gpuquant folder)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Literal, Optional
import uuid

from pydantic import BaseModel, Field

from .config import AppConfig

SearchMode = Literal["libfree", "library", "stage2"]


class SearchJobRequest(BaseModel):
    mode: SearchMode
    # Common outputs
    out_dir: str = Field(..., description="Output directory for search results")
    out_prefix: str = Field(default="rtdia_cohort", description="Output matrix filename prefix")

    # Mode 1 & 2 inputs (.raw folder)
    raw_dir: Optional[str] = None
    raw_glob: str = "*.raw"
    threads: int = Field(default=16, ge=1, le=128)
    skip_existing: bool = True
    max_runs: Optional[int] = Field(default=None, ge=1)

    # Mode 1 (Library-Free FASTA)
    fasta: Optional[str] = None
    nce: float = Field(default=27.0, ge=10.0, le=50.0)
    instrument: str = "Lumos"
    missed_cleavages: int = Field(default=1, ge=0, le=3)
    charges: str = "2,3,4"
    min_prec_mz: float = 380.0
    max_prec_mz: float = 980.0
    ox_m: bool = False
    nterm_acetyl: bool = False
    pass1_max_runs: Optional[int] = Field(default=None, ge=1)
    chunk_targets: int = Field(default=128000, ge=8000, le=512000)

    # Mode 2 (Spectral Library)
    speclib: Optional[str] = None
    rt_half_win: float = Field(default=20.0, ge=5.0, le=120.0)
    decoy_mode: Literal["mutated", "pseudo_reverse"] = "mutated"
    phys_quant_mode: Literal["trapz_hw1_ms1_7scan", "trapz_hw2_ms1_7scan", "legacy"] = "trapz_hw1_ms1_7scan"

    # Mode 3 (Stage-2 Zero-Reread Re-Quant)
    cohort_dir: Optional[str] = None

    # Shared Stage-2 quantification options
    quant_backend: Literal["huber_irls", "maxlfq", "directlfq"] = "huber_irls"
    mbr_mode: Literal["joint_pass2", "legacy_marginal"] = "joint_pass2"
    joint_max_pep: float = Field(default=0.12, ge=0.01, le=0.50)
    soft_coel_prior: bool = True
    postprocess: Literal["none", "staver"] = "none"


def detect_host_capabilities(config: AppConfig) -> Dict[str, Any]:
    """Probe local Python, CUDA GPU, .NET runtime, and compiled Raw2Csr.dll availability."""
    decoder_dll = config.repo_root / "decoder" / "bin" / "Release" / "net8.0" / "Raw2Csr.dll"
    has_dll = decoder_dll.is_file()
    has_dotnet = shutil.which("dotnet") is not None

    has_torch = False
    has_cuda = False
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None

    try:
        import torch  # type: ignore

        has_torch = True
        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024 ** 3), 1)
    except Exception:
        pass

    # Fallback probe via nvidia-smi in case webapp venv doesn't include torch
    if not has_cuda and shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [x.strip() for x in line.split(",")]
                gpu_name = parts[0]
                if len(parts) >= 2:
                    vram_gb = round(float(parts[1]) / 1024.0, 1)
                has_cuda = True
        except Exception:
            pass

    can_run_raw_gpu = bool(has_cuda and has_torch and has_dll and has_dotnet)
    return {
        "python_executable": sys.executable,
        "has_torch": has_torch,
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "has_dotnet": has_dotnet,
        "has_raw2csr_dll": has_dll,
        "decoder_dll_path": str(decoder_dll),
        "can_run_raw_gpu": can_run_raw_gpu,
        "can_run_stage2_cpu": True,
    }


def _resolve_checked_path(config: AppConfig, raw: str, must_exist: bool = False, is_dir: bool = False) -> Path:
    p = Path(raw).expanduser().resolve()
    if not config.is_path_allowed(p):
        raise PermissionError(f"Path outside allowed roots: {p}")
    if must_exist:
        if is_dir and not p.is_dir():
            raise FileNotFoundError(f"Directory not found: {p}")
        if not is_dir and not p.is_file():
            raise FileNotFoundError(f"File not found: {p}")
    return p


def build_search_command(config: AppConfig, req: SearchJobRequest, validate_inputs: bool = True) -> Dict[str, Any]:
    """Build exact reproducible CLI argv + preview shell string for any of the 3 search modes."""
    py = sys.executable
    out_dir = _resolve_checked_path(config, req.out_dir, must_exist=False)
    n_matched_files = 0
    matched_label = ""

    if req.mode == "libfree":
        if not req.raw_dir or not req.fasta:
            raise ValueError("Library-Free mode requires both `raw_dir` and `fasta`.")
        raw_dir = _resolve_checked_path(config, req.raw_dir, must_exist=validate_inputs, is_dir=True)
        fasta = _resolve_checked_path(config, req.fasta, must_exist=validate_inputs, is_dir=False)
        if raw_dir.is_dir():
            matches = sorted(raw_dir.glob(req.raw_glob))
            if req.max_runs:
                matches = matches[: req.max_runs]
            n_matched_files = len(matches)
            matched_label = f"{n_matched_files} .raw file(s)"
            if validate_inputs and n_matched_files == 0:
                raise FileNotFoundError(f"No files matching '{req.raw_glob}' found in {raw_dir}")

        script = config.repo_root / "benchmarks" / "run_libfree_pipeline.py"
        argv = [
            py,
            str(script),
            "--fasta", str(fasta),
            "--raw-dir", str(raw_dir),
            "--raw-glob", req.raw_glob,
            "--out-dir", str(out_dir),
            "--out-prefix", req.out_prefix,
            "--threads", str(req.threads),
            "--nce", str(req.nce),
            "--instrument", req.instrument,
            "--missed-cleavages", str(req.missed_cleavages),
            "--charges", req.charges,
            "--min-prec-mz", str(req.min_prec_mz),
            "--max-prec-mz", str(req.max_prec_mz),
            "--chunk-targets", str(req.chunk_targets),
            "--decoy-mode", req.decoy_mode,
            "--phys-quant-mode", req.phys_quant_mode,
            "--quant-backend", req.quant_backend,
            "--mbr-mode", req.mbr_mode,
            "--joint-max-pep", str(req.joint_max_pep),
            "--postprocess", req.postprocess,
        ]
        if req.ox_m:
            argv.append("--ox-m")
        if req.nterm_acetyl:
            argv.append("--nterm-acetyl")
        if req.pass1_max_runs:
            argv.extend(["--pass1-max-runs", str(req.pass1_max_runs)])
        if req.max_runs:
            argv.extend(["--max-runs", str(req.max_runs)])
        if req.skip_existing:
            argv.append("--skip-existing")
        if not req.soft_coel_prior:
            argv.append("--no-soft-coel-prior")

    elif req.mode == "library":
        if not req.raw_dir or not req.speclib:
            raise ValueError("Spectral Library mode requires both `raw_dir` and `speclib`.")
        raw_dir = _resolve_checked_path(config, req.raw_dir, must_exist=validate_inputs, is_dir=True)
        speclib = _resolve_checked_path(config, req.speclib, must_exist=validate_inputs, is_dir=False)
        if raw_dir.is_dir():
            matches = sorted(raw_dir.glob(req.raw_glob))
            if req.max_runs:
                matches = matches[: req.max_runs]
            n_matched_files = len(matches)
            matched_label = f"{n_matched_files} .raw file(s)"
            if validate_inputs and n_matched_files == 0:
                raise FileNotFoundError(f"No files matching '{req.raw_glob}' found in {raw_dir}")

        script = config.repo_root / "benchmarks" / "run_cohort_stage1.py"
        argv = [
            py,
            str(script),
            "--raw-dir", str(raw_dir),
            "--raw-glob", req.raw_glob,
            "--speclib", str(speclib),
            "--out-dir", str(out_dir),
            "--out-prefix", req.out_prefix,
            "--threads", str(req.threads),
            "--rt-half-win", str(req.rt_half_win),
            "--decoy-mode", req.decoy_mode,
            "--phys-quant-mode", req.phys_quant_mode,
            "--quant-backend", req.quant_backend,
            "--mbr-mode", req.mbr_mode,
            "--joint-max-pep", str(req.joint_max_pep),
            "--postprocess", req.postprocess,
        ]
        if req.max_runs:
            argv.extend(["--max-runs", str(req.max_runs)])
        if req.skip_existing:
            argv.append("--skip-existing")
        if not req.soft_coel_prior:
            argv.append("--no-soft-coel-prior")

    else:  # stage2
        src_dir_str = req.cohort_dir or req.out_dir
        cohort_dir = _resolve_checked_path(config, src_dir_str, must_exist=validate_inputs, is_dir=True)
        gq_dir = cohort_dir / "gpuquant"
        gq_files = sorted(gq_dir.glob("*.gpuquant")) if gq_dir.is_dir() else sorted(cohort_dir.glob("*.gpuquant"))
        n_matched_files = len(gq_files)
        matched_label = f"{n_matched_files} .gpuquant file(s)"
        if validate_inputs and n_matched_files == 0:
            raise FileNotFoundError(f"No .gpuquant files found in {cohort_dir}")
        if validate_inputs and not (cohort_dir / "library_index.parquet").is_file():
            raise FileNotFoundError(f"library_index.parquet not found in {cohort_dir}")

        script = config.webapp_root / "backend" / "run_stage2_cli.py"
        argv = [
            py,
            str(script),
            "--cohort-dir", str(cohort_dir),
            "--out-dir", str(out_dir),
            "--out-prefix", req.out_prefix,
            "--quant-backend", req.quant_backend,
            "--mbr-mode", req.mbr_mode,
            "--joint-max-pep", str(req.joint_max_pep),
            "--postprocess", req.postprocess,
        ]
        if not req.soft_coel_prior:
            argv.append("--no-soft-coel-prior")

    cli_preview = " ".join(shlex.quote(a) for a in argv)
    return {
        "argv": argv,
        "cli_preview": cli_preview,
        "out_dir": str(out_dir),
        "n_matched_files": n_matched_files,
        "matched_label": matched_label,
    }


_RUN_LINE_RE = re.compile(
    r"\[(\d+)/(\d+)\]\s+(\S+)\s+\|.*?Precs=\s*([\d,]+)\s+PGs=\s*([\d,]+)\s+\|\s+RT_MAD=\s*([\d.]+)s\s+PEG=\s*([\d.]+)\s+\|\s+(\S+)"
)


@dataclass
class SearchJobRecord:
    job_id: str
    mode: SearchMode
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    created_at: str
    out_dir: str
    out_prefix: str
    cli_preview: str
    argv: List[str]
    request_summary: Dict[str, Any]
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    return_code: Optional[int] = None
    stage: str = "Queued"
    runs_done: int = 0
    runs_total: int = 0
    error_message: Optional[str] = None
    recent_runs: List[Dict[str, Any]] = field(default_factory=list)
    logs: Deque[str] = field(default_factory=lambda: deque(maxlen=400))

    def to_dict(self, include_logs: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "job_id": self.job_id,
            "mode": self.mode,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "return_code": self.return_code,
            "out_dir": self.out_dir,
            "out_prefix": self.out_prefix,
            "cli_preview": self.cli_preview,
            "request_summary": self.request_summary,
            "stage": self.stage,
            "runs_done": self.runs_done,
            "runs_total": self.runs_total,
            "error_message": self.error_message,
            "recent_runs": self.recent_runs[-30:],
            "log_count": len(self.logs),
        }
        if include_logs:
            d["logs"] = list(self.logs)
        return d


class SearchJobManager:
    """Thread-safe single-GPU FIFO job queue running isolated subprocesses."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._lock = threading.Lock()
        self._jobs: Dict[str, SearchJobRecord] = {}
        self._job_order: List[str] = []
        self._queue: queue.Queue[str] = queue.Queue()
        self._active_proc: Optional[subprocess.Popen[str]] = None
        self._active_job_id: Optional[str] = None

        self._worker = threading.Thread(target=self._worker_loop, name="ImmeDIAteJobWorker", daemon=True)
        self._worker.start()

    def submit(self, req: SearchJobRequest) -> SearchJobRecord:
        caps = detect_host_capabilities(self.config)
        if req.mode in ("libfree", "library") and not caps["can_run_raw_gpu"]:
            missing = []
            if not caps["has_cuda"]:
                missing.append("NVIDIA CUDA GPU")
            if not caps["has_torch"]:
                missing.append("PyTorch")
            if not caps["has_dotnet"]:
                missing.append(".NET 8 runtime")
            if not caps["has_raw2csr_dll"]:
                missing.append("compiled decoder/bin/Release/net8.0/Raw2Csr.dll")
            raise RuntimeError(
                f"Cannot run raw GPU search on this host (missing: {', '.join(missing)}). "
                f"Copy the CLI command to your Windows GPU workstation, or use Stage-2 Zero-Reread Re-Quant mode on CPU."
            )

        plan = build_search_command(self.config, req, validate_inputs=True)
        jid = uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rec = SearchJobRecord(
            job_id=jid,
            mode=req.mode,
            status="queued",
            created_at=now,
            out_dir=plan["out_dir"],
            out_prefix=req.out_prefix,
            cli_preview=plan["cli_preview"],
            argv=plan["argv"],
            runs_total=plan["n_matched_files"],
            request_summary={
                "mode": req.mode,
                "raw_dir": req.raw_dir,
                "fasta": req.fasta,
                "speclib": req.speclib,
                "cohort_dir": req.cohort_dir,
                "quant_backend": req.quant_backend,
                "mbr_mode": req.mbr_mode,
                "postprocess": req.postprocess,
                "matched_label": plan["matched_label"],
            },
        )
        with self._lock:
            self._jobs[jid] = rec
            self._job_order.insert(0, jid)
            self._job_order = self._job_order[:25]
        self._queue.put(jid)
        return rec

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict(include_logs=False) for jid in self._job_order if jid in self._jobs]

    def get_job(self, job_id: str, include_logs: bool = True) -> Dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            return rec.to_dict(include_logs=include_logs)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            if rec.status == "queued":
                rec.status = "cancelled"
                rec.stage = "Cancelled"
                rec.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                return rec.to_dict(include_logs=True)
            proc = self._active_proc if self._active_job_id == job_id else None

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        with self._lock:
            if rec.status == "running":
                rec.status = "cancelled"
                rec.stage = "Cancelled by user"
                rec.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            return rec.to_dict(include_logs=True)

    def _parse_progress_line(self, rec: SearchJobRecord, line: str) -> None:
        if "[Step 1]" in line:
            rec.stage = "Step 1: AlphaPeptDeep Library Prediction"
        elif "[Step 2]" in line:
            rec.stage = "Step 2: Pass-1 Library-Free Distillation"
        elif "[Init]" in line:
            rec.stage = "Initializing Spectral Library & Buckets"
        elif "[Stage 1 Complete]" in line:
            rec.stage = "Stage 1 Complete — Preparing Stage 2"
        elif "[Stage 2]" in line:
            rec.stage = "Stage 2: Zero-Reread MBR & Protein Quantification"
        elif "[Stage 2 Complete" in line:
            rec.stage = "Stage 2 Complete"

        m = _RUN_LINE_RE.search(line)
        if m:
            done_i, tot_i = int(m.group(1)), int(m.group(2))
            rec.runs_done = done_i
            rec.runs_total = max(rec.runs_total, tot_i)
            rec.stage = f"Stage 1 GPU Search ({done_i}/{tot_i})"
            rec.recent_runs.append(
                {
                    "index": done_i,
                    "run_stem": m.group(3),
                    "n_precursors_1pct": int(m.group(4).replace(",", "")),
                    "n_proteins_1pct": int(m.group(5).replace(",", "")),
                    "rt_mad_sec": float(m.group(6)),
                    "peg_comb_score": float(m.group(7)),
                    "qc_fault": m.group(8),
                }
            )

    def _worker_loop(self) -> None:
        while True:
            jid = self._queue.get()
            with self._lock:
                rec = self._jobs.get(jid)
                if rec is None or rec.status != "queued":
                    continue
                rec.status = "running"
                rec.stage = "Starting subprocess..."
                rec.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                self._active_job_id = jid

            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            existing_pp = env.get("PYTHONPATH", "")
            sep = ";" if os.name == "nt" else ":"
            add_pp = f"{self.config.repo_root / 'engine'}{sep}{self.config.repo_root}"
            env["PYTHONPATH"] = f"{add_pp}{sep}{existing_pp}" if existing_pp else add_pp

            try:
                proc = subprocess.Popen(
                    rec.argv,
                    cwd=str(self.config.repo_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                )
                with self._lock:
                    self._active_proc = proc

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    with self._lock:
                        rec.logs.append(line)
                        self._parse_progress_line(rec, line)

                rc = proc.wait()
                with self._lock:
                    rec.return_code = rc
                    rec.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    if rec.status == "cancelled":
                        pass
                    elif rc == 0:
                        rec.status = "completed"
                        rec.stage = "Completed"
                    else:
                        rec.status = "failed"
                        rec.stage = f"Failed (exit code {rc})"
                        tail = list(rec.logs)[-6:]
                        rec.error_message = "\n".join(tail) if tail else f"Exited with code {rc}"
            except Exception as exc:
                with self._lock:
                    rec.status = "failed"
                    rec.stage = "Launch error"
                    rec.error_message = str(exc)
                    rec.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            finally:
                with self._lock:
                    self._active_proc = None
                    self._active_job_id = None
                time.sleep(0.05)
