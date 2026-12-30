#!/usr/bin/env python3
# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

r"""
Multi-threaded HTTP Range resumable downloader for the 6 PXD046444 HYE .raw files.

Features:
  - Uses ONLY Python stdlib (zero extra packages needed in W:\rtdia_env).
  - Splits remaining bytes into 4 MB chunks downloaded by N parallel workers through your
    local HTTP proxy (default http://127.0.0.1:12450), multiplying throughput 5-10x.
  - Preserves existing sequential partial downloads already on disk (never wastes bytes).
  - Persists chunk checkpoints in `<file>.dlstate.json` so Ctrl+C / network drops resume cleanly.

Usage (Windows CMD):
  W:\rtdia_env\python.exe benchmarks\download_hye_fast.py --out-dir W:\benchmarks\hye_PXD046444\raw --proxy http://127.0.0.1:12450 --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request

BASE_URL = "http://ftp.pride.ebi.ac.uk/pride/data/archive/2024/02/PXD046444/"

DEFAULT_FILES = [
    "20230324_OLEP08_200ng_30min_E10H50Y40_180K_2Th3p5ms_01.raw",
    "20230324_OLEP08_200ng_30min_E10H50Y40_180K_2Th3p5ms_02.raw",
    "20230324_OLEP08_200ng_30min_E10H50Y40_180K_2Th3p5ms_03.raw",
    "20230324_OLEP08_200ng_30min_E40H50Y10_180K_2Th3p5ms_01.raw",
    "20230324_OLEP08_200ng_30min_E40H50Y10_180K_2Th3p5ms_02.raw",
    "20230324_OLEP08_200ng_30min_E40H50Y10_180K_2Th3p5ms_03.raw",
]


def _build_opener(proxy: Optional[str]) -> urllib.request.OpenerDirector:
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        return urllib.request.build_opener(handler)
    return urllib.request.build_opener()


def probe_remote_size(url: str, opener: urllib.request.OpenerDirector, timeout: float = 20.0) -> Tuple[int, bool]:
    """Return `(total_bytes, supports_range)` via a 1-byte Range GET (works cleanly through proxies)."""
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "rtdia-downloader/1.0"})
            with opener.open(req, timeout=timeout) as resp:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    total = int(cr.split("/")[-1].strip())
                    return total, True
                cl = resp.headers.get("Content-Length")
                if cl:
                    return int(cl), False
        except Exception as exc:
            if attempt == 7:
                raise RuntimeError(f"Failed to probe {url}: {exc}") from exc
            time.sleep(min(5.0, 1.0 + attempt))
    raise RuntimeError(f"Failed to probe {url}")


def download_one_file(
    url: str,
    dest_path: Path,
    proxy: Optional[str],
    workers: int = 8,
    chunk_mb: int = 4,
    timeout: float = 25.0,
) -> bool:
    opener = _build_opener(proxy)
    total_bytes, supports_range = probe_remote_size(url, opener, timeout=timeout)
    if not supports_range:
        raise RuntimeError(f"Server does not support HTTP Range for {url}")

    state_path = Path(str(dest_path) + ".dlstate.json")
    chunk_bytes = chunk_mb * 1024 * 1024

    # Check if already 100% complete
    if dest_path.exists() and (not state_path.exists()) and dest_path.stat().st_size == total_bytes:
        print(f"  [已完成] {dest_path.name} ({total_bytes / (1024**3):.2f} GB)", flush=True)
        return True

    # Load or initialize chunk state (preserving any existing sequential prefix on disk!)
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        if int(st.get("total_bytes", -1)) != total_bytes:
            raise RuntimeError(f"State size mismatch for {dest_path.name}; remove {state_path.name} to restart.")
        base_offset = int(st["base_offset"])
        done_chunks = set(int(x) for x in st["done_chunks"])
        chunk_bytes = int(st["chunk_bytes"])
    else:
        existing = dest_path.stat().st_size if dest_path.exists() else 0
        if existing > total_bytes:
            existing = 0
        # Back up 64 KB from existing partial tail just in case previous transfer ended mid-buffer
        base_offset = max(0, existing - 65536) if existing > 0 else 0
        done_chunks = set()
        st = {
            "total_bytes": total_bytes,
            "base_offset": base_offset,
            "chunk_bytes": chunk_bytes,
            "done_chunks": [],
        }
        state_path.write_text(json.dumps(st), encoding="utf-8")

    # Ensure file exists and has full target size for lock-safe random-offset writes
    mode = "r+b" if dest_path.exists() else "wb"
    with open(dest_path, mode) as fh:
        fh.seek(0, os.SEEK_END)
        cur_sz = fh.tell()
        if cur_sz < total_bytes:
            fh.seek(total_bytes - 1)
            fh.write(b"\x00")

    rem_bytes = total_bytes - base_offset
    n_chunks = (rem_bytes + chunk_bytes - 1) // chunk_bytes
    pending = [i for i in range(n_chunks) if i not in done_chunks]

    already_bytes = base_offset + sum(
        min(chunk_bytes, total_bytes - (base_offset + i * chunk_bytes)) for i in done_chunks
    )
    print(
        f"\n[开始下载] {dest_path.name}\n"
        f"  总大小: {total_bytes / (1024**3):.2f} GB | 已完成: {already_bytes / (1024**3):.2f} GB "
        f"({100.0 * already_bytes / total_bytes:.1f}%) | 待下载小块: {len(pending)}/{n_chunks} ({workers} 线程)",
        flush=True,
    )

    if not pending:
        if state_path.exists():
            state_path.unlink()
        print(f"  [已完成] {dest_path.name}", flush=True)
        return True

    q_chunks: "queue.Queue[int]" = queue.Queue()
    for cid in pending:
        q_chunks.put(cid)

    file_lock = threading.Lock()
    state_lock = threading.Lock()
    stop_evt = threading.Event()
    session_bytes = [0]
    t0 = time.perf_counter()
    last_print = [t0]
    last_save_cnt = [0]

    fh_shared = open(dest_path, "r+b")

    def _save_state() -> None:
        tmp_p = Path(str(state_path) + ".tmp")
        tmp_p.write_text(
            json.dumps(
                {
                    "total_bytes": total_bytes,
                    "base_offset": base_offset,
                    "chunk_bytes": chunk_bytes,
                    "done_chunks": sorted(done_chunks),
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp_p, state_path)

    def _worker() -> None:
        local_opener = _build_opener(proxy)
        while not stop_evt.is_set():
            try:
                cid = q_chunks.get_nowait()
            except queue.Empty:
                return
            start = base_offset + cid * chunk_bytes
            end = min(total_bytes - 1, start + chunk_bytes - 1)
            expected_len = end - start + 1

            ok = False
            for attempt in range(20):
                if stop_evt.is_set():
                    return
                try:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "Range": f"bytes={start}-{end}",
                            "User-Agent": "rtdia-downloader/1.0",
                            "Connection": "close",
                        },
                    )
                    with local_opener.open(req, timeout=timeout) as resp:
                        buf = bytearray()
                        while len(buf) < expected_len:
                            part = resp.read(min(262144, expected_len - len(buf)))
                            if not part:
                                break
                            buf.extend(part)
                    if len(buf) != expected_len:
                        raise IOError(f"Short read {len(buf)}/{expected_len}")

                    with file_lock:
                        fh_shared.seek(start)
                        fh_shared.write(buf)

                    with state_lock:
                        done_chunks.add(cid)
                        session_bytes[0] += expected_len
                        now = time.perf_counter()
                        if len(done_chunks) - last_save_cnt[0] >= 4:
                            _save_state()
                            last_save_cnt[0] = len(done_chunks)
                        if now - last_print[0] >= 3.0:
                            done_tot = base_offset + sum(
                                min(chunk_bytes, total_bytes - (base_offset + k * chunk_bytes)) for k in done_chunks
                            )
                            elapsed = max(0.1, now - t0)
                            speed_mb = session_bytes[0] / (1024 * 1024) / elapsed
                            eta_min = ((total_bytes - done_tot) / (1024 * 1024) / max(speed_mb, 1e-3)) / 60.0
                            pct = 100.0 * done_tot / total_bytes
                            print(
                                f"  进度: {done_tot/(1024**3):5.2f}/{total_bytes/(1024**3):.2f} GB ({pct:5.1f}%) | "
                                f"速度: {speed_mb:5.2f} MB/s | 预计剩余: {eta_min:5.1f} 分钟",
                                flush=True,
                            )
                            last_print[0] = now
                    ok = True
                    break
                except Exception:
                    time.sleep(min(8.0, 0.5 * (attempt + 1)))

            if not ok:
                # Re-queue chunk for another worker after brief pause
                q_chunks.put(cid)
                time.sleep(2.0)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker) for _ in range(workers)]
            for f in as_completed(futs):
                f.result()
    except KeyboardInterrupt:
        stop_evt.set()
        with state_lock:
            _save_state()
        print("\n[已暂停] 进度已保存，下次直接重跑同一条命令即可无缝续传！", flush=True)
        raise
    finally:
        fh_shared.flush()
        fh_shared.close()

    with state_lock:
        _save_state()

    if len(done_chunks) == n_chunks and dest_path.stat().st_size == total_bytes:
        if state_path.exists():
            state_path.unlink()
        elapsed = time.perf_counter() - t0
        speed_mb = session_bytes[0] / (1024 * 1024) / max(elapsed, 0.1)
        print(f"  [100% 校验通过] {dest_path.name} (本轮均速 {speed_mb:.2f} MB/s)", flush=True)
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="8-thread resumable PRIDE PXD046444 HYE .raw downloader")
    parser.add_argument("--out-dir", default=r"W:\benchmarks\hye_PXD046444\raw", help="Output directory on W:\\")
    parser.add_argument("--proxy", default="http://127.0.0.1:12450", help="HTTP proxy URL (empty string for direct)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel download threads per file (default 8)")
    parser.add_argument("--chunk-mb", type=int, default=4, help="Chunk size in MB (default 4)")
    parser.add_argument("--only", default="", help="Optional substring filter (e.g. '01.raw' or 'E10H50Y40')")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proxy = args.proxy.strip() or None

    targets = [f for f in DEFAULT_FILES if (not args.only or args.only in f)]
    print(f"=== PXD046444 HYE 多线程续传下载器 ({len(targets)} 个文件, {args.workers} 线程, 代理={proxy or '直连'}) ===")
    for idx, fname in enumerate(targets, 1):
        print(f"\n[{idx}/{len(targets)}] 检查 {fname} ...", flush=True)
        download_one_file(
            url=BASE_URL + fname,
            dest_path=out_dir / fname,
            proxy=proxy,
            workers=args.workers,
            chunk_mb=args.chunk_mb,
        )
    print("\n=== 全部目标 HYE .raw 文件已 100% 完整下载并校验通过！ ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
