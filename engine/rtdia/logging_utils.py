# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Live console + UTF-8 log-file mirroring utilities for ImmeDIAte CLI workflows.

Ensures every CLI pipeline streams real-time progress directly to the terminal
(auto-flushed, safe against Windows GBK console encoding errors) while
simultaneously writing a complete UTF-8 log file without requiring shell
redirection (`> run.log 2>&1`) or `python -u`.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sys
import threading
from typing import Iterator, Optional, TextIO, Union


class _LiveTeeStream:
    """Thread-safe stream wrapper mirroring writes to both console and a UTF-8 log file."""

    def __init__(self, orig: TextIO, log_fh: TextIO, lock: threading.Lock) -> None:
        self._orig = orig
        self._log_fh = log_fh
        self._lock = lock

    @property
    def encoding(self) -> str:
        return getattr(self._orig, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(self._orig, "errors", None) or "replace"

    def isatty(self) -> bool:
        try:
            return bool(self._orig.isatty())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._orig.fileno()

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            self._log_fh.write(data)
            self._log_fh.flush()
            try:
                self._orig.write(data)
            except UnicodeEncodeError:
                enc = self.encoding
                safe = data.encode(enc, errors="replace").decode(enc, errors="replace")
                self._orig.write(safe)
            try:
                self._orig.flush()
            except Exception:
                pass
        return len(data)

    def flush(self) -> None:
        with self._lock:
            try:
                self._log_fh.flush()
            except Exception:
                pass
            try:
                self._orig.flush()
            except Exception:
                pass


def resolve_log_path(
    explicit_log_file: Optional[str],
    default_log_path: Path,
) -> Optional[Path]:
    """Resolve optional `--log-file` CLI argument; pass 'none'/'off' to disable file logging."""
    if explicit_log_file is None:
        return default_log_path
    cleaned = explicit_log_file.strip()
    if cleaned.lower() in ("", "none", "off", "false", "null"):
        return None
    return Path(cleaned)


@contextmanager
def tee_console_and_log(
    log_path: Optional[Union[str, Path]],
    *,
    append: bool = False,
) -> Iterator[Optional[Path]]:
    """Mirror stdout/stderr live to the console AND to a UTF-8 log file."""
    if log_path is None:
        yield None
        return

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (append and path.exists() and path.stat().st_size > 0) else "w"
    orig_out = sys.stdout
    orig_err = sys.stderr
    lock = threading.Lock()

    with open(path, mode, encoding="utf-8", buffering=1) as fh:
        if mode == "a":
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            fh.write(f"\n==================== RESUMED SESSION ({ts}) ====================\n")
            fh.flush()
        tee_out = _LiveTeeStream(orig_out, fh, lock)
        tee_err = _LiveTeeStream(orig_err, fh, lock)
        sys.stdout = tee_out  # type: ignore[assignment]
        sys.stderr = tee_err  # type: ignore[assignment]
        try:
            print(f"[Log] Live console output mirrored -> {path}")
            yield path
        finally:
            try:
                tee_out.flush()
                tee_err.flush()
            finally:
                sys.stdout = orig_out
                sys.stderr = orig_err
