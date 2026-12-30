# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Binary memory protocol (`RTDIAV21`), frozen 32-feature contract, and zero-copy
`mmap` / PyTorch loader for `.csrbin` files and `/dev/shm` slots.
"""

from __future__ import annotations

import ctypes
import enum
import mmap
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

RTDIA_MAGIC_V21 = 0x5254444941563231  # "RTDIAV21"
RTDIA_VERSION_V21 = 21
RTDIA_ALIGNMENT = 64
RTDIA_MZ_MIN_DA = 200
RTDIA_COARSE_BIN_DA = 2
RTDIA_N_COARSE_BINS = 650
RTDIA_COARSE_STRIDE = 651  # 650 x 2-Da bins + 1 sentinel column (tuned for 2,500-3,500 peak Astral MS2)

RTDIA_FLAG_HAS_FAIMS = 1 << 0
RTDIA_FLAG_VARIABLE_WINDOWS = 1 << 1
RTDIA_FLAG_OVERLAPPING_WINDOWS = 1 << 2


def align64(offset: int) -> int:
    """Round byte offset up to the nearest 64-byte boundary for SIMD / CUDA DMA."""
    rem = offset % RTDIA_ALIGNMENT
    return offset if rem == 0 else offset + (RTDIA_ALIGNMENT - rem)


def fnv1a_64(text: str) -> int:
    """Deterministic 64-bit FNV-1a hash matching C# `ShmProtocol.Fnv1a64`."""
    h = 0xCBF29CE484222325
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class RtDiaShmHeader(ctypes.LittleEndianStructure):
    """Exact 256-byte C/C#-aligned header (`protocol/shm_header_v21.h`)."""

    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("run_id_hash", ctypes.c_uint64),
        ("n_buckets", ctypes.c_uint32),
        ("n_ms1_scans", ctypes.c_uint32),
        ("n_ms2_scans", ctypes.c_uint32),
        ("n_ms1_peaks", ctypes.c_uint32),
        ("n_ms2_peaks", ctypes.c_uint32),
        ("mz_min_da", ctypes.c_uint32),
        ("coarse_bin_da", ctypes.c_uint32),
        ("n_coarse_bins", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint64),
        ("off_bucket_bounds", ctypes.c_uint64),
        ("off_ms1_off", ctypes.c_uint64),
        ("off_ms1_rt", ctypes.c_uint64),
        ("off_ms1_mz", ctypes.c_uint64),
        ("off_ms1_int", ctypes.c_uint64),
        ("off_bucket_scan_off", ctypes.c_uint64),
        ("off_ms2_off", ctypes.c_uint64),
        ("off_ms2_rt", ctypes.c_uint64),
        ("off_ms2_mz", ctypes.c_uint64),
        ("off_ms2_int", ctypes.c_uint64),
        ("off_coarse_bin", ctypes.c_uint64),
        ("off_ms1_map", ctypes.c_uint64),
        ("off_telemetry", ctypes.c_uint64),
        ("reserved", ctypes.c_uint8 * 88),
    ]

    @classmethod
    def field_offsets(cls) -> Dict[str, int]:
        return {name: getattr(cls, name).offset for name, _ in cls._fields_}


class RtDiaTelemetryHeader(ctypes.LittleEndianStructure):
    """Exact 64-byte hardware telemetry header stored at `off_telemetry`."""

    _fields_ = [
        ("faims_cv_volt", ctypes.c_float),
        ("ms1_max_iit_ms", ctypes.c_float),
        ("ms2_max_iit_ms", ctypes.c_float),
        ("pre_grad_bg_tic_mean", ctypes.c_float),
        ("grad_tic_mean", ctypes.c_float),
        ("pct_ms1_at_max_iit", ctypes.c_float),
        ("lc_pressure_max_bar", ctypes.c_float),
        ("lc_inject_delta_bar", ctypes.c_float),
        ("peg_comb_score", ctypes.c_float),
        ("n_lc_points", ctypes.c_uint32),
        ("reserved", ctypes.c_uint8 * 24),
    ]


assert ctypes.sizeof(RtDiaShmHeader) == 256, f"Header size mismatch: {ctypes.sizeof(RtDiaShmHeader)}"
assert ctypes.sizeof(RtDiaTelemetryHeader) == 64, "Telemetry header must be 64 bytes"


class FeatureIdx(enum.IntEnum):
    """
    Frozen 32-dimension physical feature index contract (`feat_00 .. feat_31`)
    shared between Triton `[16x16]` kernel, MS1 micro-kernel, 3-Fold GPU MLP,
    and `.gpuquant` flat `float16` Parquet columns.
    """

    COSINE_RAW = 0              # Unsmoothed apex fragment cosine similarity
    SPECTRAL_ANGLE = 1          # Normalized spectral contrast angle [0..1]
    COSINE_SQRT = 2             # Sqrt-intensity weighted cosine similarity
    COELUTION_MEAN_R = 3        # Mean fragment-to-consensus Pearson r across matched ions
    COELUTION_MAX_R = 4         # Top-3 clean fragment co-elution Pearson r
    N_MATCHED_FRAGS = 5         # Count of fragments with raw signal > 0 at apex
    N_CLEAN_FRAGS = 6           # Count of fragments with co-elution r >= 0.70
    CLEAN_LIB_FRACTION = 7      # Sum of library relative intensities for clean fragments
    LOG2_RAW_AREA_SUM = 8       # log2(1 + raw sum of matched fragments)
    LOG2_COMPENSATED_QUANT = 9  # log2(1 + library-ratio compensated Stage 1 quant)
    APEX_SNR = 10               # Apex intensity / local +/-15 s baseline median
    APEX_FWHM_SCANS = 11        # Estimated peak width in cycles
    APEX_ASYMMETRY = 12         # Right half-width / left half-width symmetry score
    DELTA_RT_SEC = 13           # Observed apex RT - calibrated predicted RT (s)
    ABS_DELTA_RT_SEC = 14       # |Observed apex RT - calibrated predicted RT| (s)
    MS2_PPM_MEDIAN = 15         # Intensity-weighted median fragment mass error (ppm)
    MS2_PPM_ABS_MAD = 16        # Fragment mass error dispersion MAD (ppm)
    TOP1_FRAG_FRAC_ERR = 17     # |Observed top-1 ratio - library top-1 ratio|
    CHIMERIC_BG_RATIO = 18      # Out-of-peak-footprint fragment signal fraction
    SECOND_APEX_RATIO = 19      # Score ratio of 2nd-best local apex to current apex
    DIST_TO_WINDOW_EDGE_TH = 20 # min(prec_mz - iso_lo, iso_hi - prec_mz) in Th
    MS1_ISO_COSINE = 21         # Theoretical vs observed (M0, M+1, M+2) envelope cosine
    MS1_MINUS1_RATIO = 22       # M-1 (-1.00335 Da) / (M0 + 1e-6) chimeric precursor flag
    MS1_PPM_ERR = 23            # Calibrated MS1 M0 mass error (ppm)
    MS1_MS2_COELUTION_R = 24    # 3-point MS1 M0 vs MS2 sum co-elution correlation
    LOG2_MS1_M0_AREA = 25       # log2(1 + MS1 M0 3-scan area)
    MS1_TO_MS2_LOG_RATIO = 26   # log2((MS1_M0 + 1) / (MS2_Clean + 1))
    PRECURSOR_CHARGE = 27       # Charge state (e.g., 2, 3, 4)
    PRECURSOR_MZ_NORM = 28      # (precursor_mz - 380) / 600
    PEPTIDE_LEN_NORM = 29       # Peptide sequence length / 30.0
    LIB_ENTROPY = 30            # Shannon spectral entropy of library fragment weights
    N_LIB_FRAGS = 31            # Valid library fragment count (<= 12)


assert len(FeatureIdx) == 32, "Feature contract must contain exactly 32 features"


class CsrRunView:
    """
    Zero-copy memory-mapped view over a `.csrbin` file or `/dev/shm` slot.
    Exposes contiguous NumPy (and optional PyTorch pinned/CUDA) arrays.
    """

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self._fh = self.path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

        if len(self._mm) < 256:
            raise ValueError(f"File too small for RtDiaShmHeader: {len(self._mm)} bytes")

        self.header = RtDiaShmHeader.from_buffer_copy(self._mm[:256])
        if self.header.magic != RTDIA_MAGIC_V21:
            raise ValueError(
                f"Invalid magic 0x{self.header.magic:016X}, expected 0x{RTDIA_MAGIC_V21:016X}"
            )
        if self.header.version != RTDIA_VERSION_V21:
            raise ValueError(f"Unsupported protocol version {self.header.version}")
        if self.header.n_coarse_bins + 1 != RTDIA_COARSE_STRIDE:
            raise ValueError(f"Coarse bin stride must be {RTDIA_COARSE_STRIDE} ({RTDIA_N_COARSE_BINS} bins + 1 sentinel)")

        h = self.header
        self.bucket_bounds = np.ndarray(
            (h.n_buckets, 2), dtype=np.float32, buffer=self._mm, offset=h.off_bucket_bounds
        )
        self.ms1_off = np.ndarray(
            (h.n_ms1_scans + 1,), dtype=np.int32, buffer=self._mm, offset=h.off_ms1_off
        )
        self.ms1_rt = np.ndarray(
            (h.n_ms1_scans,), dtype=np.float32, buffer=self._mm, offset=h.off_ms1_rt
        )
        self.ms1_mz = np.ndarray(
            (h.n_ms1_peaks,), dtype=np.float32, buffer=self._mm, offset=h.off_ms1_mz
        )
        self.ms1_int = np.ndarray(
            (h.n_ms1_peaks,), dtype=np.float32, buffer=self._mm, offset=h.off_ms1_int
        )

        self.bucket_scan_off = np.ndarray(
            (h.n_buckets + 1,), dtype=np.int32, buffer=self._mm, offset=h.off_bucket_scan_off
        )
        self.ms2_off = np.ndarray(
            (h.n_ms2_scans + 1,), dtype=np.int32, buffer=self._mm, offset=h.off_ms2_off
        )
        self.ms2_rt = np.ndarray(
            (h.n_ms2_scans,), dtype=np.float32, buffer=self._mm, offset=h.off_ms2_rt
        )
        self.ms2_mz = np.ndarray(
            (h.n_ms2_peaks,), dtype=np.float32, buffer=self._mm, offset=h.off_ms2_mz
        )
        self.ms2_int = np.ndarray(
            (h.n_ms2_peaks,), dtype=np.float32, buffer=self._mm, offset=h.off_ms2_int
        )
        self.coarse_bin = np.ndarray(
            (h.n_ms2_scans, RTDIA_COARSE_STRIDE),
            dtype=np.uint16,
            buffer=self._mm,
            offset=h.off_coarse_bin,
        )
        self.ms1_map = np.ndarray(
            (h.n_ms2_scans,), dtype=np.int32, buffer=self._mm, offset=h.off_ms1_map
        )

        self.telemetry = RtDiaTelemetryHeader.from_buffer_copy(
            self._mm[h.off_telemetry : h.off_telemetry + 64]
        )
        trace_base = h.off_telemetry + 64
        self.ms1_iit_ms = np.ndarray(
            (h.n_ms1_scans,), dtype=np.float32, buffer=self._mm, offset=trace_base
        )
        self.ms1_tic = np.ndarray(
            (h.n_ms1_scans,),
            dtype=np.float32,
            buffer=self._mm,
            offset=trace_base + h.n_ms1_scans * 4,
        )

    def to_torch(self, device: str = "cpu", pin_host: bool = False) -> Dict[str, "torch.Tensor"]:
        """Wrap arrays as PyTorch tensors and transfer asynchronously if `device` is CUDA."""
        import torch

        arrays = {
            "bucket_bounds": self.bucket_bounds,
            "ms1_off": self.ms1_off,
            "ms1_rt": self.ms1_rt,
            "ms1_mz": self.ms1_mz,
            "ms1_int": self.ms1_int,
            "bucket_scan_off": self.bucket_scan_off,
            "ms2_off": self.ms2_off,
            "ms2_rt": self.ms2_rt,
            "ms2_mz": self.ms2_mz,
            "ms2_int": self.ms2_int,
            "coarse_bin": self.coarse_bin.view(np.int16),  # zero-copy uint16 bitcast for Torch
            "ms1_map": self.ms1_map,
        }
        tensors: Dict[str, torch.Tensor] = {}
        target = torch.device(device)
        for k, arr in arrays.items():
            # Copy writable view only when pinning or moving to GPU; zero-copy on CPU
            if target.type == "cuda":
                host_t = torch.from_numpy(np.array(arr, copy=True))
                if pin_host:
                    host_t = host_t.pin_memory()
                tensors[k] = host_t.to(target, non_blocking=pin_host)
            else:
                tensors[k] = torch.from_numpy(np.array(arr, copy=False))
        return tensors

    def close(self) -> None:
        # Release NumPy buffer views first so Windows mmap.close() never raises BufferError
        for attr in (
            "bucket_bounds",
            "ms1_off",
            "ms1_rt",
            "ms1_mz",
            "ms1_int",
            "bucket_scan_off",
            "ms2_off",
            "ms2_rt",
            "ms2_mz",
            "ms2_int",
            "coarse_bin",
            "ms1_map",
            "ms1_iit_ms",
            "ms1_tic",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "CsrRunView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def build_coarse_bin_87(ms2_mz: np.ndarray, ms2_off: np.ndarray) -> np.ndarray:
    """
    Build the `[N_ms2_scans, 87]` `uint16` 16-Da coarse lookup index in Python
    (used for synthetic benchmark generation & C# cross-validation).
    Column 86 (`index == 86`) is always `n_peaks_in_scan` (sentinel guard).
    """
    n_scans = len(ms2_off) - 1
    out = np.zeros((n_scans, RTDIA_COARSE_STRIDE), dtype=np.uint16)
    grid_edges = RTDIA_MZ_MIN_DA + np.arange(RTDIA_N_COARSE_BINS, dtype=np.float32) * RTDIA_COARSE_BIN_DA
    for s in range(n_scans):
        p0, p1 = int(ms2_off[s]), int(ms2_off[s + 1])
        n_p = p1 - p0
        if n_p > 65535:
            raise ValueError(f"Scan {s} has {n_p} > 65535 peaks; violates uint16 invariant")
        if n_p > 0:
            scan_mz = ms2_mz[p0:p1]
            # First index >= bin lower edge (150 + b * 16)
            out[s, :RTDIA_N_COARSE_BINS] = np.searchsorted(scan_mz, grid_edges, side="left").astype(
                np.uint16
            )
        out[s, RTDIA_N_COARSE_BINS] = np.uint16(n_p)
    return out


def write_csrbin_from_arrays(
    out_path: Union[str, Path],
    run_name: str,
    bucket_bounds: np.ndarray,
    ms1_off: np.ndarray,
    ms1_rt: np.ndarray,
    ms1_mz: np.ndarray,
    ms1_int: np.ndarray,
    bucket_scan_off: np.ndarray,
    ms2_off: np.ndarray,
    ms2_rt: np.ndarray,
    ms2_mz: np.ndarray,
    ms2_int: np.ndarray,
    ms1_map: np.ndarray,
    coarse_bin: Optional[np.ndarray] = None,
    flags: int = 0,
    telemetry: Optional[RtDiaTelemetryHeader] = None,
    ms1_iit_ms: Optional[np.ndarray] = None,
    ms1_tic: Optional[np.ndarray] = None,
) -> Path:
    """Serialize CSR arrays into a 64-byte aligned `RTDIAV21` `.csrbin` image."""
    bucket_bounds = np.ascontiguousarray(bucket_bounds, dtype=np.float32)
    ms1_off = np.ascontiguousarray(ms1_off, dtype=np.int32)
    ms1_rt = np.ascontiguousarray(ms1_rt, dtype=np.float32)
    ms1_mz = np.ascontiguousarray(ms1_mz, dtype=np.float32)
    ms1_int = np.ascontiguousarray(ms1_int, dtype=np.float32)
    bucket_scan_off = np.ascontiguousarray(bucket_scan_off, dtype=np.int32)
    ms2_off = np.ascontiguousarray(ms2_off, dtype=np.int32)
    ms2_rt = np.ascontiguousarray(ms2_rt, dtype=np.float32)
    ms2_mz = np.ascontiguousarray(ms2_mz, dtype=np.float32)
    ms2_int = np.ascontiguousarray(ms2_int, dtype=np.float32)
    ms1_map = np.ascontiguousarray(ms1_map, dtype=np.int32)

    if coarse_bin is None:
        coarse_bin = build_coarse_bin_87(ms2_mz, ms2_off)
    else:
        coarse_bin = np.ascontiguousarray(coarse_bin, dtype=np.uint16)

    n_ms1_scans = len(ms1_rt)
    if ms1_iit_ms is None:
        ms1_iit_ms = np.full((n_ms1_scans,), 3.0, dtype=np.float32)
    else:
        ms1_iit_ms = np.ascontiguousarray(ms1_iit_ms, dtype=np.float32)
    if ms1_tic is None:
        ms1_tic = np.zeros((n_ms1_scans,), dtype=np.float32)
    else:
        ms1_tic = np.ascontiguousarray(ms1_tic, dtype=np.float32)

    if telemetry is None:
        telemetry = RtDiaTelemetryHeader(
            faims_cv_volt=0.0,
            ms1_max_iit_ms=50.0,
            ms2_max_iit_ms=3.0,
            pre_grad_bg_tic_mean=float(ms1_tic[: max(1, n_ms1_scans // 10)].mean())
            if n_ms1_scans
            else 0.0,
            grad_tic_mean=float(ms1_tic.mean()) if n_ms1_scans else 0.0,
            pct_ms1_at_max_iit=0.0,
            lc_pressure_max_bar=0.0,
            lc_inject_delta_bar=0.0,
            peg_comb_score=0.0,
            n_lc_points=0,
        )

    telemetry_blob = (
        bytes(telemetry) + ms1_iit_ms.tobytes() + ms1_tic.tobytes()
    )

    blocks = [
        ("off_bucket_bounds", bucket_bounds.tobytes()),
        ("off_ms1_off", ms1_off.tobytes()),
        ("off_ms1_rt", ms1_rt.tobytes()),
        ("off_ms1_mz", ms1_mz.tobytes()),
        ("off_ms1_int", ms1_int.tobytes()),
        ("off_bucket_scan_off", bucket_scan_off.tobytes()),
        ("off_ms2_off", ms2_off.tobytes()),
        ("off_ms2_rt", ms2_rt.tobytes()),
        ("off_ms2_mz", ms2_mz.tobytes()),
        ("off_ms2_int", ms2_int.tobytes()),
        ("off_coarse_bin", coarse_bin.tobytes()),
        ("off_ms1_map", ms1_map.tobytes()),
        ("off_telemetry", telemetry_blob),
    ]

    cursor = 256
    offsets: Dict[str, int] = {}
    for name, payload in blocks:
        cursor = align64(cursor)
        offsets[name] = cursor
        cursor += len(payload)
    total_bytes = align64(cursor)

    hdr = RtDiaShmHeader(
        magic=RTDIA_MAGIC_V21,
        version=RTDIA_VERSION_V21,
        flags=flags,
        run_id_hash=fnv1a_64(run_name),
        n_buckets=bucket_bounds.shape[0],
        n_ms1_scans=n_ms1_scans,
        n_ms2_scans=len(ms2_rt),
        n_ms1_peaks=len(ms1_mz),
        n_ms2_peaks=len(ms2_mz),
        mz_min_da=RTDIA_MZ_MIN_DA,
        coarse_bin_da=RTDIA_COARSE_BIN_DA,
        n_coarse_bins=RTDIA_N_COARSE_BINS,
        total_bytes=total_bytes,
        **offsets,
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(bytes(hdr))
        pos = 256
        for name, payload in blocks:
            pad = offsets[name] - pos
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(payload)
            pos = offsets[name] + len(payload)
        tail = total_bytes - pos
        if tail > 0:
            f.write(b"\x00" * tail)
    return out_p
