/*
 * Copyright (c) 2026 Xiaomeng Xu
 * Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.
 *
 * Canonical Binary Memory Layout Contract (v2.1) for:
 *   1. Standalone / Cloud NVMe mmap files (`*.csrbin`)
 *   2. Production `/dev/shm` zero-copy pinned ring-buffer slots
 *
 * Every uint64_t field is naturally 8-byte aligned (zero compiler padding drift
 * across C, C# StructLayout, Rust repr(C), and Python ctypes).
 * Every array block offset (`off_*`) MUST be 64-byte aligned for CUDA Async DMA.
 */

#ifndef RTDIA_SHM_HEADER_V21_H
#define RTDIA_SHM_HEADER_V21_H

#include <stdint.h>

#define RTDIA_MAGIC_V21      0x5254444941563231ULL /* "RTDIAV21" */
#define RTDIA_VERSION_V21    21U
#define RTDIA_ALIGNMENT      64ULL
#define RTDIA_MZ_MIN_DA      200U
#define RTDIA_COARSE_BIN_DA  2U
#define RTDIA_N_COARSE_BINS  650U
#define RTDIA_COARSE_STRIDE  651U  /* 650 x 2-Da bins [200..1500+ m/z] + 1 sentinel column */

/* Header bit flags */
#define RTDIA_FLAG_HAS_FAIMS           (1U << 0)
#define RTDIA_FLAG_VARIABLE_WINDOWS    (1U << 1)
#define RTDIA_FLAG_OVERLAPPING_WINDOWS (1U << 2)

typedef struct {
    /* Bytes 0..64: Core run dimensions & coarse-grid configuration */
    uint64_t magic;               /* Offset 0:   0x5254444941563231ULL */
    uint32_t version;             /* Offset 8:   21 */
    uint32_t flags;               /* Offset 12:  RTDIA_FLAG_* bitmask */
    uint64_t run_id_hash;         /* Offset 16:  64-bit FNV-1a hash of run stem */
    uint32_t n_buckets;           /* Offset 24:  Dynamic isolation window count */
    uint32_t n_ms1_scans;         /* Offset 28:  Orbitrap MS1 scan count */
    uint32_t n_ms2_scans;         /* Offset 32:  Astral MS2 total scan count */
    uint32_t n_ms1_peaks;         /* Offset 36:  Total MS1 centroid peaks */
    uint32_t n_ms2_peaks;         /* Offset 40:  Total MS2 centroid peaks */
    uint32_t mz_min_da;           /* Offset 44:  150 */
    uint32_t coarse_bin_da;       /* Offset 48:  16 */
    uint32_t n_coarse_bins;       /* Offset 52:  86 (physical row width = 87 uint16s!) */
    uint64_t total_bytes;         /* Offset 56:  Total valid byte length of payload */

    /* Bytes 64..168: 64-byte aligned offsets to flat contiguous tensor blocks */
    uint64_t off_bucket_bounds;   /* Offset 64:  float32[n_buckets, 2] (iso_lo, iso_hi) */
    uint64_t off_ms1_off;         /* Offset 72:  int32[n_ms1_scans + 1] */
    uint64_t off_ms1_rt;          /* Offset 80:  float32[n_ms1_scans] (seconds) */
    uint64_t off_ms1_mz;          /* Offset 88:  float32[n_ms1_peaks] (ascending per scan) */
    uint64_t off_ms1_int;         /* Offset 96:  float32[n_ms1_peaks] */
    uint64_t off_bucket_scan_off; /* Offset 104: int32[n_buckets + 1] */
    uint64_t off_ms2_off;         /* Offset 112: int32[n_ms2_scans + 1] */
    uint64_t off_ms2_rt;          /* Offset 120: float32[n_ms2_scans] (seconds) */
    uint64_t off_ms2_mz;          /* Offset 128: float32[n_ms2_peaks] (ascending per scan) */
    uint64_t off_ms2_int;         /* Offset 136: float32[n_ms2_peaks] */
    uint64_t off_coarse_bin;      /* Offset 144: uint16[n_ms2_scans, 87] */
    uint64_t off_ms1_map;         /* Offset 152: int32[n_ms2_scans] -> nearest MS1 index */
    uint64_t off_telemetry;       /* Offset 160: RtDiaTelemetryHeader + MS1 traces */

    /* Bytes 168..256: Reserved for future extensions */
    uint8_t  reserved[88];        /* Offset 168..256 (Total = 256 bytes exact) */
} RtDiaShmHeader;

/* 64-byte fixed telemetry header stored at `off_telemetry`, followed immediately by:
 *   - float32 ms1_iit_ms[n_ms1_scans]
 *   - float32 ms1_tic[n_ms1_scans]
 */
typedef struct {
    float    faims_cv_volt;         /* Offset 0:  0.0 if no FAIMS, else e.g. -45.0 */
    float    ms1_max_iit_ms;        /* Offset 4:  Configured MS1 maximum injection time */
    float    ms2_max_iit_ms;        /* Offset 8:  Configured MS2 maximum injection time */
    float    pre_grad_bg_tic_mean;  /* Offset 12: 0.0-0.8 min baseline solvent ensemble TIC */
    float    grad_tic_mean;         /* Offset 16: Active gradient mean MS1 TIC */
    float    pct_ms1_at_max_iit;    /* Offset 20: Fraction [0..1] of MS1 scans hitting MaxIIT */
    float    lc_pressure_max_bar;   /* Offset 24: Peak LC pump pressure (bar), 0 if absent */
    float    lc_inject_delta_bar;   /* Offset 28: Injection valve pressure transient (bar) */
    float    peg_comb_score;        /* Offset 32: +1/+2 44.026 Da polymer series ratio */
    uint32_t n_lc_points;           /* Offset 36: Optional LC trace count */
    uint8_t  reserved[24];          /* Offset 40..64 (Total = 64 bytes exact) */
} RtDiaTelemetryHeader;

#endif /* RTDIA_SHM_HEADER_V21_H */
