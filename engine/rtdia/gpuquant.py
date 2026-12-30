# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
Symmetric 1:1 Target/Decoy `.gpuquant` v2.1 Parquet Writer & Reader.

Implements all v2.1 statistical & storage guarantees:
  1. Symmetric retention of active Target AND 1:1 Decoy Top-3 candidate apexes
     (matched >= 2 fragments, zero FDR cutoff) so Stage 2 Global MBR & Picked-Protein
     FDR have an exact symmetric null distribution.
  2. Decoy rows store zeros for `frag_area_00..11`, `frag_corr_00..11`, and `ms1_area_m0`
     (compressing to ~0 bytes under Parquet RLE + Zstd).
  3. Flat columnar layout (`feat_00..31`, `frag_area_00..11`, `frag_corr_00..11`) with
     `BYTE_STREAM_SPLIT + ZSTD(3)` and self-contained calibration/telemetry JSON Footer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .golden_pytorch import Top3SketchOutput

GPUQUANT_SCHEMA_VERSION = "2.1"


def write_gpuquant_parquet(
    out_path: Union[str, Path],
    sketch: Top3SketchOutput,
    rt_calibrated: np.ndarray,
    stage1_qval: np.ndarray,
    run_metadata: Dict[str, Any],
    zstd_level: int = 3,
    stage1_score: Optional[np.ndarray] = None,
) -> Path:
    """
    Write flat columnar `.gpuquant` Parquet file with self-contained JSON footer metadata.

    Parameters
    ----------
    sketch:
        Top-3 candidate apex output (`[N, 3, ...]`) covering BOTH Targets and 1:1 Decoys.
    rt_calibrated:
        Calibrated standardized iRT of each Top-3 apex (`float32[N, 3]`).
    stage1_qval:
        Stage 1 single-run 3-Fold CV MLP q-value per candidate apex (`float16[N, 3]`).
    run_metadata:
        Self-contained dict stored in Parquet schema metadata (`calibration`, `telemetry`,
        `online_norm_factor`, `faims_cv`, etc.).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    n_prec = sketch.precursor_id.shape[0]
    # Keep every candidate apex with valid RT > 0 (symmetric across Targets and Decoys)
    valid_mask = sketch.top3_rt_sec > 0.0  # [N, 3]
    p_idx, r_idx = np.nonzero(valid_mask)

    is_decoy_flat = sketch.is_decoy[p_idx].astype(bool)
    is_target_flat = ~is_decoy_flat

    cols: Dict[str, pa.Array] = {
        "precursor_id": pa.array(sketch.precursor_id[p_idx].astype(np.uint32)),
        "is_decoy": pa.array(is_decoy_flat),
        "apex_rank": pa.array(r_idx.astype(np.uint8)),
        "rt_sec": pa.array(sketch.top3_rt_sec[p_idx, r_idx].astype(np.float32)),
        "rt_calibrated": pa.array(rt_calibrated[p_idx, r_idx].astype(np.float32)),
        "ms1_area_m0": pa.array(
            np.where(is_target_flat, sketch.top3_ms1_area[p_idx, r_idx], 0.0).astype(np.float32)
        ),
        "stage1_qval": pa.array(stage1_qval[p_idx, r_idx].astype(np.float16)),
        "stage1_score": pa.array(
            (stage1_score[p_idx, r_idx] if stage1_score is not None else np.zeros((len(p_idx),), dtype=np.float32)).astype(
                np.float32
            )
        ),
    }

    feats = sketch.top3_features[p_idx, r_idx, :]  # [M, 32] f16
    for j in range(32):
        cols[f"feat_{j:02d}"] = pa.array(feats[:, j])

    fareas = sketch.top3_frag_areas[p_idx, r_idx, :]  # [M, 12] f32
    fcorrs = sketch.top3_frag_corr[p_idx, r_idx, :]   # [M, 12] f16
    for j in range(12):
        cols[f"frag_area_{j:02d}"] = pa.array(
            np.where(is_target_flat, fareas[:, j], 0.0).astype(np.float32)
        )
        cols[f"frag_corr_{j:02d}"] = pa.array(
            np.where(is_target_flat, fcorrs[:, j], 0.0).astype(np.float16)
        )

    table = pa.table(cols)
    footer_meta = {
        b"rtdia_schema_version": GPUQUANT_SCHEMA_VERSION.encode("utf-8"),
        b"rtdia_run_metadata": json.dumps(run_metadata, separators=(",", ":")).encode("utf-8"),
    }
    existing = table.schema.metadata or {}
    table = table.replace_schema_metadata({**existing, **footer_meta})

    # PyArrow BYTE_STREAM_SPLIT applies to FLOAT/DOUBLE/INT32/INT64/FIXED_LEN_BYTE_ARRAY (float16),
    # not bool/uint8/uint32 metadata columns.
    bss_cols = [c for c in cols.keys() if c not in ("precursor_id", "is_decoy", "apex_rank")]
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        out_p,
        compression="zstd",
        compression_level=zstd_level,
        use_byte_stream_split=bss_cols,
    )
    return out_p


def read_gpuquant_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    """Read self-contained JSON run metadata from `.gpuquant` Parquet footer in < 1 ms."""
    import pyarrow.parquet as pq

    meta = pq.read_metadata(path).metadata or {}
    raw = meta.get(b"rtdia_run_metadata")
    if raw is None:
        return {}
    return json.loads(raw.decode("utf-8"))
