# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""RT-GPU-DIA (`rtdia`) core Python package."""

from .protocol import (
    RTDIA_COARSE_STRIDE,
    RTDIA_MAGIC_V21,
    RTDIA_VERSION_V21,
    CsrRunView,
    FeatureIdx,
    RtDiaShmHeader,
    RtDiaTelemetryHeader,
    write_csrbin_from_arrays,
)

__version__ = "0.2.1"
__all__ = [
    "RTDIA_COARSE_STRIDE",
    "RTDIA_MAGIC_V21",
    "RTDIA_VERSION_V21",
    "CsrRunView",
    "FeatureIdx",
    "RtDiaShmHeader",
    "RtDiaTelemetryHeader",
    "write_csrbin_from_arrays",
]
