# cryomodel/nucleotide/__init__.py
"""Nucleotide density analysis tools.

Heavy BaseHunter helpers (MRC / scipy) are imported lazily so lightweight
submodules such as ``ry_match`` can load inside ChimeraX without ``mrcfile``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "read_mrc_file",
    "write_mrc_file",
    "threshold_volume",
    "generate_point_cloud",
    "compare_point_clouds_emd",
    "evaluate_group_consistency",
    "sort_volumes_into_groups",
    "monte_carlo_refine",
    "compute_average_volume",
    "calculate_normalized_cross_correlation",
    "calculate_group_ncc",
    "write_group_with_ncc",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import basehunter as _basehunter

        return getattr(_basehunter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
