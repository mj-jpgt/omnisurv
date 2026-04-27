"""
OmniSurv Utilities
==================

Utility functions for reproducibility, quality checks, I/O, and WSI handling.
"""

from omnisurv.utils.reproducibility import set_seed, log_environment
from omnisurv.utils.checks import (
    pre_flight_representation_check,
    smoke_eval,
    check_label_leakage_permutation,
    eff_rank,
    var_floor,
    cosine_stats,
)
from omnisurv.utils.io import (
    save_checkpoint,
    load_checkpoint,
    save_results,
)

__all__ = [
    "set_seed",
    "log_environment",
    "pre_flight_representation_check",
    "smoke_eval",
    "check_label_leakage_permutation",
    "eff_rank",
    "var_floor",
    "cosine_stats",
    "save_checkpoint",
    "load_checkpoint",
    "save_results",
]
