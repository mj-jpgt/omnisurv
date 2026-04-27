"""
OmniSurv Evaluation Module
==========================

Comprehensive evaluation metrics and analysis tools.
"""

from omnisurv.evaluation.metrics import (
    compute_c_index,
    compute_time_dependent_auc,
    compute_brier_score,
    compute_calibration,
)
from omnisurv.evaluation.tasks import (
    evaluate_survival,
    evaluate_retrieval,
    evaluate_biomarker_prediction,
    run_comprehensive_evaluation,
)

__all__ = [
    "compute_c_index",
    "compute_time_dependent_auc",
    "compute_brier_score",
    "compute_calibration",
    "evaluate_survival",
    "evaluate_retrieval",
    "evaluate_biomarker_prediction",
    "run_comprehensive_evaluation",
]
