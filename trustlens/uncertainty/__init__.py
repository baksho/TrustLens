"""Uncertainty baselines: ensembles, feature-space OOD scores, selective prediction."""

from trustlens.uncertainty.ensembles import ensemble_log_probs, entropy_from_logprobs, mutual_information
from trustlens.uncertainty.ood_detection import ClassConditionalMahalanobis, ood_auroc
from trustlens.uncertainty.selective_prediction import (aurc, error_detection_metrics, fast_auroc,
                                                        risk_at_coverage, risk_coverage)

__all__ = ["ensemble_log_probs", "entropy_from_logprobs", "mutual_information",
           "ClassConditionalMahalanobis", "ood_auroc", "aurc", "error_detection_metrics",
           "fast_auroc", "risk_at_coverage", "risk_coverage"]
