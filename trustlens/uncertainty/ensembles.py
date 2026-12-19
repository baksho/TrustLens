"""Deep-ensemble predictive distributions and uncertainty decompositions."""

from __future__ import annotations

import numpy as np
from scipy.special import log_softmax, logsumexp


def ensemble_log_probs(member_logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """log of the mean member probability. member_logits: (M, n, C)."""
    lp = log_softmax(np.asarray(member_logits, dtype=np.float64) / temperature, axis=2)
    return logsumexp(lp, axis=0) - np.log(lp.shape[0])


def entropy_from_logprobs(log_p: np.ndarray) -> np.ndarray:
    return -(np.exp(log_p) * log_p).sum(axis=-1)


def mutual_information(member_logits: np.ndarray) -> np.ndarray:
    """Epistemic part: H[mean p] - mean H[p_m]."""
    lp = log_softmax(np.asarray(member_logits, dtype=np.float64), axis=2)
    total = entropy_from_logprobs(ensemble_log_probs(member_logits))
    return total - entropy_from_logprobs(lp).mean(axis=0)
