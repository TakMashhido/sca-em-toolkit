"""Evaluation metrics for side-channel attacks.

Guessing entropy (mean rank of the correct key) is the standard metric; see
Standaert, Malkin and Yung, "A unified framework for the analysis of
side-channel key recovery attacks" (EUROCRYPT 2009).
"""
from __future__ import annotations

import numpy as np


def rank_of_key(scores: np.ndarray, correct_key: int) -> int:
    """Rank of the correct key in ``scores`` sorted high-to-low (0 = best)."""
    order = np.argsort(scores)[::-1]
    return int(np.where(order == correct_key)[0][0])


def guessing_entropy(score_list, correct_key: int) -> float:
    """Mean rank of the correct key across repeated attacks."""
    ranks = [rank_of_key(s, correct_key) for s in score_list]
    return float(np.mean(ranks))


def success_rate(score_list, correct_key: int, order: int = 1) -> float:
    """Fraction of attacks whose correct key lands in the top ``order``."""
    hits = [rank_of_key(s, correct_key) < order for s in score_list]
    return float(np.mean(hits))
