"""Score and probability ensembling (Perin, Chmielewski and Picek, TCHES 2020).

Averaging the (log-)scores of several independently trained models reduces
variance and improves guessing entropy over any single model.
"""
from __future__ import annotations

import numpy as np


def average_scores(score_arrays):
    """Mean of several (256,) score vectors after per-model standardisation."""
    stacked = []
    for s in score_arrays:
        s = np.asarray(s, dtype=np.float64)
        stacked.append((s - s.mean()) / (s.std() + 1e-12))
    return np.mean(stacked, axis=0)


def ensemble_best_key(score_arrays):
    return int(np.argmax(average_scores(score_arrays)))
