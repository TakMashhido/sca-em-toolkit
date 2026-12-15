"""Test Vector Leakage Assessment (Welch's t-test).

Goodwill, Jun, Jaffe and Rohatgi, "A testing methodology for side-channel
resistance validation" (NIST non-invasive attack testing workshop, 2011).
A |t| above 4.5 at any sample is the conventional evidence of leakage.
"""
from __future__ import annotations

import numpy as np


def welch_t(group_a: np.ndarray, group_b: np.ndarray) -> np.ndarray:
    """Per-sample Welch t-statistic between two trace groups (shape (n, S))."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    ma, mb = a.mean(0), b.mean(0)
    va, vb = a.var(0, ddof=1), b.var(0, ddof=1)
    na, nb = a.shape[0], b.shape[0]
    denom = np.sqrt(va / na + vb / nb) + 1e-12
    return (ma - mb) / denom


def tvla_fixed_vs_random(traces: np.ndarray, is_fixed: np.ndarray) -> np.ndarray:
    """Fixed-vs-random TVLA. ``is_fixed`` is a boolean mask over traces."""
    is_fixed = np.asarray(is_fixed, dtype=bool)
    return welch_t(traces[is_fixed], traces[~is_fixed])


def leaks(t_values: np.ndarray, threshold: float = 4.5) -> bool:
    """True if any sample exceeds the conventional |t| threshold."""
    return bool(np.max(np.abs(t_values)) > threshold)
