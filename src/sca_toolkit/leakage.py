"""Leakage models mapping an intermediate value to predicted leakage.

These are the hypotheses a distinguisher correlates against the measured
trace. See Mangard, Oswald and Popp, "Power Analysis Attacks" (2007).
"""
from __future__ import annotations

import numpy as np

from .aes import HW


def hamming_weight(values):
    """HW model: leakage proportional to the number of set bits."""
    return HW[np.asarray(values, dtype=np.uint8)]


def hamming_distance(values, reference):
    """HD model: leakage proportional to bits flipped from ``reference``."""
    v = np.asarray(values, dtype=np.uint8)
    r = np.asarray(reference, dtype=np.uint8)
    return HW[v ^ r]


def identity(values):
    """Identity model: used by profiled (template/deep-learning) attacks."""
    return np.asarray(values, dtype=np.float64)


def bit(values, index):
    """Single-bit selection function (classic Kocher DPA)."""
    v = np.asarray(values, dtype=np.uint8)
    return ((v >> index) & 1).astype(np.float64)
