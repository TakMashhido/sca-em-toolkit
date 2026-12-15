"""Cross-device / portability utilities.

Profiling on one device and attacking another suffers from distribution shift.
Per-trace standardisation plus matching the profiling and attack feature means
is a simple, effective first step (a lightweight domain-adaptation baseline).
"""
from __future__ import annotations

import numpy as np


def standardize(traces):
    """Zero-mean, unit-variance per sample (robust portability baseline)."""
    t = np.asarray(traces, dtype=np.float64)
    return (t - t.mean(0)) / (t.std(0) + 1e-12)


def match_means(profile_traces, attack_traces):
    """Shift attack traces so their per-sample mean matches the profiling set."""
    prof = np.asarray(profile_traces, dtype=np.float64)
    att = np.asarray(attack_traces, dtype=np.float64)
    return att - att.mean(0) + prof.mean(0)
