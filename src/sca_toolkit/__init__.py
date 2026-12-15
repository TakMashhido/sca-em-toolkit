"""sca-em-toolkit: electromagnetic/DSO side-channel analysis.

A compact, dependency-light toolkit for teaching and reproducible research:
trace simulation, TVLA leakage detection, CPA/DPA, template attacks,
deep-learning profiling, and advanced/hybrid distinguishers. Every routine
runs on synthetic or self-captured data only.
"""
from __future__ import annotations

from . import aes, leakage, simulate, tvla, cpa, dpa, template, metrics
from .cpa import cpa_attack, cpa_byte
from .tvla import welch_t, tvla_fixed_vs_random
from .metrics import guessing_entropy, success_rate

__all__ = [
    "aes", "leakage", "simulate", "tvla", "cpa", "dpa", "template", "metrics",
    "cpa_attack", "cpa_byte", "welch_t", "tvla_fixed_vs_random",
    "guessing_entropy", "success_rate",
]
__version__ = "1.0.0"
