"""Correlation Power/EM Analysis (CPA).

Brier, Clavier and Olivier, "Correlation Power Analysis with a Leakage Model"
(CHES 2004). The distinguisher is Pearson correlation between the Hamming-weight
model of ``Sbox(p XOR k)`` and each trace sample, maximised over 256 key guesses.
"""
from __future__ import annotations

import numpy as np

from .aes import SBOX, HW


def _correlation_all_keys(traces: np.ndarray, plain_byte: np.ndarray) -> np.ndarray:
    """Return |rho| of shape (256, n_samples) for every key hypothesis."""
    t = np.asarray(traces, dtype=np.float64)
    p = np.asarray(plain_byte, dtype=np.uint8)
    n, s = t.shape

    # Model matrix H: (256, n) Hamming weight of Sbox(p ^ k) for each guess.
    guesses = np.arange(256, dtype=np.uint8)
    inter = SBOX[p[None, :] ^ guesses[:, None]]        # (256, n)
    h = HW[inter]                                       # (256, n)

    hc = h - h.mean(1, keepdims=True)                   # center rows
    tc = t - t.mean(0, keepdims=True)                   # center columns
    num = hc @ tc                                       # (256, s)
    denom = np.sqrt((hc ** 2).sum(1)[:, None] * (tc ** 2).sum(0)[None, :]) + 1e-12
    return np.abs(num / denom)


def cpa_byte(traces: np.ndarray, plain_byte: np.ndarray):
    """Attack one key byte.

    Returns ``(best_key, scores, corr)`` where ``scores`` is the per-key peak
    correlation (length 256, higher is better) and ``corr`` is the full
    (256, n_samples) matrix.
    """
    corr = _correlation_all_keys(traces, plain_byte)
    scores = corr.max(axis=1)
    return int(np.argmax(scores)), scores, corr


def cpa_attack(traces: np.ndarray, plaintext: np.ndarray):
    """Attack every key byte present in ``plaintext`` (shape (n, n_bytes))."""
    plaintext = np.asarray(plaintext, dtype=np.uint8)
    n_bytes = plaintext.shape[1]
    recovered = np.zeros(n_bytes, dtype=np.uint8)
    all_scores = np.zeros((n_bytes, 256))
    for b in range(n_bytes):
        k, scores, _ = cpa_byte(traces, plaintext[:, b])
        recovered[b] = k
        all_scores[b] = scores
    return recovered, all_scores


def cpa_ge_curve(traces, plain_byte, correct_key, trace_counts):
    """Guessing entropy of one byte as a function of number of traces used."""
    from .metrics import rank_of_key
    ranks = []
    for m in trace_counts:
        _, scores, _ = cpa_byte(traces[:m], plain_byte[:m])
        ranks.append(rank_of_key(scores, correct_key))
    return np.array(ranks, dtype=float)
