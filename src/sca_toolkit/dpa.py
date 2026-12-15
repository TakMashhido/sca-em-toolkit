"""Difference-of-means DPA (Kocher, Jaffe and Jun, CRYPTO 1999)."""
from __future__ import annotations

import numpy as np

from .aes import SBOX


def dpa_byte(traces: np.ndarray, plain_byte: np.ndarray, bit_index: int = 0):
    """Single-bit DPA. Returns ``(best_key, scores)`` over 256 guesses."""
    t = np.asarray(traces, dtype=np.float64)
    p = np.asarray(plain_byte, dtype=np.uint8)
    scores = np.zeros(256)
    for k in range(256):
        sel = (SBOX[p ^ np.uint8(k)] >> bit_index) & 1
        if sel.sum() == 0 or (~sel.astype(bool)).sum() == 0:
            continue
        diff = t[sel == 1].mean(0) - t[sel == 0].mean(0)
        scores[k] = np.max(np.abs(diff))
    return int(np.argmax(scores)), scores
