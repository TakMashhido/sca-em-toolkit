"""Second-order CPA against first-order Boolean masking.

A masked implementation leaks the masked value ``v ^ m`` and the mask ``m`` at
two separate points. Neither alone correlates with ``v``; their centred product
does. This is the classic higher-order combining function (Prouff, Rivain and
Bevan, IEEE TC 2009).
"""
from __future__ import annotations

import numpy as np

from ..aes import SBOX, HW


def centered_product(traces, poi_a, poi_b):
    """Combine two leak points into a second-order sample (centred product)."""
    t = np.asarray(traces, dtype=np.float64)
    a = t[:, poi_a] - t[:, poi_a].mean()
    b = t[:, poi_b] - t[:, poi_b].mean()
    return a * b


def second_order_cpa_byte(traces, plain_byte, poi_a, poi_b):
    """Recover one key byte from a first-order masked trace set.

    ``poi_a`` and ``poi_b`` are the masked-value and mask leak points. Returns
    ``(best_key, scores)`` over 256 guesses.
    """
    combined = centered_product(traces, poi_a, poi_b)
    p = np.asarray(plain_byte, dtype=np.uint8)
    cc = combined - combined.mean()
    scores = np.zeros(256)
    for k in range(256):
        h = HW[SBOX[p ^ np.uint8(k)]]
        hc = h - h.mean()
        denom = np.sqrt((hc ** 2).sum() * (cc ** 2).sum()) + 1e-12
        scores[k] = abs((hc @ cc) / denom)
    return int(np.argmax(scores)), scores
