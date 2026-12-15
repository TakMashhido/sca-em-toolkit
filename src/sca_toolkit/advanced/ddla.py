"""Non-profiled deep-learning SCA (DDLA), Timon, TCHES 2019(2).

For each key guess, label traces by a bit of the hypothesised intermediate,
train a small network, and use training fit (accuracy/loss) as the
distinguisher. The correct key yields a learnable (consistent) labelling; wrong
keys do not. This is expensive (one model per guess); keep trace counts and
epochs modest.
"""
from __future__ import annotations

import numpy as np

from ..aes import SBOX


def ddla_byte(traces, plain_byte, bit_index=0, key_candidates=None,
              hidden=(20,), max_iter=30, seed=0):
    """Returns ``(best_key, scores)`` where score is training accuracy per guess."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    t = StandardScaler().fit_transform(np.asarray(traces, dtype=np.float64))
    p = np.asarray(plain_byte, dtype=np.uint8)
    if key_candidates is None:
        key_candidates = range(256)
    scores = np.full(256, np.nan)
    for k in key_candidates:
        y = (SBOX[p ^ np.uint8(k)] >> bit_index) & 1
        if y.sum() in (0, len(y)):
            scores[k] = 0.0
            continue
        clf = MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter,
                            random_state=seed)
        clf.fit(t, y)
        scores[k] = clf.score(t, y)       # training accuracy as distinguisher
    best = int(np.nanargmax(scores))
    return best, scores
