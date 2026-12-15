"""Profiled deep-learning side-channel analysis.

Default model is a multilayer perceptron (scikit-learn) so the toolkit trains
and tests without a GPU or heavy dependencies. An optional PyTorch CNN
(``build_cnn``) is provided for the jitter/masking experiments discussed in the
book; it imports torch lazily and is only exercised when torch is installed.

References: Benadjila et al., JCEN 2020 (ASCAD); Zaid et al., TCHES 2020
(efficient CNN architectures); Kim et al., TCHES 2019 (noise + CNN).
"""
from __future__ import annotations

import numpy as np

from .aes import SBOX, HW


def make_labels(plaintext_byte, key_byte, model="identity"):
    inter = SBOX[np.asarray(plaintext_byte, np.uint8) ^ np.uint8(key_byte)]
    return (HW[inter].astype(int) if model == "hw" else inter.astype(int))


def train_mlp(traces, labels, n_classes=256, hidden=(128, 128), max_iter=60, seed=0):
    """Train an MLP classifier that estimates P(class | trace)."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(traces)
    xs = scaler.transform(traces)
    clf = MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter,
                        random_state=seed, early_stopping=False)
    clf.fit(xs, labels)
    return clf, scaler


def dl_attack(clf, scaler, traces, plain_byte, model="identity"):
    """Accumulate log P(class | trace) over key guesses. Returns scores (256,)."""
    xs = scaler.transform(np.asarray(traces, dtype=np.float64))
    logp = clf.predict_log_proba(xs)                 # (n, n_classes)
    classes = np.asarray(clf.classes_)
    col = {int(c): j for j, c in enumerate(classes)}
    p = np.asarray(plain_byte, dtype=np.uint8)

    scores = np.zeros(256)
    for k in range(256):
        lbl = make_labels(p, k, model)
        acc = 0.0
        for i, c in enumerate(lbl):
            j = col.get(int(c))
            if j is not None:
                acc += logp[i, j]
        scores[k] = acc
    return scores


def dl_ge_curve(clf, scaler, traces, plain_byte, correct_key, trace_counts, model="identity"):
    """Guessing entropy vs number of attack traces for a trained model."""
    from .metrics import rank_of_key
    xs = scaler.transform(np.asarray(traces, dtype=np.float64))
    logp = clf.predict_log_proba(xs)
    classes = np.asarray(clf.classes_)
    col = {int(c): j for j, c in enumerate(classes)}
    p = np.asarray(plain_byte, dtype=np.uint8)

    # Precompute per-trace log-prob contribution for every key guess.
    per = np.zeros((len(p), 256))
    for k in range(256):
        lbl = make_labels(p, k, model)
        for i, c in enumerate(lbl):
            j = col.get(int(c))
            if j is not None:
                per[i, k] = logp[i, j]
    ranks = []
    for m in trace_counts:
        ranks.append(rank_of_key(per[:m].sum(0), correct_key))
    return np.array(ranks, dtype=float)


def build_cnn(n_samples, n_classes=256):
    """Optional PyTorch CNN (Zaid-style). Requires the ``dl`` extra."""
    import torch
    from torch import nn

    class SCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(1, 8, 11, padding=5), nn.BatchNorm1d(8), nn.ReLU(),
                nn.AvgPool1d(2),
                nn.Conv1d(8, 16, 11, padding=5), nn.BatchNorm1d(16), nn.ReLU(),
                nn.AvgPool1d(2),
            )
            self.head = nn.Sequential(
                nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, n_classes))

        def forward(self, x):
            return self.head(self.features(x))

    return SCNN()
