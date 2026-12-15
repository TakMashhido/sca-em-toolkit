"""Template attacks (Chari, Rao and Rohatgi, CHES 2002).

A profiled attack: on a controlled device, learn a Gaussian template
(mean + pooled covariance over points of interest) for each value class,
then classify the target traces by maximum likelihood.
"""
from __future__ import annotations

import numpy as np

from .aes import SBOX, HW


def select_poi(traces, labels, n_poi=10):
    """Pick the most class-discriminative samples (sum-of-squared-differences)."""
    traces = np.asarray(traces, dtype=np.float64)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    overall = traces.mean(0)
    sost = np.zeros(traces.shape[1])
    for c in classes:
        m = traces[labels == c].mean(0)
        sost += (m - overall) ** 2
    return np.argsort(sost)[::-1][:n_poi]


def profile(traces, labels, n_classes=9, n_poi=10):
    """Build templates. Returns dict with poi, means (C, p), pooled cov (p, p)."""
    traces = np.asarray(traces, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    poi = select_poi(traces, labels, n_poi)
    x = traces[:, poi]
    means = np.zeros((n_classes, len(poi)))
    resid = []
    for c in range(n_classes):
        xc = x[labels == c]
        if len(xc) == 0:
            means[c] = x.mean(0)
            continue
        means[c] = xc.mean(0)
        resid.append(xc - means[c])
    resid = np.vstack(resid)
    cov = np.cov(resid, rowvar=False) + 1e-6 * np.eye(len(poi))
    return {"poi": poi, "means": means, "cov": cov, "n_classes": n_classes}


def _logpdf(x, mean, inv_cov, logdet, k):
    d = x - mean
    return -0.5 * (d @ inv_cov @ d) - 0.5 * logdet - 0.5 * k * np.log(2 * np.pi)


def attack(tpl, traces, plain_byte, label_model="hw"):
    """Accumulate template log-likelihood per key guess. Returns scores (256,)."""
    traces = np.asarray(traces, dtype=np.float64)
    p = np.asarray(plain_byte, dtype=np.uint8)
    x = traces[:, tpl["poi"]]
    inv_cov = np.linalg.inv(tpl["cov"])
    sign, logdet = np.linalg.slogdet(tpl["cov"])
    k_dim = x.shape[1]

    scores = np.zeros(256)
    for k in range(256):
        inter = SBOX[p ^ np.uint8(k)]
        cls = HW[inter].astype(int) if label_model == "hw" else inter.astype(int)
        ll = 0.0
        for xi, c in zip(x, cls):
            ll += _logpdf(xi, tpl["means"][c], inv_cov, logdet, k_dim)
        scores[k] = ll
    return scores


def labels_hw(plaintext_byte, key_byte):
    """Convenience: Hamming-weight class labels for profiling."""
    return HW[SBOX[np.asarray(plaintext_byte, np.uint8) ^ np.uint8(key_byte)]].astype(int)
