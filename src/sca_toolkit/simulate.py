"""Synthetic EM/power trace generator for reproducible experiments.

The generator follows the standard leakage model used throughout the
side-channel literature: the measured sample at the leak point is an affine
function of the Hamming weight of a key-dependent intermediate, plus Gaussian
noise. Optional jitter and first-order Boolean masking let the same generator
exercise alignment and higher-order attacks.

No physical device is involved; every byte is drawn from ``numpy`` RNG.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aes import SBOX, HW


@dataclass
class TraceSet:
    traces: np.ndarray      # (n_traces, n_samples) float64
    plaintext: np.ndarray   # (n_traces, n_bytes) uint8
    key: np.ndarray         # (n_bytes,) uint8
    leak_samples: np.ndarray  # (n_bytes,) int, index of each byte's leak point


def simulate_aes_subbytes(
    n_traces: int = 5000,
    n_bytes: int = 1,
    n_samples: int = 200,
    noise_std: float = 2.0,
    amplitude: float = 1.0,
    jitter: int = 0,
    masking: bool = False,
    seed: int | None = 0,
) -> TraceSet:
    """Generate traces leaking ``Sbox(p XOR k)`` for ``n_bytes`` key bytes.

    Parameters mirror the knobs an evaluator actually turns:
    ``noise_std`` sets SNR, ``jitter`` desynchronises traces (tests alignment),
    ``masking`` splits the sensitive value into two shares (defeats first-order
    CPA, needs higher-order or deep-learning attacks).
    """
    rng = np.random.default_rng(seed)
    key = rng.integers(0, 256, size=n_bytes, dtype=np.uint8)
    plaintext = rng.integers(0, 256, size=(n_traces, n_bytes), dtype=np.uint8)

    traces = rng.normal(0.0, noise_std, size=(n_traces, n_samples))
    # Spread each byte's leak point across the record.
    leak_samples = np.linspace(n_samples * 0.15, n_samples * 0.85, n_bytes).astype(int)

    for b in range(n_bytes):
        inter = SBOX[plaintext[:, b] ^ key[b]]
        if masking:
            mask = rng.integers(0, 256, size=n_traces, dtype=np.uint8)
            masked = inter ^ mask
            # two leak points: masked value and the mask itself
            idx = int(leak_samples[b])
            traces[:, idx] += amplitude * HW[masked]
            traces[:, min(idx + 3, n_samples - 1)] += amplitude * HW[mask]
        else:
            traces[:, int(leak_samples[b])] += amplitude * HW[inter]

    if jitter > 0:
        shifted = np.empty_like(traces)
        for i in range(n_traces):
            s = int(rng.integers(-jitter, jitter + 1))
            shifted[i] = np.roll(traces[i], s)
        traces = shifted

    return TraceSet(traces=traces, plaintext=plaintext, key=key, leak_samples=leak_samples)
