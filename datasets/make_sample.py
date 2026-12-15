"""Generate the small synthetic sample dataset shipped with the toolkit.

Run: uv run python datasets/make_sample.py
Produces datasets/sample_traces.npz (synthetic; see Appendix H of the book).
"""
import numpy as np
from sca_toolkit.simulate import simulate_aes_subbytes

ts = simulate_aes_subbytes(n_traces=2000, n_bytes=16, n_samples=80, noise_std=2.5, seed=7)
np.savez_compressed(
    "datasets/sample_traces.npz",
    traces=ts.traces.astype(np.float32),     # (2000, 80)
    plaintext=ts.plaintext,                  # (2000, 16) uint8
    key=ts.key,                              # (16,) uint8  -- known, for validation
    leak_samples=ts.leak_samples,
)
print("wrote datasets/sample_traces.npz")
