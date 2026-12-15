import numpy as np
from sca_toolkit import tvla
from sca_toolkit.simulate import simulate_aes_subbytes


def test_tvla_detects_leakage():
    ts = simulate_aes_subbytes(n_traces=2000, noise_std=1.0, seed=1)
    # fixed group: plaintext byte 0x00; random group: the rest
    is_fixed = ts.plaintext[:, 0] == ts.plaintext[0, 0]
    t = tvla.welch_t(ts.traces[is_fixed], ts.traces[~is_fixed])
    assert np.max(np.abs(t)) > 4.5


def test_tvla_no_false_leak_on_noise():
    rng = np.random.default_rng(0)
    traces = rng.normal(size=(2000, 50))
    mask = rng.integers(0, 2, size=2000).astype(bool)
    t = tvla.welch_t(traces[mask], traces[~mask])
    assert np.max(np.abs(t)) < 6.0  # pure noise: rarely crosses, generous bound
