import numpy as np
from sca_toolkit import cpa
from sca_toolkit.simulate import simulate_aes_subbytes


def test_cpa_recovers_single_byte():
    ts = simulate_aes_subbytes(n_traces=3000, noise_std=3.0, seed=2)
    best, scores, corr = cpa.cpa_byte(ts.traces, ts.plaintext[:, 0])
    assert best == int(ts.key[0])
    assert corr.shape == (256, ts.traces.shape[1])


def test_cpa_recovers_multiple_bytes():
    ts = simulate_aes_subbytes(n_traces=3000, n_bytes=4, noise_std=2.0, seed=3)
    recovered, _ = cpa.cpa_attack(ts.traces, ts.plaintext)
    assert np.array_equal(recovered, ts.key)


def test_cpa_ge_decreases():
    ts = simulate_aes_subbytes(n_traces=4000, noise_std=4.0, seed=4)
    counts = [200, 1000, 4000]
    ranks = cpa.cpa_ge_curve(ts.traces, ts.plaintext[:, 0], int(ts.key[0]), counts)
    assert ranks[-1] <= ranks[0]
    assert ranks[-1] == 0
