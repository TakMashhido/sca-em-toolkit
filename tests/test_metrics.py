import numpy as np
from sca_toolkit import metrics


def test_rank_of_key():
    scores = np.zeros(256); scores[42] = 10; scores[7] = 5
    assert metrics.rank_of_key(scores, 42) == 0
    assert metrics.rank_of_key(scores, 7) == 1


def test_success_rate():
    s = [np.eye(256)[3] for _ in range(10)]
    assert metrics.success_rate(s, 3, order=1) == 1.0
    assert metrics.guessing_entropy(s, 3) == 0.0
