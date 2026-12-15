import numpy as np
from sca_toolkit import aes, leakage


def test_sbox_is_permutation():
    assert len(np.unique(aes.SBOX)) == 256
    assert np.array_equal(aes.INV_SBOX[aes.SBOX], np.arange(256))


def test_hamming_weight():
    assert leakage.hamming_weight([0, 1, 255, 170]).tolist() == [0, 1, 8, 4]


def test_hamming_distance():
    assert leakage.hamming_distance([0xFF], [0x00]).tolist() == [8]
