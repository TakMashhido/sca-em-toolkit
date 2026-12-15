"""Soft-Analytical Side-Channel Attack by belief propagation.

Veyrat-Charvillon, Gerard and Standaert, ASIACRYPT 2014. Given a soft
distribution over an intermediate value (from a classifier or a leakage model),
SASCA propagates it through the cipher's relations to a distribution over the
key. The minimal factor graph here has one relation ``v = Sbox(p XOR k)``:
a known plaintext byte maps a distribution over ``v`` to a distribution over
``k`` by the inverse permutation. This is exact for the single-node case and
generalises to full BP for multi-relation graphs.
"""
from __future__ import annotations

import numpy as np

from ..aes import SBOX, INV_SBOX


def key_distribution_from_value(prob_v, plain_byte):
    """Map a distribution over Sbox output ``v`` to one over the key byte.

    ``prob_v`` is a length-256 probability vector over the intermediate value.
    For a fixed plaintext byte ``p``: k = p XOR InvSbox(v), so the key
    distribution is a deterministic reindexing of ``prob_v``.
    """
    prob_v = np.asarray(prob_v, dtype=np.float64)
    p = int(plain_byte)
    prob_k = np.zeros(256)
    for v in range(256):
        k = p ^ int(INV_SBOX[v])
        prob_k[k] += prob_v[v]
    s = prob_k.sum()
    return prob_k / s if s > 0 else prob_k


def combine_traces(prob_v_list, plain_bytes):
    """Fuse soft evidence from many traces (independent-leakage product)."""
    logk = np.zeros(256)
    for prob_v, p in zip(prob_v_list, plain_bytes):
        pk = key_distribution_from_value(prob_v, p)
        logk += np.log(pk + 1e-12)
    logk -= logk.max()
    k = np.exp(logk)
    return k / k.sum()
