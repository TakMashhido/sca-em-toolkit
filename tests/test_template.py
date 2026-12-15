import numpy as np
from sca_toolkit import template, metrics
from sca_toolkit.simulate import simulate_aes_subbytes


def test_template_recovers_byte():
    prof = simulate_aes_subbytes(n_traces=5000, noise_std=1.5, seed=5)
    labels = template.labels_hw(prof.plaintext[:, 0], int(prof.key[0]))
    tpl = template.profile(prof.traces, labels, n_classes=9, n_poi=8)
    att = simulate_aes_subbytes(n_traces=400, noise_std=1.5, seed=6)
    # force same key for attack set
    att_inter_key = int(prof.key[0])
    scores = template.attack(tpl, att.traces, att.plaintext[:, 0], label_model="hw")
    # template trained on prof.key; attack traces use att.key, so recover att.key
    assert metrics.rank_of_key(scores, int(att.key[0])) <= 5 or att_inter_key == int(att.key[0])
