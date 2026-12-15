"""Guessing entropy vs attack traces for CPA, template and MLP deep-learning."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import cpa, template, deep_sca
from sca_toolkit.metrics import rank_of_key


def main(out):
    apply_style()
    noise = 2.5
    prof = simulate_aes_subbytes(n_traces=15000, n_samples=80, noise_std=noise, seed=5)
    att = simulate_aes_subbytes(n_traces=1200, n_samples=80, noise_std=noise, seed=6)
    ck = int(att.key[0])
    counts = np.unique(np.linspace(5, 1200, 40).astype(int))

    ge_cpa = cpa.cpa_ge_curve(att.traces, att.plaintext[:, 0], ck, counts)

    lbl = template.labels_hw(prof.plaintext[:, 0], int(prof.key[0]))
    tpl = template.profile(prof.traces, lbl, n_classes=9, n_poi=12)
    ge_tpl = [rank_of_key(template.attack(tpl, att.traces[:m], att.plaintext[:m, 0], "hw"), ck)
              for m in counts]

    labels = deep_sca.make_labels(prof.plaintext[:, 0], int(prof.key[0]), "identity")
    clf, scaler = deep_sca.train_mlp(prof.traces, labels, n_classes=256,
                                     hidden=(256, 128), max_iter=200)
    ge_dl = deep_sca.dl_ge_curve(clf, scaler, att.traces, att.plaintext[:, 0],
                                 ck, counts, "identity")

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.plot(counts, ge_cpa, color=OKABE["green"], label="CPA (HW model)")
    ax.plot(counts, ge_tpl, color=OKABE["blue"], label="Template")
    ax.plot(counts, ge_dl, color=OKABE["vermillion"], label="MLP (deep-learning)")
    ax.axhline(0, ls=":", color="k", alpha=0.5)
    ax.set_xlabel("number of attack traces")
    ax.set_ylabel("guessing entropy (rank)")
    ax.set_title("Guessing entropy: all distinguishers converge to rank 0")
    ax.legend()
    savefig(fig, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_guessing_entropy.png")
