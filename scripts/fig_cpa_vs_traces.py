"""Correct-key vs best-wrong-key correlation as the trace count grows."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import cpa


def main(out):
    apply_style()
    ts = simulate_aes_subbytes(n_traces=5000, n_samples=200, noise_std=5.0, seed=3)
    correct = int(ts.key[0])
    counts = np.unique(np.linspace(50, 5000, 40).astype(int))
    c_correct, c_wrong = [], []
    for m in counts:
        _, scores, _ = cpa.cpa_byte(ts.traces[:m], ts.plaintext[:m, 0])
        c_correct.append(scores[correct])
        wrong = np.delete(scores, correct)
        c_wrong.append(wrong.max())
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.plot(counts, c_correct, color=OKABE["vermillion"], label="correct key")
    ax.plot(counts, c_wrong, color=OKABE["grey"], label="best wrong key")
    ax.set_xlabel("number of traces")
    ax.set_ylabel(r"peak $|\rho|$")
    ax.set_title("Correlation vs trace count: the correct key separates")
    ax.legend()
    savefig(fig, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_cpa_vs_traces.png")
