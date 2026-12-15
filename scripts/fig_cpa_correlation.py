"""CPA result: correlation peak per key guess, and correlation over time."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import cpa


def main(out):
    apply_style()
    ts = simulate_aes_subbytes(n_traces=3000, n_samples=200, noise_std=3.0, seed=2)
    best, scores, corr = cpa.cpa_byte(ts.traces, ts.plaintext[:, 0])
    correct = int(ts.key[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax1.vlines(range(256), 0, scores, color=OKABE["grey"], alpha=0.5, lw=0.7)
    ax1.vlines(correct, 0, scores[correct], color=OKABE["vermillion"], lw=2.2)
    ax1.plot(correct, scores[correct], "o", color=OKABE["vermillion"])
    ax1.annotate(f"correct key = 0x{correct:02X}",
                 (correct, scores[correct]), textcoords="offset points",
                 xytext=(8, -2), color=OKABE["vermillion"], fontsize=9)
    ax1.set_xlabel("key hypothesis")
    ax1.set_ylabel(r"peak $|\rho|$")
    ax1.set_title("Distinguisher over 256 guesses")

    for k in range(256):
        if k != correct:
            ax2.plot(corr[k], color=OKABE["grey"], alpha=0.12, lw=0.5)
    ax2.plot(corr[correct], color=OKABE["vermillion"], lw=2.0, label="correct key")
    ax2.axhline(4.5 / np.sqrt(ts.traces.shape[0]) * 10, ls=":", color="k", alpha=0)
    ax2.set_xlabel("sample index (time)")
    ax2.set_ylabel(r"$|\rho_k(t)|$")
    ax2.set_title("Correlation over time")
    ax2.legend(loc="upper right")
    savefig(fig, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_cpa_correlation.png")
