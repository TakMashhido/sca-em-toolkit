"""Example simulated EM trace with the cryptographic window annotated."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes


def main(out):
    apply_style()
    ts = simulate_aes_subbytes(n_traces=50, n_bytes=16, n_samples=400, noise_std=1.2, seed=0)
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.plot(ts.traces[0], color=OKABE["blue"], lw=1.0, alpha=0.9)
    lo, hi = int(ts.leak_samples.min()) - 10, int(ts.leak_samples.max()) + 10
    ax.axvspan(lo, hi, color=OKABE["orange"], alpha=0.18, label="cryptographic window")
    for s in ts.leak_samples:
        ax.axvline(s, color=OKABE["vermillion"], lw=0.5, alpha=0.4)
    ax.set_xlabel("sample index (time)")
    ax.set_ylabel("EM amplitude (a.u.)")
    ax.set_title("Single EM trace: 16 SubBytes leak points inside the crypto window")
    ax.legend(loc="upper right")
    savefig(fig, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_example_trace.png")
