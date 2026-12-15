"""Signal-to-noise ratio across samples, locating the leak point in time."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit.aes import SBOX, HW


def main(out):
    apply_style()
    ts = simulate_aes_subbytes(n_traces=4000, n_samples=200, noise_std=3.0, seed=4)
    inter = SBOX[ts.plaintext[:, 0] ^ ts.key[0]]
    cls = HW[inter].astype(int)
    means, vars = [], []
    for c in range(9):
        grp = ts.traces[cls == c]
        if len(grp) > 1:
            means.append(grp.mean(0)); vars.append(grp.var(0))
    snr = np.var(np.array(means), axis=0) / (np.mean(np.array(vars), axis=0) + 1e-12)
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.plot(snr, color=OKABE["blue"])
    ax.fill_between(range(len(snr)), snr, color=OKABE["blue"], alpha=0.15)
    peak = int(np.argmax(snr))
    ax.axvline(peak, color=OKABE["vermillion"], ls="--", label=f"leak point @ {peak}")
    ax.set_xlabel("sample index (time)")
    ax.set_ylabel("SNR")
    ax.set_title("SNR locates the sensitive computation in time")
    ax.legend()
    savefig(fig, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_snr.png")
