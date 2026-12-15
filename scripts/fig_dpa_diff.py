"""Differential trace (difference of means) for the correct vs a wrong key."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit.aes import SBOX

def diff_trace(traces, plain, key, bit=0):
    sel = (SBOX[plain ^ np.uint8(key)] >> bit) & 1
    return traces[sel == 1].mean(0) - traces[sel == 0].mean(0)

def main(out):
    apply_style()
    ts = simulate_aes_subbytes(n_traces=4000, n_samples=160, noise_std=3.0, seed=11)
    p0 = ts.plaintext[:, 0]
    d_correct = diff_trace(ts.traces, p0, int(ts.key[0]))
    d_wrong = diff_trace(ts.traces, p0, (int(ts.key[0]) + 77) % 256)
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.plot(d_wrong, color=OKABE["grey"], lw=1.1, label="wrong key")
    ax.plot(d_correct, color=OKABE["vermillion"], lw=1.8, label="correct key")
    ax.axhline(0, color="k", lw=0.6, alpha=0.5)
    ax.set_xlabel("sample index (time)"); ax.set_ylabel("difference of means")
    ax.set_title("DPA differential trace: the correct key spikes at the leak sample")
    ax.legend(loc="upper right")
    savefig(fig, out)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_dpa_diff.png")
