"""Trace misalignment before and after static alignment."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes

def main(out):
    apply_style()
    ts = simulate_aes_subbytes(n_traces=12, n_samples=140, noise_std=0.6, jitter=9, seed=21)
    ref = simulate_aes_subbytes(n_traces=1, n_samples=140, noise_std=0.6, seed=99).traces[0]
    # static alignment by cross-correlation to the reference
    aligned = []
    for tr in ts.traces:
        lag = np.argmax(np.correlate(tr - tr.mean(), ref - ref.mean(), "full")) - (len(ref) - 1)
        aligned.append(np.roll(tr, -lag))
    aligned = np.array(aligned)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
    for tr in ts.traces: a1.plot(tr, color=OKABE["blue"], lw=0.7, alpha=0.5)
    for tr in aligned:    a2.plot(tr, color=OKABE["green"], lw=0.7, alpha=0.5)
    a1.set_title("Before: jittered, misaligned"); a2.set_title("After: statically aligned")
    for a in (a1, a2): a.set_xlabel("sample index")
    a1.set_ylabel("EM amplitude")
    savefig(fig, out)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_alignment.png")
