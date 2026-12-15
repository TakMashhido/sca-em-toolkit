"""First-order CPA fails on a masked target; second-order CPA recovers the key."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import cpa
from sca_toolkit.advanced import higher_order


def main(out):
    apply_style()
    ts = simulate_aes_subbytes(n_traces=8000, n_samples=60, masking=True,
                               noise_std=0.6, seed=8)
    correct = int(ts.key[0])
    _, s1, _ = cpa.cpa_byte(ts.traces, ts.plaintext[:, 0])
    a = int(ts.leak_samples[0]); b = min(a + 3, ts.traces.shape[1] - 1)
    _, s2 = higher_order.second_order_cpa_byte(ts.traces, ts.plaintext[:, 0], a, b)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=False)
    for ax, s, title in [(ax1, s1, "First-order CPA (fails)"),
                         (ax2, s2, "Second-order CPA (succeeds)")]:
        ax.vlines(range(256), 0, s, color=OKABE["grey"], alpha=0.5, lw=0.7)
        ax.vlines(correct, 0, s[correct], color=OKABE["vermillion"], lw=2.2)
        ax.set_xlabel("key hypothesis")
        ax.set_title(title)
    ax1.set_ylabel(r"$|\rho|$")
    fig.suptitle("Masking defeats first-order CPA; the centred product restores leakage",
                 fontsize=11, weight="bold")
    savefig(fig, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_masking_second_order.png")
