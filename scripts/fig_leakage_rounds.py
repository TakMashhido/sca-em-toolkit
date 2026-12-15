"""Illustrative EM envelope across AES rounds, marking the attacked first round."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig, OKABE

def main(out):
    apply_style()
    rng = np.random.default_rng(3)
    n = 1100
    t = np.arange(n)
    env = np.zeros(n)
    for r in range(10):
        c = 60 + r * 100
        env += np.exp(-((t - c) ** 2) / (2 * 22 ** 2)) * (1.0 + 0.05 * r)
    sig = env * (0.6 + 0.4 * np.sin(t / 2.0)) + rng.normal(0, 0.04, n)
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    ax.plot(sig, color=OKABE["blue"], lw=0.8)
    ax.axvspan(30, 95, color=OKABE["vermillion"], alpha=0.18)
    ax.annotate("first round:\nattack here", (62, sig.max() * 0.9),
                color=OKABE["vermillion"], fontsize=9, ha="center")
    for r in range(10):
        ax.annotate(f"R{r+1}", (60 + r * 100, -0.15), fontsize=7,
                    color=OKABE["grey"], ha="center")
    ax.set_xlabel("sample index (time)"); ax.set_ylabel("EM amplitude")
    ax.set_title("Ten AES rounds in one EM trace; the first round is the attack target")
    savefig(fig, out)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_leakage_rounds.png")
