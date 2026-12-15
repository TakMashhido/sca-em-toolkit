"""Spatial EM leakage map: TVLA |t| at every probe position over the die."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from _style import apply_style, savefig
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import tvla


def main(out):
    apply_style()
    rng = np.random.default_rng(0)
    nx, ny = 16, 12
    hotspot = np.array([10.5, 7.0])
    tmap = np.zeros((ny, nx))
    base = simulate_aes_subbytes(n_traces=800, noise_std=1.0, seed=1)
    is_fixed = base.plaintext[:, 0] == base.plaintext[0, 0]
    for iy in range(ny):
        for ix in range(nx):
            d = np.hypot(ix - hotspot[0], iy - hotspot[1])
            coupling = np.exp(-(d ** 2) / (2 * 2.2 ** 2))  # probe pickup vs distance
            traces = base.traces * coupling + rng.normal(0, 1.0, base.traces.shape)
            t = tvla.welch_t(traces[is_fixed], traces[~is_fixed])
            tmap[iy, ix] = np.max(np.abs(t))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(tmap, origin="lower", cmap="viridis", aspect="auto")
    cs = ax.contour(tmap, levels=[4.5], colors="white", linewidths=1.2)
    ax.clabel(cs, fmt="|t|=4.5")
    ax.plot(hotspot[0], hotspot[1], "r*", ms=14, label="selected probe spot")
    ax.set_xlabel("probe x (grid)")
    ax.set_ylabel("probe y (grid)")
    ax.set_title("EM leakage map (TVLA |t|) across the die")
    fig.colorbar(im, ax=ax, label="max |t|")
    ax.legend(loc="lower left")
    ax.grid(False)
    savefig(fig, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_tvla_heatmap.png")
