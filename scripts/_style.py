"""Shared publication style: Okabe-Ito palette, clean axes, legible fonts."""
import matplotlib as mpl
import matplotlib.pyplot as plt

OKABE = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "yellow": "#F0E442", "black": "#000000", "grey": "#7F7F7F",
}
CYCLE = [OKABE["blue"], OKABE["orange"], OKABE["green"], OKABE["vermillion"],
         OKABE["purple"], OKABE["sky"]]


def apply_style():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "axes.prop_cycle": mpl.cycler(color=CYCLE),
    })


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print("wrote", path)
