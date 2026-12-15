"""Generate every figure the book embeds, into the given output directory."""
import sys
import os
import importlib

FIGS = {
    "fig_example_trace": "fig_example_trace.png",
    "fig_tvla_heatmap": "fig_tvla_heatmap.png",
    "fig_snr": "fig_snr.png",
    "fig_cpa_correlation": "fig_cpa_correlation.png",
    "fig_cpa_vs_traces": "fig_cpa_vs_traces.png",
    "fig_guessing_entropy": "fig_guessing_entropy.png",
    "fig_masking_second_order": "fig_masking_second_order.png",
    "fig_leakage_rounds": "fig_leakage_rounds.png",
    "fig_dpa_diff": "fig_dpa_diff.png",
    "fig_alignment": "fig_alignment.png",
}


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    for mod, fname in FIGS.items():
        print("==>", mod)
        m = importlib.import_module(mod)
        m.main(os.path.join(outdir, fname))
    print("all figures written to", outdir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../figures")
