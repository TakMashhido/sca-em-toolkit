# sca-em-toolkit

### Companion code to the book *The Silent Signal: Electromagnetic Side-Channel Analysis of Automotive Key Fobs*

Electromagnetic / DSO **side-channel analysis** toolkit for teaching and reproducible research. It
implements every attack in the book and runs **only on synthetic or self-captured data**: trace
simulation, TVLA leakage detection, CPA/DPA, template attacks, deep-learning profiling, and advanced /
hybrid distinguishers.

<!-- BUY LINKS: replace the # placeholders with your store URLs before release. -->
**Get the book:**
[Buy on Gumroad](#) &nbsp;|&nbsp; [Buy on Amazon KDP](#) &nbsp;|&nbsp; [Buy on Leanpub](#)
&nbsp;·&nbsp; *(links added at publication)*

**What you will learn**
- How to build an EM side-channel bench and recover an AES key from physical leakage.
- How classical correlation, template attacks, and deep learning compare, with runnable code.
- How real automotive ciphers (KeeLoq, Hitag2, Megamos, DST80) were broken, and how to defend.

![Guessing entropy](figures/fig_guessing_entropy.png)

> Authorized research and education only. Use on hardware solely where you own the device or hold
> written authorization. See `SECURITY.md`.

## Install (uv)

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"      # add ".[dev,dl]" for the optional PyTorch CNN
uv run pytest -q                # run the test suite (every attack recovers the known key)
```

## Quick start

```python
import numpy as np
from sca_toolkit import cpa

d = np.load("datasets/sample_traces.npz")        # synthetic sample dataset
recovered, _ = cpa.cpa_attack(d["traces"], d["plaintext"])
assert (recovered == d["key"]).all()             # full AES round-key recovery
```

## What is implemented

| Module | Method | Reference |
|---|---|---|
| `tvla` | Welch t-test leakage assessment | Goodwill et al., NIST NIAT 2011 |
| `cpa` / `dpa` | Correlation / differential analysis | Brier et al. 2004; Kocher et al. 1999 |
| `template` | Gaussian template attack | Chari, Rao, Rohatgi, CHES 2002 |
| `deep_sca` | MLP / CNN profiled DL-SCA | Benadjila et al. 2020; Zaid et al. 2020 |
| `advanced.higher_order` | Second-order CPA vs masking | Prouff, Rivain, Bevan 2009 |
| `advanced.ddla` | Non-profiled deep learning | Timon, TCHES 2019 |
| `advanced.ensemble` | Model/score ensembling | Perin, Chmielewski, Picek 2020 |
| `advanced.transfer` | Cross-device portability | cross-device SCA |
| `advanced.sasca` | Soft-analytical SCA (belief propagation) | Veyrat-Charvillon et al. 2014 |

## Reproduce the book figures

```bash
uv run python scripts/make_all_figures.py figures/
uv run python datasets/make_sample.py      # regenerate the sample dataset
```

## Full-scale benchmark (optional GPU)

`scripts/full_gpu_benchmark.py` runs every attack at realistic trace counts and finishes by training
the PyTorch CNN to convergence for a profiled deep-learning attack with a guessing-entropy curve. The
CNN stage uses CUDA automatically when a GPU is visible, falls back to the CPU otherwise, and is
skipped with a note if PyTorch is not installed.

```bash
uv run python scripts/full_gpu_benchmark.py          # full run (needs the .[dev,dl] extra for the CNN)
uv run python scripts/full_gpu_benchmark.py --quick  # smaller, for CI/smoke
```

Every stage reports PASS/FAIL and timing; the process exits non-zero if any stage fails.

## Layout

```
src/sca_toolkit/   core + advanced/ attacks
scripts/           figure generators and the end-to-end demo
tests/             pytest suite
datasets/          synthetic sample dataset (Appendix H of the book)
figures/           generated PNGs
```

## License

MIT, (c) 2026 Koustav Kumar Mondal. See `LICENSE`. Errata: `errata.md`.
