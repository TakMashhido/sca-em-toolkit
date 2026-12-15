# sca-em-toolkit

Electromagnetic / DSO **side-channel analysis** toolkit for teaching and reproducible
research. It implements the attacks described in the companion book *The Silent Signal*
and runs **only on synthetic or self-captured data**: trace simulation, TVLA leakage
detection, CPA/DPA, template attacks, deep-learning profiling, and advanced / hybrid
distinguishers.

> Authorized research and education only. Use on hardware solely where you own the device or
> hold written authorization. See `SECURITY.md`.

## Install (uv)

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"      # add ".[dev,dl]" for the optional PyTorch CNN
uv run pytest -q                # run the test suite
```

## Quick start

```python
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import cpa

ts = simulate_aes_subbytes(n_traces=3000, n_bytes=16, noise_std=2.0)
recovered, _ = cpa.cpa_attack(ts.traces, ts.plaintext)
assert (recovered == ts.key).all()   # full AES round-key byte recovery
```

## What is implemented

| Module | Method | Reference |
|---|---|---|
| `tvla` | Welch t-test leakage assessment | Goodwill et al., NIST NIAT 2011 |
| `cpa` | Correlation Power/EM Analysis | Brier, Clavier, Olivier, CHES 2004 |
| `dpa` | Difference-of-means DPA | Kocher, Jaffe, Jun, CRYPTO 1999 |
| `template` | Gaussian template attack | Chari, Rao, Rohatgi, CHES 2002 |
| `deep_sca` | MLP/CNN profiled DL-SCA | Benadjila et al., JCEN 2020; Zaid et al., TCHES 2020 |
| `advanced.higher_order` | Second-order CPA vs masking | Prouff, Rivain, Bevan, IEEE TC 2009 |
| `advanced.ddla` | Non-profiled deep-learning SCA | Timon, TCHES 2019 |
| `advanced.ensemble` | Model/score ensembling | Perin, Chmielewski, Picek, TCHES 2020 |
| `advanced.transfer` | Cross-device portability | Bhasin et al., cross-device SCA |
| `advanced.sasca` | Soft-analytical SCA (belief propagation) | Veyrat-Charvillon et al., ASIACRYPT 2014 |

## Reproduce the book figures

```bash
uv run python scripts/make_all_figures.py figures/
```

## Layout

```
src/sca_toolkit/      core + advanced/ attacks
scripts/              figure generators and the end-to-end demo
tests/                pytest suite (each attack recovers the known key)
figures/              generated PNGs
```

## License

MIT, (c) 2026 Koustav Kumar Mondal. See `LICENSE`.
