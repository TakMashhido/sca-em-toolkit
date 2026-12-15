# Sample dataset

`sample_traces.npz` is a **synthetic** trace set generated from the leakage model in Appendix H of
*The Silent Signal*. It lets you run every attack in the toolkit without hardware. It is not a
real-device capture.

| Array | Shape, dtype | Meaning |
|---|---|---|
| `traces` | (2000, 80) float32 | Simulated EM amplitude per sample. |
| `plaintext` | (2000, 16) uint8 | Random plaintext bytes. |
| `key` | (16,) uint8 | The fixed key the traces leak (known, for validation). |
| `leak_samples` | (16,) int | Sample index where each byte leaks. |

Regenerate with `uv run python datasets/make_sample.py`.

```python
import numpy as np
from sca_toolkit import cpa
d = np.load("datasets/sample_traces.npz")
recovered, _ = cpa.cpa_attack(d["traces"], d["plaintext"])
assert (recovered == d["key"]).all()
```
