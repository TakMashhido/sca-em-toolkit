"""End-to-end demonstration: recover a full 16-byte AES round key by CPA."""
import numpy as np
from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import cpa


def main():
    ts = simulate_aes_subbytes(n_traces=4000, n_bytes=16, n_samples=400,
                               noise_std=2.5, seed=42)
    recovered, scores = cpa.cpa_attack(ts.traces, ts.plaintext)
    true_hex = " ".join(f"{b:02X}" for b in ts.key)
    rec_hex = " ".join(f"{b:02X}" for b in recovered)
    ok = bool(np.array_equal(recovered, ts.key))
    print("true key:     ", true_hex)
    print("recovered key:", rec_hex)
    print("match:        ", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
