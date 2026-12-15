"""Full-scale end-to-end benchmark of the whole toolkit, GPU-accelerated.

Runs every attack in the package at realistic trace counts on synthetic data,
reports PASS/FAIL and timing per stage, and finishes by training the PyTorch CNN
to convergence and running a profiled deep-learning attack with a guessing-entropy
curve. The CNN stage uses CUDA automatically when a GPU is visible and falls back
to the CPU otherwise; if PyTorch is not installed (no ``dl`` extra) that one stage
is skipped and reported as such.

Usage
-----
    uv run python scripts/full_gpu_benchmark.py            # full run (default)
    uv run python scripts/full_gpu_benchmark.py --quick    # smaller, for CI/smoke

Exit code is 0 only if every stage that ran passed.
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np

from sca_toolkit.simulate import simulate_aes_subbytes
from sca_toolkit import cpa, dpa, tvla, template, deep_sca, metrics, aes
from sca_toolkit.advanced import higher_order, ddla, ensemble, transfer, sasca

# DDLA fits one small MLP per key guess at a modest iteration budget; the
# non-convergence of each is expected and is not a benchmark failure.
warnings.filterwarnings("ignore", message=".*Stochastic Optimizer.*")

RESULTS: list[tuple[str, bool]] = []


def stage(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def run(cfg: dict) -> int:
    # 1. TVLA -----------------------------------------------------------------
    t0 = time.time()
    ts = simulate_aes_subbytes(n_traces=cfg["tvla_n"], n_samples=400, noise_std=cfg["tvla_noise"], seed=100)
    is_fixed = ts.plaintext[:, 0] == ts.plaintext[0, 0]
    tval = tvla.welch_t(ts.traces[is_fixed], ts.traces[~is_fixed])
    peak = float(np.max(np.abs(tval)))
    stage("TVLA leakage detection", peak > 4.5, f"|t|max={peak:.1f} (>4.5)  {time.time()-t0:.1f}s")

    # 2. Full 16-byte CPA -----------------------------------------------------
    t0 = time.time()
    big = simulate_aes_subbytes(n_traces=cfg["cpa_n"], n_bytes=16, n_samples=400, noise_std=3.0, seed=101)
    rec, _ = cpa.cpa_attack(big.traces, big.plaintext)
    ok = bool(np.array_equal(rec, big.key))
    stage("CPA full 16-byte round-key recovery", ok,
          f"{'all 16 bytes' if ok else 'MISMATCH'}  {time.time()-t0:.1f}s")

    # 3. DPA ------------------------------------------------------------------
    t0 = time.time()
    k_dpa, _ = dpa.dpa_byte(ts.traces, ts.plaintext[:, 0], bit_index=0)
    stage("DPA single-bit byte recovery", k_dpa == int(ts.key[0]),
          f"key={k_dpa:#04x} true={int(ts.key[0]):#04x}  {time.time()-t0:.1f}s")

    # 4. Template + GE --------------------------------------------------------
    t0 = time.time()
    prof = simulate_aes_subbytes(n_traces=cfg["tpl_n"], n_samples=300, noise_std=2.0, seed=102)
    lab = template.labels_hw(prof.plaintext[:, 0], int(prof.key[0]))
    tpl = template.profile(prof.traces, lab, n_classes=9, n_poi=20)
    full = simulate_aes_subbytes(n_traces=5000, n_samples=300, noise_std=2.0, seed=102)
    sc = template.attack(tpl, full.traces[:3000], full.plaintext[:3000, 0], label_model="hw")
    rank = metrics.rank_of_key(sc, int(full.key[0]))
    stage("Template attack + GE", rank == 0, f"rank={rank}  {time.time()-t0:.1f}s")

    # 5. MLP profiled DL-SCA (sklearn) + GE curve -----------------------------
    t0 = time.time()
    pr = simulate_aes_subbytes(n_traces=cfg["mlp_n"], n_samples=200, noise_std=1.5, seed=103)
    lab = deep_sca.make_labels(pr.plaintext[:, 0], int(pr.key[0]), model="hw")
    clf, scaler = deep_sca.train_mlp(pr.traces, lab, n_classes=9, hidden=(128, 128), max_iter=cfg["mlp_iter"])
    at = simulate_aes_subbytes(n_traces=3000, n_samples=200, noise_std=1.5, seed=103)
    counts = [50, 100, 300, 1000, 3000]
    ge = deep_sca.dl_ge_curve(clf, scaler, at.traces, at.plaintext[:, 0], int(at.key[0]), counts, model="hw")
    stage("MLP profiled DL-SCA + GE curve", ge[-1] == 0, f"GE {ge.tolist()} at {counts}  {time.time()-t0:.1f}s")

    # 6. DDLA full 256-key search ---------------------------------------------
    t0 = time.time()
    dd = simulate_aes_subbytes(n_traces=cfg["ddla_n"], n_samples=120, noise_std=0.6, seed=104)
    best, _ = ddla.ddla_byte(dd.traces, dd.plaintext[:, 0], bit_index=0,
                             key_candidates=range(256), hidden=(20,), max_iter=30)
    stage("DDLA non-profiled, full 256-key search", best == int(dd.key[0]),
          f"best={best:#04x} true={int(dd.key[0]):#04x}  {time.time()-t0:.1f}s")

    # 7. Second-order CPA vs masking ------------------------------------------
    t0 = time.time()
    mk = simulate_aes_subbytes(n_traces=cfg["ho_n"], n_samples=200, noise_std=0.8, masking=True, seed=105)
    a = int(mk.leak_samples[0]); b = min(a + 3, mk.traces.shape[1] - 1)
    k_ho, _ = higher_order.second_order_cpa_byte(mk.traces, mk.plaintext[:, 0], a, b)
    stage("Second-order CPA breaks masking", k_ho == int(mk.key[0]),
          f"key={k_ho:#04x} true={int(mk.key[0]):#04x}  {time.time()-t0:.1f}s")

    # 8. Ensemble / transfer / SASCA ------------------------------------------
    t0 = time.time()
    e = simulate_aes_subbytes(n_traces=6000, n_samples=200, noise_std=3.5, seed=106)
    _, s1, _ = cpa.cpa_byte(e.traces[:3000], e.plaintext[:3000, 0])
    _, s2, _ = cpa.cpa_byte(e.traces[3000:], e.plaintext[3000:, 0])
    ok_e = ensemble.ensemble_best_key([s1, s2]) == int(e.key[0])
    z = transfer.standardize(e.traces)
    ok_t = z.shape == e.traces.shape and abs(float(z.mean())) < 1e-6
    key_fob, p0 = 0x2B, 0x15
    v = int(aes.SBOX[p0 ^ key_fob]); pv = np.zeros(256); pv[v] = 1.0
    ok_s = int(np.argmax(sasca.key_distribution_from_value(pv, p0))) == key_fob
    stage("Ensemble / transfer / SASCA", ok_e and ok_t and ok_s,
          f"ensemble={ok_e} transfer={ok_t} sasca={ok_s}  {time.time()-t0:.1f}s")

    # 9. CNN profiled DL-SCA, trained to convergence (GPU if available) -------
    run_cnn_stage(cfg)

    print("=" * 70, flush=True)
    npass = sum(1 for _, ok in RESULTS if ok)
    print(f"SUMMARY: {npass}/{len(RESULTS)} stages passed", flush=True)
    for name, ok in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}", flush=True)
    allpass = npass == len(RESULTS)
    print("OVERALL:", "ALL PASS" if allpass else "SOME FAILED", flush=True)
    return 0 if allpass else 1


def run_cnn_stage(cfg: dict) -> None:
    try:
        import torch
        from torch import nn
    except ImportError:
        print("[SKIP] CNN profiled DL-SCA  (PyTorch not installed; use the 'dl' extra)", flush=True)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print("-" * 70, flush=True)
    print(f"CNN DL-SCA: training to convergence on {dev.type.upper()} ({name})", flush=True)
    t0 = time.time()
    torch.manual_seed(0)

    n_prof, n_att, s = cfg["cnn_prof"], cfg["cnn_att"], 400
    allset = simulate_aes_subbytes(n_traces=n_prof + n_att, n_samples=s, noise_std=1.0, seed=200)
    key_byte = int(allset.key[0])

    x = torch.tensor(allset.traces, dtype=torch.float32).unsqueeze(1)
    mu, sd = x[:n_prof].mean(), x[:n_prof].std()      # standardise on profiling stats only
    x = (x - mu) / (sd + 1e-9)
    y = torch.tensor(deep_sca.make_labels(allset.plaintext[:, 0], key_byte, model="hw"), dtype=torch.long)

    xp, yp = x[:n_prof].to(dev), y[:n_prof].to(dev)
    xa = x[n_prof:].to(dev)
    pa = allset.plaintext[n_prof:, 0]

    net = deep_sca.build_cnn(n_samples=s, n_classes=9).to(dev)
    with torch.no_grad():
        _ = net(xp[:16])                              # realise LazyLinear
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()

    net.train()
    for ep in range(cfg["cnn_epochs"]):
        perm = torch.randperm(n_prof, device=dev)
        tot = 0.0
        for i in range(0, n_prof, 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = lossf(net(xp[idx]), yp[idx])
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep % 10 == 0 or ep == cfg["cnn_epochs"] - 1:
            print(f"  epoch {ep:2d}  loss {tot / n_prof:.4f}", flush=True)

    net.eval()
    with torch.no_grad():
        logp = torch.log_softmax(net(xa), dim=1).cpu().numpy()
    per = np.zeros((n_att, 256))
    for k in range(256):
        hw = aes.HW[aes.SBOX[pa ^ np.uint8(k)]].astype(int)
        per[:, k] = logp[np.arange(n_att), hw]
    ge_counts = [c for c in [10, 50, 100, 500, 1000, 2000, 5000] if c <= n_att]
    ge_curve = [metrics.rank_of_key(per[:m].sum(0), key_byte) for m in ge_counts]
    detail = f"GE {ge_curve} at {ge_counts}"
    if dev.type == "cuda":
        detail += f"; peakGPU={torch.cuda.max_memory_allocated()/1e6:.0f}MB"
    detail += f"  {time.time()-t0:.1f}s"
    stage(f"CNN profiled DL-SCA on {dev.type.upper()} (GE->0)", ge_curve[-1] == 0, detail)
    print(f"  recovered key byte: {int(np.argmax(per.sum(0))):#04x}  true: {key_byte:#04x}", flush=True)


FULL = dict(tvla_n=20000, tvla_noise=2.0, cpa_n=10000, tpl_n=40000, mlp_n=30000, mlp_iter=150,
            ddla_n=3000, ho_n=20000, cnn_prof=50000, cnn_att=5000, cnn_epochs=60)
QUICK = dict(tvla_n=8000, tvla_noise=0.8, cpa_n=3000, tpl_n=6000, mlp_n=4000, mlp_iter=40,
             ddla_n=3000, ho_n=4000, cnn_prof=5000, cnn_att=1000, cnn_epochs=10)


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-scale GPU benchmark for sca-em-toolkit.")
    ap.add_argument("--quick", action="store_true", help="smaller sizes for CI/smoke runs")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    print("=" * 70, flush=True)
    print(f"sca-em-toolkit benchmark  ({'quick' if args.quick else 'full'} run)", flush=True)
    print("=" * 70, flush=True)
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
