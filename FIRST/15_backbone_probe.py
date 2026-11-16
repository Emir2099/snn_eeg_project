"""
15_backbone_probe.py -- ANN-only probe: can a different recipe close the cross-session gap to Q-EEGNet (71.2%)?

For each subject it trains the ReLU EEGNet on ALL of A0XT (no hold-out, no checkpoint selection, last-epoch weights)
and tests once on A0XE. No SNN and no conversion. It compares four recipes:

  V0_current        your pipeline: kernel 125, pools 4 and 8, global per-channel z-score (train statistics)
  V1_trial_norm     as V0 but each trial and channel is z-scored over time (removes session amplitude drift)
  V2_qeegnet_trial  Q-EEGNet shape: kernel 64, pools 8 and 8, per-trial z-score
  V3_qeegnet_global as V2 but with the global z-score

Put this file next to 05_eeg_snn_pipeline.py and 09_cross_session_eval.py.
    python 15_backbone_probe.py --subjects 1 --epochs 150 --seeds 1        # smoke test, one subject
    python 15_backbone_probe.py --subjects 1-9 --epochs 150 --seeds 3      # the real run
    python 15_backbone_probe.py --selftest                                 # no data needed, checks the code path
"""
import os, json, time, argparse, importlib.util
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import scipy.io as sio

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(THIS_DIR, "backbone_probe_results.json")

VARIANTS = {
    "V0_current":        dict(kernel=125, pool=(4, 8), norm="global"),
    "V1_trial_norm":     dict(kernel=125, pool=(4, 8), norm="trial"),
    "V2_qeegnet_trial":  dict(kernel=64,  pool=(8, 8), norm="trial"),
    "V3_qeegnet_global": dict(kernel=64,  pool=(8, 8), norm="global"),
}
N_CH, N_T, N_CLS, F1, D, F2 = 22, 1000, 4, 8, 2, 16


class ProbeEEGNet(nn.Module):
    """Same layers as EEGNet in 05_eeg_snn_pipeline.py, with the temporal kernel and the two pool sizes as arguments."""
    def __init__(self, kernel=125, pool=(4, 8), dropout=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel), padding=(0, kernel // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (N_CH, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D),
            nn.ReLU(), nn.AvgPool2d((1, pool[0])), nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False), nn.BatchNorm2d(F2),
            nn.ReLU(), nn.AvgPool2d((1, pool[1])), nn.Dropout(dropout))
        with torch.no_grad():
            flat = self.block2(self.block1(torch.zeros(1, 1, N_CH, N_T))).numel()
        self.classifier = nn.Linear(flat, N_CLS)

    def forward(self, x):
        x = self.block2(self.block1(x.unsqueeze(1)))
        return self.classifier(x.flatten(1))


def encoder_macs(kernel):
    w = N_T + 2 * (kernel // 2) - kernel + 1          # temporal conv output width
    return F1 * kernel * N_CH * w + F1 * D * N_CH * w   # temporal conv + depthwise spatial conv


def normalise(X_tr, X_te, mode):
    if mode == "global":
        m = X_tr.mean(axis=(0, 2), keepdims=True)
        s = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
        return np.clip((X_tr - m) / s, -6, 6), np.clip((X_te - m) / s, -6, 6)
    def per_trial(X):
        m = X.mean(axis=2, keepdims=True)
        s = X.std(axis=2, keepdims=True) + 1e-8
        return np.clip((X - m) / s, -6, 6)
    return per_trial(X_tr), per_trial(X_te)


def train_and_test(X_tr, y_tr, X_te, y_te, v, epochs, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    Xa, Xb = normalise(X_tr, X_te, v["norm"])
    Xa = torch.tensor(Xa, dtype=torch.float32, device=device); ya = torch.tensor(y_tr, dtype=torch.long, device=device)
    Xb = torch.tensor(Xb, dtype=torch.float32, device=device); yb = torch.tensor(y_te, dtype=torch.long, device=device)
    model = ProbeEEGNet(v["kernel"], v["pool"]).to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    warm = min(20, max(1, epochs // 5))
    lam = lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, epochs - warm)))
    sched = optim.lr_scheduler.LambdaLR(opt, lam)
    lossf = nn.CrossEntropyLoss()
    n = len(ya)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            if len(idx) < 2:
                continue                                   # BatchNorm needs more than one sample
            opt.zero_grad(); lossf(model(Xa[idx]), ya[idx]).backward(); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(Xb[i:i + 64]).argmax(1) for i in range(0, len(yb), 64)])
    return 100.0 * (pred == yb).float().mean().item()


def parse_subjects(s):
    if "-" in s:
        a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def load_real(sid, xs):
    base = xs.base
    X_T, y_T = base.load_subject_data(xs.DATA_DIR, sid)
    X_E, selection, n_raw = xs.load_E_session(sid)
    mat = sio.loadmat(os.path.join(xs.MAT_DIR, f"A{sid:02d}E.mat"))
    y_all = mat["classlabel"].flatten().astype(np.int64) - 1
    assert len(y_all) == n_raw, "label count does not match E-session trial count"
    return X_T, y_T, X_E, y_all[selection]


def load_selftest(sid):
    rng = np.random.RandomState(sid)
    mk = lambda n: (rng.randn(n, N_CH, N_T).astype(np.float32), rng.randint(0, N_CLS, n).astype(np.int64))
    return (*mk(96), *mk(64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    n_params = sum(p.numel() for p in ProbeEEGNet(125, (4, 8)).parameters())
    assert n_params == 3932, f"V0 has {n_params} parameters, expected 3932 (your EEGNet)"
    print(f"V0 parameter count {n_params} (matches your EEGNet).  Encoder MACs: " +
          ", ".join(f"k={k}: {encoder_macs(k) / 1e6:.3f}M" for k in (125, 64)))

    xs = None
    if not a.selftest:
        spec = importlib.util.spec_from_file_location("xsession", os.path.join(THIS_DIR, "09_cross_session_eval.py"))
        xs = importlib.util.module_from_spec(spec); spec.loader.exec_module(xs)
        ids = parse_subjects(a.subjects)
        epochs, seeds = a.epochs, a.seeds
    else:
        ids, epochs, seeds = [1], 2, 1

    res = {v: {} for v in VARIANTS}
    for sid in ids:
        X_T, y_T, X_E, y_E = load_selftest(sid) if a.selftest else load_real(sid, xs)
        print(f"\nS{sid}: train {len(y_T)} trials (A0XT), test {len(y_E)} trials (A0XE)", flush=True)
        for name, v in VARIANTS.items():
            t0 = time.time()
            accs = [train_and_test(X_T, y_T, X_E, y_E, v, epochs, 1000 + s, device) for s in range(seeds)]
            res[name][sid] = float(np.mean(accs))
            print(f"  {name:<18} {np.mean(accs):6.2f}%  (seeds {np.round(accs, 1).tolist()}, {time.time() - t0:.0f}s)", flush=True)

    print("\nCross-session accuracy on A0XE (%), mean over seeds")
    print(f"{'variant':<18}" + "".join(f"{'S' + str(s):>7}" for s in ids) + f"{'mean':>8}")
    for name in VARIANTS:
        row = [res[name][s] for s in ids]
        print(f"{name:<18}" + "".join(f"{x:7.1f}" for x in row) + f"{np.mean(row):8.2f}")
    if not a.selftest:
        json.dump({"epochs": epochs, "seeds": seeds, "results": res}, open(OUT, "w"), indent=1)
        print("Saved", OUT)


if __name__ == "__main__":
    main()
