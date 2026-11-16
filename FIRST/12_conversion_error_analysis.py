"""
12_conversion_error_analysis.py  --  Reviewer 2: why do Feet/Tongue degrade after conversion?

Uses ONLY existing checkpoints (no training).  Target: SpikingJelly 0.0.0.0.14, where Converter replaces
every ReLU by  'snn tailor.{i}.0' VoltageScaler(1/lambda) -> '.1' IFNode(v_threshold=1, v_reset=None = SOFT reset)
-> '.2' VoltageScaler(lambda).

Part A  per-layer / per-class ANN->SNN conversion error for T = 8,16,32,64 (one 64-step run; IF dynamics are causal,
        so the state after step 8/16/32/64 equals a T=8/16/32/64 run):
        rel_err (total rate error), cosine (feature-distribution agreement), clip_mass/clip_frac (clipping error),
        missed (active ANN units that never fire; 1/T quantisation), spurious (ANN-silent units that fire; unevenness),
        resid / resid_ge_half (residual membrane potential), sub_res, mean_act, plus ANN logit margin vs flip rate.
Part B  Direct-SNN (STBP, T=8) LIF activity per class: mean rate, silent fraction, saturated fraction.
Part C  Signal-level separability of the 4 classes (mu/beta log band power at C3/Cz/C4, one-vs-rest AUC), no model.

Run from the folder containing 05_eeg_snn_pipeline.py.  TEST FIRST:   python 12_conversion_error_analysis.py --subjects 1
Then:  python 12_conversion_error_analysis.py --subjects 1-9        (add --parts A,B,C to choose parts)
"""
import os, re, sys, json, time, argparse, importlib.util
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy.signal import welch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("base_pipeline", os.path.join(THIS_DIR, "05_eeg_snn_pipeline.py"))
base = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(base)
from spikingjelly.activation_based import functional, ann2snn, neuron

PROJECT_ROOT = os.path.dirname(THIS_DIR)                       # same convention as 09/10/11: data/ and checkpoints/ sit next to FIRST/
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "eeg")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")


def require_files(ids):
    """Fail loudly: base.load_subject_data silently falls back to SYNTHETIC data when a GDF file is missing."""
    need = [os.path.join(DATA_DIR, f"A{s:02d}T.gdf") for s in ids]
    need += [os.path.join(CKPT_DIR, f"subj{s}_EEGNet.pth") for s in ids] + [os.path.join(CKPT_DIR, f"subj{s}_SNN_EEGNet.pth") for s in ids]
    miss = [p for p in need if not os.path.exists(p)]
    if miss:
        raise FileNotFoundError("Missing files (check PROJECT_ROOT = %s):\n  " % PROJECT_ROOT + "\n  ".join(miss))
CLASSES = ["LH", "RH", "Feet", "Tongue"]
CK = [8, 16, 32, 64]
BS = 32
CH = {"C3": 7, "Cz": 9, "C4": 11}      # standard BCI IV-2a 22-channel order: Fz,FC3,FC1,FCz,FC2,FC4,C5,C3,C1,Cz,C2,C4,C6,CP3,CP1,CPz,CP2,CP4,P1,Pz,P2,POz
OUT = os.path.join(THIS_DIR, "conversion_error_results.json")


# ----------------------------------------------------------------- pure-numpy metric helpers (unit-tested)
def layer_metrics(a_n, r, v, T):
    """a_n: ANN activation / lambda [N,...]; r: SNN firing rate = spikes/T [N,...];
    v: membrane potential after step T [N,...]. Returns dict of per-trial [N] arrays."""
    N = a_n.shape[0]
    a = a_n.reshape(N, -1).astype(np.float64)
    rr = r.reshape(N, -1).astype(np.float64)
    vv = v.reshape(N, -1).astype(np.float64)
    tgt = np.minimum(a, 1.0)                      # an IF neuron cannot fire above rate 1
    eps = 1e-12
    active = tgt > 0
    unclipped = (a > 0) & (a <= 1.0)              # residual potential is only meaningful for units NOT clipped by lambda
    n_unc = np.maximum(unclipped.sum(1), 1)
    n_act = np.maximum(active.sum(1), 1)
    n_off = np.maximum((~active).sum(1), 1)
    cos = (tgt * rr).sum(1) / (np.linalg.norm(tgt, axis=1) * np.linalg.norm(rr, axis=1) + eps)
    return dict(
        rel_err=np.linalg.norm(rr - tgt, axis=1) / (np.linalg.norm(tgt, axis=1) + eps),
        cosine=cos,
        clip_mass=np.maximum(a - 1, 0).sum(1) / (a.sum(1) + eps),
        clip_frac=(a > 1).mean(1),
        missed=((rr == 0) & active).sum(1) / n_act,
        spurious=((rr > 0) & (~active)).sum(1) / n_off,
        resid=(np.maximum(vv, 0) * unclipped).sum(1) / n_unc,
        resid_ge_half=((vv >= 0.5) & unclipped).sum(1) / n_unc,
        sub_res=((a > 0) & (a < 1.0 / T)).mean(1),
        mean_act=a.mean(1),
    )


def margin_of(z):
    s = np.sort(z, axis=1)
    return s[:, -1] - s[:, -2]


def cat(lst):
    return np.concatenate(lst, axis=0) if len(lst) else np.array([])


def class_mean(vals, y, c):
    m = (y == c)
    return float(np.mean(vals[m])) if m.any() else float("nan")


# ----------------------------------------------------------------- data / model helpers
def prep(sid):
    X, y = base.load_subject_data(DATA_DIR, sid)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=base.CONFIG["test_split"], random_state=42, stratify=y)
    mean = X_tr.mean(axis=(0, 2), keepdims=True); std = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
    f = lambda Z: np.clip((Z - mean) / std, -6, 6).astype(np.float32)
    return f(X_tr), y_tr, f(X_te), y_te


def load_eegnet(sid):
    c = base.CONFIG
    m = base.EEGNet(n_channels=c["n_channels"], n_timepoints=c["n_timepoints"], n_classes=c["n_classes"], F1=c["F1"],
                    D=c["D"], F2=c["F2"], dropout=c["dropout_rate"], sfreq=c["sfreq"])
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"subj{sid}_EEGNet.pth"), map_location="cpu"))
    return m.eval()


def load_snn_direct(sid, T=8):
    c = base.CONFIG
    m = base.SNN_EEGNet(n_channels=c["n_channels"], n_timepoints=c["n_timepoints"], n_classes=c["n_classes"], F1=c["F1"],
                        D=c["D"], F2=c["F2"], dropout=c["dropout_rate"], sfreq=c["sfreq"], T=T)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"subj{sid}_SNN_EEGNet.pth"), map_location="cpu"))
    return m.eval()


def batches(X):
    for i in range(0, len(X), BS):
        yield torch.from_numpy(X[i:i + BS])


# ----------------------------------------------------------------- Part A
def part_A(sid, P):
    X_tr, y_tr, X_te, y_te = prep(sid)
    ann = load_eegnet(sid)
    relus = [m for m in ann.modules() if isinstance(m, nn.ReLU)]
    L = len(relus)
    # (1) training-set max of each ReLU output (reference only; the converter uses an EMA of per-batch maxima, see below)
    lam = [0.0] * L
    hs = [m.register_forward_hook(lambda mod, i, o, k=k: lam.__setitem__(k, max(lam[k], float(o.max())))) for k, m in enumerate(relus)]
    with torch.no_grad():
        for xb in batches(X_tr): ann(xb)
    for h in hs: h.remove()
    # (2) ANN activations + logits on the TEST split
    store = {k: [] for k in range(L)}
    hs = [m.register_forward_hook(lambda mod, i, o, k=k: store[k].append(o.detach().numpy().copy())) for k, m in enumerate(relus)]
    with torch.no_grad():
        za = np.concatenate([ann(xb).numpy() for xb in batches(X_te)])
    for h in hs: h.remove()
    acts = {k: np.concatenate(store[k]) for k in range(L)}
    # (3) convert a FRESH copy (the converter symbolic-traces the module it is given)
    calib = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()), batch_size=BS, shuffle=False)
    snn = ann2snn.Converter(mode='max', dataloader=calib)(load_eegnet(sid)).eval()
    ifs = sorted([(int(re.findall(r'\d+', n)[-2]), n, m) for n, m in snn.named_modules() if isinstance(m, neuron.IFNode)])
    assert len(ifs) == L, f"{len(ifs)} IF layers vs {L} ReLUs - print(snn) and adapt"
    try:
        conv_scale = [float(snn.get_submodule(f"snn tailor.{i}.2").scale) for i, _, _ in ifs]
    except Exception:
        conv_scale = None
    # SpikingJelly 0.0.0.0.14 Converter(mode='max') does NOT use the global max: VoltageHook keeps an exponential moving average
    # (momentum 0.1) of per-batch maxima, so lambda is order-dependent and below the training max. Use the converter's own scale.
    lam_used = conv_scale if conv_scale is not None else lam
    run = {}
    def mk(i):
        def hook(mod, inp, out): run[i] = out.detach().clone() if run.get(i) is None else run[i] + out.detach()
        return hook
    hs = [m.register_forward_hook(mk(i)) for i, (_, _, m) in enumerate(ifs)]
    snap = {T: {"cnt": {i: [] for i in range(L)}, "v": {i: [] for i in range(L)}, "z": []} for T in CK}
    with torch.no_grad():
        for xb in batches(X_te):
            functional.reset_net(snn); run.clear(); zsum = 0
            for t in range(1, max(CK) + 1):
                zsum = zsum + snn(xb)
                if t in CK:
                    for i, (_, _, m) in enumerate(ifs):
                        snap[t]["cnt"][i].append(run[i].numpy().copy()); snap[t]["v"][i].append(m.v.detach().numpy().copy())
                    snap[t]["z"].append(zsum.numpy().copy())
    for h in hs: h.remove()
    # (4) metrics
    P["y"].append(y_te); P["margin"].append(margin_of(za)); P["ann_ok"].append(za.argmax(1) == y_te)
    log = {"subject": sid, "lambda_train_max": lam, "lambda_used": lam_used, "converter_scale": conv_scale, "ann_acc": float((za.argmax(1) == y_te).mean() * 100), "snn_acc": {}}
    for T in CK:
        zs = np.concatenate(snap[T]["z"]); P["snn_ok"].setdefault(T, []).append(zs.argmax(1) == y_te)
        log["snn_acc"][T] = float((zs.argmax(1) == y_te).mean() * 100)
        P["logit_err"].setdefault(T, []).append(np.linalg.norm(zs / T - za, axis=1) / (np.linalg.norm(za, axis=1) + 1e-9))
        for i in range(L):
            met = layer_metrics(acts[i] / lam_used[i], np.concatenate(snap[T]["cnt"][i]) / T, np.concatenate(snap[T]["v"][i]), T)
            for k, v in met.items(): P["A"].setdefault((i, T, k), []).append(v)
    return log


# ----------------------------------------------------------------- Part B
def part_B(sid, P):
    _, _, X_te, y_te = prep(sid)
    m = load_snn_direct(sid, 8); T = m.T
    cnt = {}
    def mk(n):
        def hook(mod, inp, out): cnt[n] = out.detach().clone() if cnt.get(n) is None else cnt[n] + out.detach()
        return hook
    hs = [getattr(m, n).register_forward_hook(mk(n)) for n in ("lif1", "lif2")]
    z, rec = [], {n: {"rate": [], "silent": [], "sat": []} for n in ("lif1", "lif2")}
    with torch.no_grad():
        for xb in batches(X_te):
            functional.reset_net(m); cnt.clear()
            z.append(m(xb).numpy().copy())
            for n in rec:
                c = cnt[n].numpy().reshape(len(xb), -1)
                rec[n]["rate"].append((c / T).mean(1)); rec[n]["silent"].append((c == 0).mean(1)); rec[n]["sat"].append((c == T).mean(1))
    for h in hs: h.remove()
    z = np.concatenate(z)
    P["y"].append(y_te); P["pred"].append(z.argmax(1)); P["margin"].append(margin_of(z))
    for n in rec:
        for k in rec[n]: P["B"].setdefault((n, k), []).append(np.concatenate(rec[n][k]))
    return {"subject": sid, "direct_acc": float((z.argmax(1) == y_te).mean() * 100)}


# ----------------------------------------------------------------- Part C
def part_C(sid, P):
    X, y = base.load_subject_data(DATA_DIR, sid)                      # bandpassed 4-40 Hz, un-normalised
    f, W = welch(X[:, list(CH.values()), :], fs=250, nperseg=250, axis=-1)
    feats, names = [], []
    for bn, (lo, hi) in {"mu": (8, 13), "beta": (13, 30)}.items():
        idx = (f >= lo) & (f < hi)
        feats.append(np.log(W[:, :, idx].mean(-1) + 1e-12)); names += [f"{bn}_{c}" for c in CH]
    F = np.concatenate(feats, 1)
    for c in range(4):
        aucs = [roc_auc_score(y == c, F[:, j]) for j in range(F.shape[1])]
        P["C"].setdefault(c, []).append({"best_auc": float(max(max(a, 1 - a) for a in aucs)),
                                         "auc": dict(zip(names, map(float, aucs)))})


# ----------------------------------------------------------------- summaries
def summarize_A(P):
    y = cat(P["y"]); out = {"class_n": [int((y == c).sum()) for c in range(4)], "layers": {}}
    L = 1 + max(k[0] for k in P["A"])
    for i in range(L):
        for T in CK:
            row = {k: [class_mean(cat(P["A"][(i, T, k)]), y, c) for c in range(4)] for k in
                   ("rel_err", "cosine", "clip_mass", "clip_frac", "missed", "spurious", "resid", "resid_ge_half", "sub_res", "mean_act")}
            out["layers"][f"layer{i+1}_T{T}"] = row
    ok = cat(P["ann_ok"]); mg = cat(P["margin"])
    out["ann_recall"] = [class_mean(ok.astype(float), y, c) for c in range(4)]
    out["ann_margin_median"] = [float(np.median(mg[y == c])) for c in range(4)]
    out["by_T"] = {}
    for T in CK:
        so = cat(P["snn_ok"][T]); flip = ok & ~so; resc = ~ok & so
        d = {"snn_recall": [class_mean(so.astype(float), y, c) for c in range(4)],
             "flip_rate_given_ann_correct": [float(flip[(y == c) & ok].mean()) if ((y == c) & ok).any() else float("nan") for c in range(4)],
             "rescue_rate_given_ann_wrong": [float(resc[(y == c) & ~ok].mean()) if ((y == c) & ~ok).any() else float("nan") for c in range(4)],
             "logit_rel_err": [class_mean(cat(P["logit_err"][T]), y, c) for c in range(4)],
             "margin_median_flipped": float(np.median(mg[flip])) if flip.any() else float("nan"),
             "margin_median_kept": float(np.median(mg[ok & so])) if (ok & so).any() else float("nan")}
        out["by_T"][T] = d
    return out


def summarize_B(P):
    y, pr, mg = cat(P["y"]), cat(P["pred"]), cat(P["margin"])
    out = {"recall": [float((pr[y == c] == c).mean()) for c in range(4)], "margin_median": [float(np.median(mg[y == c])) for c in range(4)],
           "feet_pred_dist": [float((pr[y == 2] == k).mean()) for k in range(4)]}
    for (n, k), v in P["B"].items():
        v = cat(v); out[f"{n}_{k}"] = [class_mean(v, y, c) for c in range(4)]
    return out


def summarize_C(P):
    return {CLASSES[c]: {"mean_best_auc": float(np.mean([r["best_auc"] for r in P["C"][c]])),
                         "mean_auc_by_feature": {k: float(np.mean([r["auc"][k] for r in P["C"][c]])) for k in P["C"][c][0]["auc"]}} for c in range(4)}


def show(title, rows):
    print(f"\n{title}\n  {'':22s}" + "".join(f"{c:>10s}" for c in CLASSES))
    for name, v in rows: print(f"  {name:22s}" + "".join(f"{x:10.3f}" for x in v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-9"); ap.add_argument("--parts", default="A,B,C")
    a = ap.parse_args()
    ids = list(range(int(a.subjects.split("-")[0]), int(a.subjects.split("-")[1]) + 1)) if "-" in a.subjects else [int(s) for s in a.subjects.split(",")]
    require_files(ids)
    parts = a.parts.upper().split(",")
    PA = {"y": [], "margin": [], "ann_ok": [], "snn_ok": {}, "logit_err": {}, "A": {}}
    PB = {"y": [], "pred": [], "margin": [], "B": {}}; PC = {"C": {}}
    logs = []
    for sid in ids:
        t0 = time.time(); print(f"\n--- subject {sid} ---", flush=True)
        if "A" in parts: l = part_A(sid, PA); logs.append(l); print("  A:", {k: (round(v, 2) if not isinstance(v, (dict, list)) else v) for k, v in l.items() if k in ("ann_acc", "snn_acc")}, flush=True)
        if "B" in parts: l = part_B(sid, PB); logs.append(l); print("  B:", l, flush=True)
        if "C" in parts: part_C(sid, PC)
        print(f"  done in {time.time()-t0:.0f}s", flush=True)
    res = {"subjects": ids, "logs": logs}
    if "A" in parts:
        res["A"] = summarize_A(PA); A = res["A"]
        print(f"\nPooled test trials per class: {A['class_n']}")
        show("ANN recall / ANN logit margin (median)", [("ann_recall", A["ann_recall"]), ("margin_median", A["ann_margin_median"])])
        for T in CK: show(f"T={T}: SNN recall, flip rate | ANN correct, logit rel. error", [("snn_recall", A["by_T"][T]["snn_recall"]), ("flip_rate", A["by_T"][T]["flip_rate_given_ann_correct"]), ("logit_rel_err", A["by_T"][T]["logit_rel_err"])])
        for key in ("layer1_T64", "layer2_T64", "layer2_T8"):
            if key in A["layers"]: show(f"{key}: per-class conversion error", list(A["layers"][key].items()))
        for L_ in ("layer1", "layer2"):
            if f"{L_}_T8" in A["layers"]: show(f"{L_}: rel_err vs T", [(f"T={T}", A["layers"][f"{L_}_T{T}"]["rel_err"]) for T in CK])
    if "B" in parts:
        res["B"] = summarize_B(PB); B = res["B"]
        show("Direct-SNN (T=8) per-class", [(k, v) for k, v in B.items() if isinstance(v, list) and len(v) == 4])
    if "C" in parts:
        res["C"] = summarize_C(PC)
        print("\nSignal-level separability (mean best one-vs-rest AUC over mu/beta @ C3,Cz,C4):", {c: round(v["mean_best_auc"], 3) for c, v in res["C"].items()})
    json.dump(res, open(OUT, "w"), indent=1, default=float); print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()