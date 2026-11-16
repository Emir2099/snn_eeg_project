"""
13_synops_audit.py -- recompute the SynOps / energy accounting properly (existing checkpoints, no training).

Why: 06_measure_synops.py counts only the TOTAL NUMBER OF SPIKES (no fan-out), on the FIRST test batch only, and the
comparison with 22.48M MACs ignores that the two layers before the first spiking layer (conv1 + depthwise spatial conv =
22.35M MACs = 99.4% of the ANN) still run on the real-valued EEG input.  This script reports, per timestep T:
  spikes_only      : what the current code reports (sum of spikes over all IF layers and all T steps)
  synops_fanout    : sum_l spikes_l * fanout_l   (paper's Eq. 16; IF1 -> 16x16 = 256, IF2 -> 4, pooling folded in)
  total_ops        : encoder MACs (analog input, executed once) + synops_fanout
  ratios           : vs the dense ANN MACs, and vs the dense MACs of the layers AFTER IF1 only (130k MACs)
  energy ratio     : ANN (MACs * 4.6 pJ) vs encoder MACs * 4.6 pJ + SynOps * 23.6 pJ
plus accuracy at every T up to 128 (answers "why T=64": is there a plateau beyond 64?) and Direct-SNN (T=8) spike counts.

Run next to 05_eeg_snn_pipeline.py.   TEST FIRST:  python 13_synops_audit.py --subjects 1      then  --subjects 1-9
"""
import os, re, json, time, argparse, importlib.util
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("base_pipeline", os.path.join(THIS_DIR, "05_eeg_snn_pipeline.py"))
base = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(base)
from spikingjelly.activation_based import functional, ann2snn, neuron

PROJECT_ROOT = os.path.dirname(THIS_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "eeg")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
CK, BS = [8, 16, 32, 64, 128], 32
ENC_MACS = 8 * 125 * 22 * 1000 + 16 * 22 * 1000        # conv1 + depthwise spatial conv: act on the analog input, before IF1
ANN_MACS = 22481984
DOWN_MACS = ANN_MACS - ENC_MACS                          # dense MACs of the layers after IF1
FANOUT = [256, 4]                                        # IF1 -> DW(1x16) x PW(16 ch) = 256 ; IF2 -> Linear(496->4) = 4  (pooling folded)
E_MAC_PJ, E_SYN_PJ = 4.6, 23.6   # Davies et al. 2018, Table 2 (minimum, pre-silicon)
OUT = os.path.join(THIS_DIR, "synops_audit_results.json")


def account(spk, fanout=FANOUT):
    """spk: mean spikes per sample for each spiking layer (summed over the T steps)."""
    spk = np.asarray(spk, dtype=float); fo = np.asarray(fanout, dtype=float)
    syn = float((spk * fo).sum())
    total = ENC_MACS + syn
    e_ann = ANN_MACS * E_MAC_PJ
    e_snn = ENC_MACS * E_MAC_PJ + syn * E_SYN_PJ
    return dict(spikes_only=float(spk.sum()), synops_fanout=syn, total_ops=total,
                ratio_total=ANN_MACS / total, ratio_downstream=DOWN_MACS / max(syn, 1e-9), energy_ratio=e_ann / e_snn)


def prep(sid):
    X, y = base.load_subject_data(DATA_DIR, sid)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=base.CONFIG["test_split"], random_state=42, stratify=y)
    m = X_tr.mean(axis=(0, 2), keepdims=True); s = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
    f = lambda Z: np.clip((Z - m) / s, -6, 6).astype(np.float32)
    return f(X_tr), y_tr, f(X_te), y_te


def load_eegnet(sid):
    c = base.CONFIG
    m = base.EEGNet(n_channels=c["n_channels"], n_timepoints=c["n_timepoints"], n_classes=c["n_classes"], F1=c["F1"], D=c["D"],
                    F2=c["F2"], dropout=c["dropout_rate"], sfreq=c["sfreq"])
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"subj{sid}_EEGNet.pth"), map_location="cpu"))
    return m.eval()


def load_direct(sid, T=8):
    c = base.CONFIG
    m = base.SNN_EEGNet(n_channels=c["n_channels"], n_timepoints=c["n_timepoints"], n_classes=c["n_classes"], F1=c["F1"], D=c["D"],
                        F2=c["F2"], dropout=c["dropout_rate"], sfreq=c["sfreq"], T=T)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"subj{sid}_SNN_EEGNet.pth"), map_location="cpu"))
    return m.eval()


def batches(X):
    for i in range(0, len(X), BS): yield torch.from_numpy(X[i:i + BS])


def ann2snn_counts(sid):
    X_tr, y_tr, X_te, y_te = prep(sid)
    calib = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()), batch_size=BS, shuffle=False)
    snn = ann2snn.Converter(mode='max', dataloader=calib)(load_eegnet(sid)).eval()
    ifs = sorted([(int(re.findall(r'\d+', n)[-2]), m) for n, m in snn.named_modules() if isinstance(m, neuron.IFNode)], key=lambda t: t[0])
    run = {}
    def mk(i):
        def hook(mod, inp, out): run[i] = out.detach().sum(dim=tuple(range(1, out.dim()))) if run.get(i) is None else run[i] + out.detach().sum(dim=tuple(range(1, out.dim())))
        return hook
    hs = [m.register_forward_hook(mk(i)) for i, (_, m) in enumerate(ifs)]
    spk = {T: [[] for _ in ifs] for T in CK}; ok = {T: [] for T in CK}
    with torch.no_grad():
        for xb, yb in zip(batches(X_te), np.array_split(y_te, range(BS, len(y_te), BS))):
            functional.reset_net(snn); run.clear(); zsum = 0
            for t in range(1, max(CK) + 1):
                zsum = zsum + snn(xb)
                if t in CK:
                    for i in range(len(ifs)): spk[t][i].append(run[i].numpy().copy())     # per-trial spikes so far (all units)
                    ok[t].append(zsum.argmax(1).numpy() == yb)
    for h in hs: h.remove()
    return ({T: [float(np.concatenate(spk[T][i]).mean()) for i in range(len(ifs))] for T in CK},
            {T: float(np.concatenate(ok[T]).mean() * 100) for T in CK})


def direct_counts(sid):
    _, _, X_te, y_te = prep(sid)
    m = load_direct(sid, 8); cnt = {}
    def mk(n):
        def hook(mod, inp, out): cnt[n] = out.detach().sum(dim=tuple(range(1, out.dim()))) if cnt.get(n) is None else cnt[n] + out.detach().sum(dim=tuple(range(1, out.dim())))
        return hook
    hs = [getattr(m, n).register_forward_hook(mk(n)) for n in ("lif1", "lif2")]
    per, ok = {"lif1": [], "lif2": []}, []
    with torch.no_grad():
        for xb, yb in zip(batches(X_te), np.array_split(y_te, range(BS, len(y_te), BS))):
            functional.reset_net(m); cnt.clear(); z = m(xb)
            for n in per: per[n].append(cnt[n].numpy().copy())
            ok.append(z.argmax(1).numpy() == yb)
    for h in hs: h.remove()
    return [float(np.concatenate(per[n]).mean()) for n in ("lif1", "lif2")], float(np.concatenate(ok).mean() * 100)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--subjects", default="1-9"); a = ap.parse_args()
    ids = list(range(int(a.subjects.split("-")[0]), int(a.subjects.split("-")[1]) + 1)) if "-" in a.subjects else [int(s) for s in a.subjects.split(",")]

    required_files = []
    for sid in ids:
        required_files.extend([
            os.path.join(DATA_DIR, f"A{sid:02d}T.gdf"),
            os.path.join(CKPT_DIR, f"subj{sid}_EEGNet.pth"),
            os.path.join(CKPT_DIR, f"subj{sid}_SNN_EEGNet.pth"),
        ])
    missing = [path for path in required_files if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Missing required SynOps audit files:\n" +
            "\n".join(f"  - {path}" for path in missing)
        )

    print(f"Data directory: {DATA_DIR}")
    print(f"Checkpoint directory: {CKPT_DIR}")
    S, ACC, D, DACC = {T: [] for T in CK}, {T: [] for T in CK}, [], []
    for sid in ids:
        t0 = time.time(); spk, acc = ann2snn_counts(sid); dsp, dacc = direct_counts(sid)
        for T in CK: S[T].append(spk[T]); ACC[T].append(acc[T])
        D.append(dsp); DACC.append(dacc)
        print(f"S{sid}: IF spikes T=64 {np.round(spk[64],0).tolist()} | acc by T { {T: round(acc[T],1) for T in CK} } | Direct LIF spikes {np.round(dsp,0).tolist()} acc {dacc:.1f} ({time.time()-t0:.0f}s)", flush=True)
    res = {"subjects": ids, "ann2snn": {}, "direct": {}}
    print(f"\nENC_MACS={ENC_MACS:,} ({100*ENC_MACS/ANN_MACS:.2f}% of ANN)  DOWNSTREAM dense MACs={DOWN_MACS:,}  fan-out={FANOUT}")
    print(f"{'T':>4} {'acc%':>6} {'IF1':>9} {'IF2':>9} {'spikes_only':>12} {'SynOps(fanout)':>15} {'total_ops':>12} {'ratio_total':>11} {'ratio_down':>10} {'energy_ratio':>12}")
    for T in CK:
        m = np.mean(np.array(S[T]), axis=0); r = account(m); r.update(acc=float(np.mean(ACC[T])), spikes_per_layer=m.tolist()); res["ann2snn"][T] = r
        print(f"{T:>4} {r['acc']:6.2f} {m[0]:9.0f} {m[1]:9.0f} {r['spikes_only']:12.0f} {r['synops_fanout']:15.0f} {r['total_ops']:12.0f} {r['ratio_total']:11.3f} {r['ratio_downstream']:10.3f} {r['energy_ratio']:12.3f}")
    md = np.mean(np.array(D), axis=0); rd = account(md); rd.update(acc=float(np.mean(DACC)), spikes_per_layer=md.tolist()); res["direct"] = rd
    print(f"Direct (T=8): acc {rd['acc']:.2f}  spikes_only={rd['spikes_only']:.0f}  SynOps(fanout)={rd['synops_fanout']:.0f}  total_ops={rd['total_ops']:.0f}  ratio_total={rd['ratio_total']:.3f}  ratio_down={rd['ratio_downstream']:.3f}")
    json.dump(res, open(OUT, "w"), indent=1); print("Saved", OUT)


if __name__ == "__main__":
    main()