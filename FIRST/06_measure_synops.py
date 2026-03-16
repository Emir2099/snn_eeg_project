# =============================================================================
# FILE: 06_measure_synops.py
# PURPOSE: Measure SynOps for already-trained EEGNet checkpoints
#          NO training — just loads .pth files, converts to SNN, counts spikes
# RUN: python3 06_measure_synops.py
# =============================================================================

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from spikingjelly.activation_based import neuron, functional, ann2snn
from sklearn.model_selection import train_test_split
import numpy as np
import os
import json
from thop import profile

# ── Must match exactly what was used during training ──
CONFIG = {
    "n_channels":   22,
    "n_timepoints": 1000,
    "n_classes":    4,
    "sfreq":        250,
    "batch_size":   32,
    "F1": 8, "D": 2, "F2": 16,
    "dropout_rate": 0.5,
    "test_split":   0.2,
    "T_list":       [8, 16, 32, 64],
    "device":       "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir":     "./data/eeg",
    "save_dir":     "./checkpoints",
    "l_freq": 4.0,
    "h_freq": 40.0,
}

try:
    import mne
    mne.set_log_level("WARNING")
    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False


# ── EEGNet class ──
class EEGNet(nn.Module):
    def __init__(self, n_channels=22, n_timepoints=1000, n_classes=4,
                 F1=8, D=2, F2=16, dropout=0.5, sfreq=250):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, sfreq // 2), padding=(0, sfreq // 4), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        self._flat_size = self._get_flat_size(n_channels, n_timepoints, F1, D, F2)
        self.classifier = nn.Linear(self._flat_size, n_classes)

    def _get_flat_size(self, n_channels, n_timepoints, F1, D, F2):
        dummy = torch.zeros(1, 1, n_channels, n_timepoints)
        x = self.block1(dummy)
        x = self.block2(x)
        return x.view(1, -1).shape[1]

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


def normalize_subject(X_train, X_test):
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std  = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train = np.clip((X_train - mean) / std, -6, 6)
    X_test  = np.clip((X_test  - mean) / std, -6, 6)
    return X_train, X_test


def load_subject_data(subject_id):
    """Same preprocessing as training — must be identical to get matching splits."""
    gdf_path = os.path.join(CONFIG["data_dir"], f"A{subject_id:02d}T.gdf")
    if not MNE_AVAILABLE or not os.path.exists(gdf_path):
        # Synthetic fallback — same seed as training
        np.random.seed(subject_id)
        n_trials = 288
        X = np.random.randn(n_trials, CONFIG["n_channels"], CONFIG["n_timepoints"]).astype(np.float32) * 5e-6
        y = np.repeat(np.arange(CONFIG["n_classes"]), n_trials // CONFIG["n_classes"])
        t = np.linspace(0, 4, CONFIG["n_timepoints"])
        for i, label in enumerate(y):
            X[i, 7:15, :] += 2e-6 * np.sin(2 * np.pi * {0:10,1:12,2:20,3:25}[label] * t)
        return X, y

    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose=False)
    old_names = raw.info["ch_names"]
    counter = {}
    new_ch_names = []
    for name in old_names:
        c = counter.get(name, 0)
        new_ch_names.append(f"{name}-{c}" if old_names.count(name) > 1 else name)
        counter[name] = c + 1
    raw.rename_channels(dict(zip(old_names, new_ch_names)))
    raw.filter(l_freq=CONFIG["l_freq"], h_freq=CONFIG["h_freq"], method="iir", verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, eog=False)
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    mi_event_ids = {k: v for k, v in event_id.items()
                    if any(str(c) in str(k) for c in [769, 770, 771, 772])}
    if not mi_event_ids:
        mi_event_ids = dict(sorted(event_id.items(),
                            key=lambda x: (events[:,2]==x[1]).sum(), reverse=True)[:4])
    epochs = mne.Epochs(raw, events, event_id=mi_event_ids,
                        tmin=0.5, tmax=4.5 - 1/CONFIG["sfreq"],
                        picks=picks, baseline=None, preload=True,
                        verbose=False, on_missing="warn")
    epochs.drop_bad(reject={"eeg": 100e-6}, verbose=False)
    X = epochs.get_data()
    sorted_mi = sorted(mi_event_ids.items())
    code_to_label = {v: i for i, (k, v) in enumerate(sorted_mi)}
    y = np.array([code_to_label[e] for e in epochs.events[:, 2]])
    tp = CONFIG["n_timepoints"]
    if X.shape[2] > tp:   X = X[:, :CONFIG["n_channels"], :tp]
    elif X.shape[2] < tp: X = np.pad(X, ((0,0),(0,0),(0,tp-X.shape[2])))
    return X[:, :CONFIG["n_channels"], :].astype(np.float32), y.astype(np.int64)


def measure_synops(snn_model, data_loader, T_val, device):
    """Run one batch through the SNN and count spikes. Returns SynOps/sample."""
    snn_model.eval()
    spike_counts = [0]
    hooks = []
    for mod in snn_model.modules():
        if isinstance(mod, neuron.IFNode):
            def _hook(m, inp, out, sc=spike_counts):
                sc[0] += out.float().sum().item()
            hooks.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        X_b, y_b = next(iter(data_loader))
        X_b = X_b.to(device)
        functional.reset_net(snn_model)
        for _ in range(T_val):
            snn_model(X_b)

    for h in hooks: h.remove()
    return spike_counts[0] / X_b.size(0)


def main():
    device = torch.device(CONFIG["device"])
    print(f"\n{'='*65}")
    print(f"  SYNOPS MEASUREMENT — using saved checkpoints")
    print(f"  No training. Loads subj{{N}}_EEGNet.pth from ./checkpoints/")
    print(f"{'='*65}\n")

    results = []

    for sid in range(1, 10):
        ckpt = os.path.join(CONFIG["save_dir"], f"subj{sid}_EEGNet.pth")
        if not os.path.exists(ckpt):
            print(f"  S{sid}: checkpoint not found at {ckpt}, skipping.")
            continue

        print(f"  Subject {sid}...")

        # Recreate exact same train/test split as training
        X, y = load_subject_data(sid)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=CONFIG["test_split"], random_state=42, stratify=y)
        X_tr, X_te = normalize_subject(X_tr, X_te)

        calib_loader = DataLoader(EEGDataset(X_tr, y_tr),
                                  batch_size=CONFIG["batch_size"], shuffle=True)
        test_loader  = DataLoader(EEGDataset(X_te, y_te),
                                  batch_size=CONFIG["batch_size"], shuffle=False)

        # Load saved weights
        model = EEGNet(n_channels=CONFIG["n_channels"],
                       n_timepoints=CONFIG["n_timepoints"],
                       n_classes=CONFIG["n_classes"],
                       F1=CONFIG["F1"], D=CONFIG["D"], F2=CONFIG["F2"],
                       dropout=CONFIG["dropout_rate"],
                       sfreq=CONFIG["sfreq"])
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model = model.to(device)
        model.eval()

        # Measure dense ANN operation count (MACs) for EEGNet baseline.
        if sid == 1:
            macs, _ = profile(model, inputs=(torch.zeros(1, 22, 1000).to(device),), verbose=False)
            print(f"    EEGNet MACs: {macs / 1e6:.2f}M")

        # Convert to SNN
        converter = ann2snn.Converter(mode="max", dataloader=calib_loader)
        snn = converter(model).to(device)

        # Measure SynOps at each T
        subj_synops = {}
        for T_val in CONFIG["T_list"]:
            synops = measure_synops(snn, test_loader, T_val, device)
            energy_fJ = synops * 10  # 10 fJ/SynOp on Loihi
            subj_synops[str(T_val)] = {
                "synops_per_sample": round(synops, 2),
                "estimated_energy_fJ": round(energy_fJ, 2),
            }
            print(f"    T={T_val:>3}: SynOps/sample = {synops:>8.1f}  |  ~{energy_fJ:.0f} fJ")

        results.append({"subject_id": sid, "synops_by_T": subj_synops})

    # Summary
    print(f"\n{'='*65}")
    print(f"  {'Subj':<6} " + "  ".join(f"T={T}" for T in CONFIG["T_list"]))
    print(f"  {'-'*55}")
    for r in results:
        row = f"  S{r['subject_id']:<5} "
        for T in CONFIG["T_list"]:
            s = r["synops_by_T"][str(T)]["synops_per_sample"]
            row += f"{s:>8.1f}    "
        print(row)

    # Mean SynOps per T
    print(f"\n  Mean SynOps/sample by T:")
    for T in CONFIG["T_list"]:
        vals = [r["synops_by_T"][str(T)]["synops_per_sample"] for r in results]
        mean_s = np.mean(vals)
        mean_e = mean_s * 10
        print(f"    T={T:>3}: {mean_s:.1f} SynOps  (~{mean_e:.0f} fJ)")

    # Save
    out_path = os.path.join(CONFIG["save_dir"], "synops_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()