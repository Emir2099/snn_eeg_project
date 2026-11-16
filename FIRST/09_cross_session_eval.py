"""
09_cross_session_eval.py — Cross-session evaluation on A0XE.gdf using
EXISTING checkpoints (no retraining). Place this file in the SAME folder
as 05_eeg_snn_pipeline.py and run from there.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import scipy.io as sio
import mne
from sklearn.model_selection import train_test_split

mne.set_log_level("WARNING")

# ── Load your existing pipeline module directly by file path ──
# (avoids renaming anything — module names can't start with a digit)
import importlib.util
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "base_pipeline", os.path.join(THIS_DIR, "05_eeg_snn_pipeline.py")
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

from spikingjelly.activation_based import functional, ann2snn

# ── CONFIG: resolve paths from the repository root, not the current cwd ──
PROJECT_ROOT = os.path.dirname(THIS_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "eeg")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
MAT_DIR = os.environ.get("MAT_LABELS_DIR", os.path.join(DATA_DIR, "matfile"))  # override if needed
T_LIST = [8, 16, 32, 64]
RESULTS_PATH = os.path.join(THIS_DIR, "cross_session_results.json")

N_CHANNELS = base.CONFIG["n_channels"]
N_TIMEPOINTS = base.CONFIG["n_timepoints"]
L_FREQ = base.CONFIG["l_freq"]
H_FREQ = base.CONFIG["h_freq"]
SFREQ = base.CONFIG["sfreq"]


def load_E_session(subject_id):
    """Load A0XE.gdf, epoch on the generic 783 cue code (E-session trials
    carry no per-trial class code), preserving chronological order so
    epochs.selection can align externally-sourced .mat labels."""
    gdf_path = os.path.join(DATA_DIR, f"A{subject_id:02d}E.gdf")
    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose=False)

    old = raw.info["ch_names"]
    counter = {}
    new_ch = []
    for name in old:
        c = counter.get(name, 0)
        new_ch.append(f"{name}-{c}" if old.count(name) > 1 else name)
        counter[name] = c + 1
    raw.rename_channels(dict(zip(old, new_ch)))

    raw.filter(L_FREQ, H_FREQ, method="iir", verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, eog=False)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    code_783_keys = [k for k, v in event_id.items() if int(float(k)) == 783]
    assert len(code_783_keys) == 1, f"Expected one 783 key, got {code_783_keys}"
    code_783_val = event_id[code_783_keys[0]]

    mask = events[:, 2] == code_783_val
    my_events = events[mask]  # chronologically ordered

    epochs = mne.Epochs(
        raw, my_events, event_id={code_783_keys[0]: code_783_val},
        tmin=0.5, tmax=4.5 - 1 / SFREQ,
        picks=picks, baseline=None, preload=True,
        verbose=False, on_missing="warn",
    )
    epochs.drop_bad(reject={"eeg": 100e-6}, verbose=False)

    X = epochs.get_data()[:, :N_CHANNELS, :N_TIMEPOINTS].astype(np.float32)
    if X.shape[2] < N_TIMEPOINTS:
        X = np.pad(X, ((0, 0), (0, 0), (0, N_TIMEPOINTS - X.shape[2])), mode="constant")
    return X, epochs.selection, len(my_events)


def evaluate_eegnet(model, X, y, batch_size=32):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            Xb = torch.FloatTensor(X[i:i+batch_size])
            yb = torch.LongTensor(y[i:i+batch_size])
            pred = model(Xb).argmax(1)
            correct += pred.eq(yb).sum().item()
            total += len(yb)
    return 100.0 * correct / total


def run_ann2snn_eval(model, X_calib, y_calib, X_test, y_test, batch_size=32):
    from torch.utils.data import TensorDataset, DataLoader
    calib_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_calib), torch.LongTensor(y_calib)),
        batch_size=batch_size, shuffle=True
    )
    model.eval()
    converter = ann2snn.Converter(mode="max", dataloader=calib_loader)
    snn = converter(model)

    results = {}
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)
    for T_val in T_LIST:
        snn.eval()
        correct = total = 0
        with torch.no_grad():
            for i in range(0, len(y_test_t), batch_size):
                Xb = X_test_t[i:i+batch_size]
                yb = y_test_t[i:i+batch_size]
                functional.reset_net(snn)
                acc_out = torch.zeros(Xb.size(0), base.CONFIG["n_classes"])
                for _ in range(T_val):
                    acc_out += snn(Xb)
                correct += acc_out.argmax(1).eq(yb).sum().item()
                total += len(yb)
        results[str(T_val)] = 100.0 * correct / total
    return results


def process_subject(sid):
    print(f"\n{'─'*60}\n  Subject {sid}\n{'─'*60}", flush=True)

    X_full_T, y_full_T = base.load_subject_data(DATA_DIR, sid)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_full_T, y_full_T, test_size=base.CONFIG["test_split"],
        random_state=42, stratify=y_full_T
    )
    mean = X_tr.mean(axis=(0, 2), keepdims=True)
    std = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
    X_tr_norm = np.clip((X_tr - mean) / std, -6, 6)

    X_E_raw, selection, n_raw_trials = load_E_session(sid)
    mat = sio.loadmat(os.path.join(MAT_DIR, f"A{sid:02d}E.mat"))
    mat_labels_0idx = mat["classlabel"].flatten().astype(np.int64) - 1
    assert len(mat_labels_0idx) == n_raw_trials
    y_E = mat_labels_0idx[selection]
    X_E_norm = np.clip((X_E_raw - mean) / std, -6, 6)

    print(f"  T-train: {len(y_tr)} | E-test (post artifact-reject): {len(y_E)}/{n_raw_trials}", flush=True)

    model = base.EEGNet(
        n_channels=base.CONFIG["n_channels"], n_timepoints=base.CONFIG["n_timepoints"],
        n_classes=base.CONFIG["n_classes"], F1=base.CONFIG["F1"], D=base.CONFIG["D"],
        F2=base.CONFIG["F2"], dropout=base.CONFIG["dropout_rate"], sfreq=base.CONFIG["sfreq"]
    )
    sd = torch.load(os.path.join(CKPT_DIR, f"subj{sid}_EEGNet.pth"), map_location="cpu")
    model.load_state_dict(sd, strict=True)
    eegnet_E_acc = evaluate_eegnet(model, X_E_norm, y_E)
    print(f"  EEGNet (T-trained) on E-session: {eegnet_E_acc:.2f}%", flush=True)

    model2 = base.EEGNet(
        n_channels=base.CONFIG["n_channels"], n_timepoints=base.CONFIG["n_timepoints"],
        n_classes=base.CONFIG["n_classes"], F1=base.CONFIG["F1"], D=base.CONFIG["D"],
        F2=base.CONFIG["F2"], dropout=base.CONFIG["dropout_rate"], sfreq=base.CONFIG["sfreq"]
    )
    model2.load_state_dict(sd, strict=True)
    t0 = time.time()
    ann2snn_by_T = run_ann2snn_eval(model2, X_tr_norm, y_tr, X_E_norm, y_E)
    best_T = max(ann2snn_by_T, key=ann2snn_by_T.get)
    print(f"  ANN2SNN by T: {ann2snn_by_T}  (took {time.time()-t0:.1f}s)", flush=True)

    return {
        "subject": sid,
        "n_E_raw_trials": int(n_raw_trials),
        "n_E_kept": int(len(y_E)),
        "eegnet_E_acc": round(eegnet_E_acc, 2),
        "ann2snn_E_by_T": {k: round(v, 2) for k, v in ann2snn_by_T.items()},
        "ann2snn_E_best_T": best_T,
        "ann2snn_E_best_acc": round(ann2snn_by_T[best_T], 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=str, default="1-9",
                         help="e.g. '1-9' or '1,2,3' or '4-9'")
    args = parser.parse_args()

    if "-" in args.subjects:
        a, b = args.subjects.split("-")
        subject_ids = list(range(int(a), int(b) + 1))
    else:
        subject_ids = [int(x) for x in args.subjects.split(",")]

    # RESUME support: skip subjects already completed
    completed = []
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            prev = json.load(f)
            completed = prev.get("per_subject", prev.get("completed", []))
    done_ids = {r["subject"] for r in completed}

    for sid in subject_ids:
        if sid in done_ids:
            print(f"Subject {sid} already done, skipping.", flush=True)
            continue
        result = process_subject(sid)
        completed.append(result)
        completed.sort(key=lambda r: r["subject"])
        with open(RESULTS_PATH, "w") as f:
            json.dump({"per_subject": completed}, f, indent=2)
        print(f"  Saved progress ({len(completed)}/9 subjects done) → {RESULTS_PATH}", flush=True)

    if len(completed) == 9:
        eegnet_accs = [r["eegnet_E_acc"] for r in completed]
        ann2snn_accs = [r["ann2snn_E_best_acc"] for r in completed]
        summary = {
            "mean_eegnet_E": round(float(np.mean(eegnet_accs)), 2),
            "std_eegnet_E": round(float(np.std(eegnet_accs)), 2),
            "mean_ann2snn_E": round(float(np.mean(ann2snn_accs)), 2),
            "std_ann2snn_E": round(float(np.std(ann2snn_accs)), 2),
            "per_subject": completed,
        }
        with open(RESULTS_PATH, "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== ALL 9 SUBJECTS DONE ===")
        print(f"Mean EEGNet (E):  {summary['mean_eegnet_E']:.2f}% (std {summary['std_eegnet_E']:.2f})")
        print(f"Mean ANN2SNN (E): {summary['mean_ann2snn_E']:.2f}% (std {summary['std_ann2snn_E']:.2f})")


if __name__ == "__main__":
    main()