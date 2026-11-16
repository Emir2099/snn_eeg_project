"""
10_confusion_and_timing.py — Per-class confusion-matrix analysis (Reviewer 2,
Comment 1) and software-simulation runtime profiling (Reviewer 2, Comment 3,
partial). Uses ONLY existing checkpoints — no retraining, no new data.

Reuses the exact within-session 80/20 split from Table 4 (random_state=42,
stratify=y) so results are directly comparable to the published numbers.

Place in the SAME folder as 05_eeg_snn_pipeline.py and run from there.
"""
import os, json, time
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

import importlib.util
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "base_pipeline", os.path.join(THIS_DIR, "05_eeg_snn_pipeline.py")
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

from spikingjelly.activation_based import functional, ann2snn

PROJECT_ROOT = os.path.dirname(THIS_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "eeg")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
CLASS_NAMES = ["Left Hand", "Right Hand", "Feet", "Tongue"]  # 769,770,771,772 in order
ANN2SNN_T = 64   # best operating point per manuscript Table 6
DIRECT_T = 8     # fixed, per CONFIG["T"] used in original training
RESULTS_PATH = os.path.join(THIS_DIR, "confusion_timing_results.json")


def build_eegnet():
    return base.EEGNet(
        n_channels=base.CONFIG["n_channels"], n_timepoints=base.CONFIG["n_timepoints"],
        n_classes=base.CONFIG["n_classes"], F1=base.CONFIG["F1"], D=base.CONFIG["D"],
        F2=base.CONFIG["F2"], dropout=base.CONFIG["dropout_rate"], sfreq=base.CONFIG["sfreq"]
    )


def build_snn_eegnet(T):
    return base.SNN_EEGNet(
        n_channels=base.CONFIG["n_channels"], n_timepoints=base.CONFIG["n_timepoints"],
        n_classes=base.CONFIG["n_classes"], F1=base.CONFIG["F1"], D=base.CONFIG["D"],
        F2=base.CONFIG["F2"], dropout=base.CONFIG["dropout_rate"], sfreq=base.CONFIG["sfreq"],
        T=T
    )


def eval_eegnet(model, X, y, batch_size=32):
    model.eval()
    preds = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            Xb = torch.FloatTensor(X[i:i+batch_size])
            preds.append(model(Xb).argmax(1).numpy())
    elapsed = time.time() - t0
    return np.concatenate(preds), elapsed


def eval_snn_direct(model, X, y, batch_size=32):
    model.eval()
    preds = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            Xb = torch.FloatTensor(X[i:i+batch_size])
            functional.reset_net(model)  # required once per forward call (internal T-loop)
            preds.append(model(Xb).argmax(1).numpy())
    elapsed = time.time() - t0
    return np.concatenate(preds), elapsed


def eval_ann2snn(model, X_calib, y_calib, X_test, y_test, T_val, batch_size=32):
    from torch.utils.data import TensorDataset, DataLoader
    calib_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_calib), torch.LongTensor(y_calib)),
        batch_size=batch_size, shuffle=True
    )
    model.eval()
    converter = ann2snn.Converter(mode="max", dataloader=calib_loader)
    snn = converter(model)
    snn.eval()

    preds = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(y_test), batch_size):
            Xb = torch.FloatTensor(X_test[i:i+batch_size])
            functional.reset_net(snn)
            acc_out = torch.zeros(Xb.size(0), base.CONFIG["n_classes"])
            for _ in range(T_val):
                acc_out += snn(Xb)
            preds.append(acc_out.argmax(1).numpy())
    elapsed = time.time() - t0
    return np.concatenate(preds), elapsed


def main():
    required_files = [
        os.path.join(DATA_DIR, f"A{sid:02d}T.gdf") for sid in range(1, 10)
    ]
    required_files += [
        os.path.join(CKPT_DIR, f"subj{sid}_EEGNet.pth") for sid in range(1, 10)
    ]
    required_files += [
        os.path.join(CKPT_DIR, f"subj{sid}_SNN_EEGNet.pth") for sid in range(1, 10)
    ]
    missing = [path for path in required_files if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Missing required files for confusion/timing evaluation:\n" +
            "\n".join(f"  - {path}" for path in missing)
        )

    all_y_true = []
    all_preds = {"EEGNet": [], "ANN2SNN": [], "SNN_Direct": []}
    timing = {"EEGNet": [], "ANN2SNN": [], "SNN_Direct": []}
    per_subject_acc = []

    for sid in range(1, 10):
        print(f"\n{'─'*50}\n  Subject {sid}\n{'─'*50}", flush=True)

        X_full, y_full = base.load_subject_data(DATA_DIR, sid)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_full, y_full, test_size=base.CONFIG["test_split"],
            random_state=42, stratify=y_full
        )
        mean = X_tr.mean(axis=(0, 2), keepdims=True)
        std = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
        X_tr_n = np.clip((X_tr - mean) / std, -6, 6)
        X_te_n = np.clip((X_te - mean) / std, -6, 6)

        # EEGNet
        m1 = build_eegnet()
        m1.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"subj{sid}_EEGNet.pth"), map_location="cpu"))
        pred_eegnet, t_eegnet = eval_eegnet(m1, X_te_n, y_te)
        acc_eegnet = (pred_eegnet == y_te).mean() * 100
        print(f"  EEGNet:     {acc_eegnet:.2f}%  ({t_eegnet:.3f}s for {len(y_te)} trials)", flush=True)

        # ANN2SNN (converted fresh from EEGNet weights, calibrated on train split)
        m2 = build_eegnet()
        m2.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"subj{sid}_EEGNet.pth"), map_location="cpu"))
        pred_ann2snn, t_ann2snn = eval_ann2snn(m2, X_tr_n, y_tr, X_te_n, y_te, ANN2SNN_T)
        acc_ann2snn = (pred_ann2snn == y_te).mean() * 100
        print(f"  ANN2SNN(T={ANN2SNN_T}): {acc_ann2snn:.2f}%  ({t_ann2snn:.3f}s for {len(y_te)} trials)", flush=True)

        # SNN Direct (STBP-trained checkpoint, T=8)
        m3 = build_snn_eegnet(DIRECT_T)
        m3.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"subj{sid}_SNN_EEGNet.pth"), map_location="cpu"))
        pred_direct, t_direct = eval_snn_direct(m3, X_te_n, y_te)
        acc_direct = (pred_direct == y_te).mean() * 100
        print(f"  SNN Direct(T={DIRECT_T}): {acc_direct:.2f}%  ({t_direct:.3f}s for {len(y_te)} trials)", flush=True)

        all_y_true.append(y_te)
        all_preds["EEGNet"].append(pred_eegnet)
        all_preds["ANN2SNN"].append(pred_ann2snn)
        all_preds["SNN_Direct"].append(pred_direct)
        timing["EEGNet"].append(t_eegnet)
        timing["ANN2SNN"].append(t_ann2snn)
        timing["SNN_Direct"].append(t_direct)
        per_subject_acc.append({
            "subject": sid, "n_test": len(y_te),
            "EEGNet": round(acc_eegnet, 2), "ANN2SNN": round(acc_ann2snn, 2),
            "SNN_Direct": round(acc_direct, 2)
        })

    # ── Pool across all subjects for aggregate confusion matrices ──
    y_true_all = np.concatenate(all_y_true)
    results = {"per_subject_accuracy": per_subject_acc, "confusion_matrices": {}, "classification_reports": {}, "timing": {}}

    for model_name in ["EEGNet", "ANN2SNN", "SNN_Direct"]:
        y_pred_all = np.concatenate(all_preds[model_name])
        cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2, 3])
        report = classification_report(y_true_all, y_pred_all, target_names=CLASS_NAMES,
                                        labels=[0, 1, 2, 3], output_dict=True, zero_division=0)
        results["confusion_matrices"][model_name] = cm.tolist()
        results["classification_reports"][model_name] = report
        total_t = sum(timing[model_name])
        results["timing"][model_name] = {
            "total_sec_all_subjects": round(total_t, 3),
            "mean_sec_per_subject": round(total_t / 9, 3),
            "mean_ms_per_trial": round(1000 * total_t / len(y_true_all), 3),
        }

        print(f"\n{'='*50}\n  {model_name} — Pooled Confusion Matrix (n={len(y_true_all)})\n{'='*50}")
        print("           " + "  ".join(f"{c[:4]:>6}" for c in CLASS_NAMES) + "  <- predicted")
        for i, row in enumerate(cm):
            print(f"  {CLASS_NAMES[i][:9]:>9}  " + "  ".join(f"{v:>6}" for v in row))
        print(f"\n  Per-class recall: " +
              ", ".join(f"{CLASS_NAMES[i]}={report[CLASS_NAMES[i]]['recall']*100:.1f}%" for i in range(4)))
        print(f"  Runtime: {results['timing'][model_name]['mean_ms_per_trial']:.2f} ms/trial "
              f"(software CPU simulation, NOT neuromorphic hardware latency)")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()