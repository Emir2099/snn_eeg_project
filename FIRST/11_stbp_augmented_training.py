"""
11_stbp_augmented_training.py — Retrain Direct-SNN (STBP) with standard
EEG data augmentation (Reviewer 2, Comment 4).

Identical protocol to the original Direct-SNN training in
05_eeg_snn_pipeline.py (same architecture, same 300 epochs, same
train/test split, same optimizer/scheduler) — the ONLY difference is
that training batches are augmented. Test data is NEVER augmented.

Saves to subjX_SNN_EEGNet_augmented.pth (does NOT overwrite your
original subjX_SNN_EEGNet.pth, so both can be compared directly).

Place in the SAME folder as 05_eeg_snn_pipeline.py and run from there.
"""
import os, json, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

import importlib.util
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "base_pipeline", os.path.join(THIS_DIR, "05_eeg_snn_pipeline.py")
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

from spikingjelly.activation_based import functional

PROJECT_ROOT = os.path.dirname(THIS_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "eeg")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_PATH = os.path.join(THIS_DIR, "stbp_augmented_results.json")


# ─────────────────────────────────────────────
# Standard EEG augmentations — applied ONLY to training data, per-trial,
# operating on already-normalized data (per-channel std ≈ 1 after
# normalize_subject(), so noise/scale magnitudes below are in
# normalized units, not raw microvolts).
# ─────────────────────────────────────────────
def augment_trial(x, rng, noise_std=0.05, max_shift=20, channel_drop_p=0.1, scale_range=0.1):
    """x: (n_channels, n_timepoints) numpy array, already normalized+clipped."""
    x = x.copy()

    # 1. Gaussian noise injection
    if rng.random() < 0.5:
        x = x + rng.normal(0, noise_std, size=x.shape).astype(np.float32)

    # 2. Time shift (circular shift along the time axis — small jitter,
    #    max_shift=20 samples at 250 Hz = 80 ms)
    if rng.random() < 0.5:
        shift = rng.integers(-max_shift, max_shift + 1)
        x = np.roll(x, shift, axis=1)

    # 3. Channel dropout (randomly zero a subset of channels — simulates
    #    electrode noise/disconnection robustness)
    if rng.random() < 0.5:
        n_ch = x.shape[0]
        drop_mask = rng.random(n_ch) < channel_drop_p
        x[drop_mask, :] = 0.0

    # 4. Random amplitude scaling
    if rng.random() < 0.5:
        scale = 1.0 + rng.uniform(-scale_range, scale_range)
        x = x * scale

    return np.clip(x, -6, 6).astype(np.float32)


class AugmentedEEGDataset(torch.utils.data.Dataset):
    """Same interface as base.EEGDataset, but applies augmentation
    on-the-fly per __getitem__ call (so each epoch sees different
    augmented versions of the same trials)."""
    def __init__(self, X, y, augment=True, seed=0):
        self.X = X.astype(np.float32)  # keep as numpy; augment per-sample
        self.y = torch.LongTensor(y)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.augment:
            x = augment_trial(x, self.rng)
        return torch.FloatTensor(x), self.y[i]


def train_snn_augmented(model, X_train, y_train, X_test, y_test, subject_id):
    device = torch.device(base.CONFIG["device"])
    model = model.to(device)

    train_ds = AugmentedEEGDataset(X_train, y_train, augment=True)
    test_ds = base.EEGDataset(X_test, y_test)  # test set: NO augmentation, ever
    train_loader = DataLoader(train_ds, batch_size=base.CONFIG["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=base.CONFIG["batch_size"], shuffle=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=base.CONFIG["lr"],
                             weight_decay=base.CONFIG["weight_decay"])

    def lr_lambda(epoch_idx):
        if epoch_idx < base.CONFIG["warmup_epochs"]:
            return float(epoch_idx + 1) / base.CONFIG["warmup_epochs"]
        progress = (epoch_idx - base.CONFIG["warmup_epochs"]) / \
            max(1, base.CONFIG["epochs"] - base.CONFIG["warmup_epochs"])
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_acc = 0
    best_epoch = 0
    save_path = os.path.join(CKPT_DIR, f"subj{subject_id}_SNN_EEGNet_augmented.pth")

    for epoch in range(1, base.CONFIG["epochs"] + 1):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            functional.reset_net(model)
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                functional.reset_net(model)
                out = model(X)
                correct += out.argmax(1).eq(y).sum().item()
                total += y.size(0)
        acc = 100.0 * correct / total

        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)

        if epoch % 25 == 0 or epoch == base.CONFIG["epochs"]:
            print(f"    Epoch {epoch:>3}/{base.CONFIG['epochs']}: "
                  f"test_acc={acc:.2f}%  (best={best_acc:.2f}% @ epoch {best_epoch})", flush=True)

    return best_acc, best_epoch


def main():
    required_files = [os.path.join(DATA_DIR, f"A{sid:02d}T.gdf") for sid in range(1, 10)]
    missing = [path for path in required_files if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Missing required T-session EEG files for augmented STBP training:\n" +
            "\n".join(f"  - {path}" for path in missing)
        )

    results = []
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            results = json.load(f).get("per_subject", [])
    done_ids = {r["subject"] for r in results}

    run_t0 = time.time()

    for sid in range(1, 10):
        if sid in done_ids:
            print(f"Subject {sid} already done, skipping.", flush=True)
            continue

        print(f"\n{'─'*60}\n  Subject {sid} — STBP + Augmentation (T=8, 300 epochs)\n{'─'*60}", flush=True)
        t0 = time.time()

        X_full, y_full = base.load_subject_data(DATA_DIR, sid)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_full, y_full, test_size=base.CONFIG["test_split"],
            random_state=42, stratify=y_full
        )
        mean = X_tr.mean(axis=(0, 2), keepdims=True)
        std = X_tr.std(axis=(0, 2), keepdims=True) + 1e-8
        X_tr_n = np.clip((X_tr - mean) / std, -6, 6)
        X_te_n = np.clip((X_te - mean) / std, -6, 6)

        model = base.SNN_EEGNet(
            n_channels=base.CONFIG["n_channels"], n_timepoints=base.CONFIG["n_timepoints"],
            n_classes=base.CONFIG["n_classes"], F1=base.CONFIG["F1"], D=base.CONFIG["D"],
            F2=base.CONFIG["F2"], dropout=base.CONFIG["dropout_rate"], sfreq=base.CONFIG["sfreq"],
            T=base.CONFIG["T"]
        )

        best_acc, best_epoch = train_snn_augmented(model, X_tr_n, y_tr, X_te_n, y_te, sid)
        elapsed_min = (time.time() - t0) / 60

        # For reference: original (non-augmented) Direct-SNN accuracy for this subject,
        # if you want to print it — pull from your own eeg_results_v2.json / Table 4.
        print(f"  Subject {sid} DONE: best_acc={best_acc:.2f}% @ epoch {best_epoch} "
              f"({elapsed_min:.1f} min)", flush=True)

        results.append({
            "subject": sid, "n_train": len(y_tr), "n_test": len(y_te),
            "best_acc": round(best_acc, 2), "best_epoch": best_epoch,
            "elapsed_min": round(elapsed_min, 1),
        })
        with open(RESULTS_PATH, "w") as f:
            json.dump({"per_subject": results}, f, indent=2)
        print(f"  Progress saved ({len(results)}/9) → {RESULTS_PATH}", flush=True)

    if len(results) == 9:
        accs = [r["best_acc"] for r in results]
        summary = {
            "mean_augmented_direct_snn": round(float(np.mean(accs)), 2),
            "std_augmented_direct_snn": round(float(np.std(accs)), 2),
            "per_subject": results,
            "total_time_min": round((time.time() - run_t0) / 60, 1),
        }
        with open(RESULTS_PATH, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n=== ALL 9 SUBJECTS DONE ===")
        print(f"Mean augmented Direct-SNN accuracy: {summary['mean_augmented_direct_snn']:.2f}% "
              f"(std {summary['std_augmented_direct_snn']:.2f})")
        print(f"(compare to original, non-augmented Direct-SNN mean: 55.06%, per Table 4)")


if __name__ == "__main__":
    main()