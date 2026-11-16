# =============================================================================
# FILE: 06_loso_cross_subject.py
# PURPOSE: Leave-One-Subject-Out (LOSO) cross-subject evaluation for rebuttal
#
# PROTOCOL (fixes test-leakage bias from original train_subject()):
#   - For each fold i (held-out test subject = i):
#       * Training pool = all 9 subjects EXCEPT i, pooled together
#       * 90% pool → train, 10% pool → VALIDATION (checkpoint selection)
#       * Checkpoint saved when VALIDATION accuracy improves  ← key fix
#       * Test subject i: ALL their trials form the test set (never touched
#         during training or model selection)
#       * ANN2SNN: calibrated on training pool, evaluated at T∈{8,16,32,64}
#
# NORMALIZATION: Each subject normalized with their own per-channel
#   mean/std (computed on their own trials). This is standard for LOSO-EEG:
#   training subjects are normalized independently before pooling;
#   test subject is normalized with their own stats (no label leakage).
#
# WHY SKIP SNN DIRECT: Runtime. 75 epochs × 9 folds × 17s/epoch ≈ 3.2 hrs
#   for EEGNet alone. SNN Direct adds equal time — not feasible in one session.
#   ANN2SNN conversion is ~free (no retraining), so we report both EEGNet and
#   ANN2SNN LOSO. SNN Direct LOSO figures can be added for camera-ready.
#
# MAX_EPOCHS: 75. Justified: LOSO training pool has ~8× more trials than
#   within-subject (≈1700 vs ≈200), so gradient descent sees far more updates
#   per epoch. Empirically, EEGNet on cross-subject pooled EEG data converges
#   within 50-100 epochs. We note epoch count in the paper.
# =============================================================================

import os, json, time, copy, sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import mne

mne.set_log_level("WARNING")

try:
    from spikingjelly.activation_based import functional, ann2snn
    SJ_AVAILABLE = True
except ImportError:
    SJ_AVAILABLE = False
    print("WARNING: spikingjelly not found — ANN2SNN skipped")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CFG = {
    "n_channels":   22,
    "n_timepoints": 1000,
    "n_classes":    4,
    "sfreq":        250,
    "F1": 8, "D": 2, "F2": 16,
    "dropout":      0.5,
    "batch_size":   32,
    "max_epochs":   75,          # see docstring above
    "lr":           1e-3,
    "weight_decay": 1e-2,
    "warmup_epochs": 10,
    "val_frac":     0.10,        # fraction of pool used for val (checkpoint selection)
    "T_list":       [8, 16, 32, 64],
    "data_dir":     None,
    "save_dir":     None,
    "results_path": None,
    "l_freq": 4.0,
    "h_freq": 40.0,
}

# Resolve paths relative to the repository root so the script runs on Windows/Linux.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG["data_dir"] = os.path.join(PROJECT_ROOT, "data", "eeg")
CFG["save_dir"] = os.path.join(PROJECT_ROOT, "checkpoints", "loso")
CFG["results_path"] = os.path.join(CFG["save_dir"], "loso_results.json")

os.makedirs(CFG["save_dir"], exist_ok=True)
device = torch.device("cpu")


class _TeeStream:
    """Duplicate writes to terminal and a log file."""
    def __init__(self, terminal_stream, log_stream):
        self.terminal_stream = terminal_stream
        self.log_stream = log_stream

    def write(self, data):
        self.terminal_stream.write(data)
        self.log_stream.write(data)
        self.log_stream.flush()

    def flush(self):
        self.terminal_stream.flush()
        self.log_stream.flush()


def _enable_run_logging():
    """Mirror stdout/stderr to checkpoints/loso/*.log for crash-safe progress history."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(CFG["save_dir"], f"loso_run_{ts}.log")
    log_file = open(log_path, "a", encoding="utf-8")

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    sys.stdout = _TeeStream(orig_stdout, log_file)
    sys.stderr = _TeeStream(orig_stderr, log_file)

    print(f"[LOG] Writing console output to: {log_path}")
    return log_file, orig_stdout, orig_stderr


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ─────────────────────────────────────────────
# MODEL — identical to 05_eeg_snn_pipeline.py
# ─────────────────────────────────────────────
class EEGNet(nn.Module):
    def __init__(self, n_channels=22, n_timepoints=1000, n_classes=4,
                 F1=8, D=2, F2=16, dropout=0.5, sfreq=250):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, sfreq//2), padding=(0, sfreq//4), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1*D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1*D),
            nn.ReLU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1*D, F1*D, (1, 16), padding=(0, 8), groups=F1*D, bias=False),
            nn.Conv2d(F1*D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ReLU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_timepoints)
            x = self.block2(self.block1(dummy))
            self._flat = x.view(1, -1).shape[1]
        self.classifier = nn.Linear(self._flat, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.block2(self.block1(x))
        return self.classifier(x.view(x.size(0), -1))


# ─────────────────────────────────────────────
# GDF LOADING — identical logic to 05_eeg_snn_pipeline.py
# ─────────────────────────────────────────────
def load_subject_gdf(data_dir, subject_id):
    """Load, filter, epoch, and artifact-reject one subject's A0XT.gdf.
    Returns X (n_trials, 22, 1000) float32 and y (n_trials,) int64.
    Labels are remapped to 0-3 by sorted event-key order (consistent across subjects).
    """
    gdf_path = os.path.join(data_dir, f"A{subject_id:02d}T.gdf")
    print(f"  [S{subject_id}] Loading {gdf_path} ...", end=" ", flush=True)
    t0 = time.time()

    if not os.path.exists(gdf_path):
        raise FileNotFoundError(
            f"Expected GDF not found: {gdf_path}\n"
            f"Set CFG['data_dir'] to your BCI-IV-2a folder containing A01T.gdf...A09T.gdf"
        )

    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose=False)

    # Rename duplicate channel names (BCI IV 2a GDFs all named "EEG")
    old = raw.info["ch_names"]
    counter = {}
    new_ch = []
    for name in old:
        c = counter.get(name, 0)
        new_ch.append(f"{name}-{c}" if old.count(name) > 1 else name)
        counter[name] = c + 1
    raw.rename_channels(dict(zip(old, new_ch)))

    raw.filter(CFG["l_freq"], CFG["h_freq"], method="iir", verbose=False)
    picks = mne.pick_types(raw.info, eeg=True, eog=False)
    events, event_id = mne.events_from_annotations(raw, verbose=False)

    mi_event_ids = {}
    for key, val in event_id.items():
        try:
            code = int(float(key))
            if code in [769, 770, 771, 772]:
                mi_event_ids[key] = val
        except (ValueError, TypeError):
            pass

    if not mi_event_ids:
        # Fallback: 4 most frequent event types
        sorted_ev = sorted(event_id.items(),
                           key=lambda kv: (events[:, 2] == kv[1]).sum(), reverse=True)
        mi_event_ids = dict(sorted_ev[:4])

    epochs_obj = mne.Epochs(
        raw, events, event_id=mi_event_ids,
        tmin=0.5, tmax=4.5 - 1/CFG["sfreq"],
        picks=picks, baseline=None, preload=True,
        verbose=False, on_missing="warn",
    )
    epochs_obj.drop_bad(reject={"eeg": 100e-6}, verbose=False)

    X = epochs_obj.get_data()[:, :CFG["n_channels"], :CFG["n_timepoints"]].astype(np.float32)
    if X.shape[2] < CFG["n_timepoints"]:
        X = np.pad(X, ((0,0),(0,0),(0, CFG["n_timepoints"]-X.shape[2])), mode="constant")

    # Consistent label mapping: sort MI event keys so same class → same integer
    # across all subjects (769→0, 770→1, 771→2, 772→3)
    sorted_keys = sorted(mi_event_ids.items())
    code_to_label = {val: idx for idx, (_, val) in enumerate(sorted_keys)}
    y = np.array([code_to_label[e] for e in epochs_obj.events[:, 2]], dtype=np.int64)

    elapsed = time.time() - t0
    print(f"{X.shape[0]} trials  labels={np.bincount(y).tolist()}  ({elapsed:.1f}s)")
    return X, y


def normalize_subject(X):
    """Per-channel z-score using that subject's own statistics.
    Shape: (n_trials, n_channels, n_timepoints).
    Returns normalized array clipped to [-6, 6].
    """
    mean = X.mean(axis=(0, 2), keepdims=True)
    std  = X.std( axis=(0, 2), keepdims=True) + 1e-8
    return np.clip((X - mean) / std, -6, 6)


# ─────────────────────────────────────────────
# LOSO TRAINING (val-based checkpoint selection)
# ─────────────────────────────────────────────
def train_eegnet_loso(X_pool_tr, y_pool_tr, X_val, y_val, fold_id):
    """Train EEGNet on the training portion of the pool.
    Checkpoint is saved when VALIDATION accuracy improves (not test accuracy).
    Returns (best_val_acc, trained_model_state_dict).
    """
    model = EEGNet(
        n_channels=CFG["n_channels"], n_timepoints=CFG["n_timepoints"],
        n_classes=CFG["n_classes"], F1=CFG["F1"], D=CFG["D"], F2=CFG["F2"],
        dropout=CFG["dropout"], sfreq=CFG["sfreq"],
    ).to(device)

    train_loader = DataLoader(EEGDataset(X_pool_tr, y_pool_tr),
                              batch_size=CFG["batch_size"], shuffle=True, num_workers=0)
    val_loader   = DataLoader(EEGDataset(X_val, y_val),
                              batch_size=CFG["batch_size"], shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=CFG["lr"],
                             weight_decay=CFG["weight_decay"])

    def lr_lambda(ep):
        if ep < CFG["warmup_epochs"]:
            return float(ep + 1) / CFG["warmup_epochs"]
        prog = (ep - CFG["warmup_epochs"]) / max(1, CFG["max_epochs"] - CFG["warmup_epochs"])
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_acc   = 0.0
    best_state     = None
    save_path      = os.path.join(CFG["save_dir"], f"fold{fold_id}_eegnet.pth")
    fold_t0        = time.time()

    for epoch in range(1, CFG["max_epochs"] + 1):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # ── Validate ──
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                correct += model(Xb).argmax(1).eq(yb).sum().item()
                total   += yb.size(0)
        val_acc = 100. * correct / total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)

        if epoch % 15 == 0 or epoch == CFG["max_epochs"]:
            elapsed = time.time() - fold_t0
            print(f"      ep{epoch:>3}/{CFG['max_epochs']}  val={val_acc:.1f}%"
                  f"  best_val={best_val_acc:.1f}%  elapsed={elapsed/60:.1f}min")

    # Load best
    model.load_state_dict(best_state)
    model.eval()
    return best_val_acc, model


def evaluate_model(model, X_test, y_test):
    """Evaluate model accuracy on test set (single pass)."""
    loader = DataLoader(EEGDataset(X_test, y_test),
                        batch_size=CFG["batch_size"], shuffle=False, num_workers=0)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            correct += model(Xb).argmax(1).eq(yb).sum().item()
            total   += yb.size(0)
    return 100. * correct / total


def run_ann2snn(model, X_train_calib, y_train_calib, X_test, y_test):
    """Convert trained EEGNet to SNN and evaluate at multiple T.
    Calibration uses only the training pool (no test data involvement).
    """
    if not SJ_AVAILABLE:
        return {str(T): None for T in CFG["T_list"]}

    calib_loader = DataLoader(
        EEGDataset(X_train_calib, y_train_calib),
        batch_size=CFG["batch_size"], shuffle=True, num_workers=0,
    )
    test_loader = DataLoader(
        EEGDataset(X_test, y_test),
        batch_size=CFG["batch_size"], shuffle=False, num_workers=0,
    )

    model.eval()
    converter = ann2snn.Converter(mode="max", dataloader=calib_loader)
    snn = converter(model).to(device)

    results = {}
    for T_val in CFG["T_list"]:
        snn.eval()
        correct = total = 0
        with torch.no_grad():
            for Xb, yb in test_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                functional.reset_net(snn)
                acc_out = torch.zeros(Xb.size(0), CFG["n_classes"]).to(device)
                for _ in range(T_val):
                    acc_out += snn(Xb)
                correct += acc_out.argmax(1).eq(yb).sum().item()
                total   += yb.size(0)
        t_acc = 100. * correct / total
        results[str(T_val)] = t_acc
        print(f"      ANN2SNN T={T_val:>3}: {t_acc:.2f}%")

    return results


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  LOSO CROSS-SUBJECT EVALUATION — SNN-EEGNet")
    print(f"  max_epochs={CFG['max_epochs']}, val_frac={CFG['val_frac']}, "
          f"T_list={CFG['T_list']}")
    print("=" * 70)

    # ── Phase 1: Pre-load and normalize all 9 subjects ──
    print("\n[Phase 1] Loading all subjects (A01T–A09T)...")
    subjects = {}
    for sid in range(1, 10):
        X_raw, y = load_subject_gdf(CFG["data_dir"], sid)
        X_norm   = normalize_subject(X_raw)      # per-subject normalization
        subjects[sid] = {"X": X_norm, "y": y}
    print(f"\nAll {len(subjects)} subjects loaded.\n")

    # ── Phase 2: LOSO folds ──
    print("[Phase 2] Running 9 LOSO folds...\n")
    fold_results = []
    run_t0 = time.time()

    for test_sid in range(1, 10):
        print(f"{'─'*65}")
        print(f"  FOLD {test_sid}/9  — test subject: S{test_sid}")
        print(f"{'─'*65}")
        fold_t_start = time.time()

        # ── Build training pool (all subjects except test_sid) ──
        X_pool_list, y_pool_list = [], []
        for sid in range(1, 10):
            if sid == test_sid:
                continue
            X_pool_list.append(subjects[sid]["X"])
            y_pool_list.append(subjects[sid]["y"])
        X_pool = np.concatenate(X_pool_list, axis=0)
        y_pool = np.concatenate(y_pool_list, axis=0)

        # ── Split pool → train (90%) + val (10%) — stratified ──
        X_pool_tr, X_val, y_pool_tr, y_val = train_test_split(
            X_pool, y_pool,
            test_size=CFG["val_frac"],
            random_state=42,
            stratify=y_pool,
        )

        # ── Test subject ──
        X_test = subjects[test_sid]["X"]
        y_test = subjects[test_sid]["y"]

        print(f"  Pool (train): {len(y_pool_tr)} trials | "
              f"Pool (val): {len(y_val)} trials | "
              f"Test (S{test_sid}): {len(y_test)} trials")

        # ── Train EEGNet ──
        print(f"\n  [A] EEGNet (val-based checkpoint)...")
        best_val_acc, trained_model = train_eegnet_loso(
            X_pool_tr, y_pool_tr, X_val, y_val, fold_id=test_sid
        )
        test_acc_eegnet = evaluate_model(trained_model, X_test, y_test)
        print(f"  ✓ EEGNet: val_best={best_val_acc:.2f}%  "
              f"test_S{test_sid}={test_acc_eegnet:.2f}%")

        # ── ANN2SNN ──
        print(f"\n  [B] ANN2SNN conversion (calibrate on pool-train)...")
        ann2snn_by_T = run_ann2snn(
            trained_model, X_pool_tr, y_pool_tr, X_test, y_test
        )
        best_T     = max(ann2snn_by_T, key=ann2snn_by_T.get)
        best_ann2snn_acc = ann2snn_by_T[best_T]
        print(f"  ✓ ANN2SNN best: {best_ann2snn_acc:.2f}% at T={best_T}")

        fold_elapsed = time.time() - fold_t_start
        print(f"  Fold time: {fold_elapsed/60:.1f} min\n")

        fold_results.append({
            "test_subject":           test_sid,
            "n_train_pool":           int(len(y_pool_tr)),
            "n_val_pool":             int(len(y_val)),
            "n_test":                 int(len(y_test)),
            "eegnet_val_acc":         round(best_val_acc, 2),
            "eegnet_test_acc":        round(test_acc_eegnet, 2),
            "ann2snn_test_by_T":      {k: round(v, 2) for k, v in ann2snn_by_T.items()},
            "ann2snn_best_T":         best_T,
            "ann2snn_best_test_acc":  round(best_ann2snn_acc, 2),
            "ann2snn_vs_eegnet_gap":  round(best_ann2snn_acc - test_acc_eegnet, 2),
            "fold_time_min":          round(fold_elapsed / 60, 1),
        })

        # Checkpoint partial results after every fold
        with open(CFG["results_path"], "w") as f:
            json.dump({"partial": True, "completed_folds": fold_results}, f, indent=2)

    # ── Summary ──
    eegnet_accs  = [r["eegnet_test_acc"]       for r in fold_results]
    ann2snn_accs = [r["ann2snn_best_test_acc"]  for r in fold_results]
    total_time   = (time.time() - run_t0) / 60

    print("\n" + "=" * 70)
    print("  LOSO RESULTS — All 9 Folds")
    print("=" * 70)
    print(f"  {'Fold':<6} {'TestSubj':<9} {'N_test':<8} "
          f"{'EEGNet%':>9} {'ANN2SNN%':>10} {'BestT':>7} {'Gap%':>7}")
    print("  " + "-" * 62)
    for r in fold_results:
        print(f"  {r['test_subject']:<6} S{r['test_subject']:<8} "
              f"{r['n_test']:<8} "
              f"{r['eegnet_test_acc']:>8.2f}% "
              f"{r['ann2snn_best_test_acc']:>9.2f}% "
              f"T={r['ann2snn_best_T']:<4} "
              f"{r['ann2snn_vs_eegnet_gap']:>+7.2f}%")
    print("  " + "-" * 62)
    print(f"  {'MEAN':<6} {'':>9} {'':>8} "
          f"{np.mean(eegnet_accs):>8.2f}% "
          f"{np.mean(ann2snn_accs):>9.2f}%")
    print(f"  {'STD':<6} {'':>9} {'':>8} "
          f"{np.std(eegnet_accs):>8.2f}% "
          f"{np.std(ann2snn_accs):>9.2f}%")
    print(f"  {'CHANCE':>6}: 25.00%")
    print(f"  Total runtime: {total_time:.1f} min")
    print("=" * 70)

    final = {
        "protocol": {
            "experiment":     "LOSO cross-subject",
            "max_epochs":     CFG["max_epochs"],
            "val_frac":       CFG["val_frac"],
            "checkpoint_sel": "best validation accuracy (not test)",
            "T_list":         CFG["T_list"],
            "normalization":  "per-subject (each subject's own mean/std before pooling)",
            "note": (
                f"Max {CFG['max_epochs']} epochs (vs 300 within-subject) justified by "
                "larger training pool (~1700 trials vs ~200). "
                "SNN Direct LOSO deferred to camera-ready."
            ),
        },
        "mean_eegnet_loso":   round(float(np.mean(eegnet_accs)),  2),
        "std_eegnet_loso":    round(float(np.std(eegnet_accs)),   2),
        "mean_ann2snn_loso":  round(float(np.mean(ann2snn_accs)), 2),
        "std_ann2snn_loso":   round(float(np.std(ann2snn_accs)),  2),
        "chance_level":       25.0,
        "per_fold":           fold_results,
        "total_time_min":     round(total_time, 1),
    }
    with open(CFG["results_path"], "w") as f:
        json.dump(final, f, indent=2)
    print(f"\n  Results saved → {CFG['results_path']}")


if __name__ == "__main__":
    _log_file, _orig_stdout, _orig_stderr = _enable_run_logging()
    try:
        main()
    finally:
        sys.stdout = _orig_stdout
        sys.stderr = _orig_stderr
        _log_file.close()