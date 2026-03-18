"""
Runs Wilcoxon signed-rank tests on the already-computed EEG results.
NO new training. Reads eeg_results_v2.json and prints everything.

Run: python3 statistical_tests.py
Requires: scipy  (pip install scipy --break-system-packages)
"""

import json
import numpy as np
from scipy import stats

# ── Load results ──────────────────────────────────────────────
with open("./checkpoints/eeg_results_v2.json") as f:
    data = json.load(f)

subjects = data["per_subject"]
n = len(subjects)

eegnet   = np.array([s["eegnet_accuracy"]           for s in subjects])
ann2snn  = np.array([s["snn_ann2snn_best_accuracy"]  for s in subjects])
snn_dir  = np.array([s["snn_direct_accuracy"]        for s in subjects])

print("=" * 60)
print(f"  N = {n} subjects")
print("=" * 60)

def report(name_a, a, name_b, b):
    diff   = a - b
    mean_d = np.mean(diff)
    stat, p = stats.wilcoxon(a, b, alternative="two-sided")
    # effect size r = Z / sqrt(N)
    # scipy doesn't return Z directly; approximate from p
    from scipy.stats import norm
    z = norm.ppf(1 - p/2)
    r = z / np.sqrt(n)
    print(f"\n  {name_a}  vs  {name_b}")
    print(f"    Mean {name_a}: {np.mean(a):.2f}%  ±  {np.std(a):.2f}%")
    print(f"    Mean {name_b}: {np.mean(b):.2f}%  ±  {np.std(b):.2f}%")
    print(f"    Mean difference: {mean_d:+.2f}%")
    print(f"    Wilcoxon W = {stat:.1f},  p = {p:.4f}  {'*' if p<0.05 else '(n.s.)'}")
    print(f"    Effect size r = {r:.3f}  "
          f"({'large' if abs(r)>=0.5 else 'medium' if abs(r)>=0.3 else 'small'})")

report("EEGNet", eegnet, "ANN2SNN", ann2snn)
report("EEGNet", eegnet, "SNN Direct", snn_dir)
report("ANN2SNN", ann2snn, "SNN Direct", snn_dir)

# ── Per-subject summary ─────────────────────────
print("\n" + "=" * 60)
print("  Per-subject differences ")
print("=" * 60)
print(f"  EEGNet  −  ANN2SNN gap:  min={np.min(eegnet-ann2snn):.2f}%  "
      f"max={np.max(eegnet-ann2snn):.2f}%  mean={np.mean(eegnet-ann2snn):.2f}%")

print("\n" + "=" * 60)

stat_ea, p_ea = stats.wilcoxon(eegnet, ann2snn, alternative="two-sided")
from scipy.stats import norm
z_ea = norm.ppf(1 - p_ea/2)
r_ea = z_ea / np.sqrt(n)
sig = "significantly" if p_ea < 0.05 else "not significantly"
print(f"""
A Wilcoxon signed-rank test across the nine subjects confirmed that
the 5.16\\% accuracy gap between EEGNet and ANN2SNN SNN-EEGNet is
{sig} different from zero (W\\,=\\,{stat_ea:.0f}, $p$\\,=\\,{p_ea:.3f},
effect size $r$\\,=\\,{r_ea:.2f}).
""")