"""
14_equivalence_tost.py -- paired equivalence test (TOST) of ANN2SNN (T=64) against its source ANN.

Unit of analysis: subject (n=9). Difference d_i = ANN2SNN_i - ANN_i, in accuracy points.
Equivalence is declared at margin delta if BOTH one-sided t-tests reject
H0: mean(d) <= -delta   and   H0: mean(d) >= +delta.   Equivalent to the 90% CI lying inside (-delta, +delta).

Per-subject accuracies are copied from Tables tab:loso and tab:crosssession in revision_patches.tex.
Run:  python 14_equivalence_tost.py
"""
import json
import numpy as np
from scipy import stats

DATA = {
    "cross_session": dict(
        ann=[72.60, 30.74, 83.39, 37.79, 25.38, 41.20, 59.57, 76.09, 75.86],
        snn=[70.46, 29.96, 82.33, 37.79, 26.89, 38.95, 61.70, 74.64, 74.48]),
    "loso": dict(
        ann=[61.99, 29.53, 57.40, 39.85, 26.91, 29.21, 31.80, 63.04, 52.53],
        snn=[62.36, 30.31, 54.87, 40.22, 27.35, 31.09, 30.74, 60.31, 54.43]),
}
MARGINS = [1.0, 1.5, 2.0, 2.5, 3.0]
N_TEST_TRIALS, ACC = 257, 0.55   # typical per-subject test size and accuracy, for the binomial SE reference

out = {}
for name, d in DATA.items():
    diff = np.array(d["snn"]) - np.array(d["ann"])
    n = len(diff); m = diff.mean(); sd = diff.std(ddof=1); se = sd / np.sqrt(n)
    lo, hi = stats.t.interval(0.90, n - 1, loc=m, scale=se)
    res = dict(n=n, mean_diff=round(m, 2), sd_diff=round(sd, 2), ci90=[round(lo, 2), round(hi, 2)],
               max_abs_subject_gap=round(float(np.abs(diff).max()), 2), tost_p={})
    for dl in MARGINS:
        p_lower = 1 - stats.t.cdf((m + dl) / se, n - 1)   # H0: mean <= -dl
        p_upper = stats.t.cdf((m - dl) / se, n - 1)       # H0: mean >= +dl
        res["tost_p"][str(dl)] = round(float(max(p_lower, p_upper)), 4)
    out[name] = res
    print(f"{name}: mean diff {m:+.2f}, SD {sd:.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}], largest single-subject gap {np.abs(diff).max():.2f}")
    for dl in MARGINS:
        print(f"    margin +/-{dl:.1f} points: TOST p = {res['tost_p'][str(dl)]:.4f}")

se_bin = 100 * np.sqrt(ACC * (1 - ACC) / N_TEST_TRIALS)
out["binomial_se_single_subject_points"] = round(float(se_bin), 2)
print(f"reference: binomial SE of one subject's accuracy at {ACC:.0%}, n={N_TEST_TRIALS}: {se_bin:.2f} points")
json.dump(out, open("equivalence_tost.json", "w"), indent=2)
