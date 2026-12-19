"""Per-metric significance testing of the models, Holm-corrected.

Each patient's frames are summarised by their median, so every metric has one value per patient and
model. Per metric a Friedman omnibus test, then a paired two-sided Wilcoxon signed-rank test per
model pair; the pairwise p-values of each metric are Holm-corrected as one family.

Reads  results/analysis/metrics_results.csv
Writes results/analysis/pairwise_wilcoxon_holm.csv and friedman_per_metric.csv
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

from itertools import combinations  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import friedmanchisquare, wilcoxon  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

# metric -> orientation to lower-is-better
METRICS = [("Dice", lambda s: 1 - s), ("HD95", lambda s: s),
           ("COMdiff", lambda s: s), ("NSD_3mm", lambda s: 1 - s)]
MIN_PATIENTS = 3  # fewer patients: the tests are undefined or meaningless


def blocks(df):
    """Per-patient medians, the four metrics stacked: index = metric|patient, columns = models."""
    stacked = []
    for metric, orient in METRICS:
        wide = df.assign(v=orient(df[metric])).pivot_table(
            index="patient", columns="model", values="v", aggfunc="median")
        wide.index = [f"{metric}|{p}" for p in wide.index]
        stacked.append(wide)
    return pd.concat(stacked).dropna()


def run_tests(stacked, models=config.models):
    """Friedman per metric, Wilcoxon per metric x pair, Holm over the pairs within each metric."""
    friedman, rows = {}, []
    for metric, _ in METRICS:
        wide = stacked[stacked.index.str.startswith(f"{metric}|")][models]
        friedman[metric] = friedmanchisquare(*[wide[c].values for c in models])
        for a, b in combinations(models, 2):
            w, p = wilcoxon(wide[a], wide[b])
            rows.append({"metric": metric, "model_a": a, "model_b": b, "n_patients": len(wide),
                         "W": w, "p_raw": p,
                         # metrics oriented lower-is-better, so < 0 means model_a is better
                         "median_diff_a_minus_b_lower_is_better": np.median(wide[a] - wide[b])})
    pairs = pd.DataFrame(rows)
    pairs["p_holm"] = pairs.groupby("metric")["p_raw"].transform(
        lambda p: multipletests(p, method="holm")[1])
    return friedman, pairs


def main():
    df = pd.read_csv(os.path.join(config.path_results_analysis, "metrics_results.csv"))
    df["patient"] = df["scan"].map(config.patient_of)
    stacked = blocks(df)
    n = stacked.index.str.split("|").str[1].nunique()
    if n < MIN_PATIENTS:
        print(f"Too few patients ({n} < {MIN_PATIENTS}) for Friedman/Wilcoxon tests; nothing written.")
        return
    friedman, pairs = run_tests(stacked)
    pairs.to_csv(os.path.join(config.path_results_analysis, "pairwise_wilcoxon_holm.csv"), index=False)
    pd.DataFrame([{"metric": m, "chi2": r.statistic, "p": r.pvalue} for m, r in friedman.items()]).to_csv(
        os.path.join(config.path_results_analysis, "friedman_per_metric.csv"), index=False)
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
