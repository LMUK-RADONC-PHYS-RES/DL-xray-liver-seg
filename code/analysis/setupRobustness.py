"""Set-up error robustness (Supplementary section G, Figure S9): does a rigid shift of the pCT degrade the models?

The pCT was shifted in LR, AP and SI by +-1, +-2, +-5 and +-10 mm, the shifted pDRRs and pDRR_labels were
generated (not part of this release) and every model was run on them. Per shift one run gives a metrics_results.csv
(see README); this script analyses those files.

Per case, the paired difference metric(shift) - metric(0 mm); the three axes and both signs are pooled into one
|shift| level (1, 2, 5, 10 mm). Patient level, the primary result: per-patient medians, a Friedman test over the five
|shift| levels (0, 1, 2, 5, 10 mm) per model and metric, and a Wilcoxon signed-rank test of each shifted level against
0 mm, Holm-adjusted over the 64 tests (4 models x 4 shift magnitudes x 4 metrics).

Reads  results/analysis/metrics_results.csv                          (0 mm)
       results/analysis/robustness/<tag>/metrics_results.csv         (tag = <LR|AP|SI>_<p|m><mag>mm, e.g. SI_p5mm)
Writes results/analysis/setup_robustness_significance.csv and setup_robustness_summary.csv
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import friedmanchisquare, wilcoxon  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

# figure label -> metrics_results.csv column. SD = normalised surface Dice at 3 mm, HD95D = HD95 at the diaphragm,
# ECD = Euclidean centroid distance. SD is not inverted: a negative difference is a degradation.
METRICS = {"SD": "NSD_3mm", "HD95": "HD95", "HD95D": "HD95_diaphragm", "ECD": "COMdiff"}
AXES = ["LR", "AP", "SI"]
MAGNITUDES = [0, 1, 2, 5, 10]
MIN_PATIENTS = 3  # fewer patients: the tests are undefined or meaningless


def tag(axis, shift):
    return f"{axis}_{'m' if shift < 0 else 'p'}{abs(shift)}mm"


def load_levels(root, models=config.models):
    """{magnitude: DataFrame(model, patient, case, axis, sign, <metrics>)}; 0 mm has axis and sign None.

    The 0 mm run is root/metrics_results.csv, a shifted run root/robustness/<tag>/metrics_results.csv.
    Returns None when a run is missing.
    """
    cols = ["model", "patient", "case"] + list(METRICS.values())
    base = pd.read_csv(os.path.join(root, "metrics_results.csv"))[cols]
    levels = {0: base.assign(axis=None, sign=None)}
    for m in MAGNITUDES[1:]:
        parts = []
        for axis in AXES:
            for sign in (-1, 1):
                path = os.path.join(root, "robustness", tag(axis, sign * m), "metrics_results.csv")
                if not os.path.isfile(path):
                    print(f"Missing {path}")
                    return None
                parts.append(pd.read_csv(path)[cols].assign(axis=axis, sign=sign))
        levels[m] = pd.concat(parts, ignore_index=True)
    return {m: df[df.model.isin(models)] for m, df in levels.items()}


def patient_values(levels, model, column, m, patients):
    """Per-patient median of the metric at |shift| = m over the finite values (cases x axes x signs for m > 0)."""
    df = levels[m]
    df = df[(df.model == model) & np.isfinite(df[column])]
    med = df.groupby("patient")[column].median()
    return med.reindex(patients).to_numpy(dtype=float)


def pooled_deltas(levels, model, column, m):
    """Paired per-case differences metric(shift) - metric(0 mm) at |shift| = m, axes and signs pooled."""
    base = levels[0]
    base = base[base.model == model].set_index("case")[column]
    df = levels[m]
    df = df[df.model == model]
    d = df[column].to_numpy(float) - base.reindex(df.case).to_numpy(float)
    return d[np.isfinite(d)]


def signed_rank(a, b):
    """Wilcoxon signed-rank of a against b, tolerating an all-zero difference vector."""
    if np.all(a - b == 0):
        return 0.0, 1.0
    return wilcoxon(a, b)


def run_tests(levels, patients, models=config.models):
    """Friedman per model x metric, Wilcoxon of each shifted level vs 0 mm, Holm over the Wilcoxon family."""
    rows = []
    for name, column in METRICS.items():
        for model in models:
            vals = {m: patient_values(levels, model, column, m, patients) for m in MAGNITUDES}
            stat, p = friedmanchisquare(*[vals[m] for m in MAGNITUDES])
            rows.append({"test": "friedman", "metric": name, "model": model, "shift_mm": np.nan,
                         "n_patients": len(patients), "statistic": stat, "p_raw": p})
            for m in MAGNITUDES[1:]:
                stat, p = signed_rank(vals[m], vals[0])
                rows.append({"test": "wilcoxon", "metric": name, "model": model, "shift_mm": m,
                             "n_patients": len(patients), "statistic": stat, "p_raw": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    fam = out.test == "wilcoxon"
    out.loc[fam, "p_holm"] = multipletests(out.loc[fam, "p_raw"], method="holm")[1]
    return out


def summary(levels, models=config.models):
    """Median (25th, 75th percentile) of the pooled paired differences per model, metric and |shift|."""
    rows = []
    for name, column in METRICS.items():
        for model in models:
            for m in MAGNITUDES[1:]:
                d = pooled_deltas(levels, model, column, m)
                rows.append({"model": model, "metric": name, "shift_mm": m, "n": len(d),
                             "delta_median": np.median(d), "delta_q25": np.percentile(d, 25),
                             "delta_q75": np.percentile(d, 75)})
    return pd.DataFrame(rows)


def main():
    root = config.path_results_analysis
    if not os.path.isfile(os.path.join(root, "metrics_results.csv")):
        print(f"Missing {os.path.join(root, 'metrics_results.csv')}; nothing written.")
        return
    levels = load_levels(root)
    if levels is None:
        print("Incomplete set of shifted runs; nothing written.")
        return
    patients = sorted(set.intersection(*[set(df.patient) for df in levels.values()]))
    if len(patients) < MIN_PATIENTS:
        print(f"Too few patients ({len(patients)} < {MIN_PATIENTS}) for Friedman/Wilcoxon tests; nothing written.")
        return
    models = [m for m in config.models if m in set(levels[0].model)]  # models that have a run
    sig = run_tests(levels, patients, models)
    sig.to_csv(os.path.join(root, "setup_robustness_significance.csv"), index=False)
    summary(levels, models).to_csv(os.path.join(root, "setup_robustness_summary.csv"), index=False)
    print(sig[sig.test == "wilcoxon"].to_string(index=False))


if __name__ == "__main__":
    main()
