"""Does model error just follow how far off the planning CT already was?

Per 4DCT scan, each model's median error is correlated with the discrepancy of the no-motion baseline
(NoRegRef, the frozen pCT mask) at the scan's mid-ventilation phase, the 4DCT phase whose liver centroid lies
closest to the mean liver position:

    same metric (article, Supplementary Figure S3)
        x  NoRegRef 1 - SD (tau = 3 mm), ECD or HD95 at the mid-ventilation phase, mean of the two imagers
        y  the model's 1 - SD, ECD or HD95, median over all frames of the scan
        Spearman rho, Benjamini-Hochberg over the 9 model-metric pairs
    3D centroid shift (article, Results)
        x  |pCT liver centroid - mid-ventilation liver centroid|
        y  the model's CTE3D, median over the phases of the scan
        Spearman rho, Benjamini-Hochberg over the 3 models

Pearson r with a Fisher-z interval is written as well.

Reads  results/analysis/metrics_results.csv and liver_com_triangulation_perphase.csv
Writes results/analysis/correlations_same_metric_midv.csv and correlations_CTE3D_midv_shift.csv
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

BASELINE = "NoRegRef"
MODELS = [m for m in config.models if m != BASELINE]
# metric -> (metrics_results.csv column, use 1 - value)
SAME_METRIC = {
    "1-SD": ("NSD_3mm", True),
    "ECD": ("COMdiff", False),
    "HD95": ("HD95", False),
}
MIN_SCANS = 4  # the Fisher-z interval of the Pearson correlation needs n > 3


def correlate(df):
    """Spearman (primary) + Pearson with Fisher-z CI, per model and metric; BH-FDR over all."""
    rows = []
    for (model, metric), sub in df.groupby(["model", "metric"], sort=False):
        x, y = sub["baseline"].to_numpy(float), sub["error"].to_numpy(float)
        rho, rho_p = stats.spearmanr(x, y)
        r, r_p = stats.pearsonr(x, y)
        n = len(x)
        se = 1.0 / np.sqrt(n - 3)
        lo, hi = np.tanh(np.arctanh(r) - 1.96 * se), np.tanh(np.arctanh(r) + 1.96 * se)
        rows.append(dict(model=model, metric=metric, n=n, spearman_rho=rho, spearman_p=rho_p,
                         pearson_r=r, pearson_ci_low=lo, pearson_ci_high=hi, pearson_p=r_p))
    out = pd.DataFrame(rows)
    for col in ["spearman_p", "pearson_p"]:
        out[col.replace("_p", "_p_fdr")] = multipletests(out[col], method="fdr_bh")[1]
    return out


def midv_phase(tri_df):
    """Per scan, the mid-ventilation phase: the 4DCT phase whose GT liver COM lies closest
    to the scan's mean liver position (Wolthaus et al. 2006). It is set by the 4DCT alone.
    Expects the NoRegRef rows of the triangulation table."""
    d = tri_df.copy()
    com = d[["gt_x", "gt_y", "gt_z"]]
    d["d_mean"] = np.linalg.norm(com.values - com.groupby(d.patient).transform("mean").values,
                                 axis=1)
    return d.loc[d.groupby("patient").d_mean.idxmin()].set_index("patient").phase


def midv_shift(tri_df):
    """Per scan, |pCT liver COM - phase COM| at the scan's mid-ventilation phase.
    Expects the NoRegRef rows of the triangulation table."""
    phase = midv_phase(tri_df)
    d = tri_df.set_index(["patient", "phase"])
    return pd.Series({s: d.err_3d[(s, p)] for s, p in phase.items()})


def frame_phase(case):
    """4DCT phase of a frame: the last '-' field of the tDRR file name (e.g. ...-Phase-30 -> 30)."""
    return int(case.split("-")[-1])


def same_metric_table(metrics_df, midv):
    """Per scan, model and metric: the NoRegRef value at the mid-ventilation phase (`midv`: scan -> phase),
    mean of the two imagers, as baseline and the model's median over all frames of the scan as error."""
    df = metrics_df.copy()
    df["phase"] = df["case"].map(frame_phase)
    for metric, (col, flip) in SAME_METRIC.items():
        df[metric] = 1 - df[col] if flip else df[col]
    nr = df[df["model"] == BASELINE]
    base = nr[nr["phase"] == nr["scan"].map(midv)].groupby("scan")[list(SAME_METRIC)].mean()
    rows = []
    for model in MODELS:
        err = df[df["model"] == model].groupby("scan")[list(SAME_METRIC)].median()
        for metric in SAME_METRIC:
            rows.append(pd.DataFrame({"scan": base.index, "model": model, "metric": metric,
                                      "baseline": base[metric].values,
                                      "error": err[metric].reindex(base.index).values}))
    return pd.concat(rows, ignore_index=True).dropna()


def cte3d_table(tri_df):
    """Per scan and model: the 3D pCT shift at the mid-ventilation phase as baseline and the model's median
    CTE3D over the phases of the scan as error."""
    shift = midv_shift(tri_df[tri_df["model"] == BASELINE])
    rows = []
    for model in MODELS:
        err = tri_df[tri_df["model"] == model].groupby("patient").err_3d.median()
        rows.append(pd.DataFrame({"scan": shift.index, "model": model, "metric": "CTE3D",
                                  "baseline": shift.values, "error": err.reindex(shift.index).values}))
    return pd.concat(rows, ignore_index=True).dropna()


def main():
    metrics_df = pd.read_csv(os.path.join(config.path_results_analysis, "metrics_results.csv"))
    tri_df = pd.read_csv(os.path.join(config.path_results_analysis, "liver_com_triangulation_perphase.csv"))
    midv = midv_phase(tri_df[tri_df["model"] == BASELINE])
    for name, table in (("same_metric_midv", same_metric_table(metrics_df, midv)),
                        ("CTE3D_midv_shift", cte3d_table(tri_df))):
        counts = table.groupby(["model", "metric"]).size()
        for (model, metric), k in counts[counts < MIN_SCANS].items():
            print(f"{model} {metric} ({name}): only {k} scans (< {MIN_SCANS}), skipped")
        table = table.groupby(["model", "metric"], sort=False).filter(lambda g: len(g) >= MIN_SCANS)
        if table.empty:
            print(f"Too few scans (< {MIN_SCANS}) for the {name} correlations; nothing written.")
            continue
        corr = correlate(table)
        corr.to_csv(os.path.join(config.path_results_analysis, f"correlations_{name}.csv"), index=False)
        print(f"\n===== {name}, scan level")
        print(corr[["metric", "model", "n", "spearman_rho", "spearman_p_fdr", "pearson_r",
                    "pearson_p_fdr"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
