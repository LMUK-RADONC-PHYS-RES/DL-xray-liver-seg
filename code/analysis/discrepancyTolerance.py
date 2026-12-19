"""How much planning-CT discrepancy can a model tolerate before its error exceeds 5 mm?
(article, Supplementary Section F, Table S3)

One point per 4DCT scan. y is the model's median error over the scan: the ECD over all frames (both imagers) or the
CTE3D over the phases. x is the NoRegRef discrepancy at the scan's mid-ventilation phase, one of

    HD95   mean of the two imagers
    SD     surface Dice (tau = 3 mm), mean of the two imagers; regressed as 1 - SD, so that larger = worse
    shift  |pCT liver centroid - mid-ventilation liver centroid| (3D)

For each model, error and x a linear quantile regression y = a + b x is fitted at the 50th, 75th and 90th percentile.
The tolerated discrepancy is x* = (5 mm - a) / b. Where the fit does not reach 5 mm inside the observed range of x,
the most extreme observed value is given as a bound instead: ">" if the error stays below 5 mm even at the largest
discrepancy, "<" if it exceeds 5 mm already at the smallest (for SD, which is reported as SD = 1 - x, the signs swap).

Reads  results/analysis/metrics_results.csv and liver_com_triangulation_perphase.csv
Writes results/analysis/discrepancy_tolerance.csv, one row per (error, x, model, percentile)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

from baselineDiscrepancyCorrelation import BASELINE, MODELS, frame_phase, midv_phase, midv_shift  # noqa: E402

MARGIN_MM = 5
QS = [0.5, 0.75, 0.9]
MIN_SCANS = 4
# x -> (NoRegRef column, use 1 - value, reported as 1 - x*)
X = {"HD95": ("HD95", False), "SD": ("NSD_3mm", True), "shift": (None, False)}
ERRORS = ["ECD", "CTE3D"]


def scan_x(metrics_df, tri_df):
    """Per scan: NoRegRef HD95, 1 - SD (mean of the two imagers) and 3D centroid shift at the mid-ventilation phase."""
    nr_tri = tri_df[tri_df["model"] == BASELINE]
    midv = midv_phase(nr_tri)
    nr = metrics_df[metrics_df["model"] == BASELINE].copy()
    nr["phase"] = nr["case"].map(frame_phase)
    x = pd.DataFrame(index=sorted(midv.index))
    for name, (col, flip) in X.items():
        if col is not None:
            v = 1 - nr[col] if flip else nr[col]
            per_phase = v.groupby([nr["scan"], nr["phase"]]).mean()
            x[name] = pd.Series({s: per_phase.get((s, p), np.nan) for s, p in midv.items()})
    x["shift"] = midv_shift(nr_tri)
    return x


def scan_errors(metrics_df, tri_df):
    """Per model and scan: median ECD over frames and median CTE3D over phases."""
    rows = []
    for model in MODELS:
        ecd = metrics_df[metrics_df["model"] == model].groupby("scan").COMdiff.median()
        cte = tri_df[tri_df["model"] == model].groupby("patient").err_3d.median()
        for error, s in (("ECD", ecd), ("CTE3D", cte)):
            rows.append(pd.DataFrame({"scan": s.index, "model": model, "error": error, "e": s.values}))
    return pd.concat(rows, ignore_index=True)


def tolerance(a, b, x_min, x_max, flip=False):
    """(x*, reported value, bound flag) of the line a + b x reaching the margin, as in Table S3. `flip`: x = 1 - SD."""
    x_star = (MARGIN_MM - a) / b if b != 0 else np.nan
    show = (lambda v: 1 - v) if flip else (lambda v: v)
    above, below = ("<", ">") if flip else (">", "<")
    if b <= 0:  # a flat or falling line never crosses upward: above the margin everywhere or never
        return x_star, *((show(x_min), below) if a > MARGIN_MM else (show(x_max), above))
    if x_star > x_max:
        return x_star, show(x_max), above
    if x_star < x_min:
        return x_star, show(x_min), below
    return x_star, show(x_star), ""


def cutoffs(df):
    """Quantile regressions per (error, x, model) of the scan table (scan, model, error, e, x columns)."""
    rows = []
    for (error, model), d in df.groupby(["error", "model"], sort=False):
        for x, (_, flip) in X.items():
            d_x = d.dropna(subset=[x])
            for q in QS:
                a, b = smf.quantreg(f"e ~ {x}", d_x).fit(q=q, max_iter=10000).params
                x_min, x_max = d_x[x].min(), d_x[x].max()
                x_star, value, bound = tolerance(a, b, x_min, x_max, flip)
                rows.append(dict(error=error, x=x, model=model, percentile=round(100 * q), n=len(d_x), a=a, b=b,
                                 x_star=x_star, x_min=x_min, x_max=x_max, bound=bound, tolerated=value))
    return pd.DataFrame(rows)


def main():
    metrics_df = pd.read_csv(os.path.join(config.path_results_analysis, "metrics_results.csv"))
    tri_df = pd.read_csv(os.path.join(config.path_results_analysis, "liver_com_triangulation_perphase.csv"))
    df = scan_errors(metrics_df, tri_df).join(scan_x(metrics_df, tri_df), on="scan", how="inner")
    if df.groupby(["error", "model"]).scan.nunique().min() < MIN_SCANS:
        print(f"Too few scans (< {MIN_SCANS}) for the discrepancy tolerance; nothing written.")
        return
    cut = cutoffs(df)
    cut.to_csv(os.path.join(config.path_results_analysis, "discrepancy_tolerance.csv"), index=False)
    cut["cell"] = cut.bound + cut.tolerated.map("{:.2f}".format)
    print(f"\n===== largest tolerated NoRegRef discrepancy (error < {MARGIN_MM} mm), x = HD95 [mm], SD [-], shift [mm]")
    print(cut.pivot_table(index=["error", "x", "model"], columns="percentile", values="cell", aggfunc="first",
                          sort=False).to_string())


if __name__ == "__main__":
    main()
