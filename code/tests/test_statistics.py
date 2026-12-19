import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
from baselineDiscrepancyCorrelation import correlate, midv_phase, same_metric_table
from perMetricWilcoxonHolm import blocks, run_tests


def _frames(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(12):
        for model, s in [("A", 0.0), ("B", 0.5), ("C", 1.0)]:
            for f in range(4):
                rows.append(dict(patient=f"p{p}", model=model, Dice=0.9 - s / 10 + rng.normal(0, .01),
                                 HD95=5 + s + rng.normal(0, .3), COMdiff=2 + s + rng.normal(0, .3),
                                 NSD_3mm=0.8 - s / 10 + rng.normal(0, .01)))
    return pd.DataFrame(rows)


def test_pairwise_p_equals_direct_wilcoxon_on_patient_medians():
    df = _frames()
    friedman, pairs = run_tests(blocks(df), models=["A", "B", "C"])
    med = df.groupby(["patient", "model"]).HD95.median().unstack()
    row = pairs[(pairs.metric == "HD95") & (pairs.model_a == "A") & (pairs.model_b == "B")].iloc[0]
    assert np.isclose(row.p_raw, wilcoxon(med["A"], med["B"]).pvalue)
    assert (pairs.p_holm >= pairs.p_raw).all() and set(friedman) == {"Dice", "HD95", "COMdiff", "NSD_3mm"}


def test_correlate_matches_scipy_and_bh_over_all_rows():
    rng = np.random.default_rng(1)
    x = rng.normal(size=30)
    y = x + rng.normal(0, .5, 30)
    df = pd.concat([pd.DataFrame(dict(model="A", metric="ECD", baseline=x, error=y)),
                    pd.DataFrame(dict(model="A", metric="CTE3D", baseline=x, error=rng.normal(size=30)))])
    out = correlate(df)
    assert np.isclose(out.spearman_rho[0], spearmanr(x, y)[0])
    assert np.allclose(out.spearman_p_fdr, multipletests(out.spearman_p, method="fdr_bh")[1])


def test_midv_phase_is_the_phase_closest_to_the_mean_position():
    d = pd.DataFrame(dict(patient="s", phase=[0, 50, 20], gt_x=[0.0, 10.0, 4.0], gt_y=0.0, gt_z=0.0))
    assert midv_phase(d)["s"] == 20


def test_same_metric_table_uses_the_midv_phase_mean_and_the_model_median():
    rows = []
    for model, offset in [("NoRegRef", 0.0), ("nnU-Net", 10.0)]:
        for phase in (0, 20):
            for i, imager in enumerate(("XR1", "XR2")):
                v = offset + phase + i  # NoRegRef at phase 20: 20 (XR1), 21 (XR2)
                rows.append(dict(model=model, scan="s", imager=imager, case=f"s-{imager}-Phase-{phase:02d}",
                                 NSD_3mm=v / 100, COMdiff=v, HD95=2 * v))
    out = same_metric_table(pd.DataFrame(rows), pd.Series({"s": 20})).set_index(["model", "metric"])
    ecd = out.loc[("nnU-Net", "ECD")]
    assert np.isclose(ecd.baseline, 20.5) and np.isclose(ecd.error, np.median([10, 11, 30, 31]))
    assert np.isclose(out.loc[("nnU-Net", "1-SD")].baseline, 1 - 0.205)
