"""Input-channel ablation of nnU-Net (Supplementary B, Figure S8).

Four nnU-Net variants (config.nnUNet_variants) that differ only in their input channels: 1ch (tDRR), 2ch pDRR (pDRR,
tDRR), 2ch pCT-liver (pDRR_label, tDRR) and the deployed 3ch model (pDRR, pDRR_label, tDRR). The frames are paired
across the variants, and the article's five metrics are compared: DSC, SD, HD95, HD95D and ECD.

Statistics at two levels:
  case level     Friedman test over the four variants per metric on the paired frames, then post-hoc Nemenyi on the
                 Friedman mean ranks. This is the test the supplement quotes.
  patient level  per-patient medians, Friedman test, and a two-sided Wilcoxon signed-rank test of each reduced variant
                 against the 3ch model, Holm-corrected over the 15 tests (3 variants x 5 metrics).
The frames are phases x imagers within patients, so the case-level p-values are anticonservative; the patient level
is the statistically sounder one.

The Nemenyi p-values are computed as in the article (scikit-posthocs posthoc_nemenyi_friedman), with the statsmodels
approximation psturng of the studentized range distribution; its p-values are bounded to [0.001, 0.9].

Reads  results/analysis/metrics_results.csv (rows of the four variants)
Writes results/analysis/ablation_summary.csv and ablation_statistics.csv
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

from itertools import combinations  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import friedmanchisquare, rankdata, wilcoxon  # noqa: E402
from statsmodels.stats.libqsturng import psturng  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

VARIANTS = list(config.nnUNet_variants)  # 1ch, 2ch pDRR, 2ch pCT-liver, 3ch
REFERENCE = 'nnU-Net'  # the deployed 3ch model; the paired differences are taken against it
# (metrics_results.csv column, the article's name)
METRICS = [('Dice', 'DSC'), ('NSD_3mm', 'SD'), ('HD95', 'HD95'), ('HD95_diaphragm', 'HD95D'), ('COMdiff', 'ECD')]
MIN_PATIENTS = 3  # fewer patients: the tests are undefined or meaningless


def nemenyi_friedman(x):
    """Nemenyi test on the Friedman mean ranks of x (blocks x groups): q statistic and p-value of every group pair.

    q_ij = |R_i - R_j| / sqrt(k (k + 1) / (6 n)) * sqrt(2), p_ij = P(Q > q_ij) for the studentized range Q of k
    groups and infinite degrees of freedom (Demsar 2006), as scikit-posthocs posthoc_nemenyi_friedman.
    """
    n, k = x.shape
    ranks = rankdata(x, axis=1).mean(axis=0)
    q = np.abs(ranks[:, None] - ranks[None, :]) / np.sqrt(k * (k + 1) / (6 * n)) * np.sqrt(2)
    return q, psturng(q, k, np.inf)


def quartiles(values):
    return np.median(values), np.percentile(values, 25), np.percentile(values, 75)


def paired(df):
    """{metric column: frames x variants table} over the frames with every metric of every variant, and their patients."""
    wide = {m: df.pivot(index='case', columns='model', values=m)[VARIANTS].dropna() for m, _ in METRICS}
    cases = sorted(set.intersection(*(set(w.index) for w in wide.values())))
    patient = df.drop_duplicates('case').set_index('case').loc[cases, 'patient']
    return {m: w.loc[cases] for m, w in wide.items()}, patient


def summary(wide, patient):
    rows = []
    for variant in VARIANTS:
        for m, name in METRICS:
            values = wide[m][variant]
            delta = values - wide[m][REFERENCE]
            per_patient = values.groupby(patient).median()
            rows.append(dict(zip(['variant', 'metric', 'median', 'q25', 'q75', 'mean', 'n'],
                                 [variant, name, *quartiles(values), values.mean(), len(values)])) |
                        dict(zip(['delta_median', 'delta_q25', 'delta_q75'], quartiles(delta))) |
                        dict(zip(['patient_median', 'patient_q25', 'patient_q75', 'n_patients'],
                                 [*quartiles(per_patient), len(per_patient)])))
    return pd.DataFrame(rows)


def statistics(wide, patient):
    """One row per test, both levels; the Holm correction runs over the patient-level Wilcoxon tests of all metrics."""
    rows = []
    blank = dict(statistic=np.nan, p_value=np.nan, delta_median=np.nan, delta_q25=np.nan, delta_q75=np.nan)
    for m, name in METRICS:
        cases = wide[m][VARIANTS]
        res = friedmanchisquare(*[cases[v] for v in VARIANTS])
        rows.append(blank | dict(level='case', metric=name, test='friedman', comparison='all four variants',
                                 n=len(cases), statistic=res.statistic, p_value=res.pvalue))
        q, p = nemenyi_friedman(cases.values)
        for i, j in combinations(range(len(VARIANTS)), 2):
            a, b = VARIANTS[i], VARIANTS[j]
            rows.append(dict(level='case', metric=name, test='nemenyi', comparison=f'{a} vs {b}', n=len(cases),
                             statistic=q[i, j], p_value=p[i, j]) |
                        dict(zip(['delta_median', 'delta_q25', 'delta_q75'], quartiles(cases[a] - cases[b]))))

        patients = cases.groupby(patient).median()
        res = friedmanchisquare(*[patients[v] for v in VARIANTS])
        rows.append(blank | dict(level='patient', metric=name, test='friedman', comparison='all four variants',
                                 n=len(patients), statistic=res.statistic, p_value=res.pvalue))
        for v in VARIANTS:
            if v != REFERENCE:
                res = wilcoxon(patients[v], patients[REFERENCE])
                rows.append(dict(level='patient', metric=name, test='wilcoxon', comparison=f'{v} vs {REFERENCE}',
                                 n=len(patients), statistic=res.statistic, p_value=res.pvalue) |
                            dict(zip(['delta_median', 'delta_q25', 'delta_q75'],
                                     quartiles(patients[v] - patients[REFERENCE]))))
    out = pd.DataFrame(rows)
    family = out.test == 'wilcoxon'
    out.loc[family, 'p_holm'] = multipletests(out.loc[family, 'p_value'], method='holm')[1]
    return out[['level', 'metric', 'test', 'comparison', 'n', 'statistic', 'p_value', 'p_holm',
                'delta_median', 'delta_q25', 'delta_q75']]


def main():
    df = pd.read_csv(os.path.join(config.path_results_analysis, 'metrics_results.csv'))
    df = df[df.model.isin(VARIANTS)]
    wide, patient = paired(df) if set(df.model) == set(VARIANTS) else ({}, pd.Series(dtype=str))
    if patient.nunique() < MIN_PATIENTS:
        print(f'Too few patients ({patient.nunique()} < {MIN_PATIENTS}) with paired cases of all four variants '
              f'for the ablation statistics; nothing written.')
        return
    print(f'{len(patient)} paired cases from {patient.nunique()} patients')
    summary(wide, patient).to_csv(os.path.join(config.path_results_analysis, 'ablation_summary.csv'), index=False)
    stats = statistics(wide, patient)
    stats.to_csv(os.path.join(config.path_results_analysis, 'ablation_statistics.csv'), index=False)
    print(stats.to_string(index=False))


if __name__ == '__main__':
    main()
