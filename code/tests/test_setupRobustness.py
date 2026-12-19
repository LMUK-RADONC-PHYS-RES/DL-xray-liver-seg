import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config
import setupRobustness as sr


def _run(rng, shift_effect, patients=8, frames=3):
    rows = []
    for p in range(patients):
        for f in range(frames):
            rows.append(dict(model="nnU-Net", patient=f"c-{p:05d}", case=f"c-{p:05d}-x-0-XR1-Phase-{f}",
                             NSD_3mm=0.8 + rng.normal(0, .01), HD95=5 + rng.normal(0, .3),
                             HD95_diaphragm=4 + rng.normal(0, .3), COMdiff=2 + rng.normal(0, .3)))
    df = pd.DataFrame(rows)
    return df


def _write_all(root, rng):
    base = _run(rng, 0)
    base.to_csv(os.path.join(root, "metrics_results.csv"), index=False)
    for m in sr.MAGNITUDES[1:]:
        for axis in sr.AXES:
            for sign in (-1, 1):
                d = base.copy()
                d["HD95"] = d["HD95"] + 0.1 * m + rng.normal(0, 0.01, len(d))
                folder = os.path.join(root, "robustness", sr.tag(axis, sign * m))
                os.makedirs(folder)
                d.to_csv(os.path.join(folder, "metrics_results.csv"), index=False)
    return base


def test_pooling_of_axes_and_signs_and_holm_over_the_family(tmp_path):
    root = str(tmp_path)
    base = _write_all(root, np.random.default_rng(0))
    levels = sr.load_levels(root, models=["nnU-Net"])
    assert len(levels[5]) == 6 * len(base)  # 3 axes x 2 signs pooled into one |shift| level
    assert len(levels[0]) == len(base)
    patients = sorted(set(base.patient))

    d = sr.pooled_deltas(levels, "nnU-Net", "HD95", 5)
    assert len(d) == 6 * len(base) and abs(np.median(d) - 0.5) < 0.05
    med0 = base.groupby("patient").HD95.median().reindex(patients).to_numpy()
    med5 = levels[5].groupby("patient").HD95.median().reindex(patients).to_numpy()
    np.testing.assert_allclose(sr.patient_values(levels, "nnU-Net", "HD95", 5, patients), med5)

    sig = sr.run_tests(levels, patients, models=["nnU-Net"])
    w = sig[(sig.test == "wilcoxon") & (sig.metric == "HD95") & (sig.shift_mm == 5)].iloc[0]
    assert np.isclose(w.p_raw, wilcoxon(med5, med0).pvalue) and w.n_patients == 8
    fam = sig[sig.test == "wilcoxon"]
    assert len(fam) == 16 and (fam.p_holm >= fam.p_raw).all()
    # Holm: the smallest raw p is multiplied by the family size
    assert np.isclose(fam.p_holm.min(), min(1.0, fam.p_raw.min() * 16))
    assert sig[sig.test == "friedman"].p_holm.isna().all()


def test_too_few_patients_writes_nothing(tmp_path, monkeypatch, capsys):
    root = str(tmp_path)
    base = _write_all(root, np.random.default_rng(1))
    keep = sorted(set(base.patient))[:2]
    for dirpath, _, files in os.walk(root):
        for f in files:
            path = os.path.join(dirpath, f)
            df = pd.read_csv(path)
            df[df.patient.isin(keep)].to_csv(path, index=False)
    monkeypatch.setattr(config, "path_results_analysis", root)
    sr.main()
    assert "Too few" in capsys.readouterr().out
    assert not os.path.exists(os.path.join(root, "setup_robustness_significance.csv"))


def test_main_writes_both_files(tmp_path, monkeypatch):
    root = str(tmp_path)
    _write_all(root, np.random.default_rng(2))
    monkeypatch.setattr(config, "path_results_analysis", root)
    sr.main()
    summ = pd.read_csv(os.path.join(root, "setup_robustness_summary.csv"))
    assert os.path.exists(os.path.join(root, "setup_robustness_significance.csv"))
    assert (summ.model == "nnU-Net").all() and len(summ) == 16
    assert set(summ.columns) >= {"model", "metric", "shift_mm", "n", "delta_median"}
