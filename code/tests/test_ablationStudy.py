import json
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, norm

import config
import ablationStudy
import main_infer_nnUNet
import main_train_nnUNet
from utilities import read_image

SCAN = "Dummy-00001-Liver-00"


def test_default_variant_is_the_deployed_3_channel_model():
    assert config.nnUNet_variant == "nnU-Net"
    dataset, channels = config.nnUNet_variants["nnU-Net"]
    assert dataset == "Dataset602_DRR-4DCT-3-channel-combined-768-largeDataset"
    assert channels == ["pDRR", "pDRR_label", "tDRR"]
    assert main_train_nnUNet.DATASET == dataset and main_train_nnUNet.DATASET_ID == "602"


def test_convert_dataset_writes_the_variant_channels_in_order(tmp_path):
    assert main_train_nnUNet.convert_dataset([SCAN], tmp_path, ["pDRR_label", "tDRR"]) == 6
    stem = f"{SCAN}-XR1-Phase-00"
    folder = os.path.join(config.path_project_data, SCAN, "XR1")
    with open(tmp_path / "imagesTr" / f"{stem}_0000.mha", "rb") as f, open(f"{folder}/pDRR_label.mha", "rb") as g:
        assert f.read() == g.read()
    with open(tmp_path / "imagesTr" / f"{stem}_0001.mha", "rb") as f, open(f"{folder}/tDRR/Phase-00.mha", "rb") as g:
        assert f.read() == g.read()
    assert not os.path.exists(tmp_path / "imagesTr" / f"{stem}_0002.mha")
    with open(tmp_path / "dataset.json") as f:
        assert json.load(f)["channel_names"] == {"0": "pDRR_label", "1": "tDRR"}


def test_variant_plans_change_only_the_per_channel_entries():
    plans_path = os.path.join(config.path_weights_nnUNet, "plans.json")
    props = {"0": {"mean": 1.0}}
    plans = main_train_nnUNet.variant_plans(plans_path, "Dataset603_x", {"foreground_intensity_properties_per_channel": props})
    with open(plans_path) as f:
        ref = json.load(f)
    assert plans["dataset_name"] == "Dataset603_x" and plans["foreground_intensity_properties_per_channel"] == props
    assert plans["configurations"]["2d"]["normalization_schemes"] == ["ZScoreNormalization"]
    assert plans["configurations"]["2d"]["use_mask_for_norm"] == [False]
    for key in ("batch_size", "patch_size", "spacing", "architecture"):
        assert plans["configurations"]["2d"][key] == ref["configurations"]["2d"][key]


def _run_inference(monkeypatch, tmp_path, variant):
    """main_infer_nnUNet.main() with a stub network: returns the channel files and the output folders used."""
    calls, loaded = [], []
    monkeypatch.setattr(config, "nnUNet_variant", variant)
    monkeypatch.setattr(config, "path_results_inference", str(tmp_path))
    monkeypatch.setattr(config, "scans", lambda: [SCAN])
    monkeypatch.setattr(main_infer_nnUNet, "load_model", lambda folder, device: loaded.append(folder))

    def predict(predictor, paths, tDRR=None):
        calls.append(paths)
        return np.zeros(read_image(paths[-1])[0].shape, np.uint8)
    monkeypatch.setattr(main_infer_nnUNet, "predict", predict)
    main_infer_nnUNet.main()
    return calls, loaded, sorted(os.listdir(tmp_path))


def test_inference_default_uses_the_three_channels_and_the_paper_weights(monkeypatch, tmp_path):
    calls, loaded, folders = _run_inference(monkeypatch, tmp_path, "nnU-Net")
    folder = os.path.join(config.path_project_data, SCAN, "XR1")
    assert calls[0] == [f"{folder}/pDRR.mha", f"{folder}/pDRR_label.mha", f"{folder}/tDRR/Phase-00.mha"]
    assert loaded == [config.path_weights_nnUNet] and folders == ["nnU-Net"]


def test_inference_variant_uses_its_channels_weights_and_folder(monkeypatch, tmp_path):
    calls, loaded, folders = _run_inference(monkeypatch, tmp_path, "nnU-Net-1ch")
    folder = os.path.join(config.path_project_data, SCAN, "XR1")
    assert calls[0] == [f"{folder}/tDRR/Phase-00.mha"] and len(calls) == 6
    assert "Dataset603_DRR-4DCT-1-channel-combined-768-largeDataset" in loaded[0] and folders == ["nnU-Net-1ch"]


def test_nemenyi_two_groups_equals_the_normal_closed_form():
    # k = 2: q = |R1 - R2| sqrt(2 n), and the studentized range of 2 normals gives p = 2 (1 - Phi(q / sqrt(2)))
    x = np.array([[1, 2], [3, 5], [0, 4], [2, 9]], float)  # group 2 always higher: mean ranks 1 and 2
    q, p = ablationStudy.nemenyi_friedman(x)
    assert np.isclose(q[0, 1], 2 * np.sqrt(2))
    assert abs(p[0, 1] - 2 * norm.sf(2.0)) < 2e-3  # psturng approximates the exact 0.0455


def test_nemenyi_three_groups_hand_computed_q():
    # n = 3 blocks, k = 3 groups, ranks (1, 2, 3) in every block: q_13 = 2 / sqrt(3 * 4 / 18) * sqrt(2) = 2 sqrt(3)
    x = np.array([[1, 2, 3], [10, 20, 30], [0.1, 0.5, 0.9]])
    q, p = ablationStudy.nemenyi_friedman(x)
    assert np.isclose(q[0, 2], 2 * np.sqrt(3)) and np.isclose(q[0, 1], np.sqrt(3))
    assert p[0, 2] < p[0, 1] < 1 and np.allclose(q, q.T)


def _frames(n_patients, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        for f in range(4):
            for v, s in zip(ablationStudy.VARIANTS, [3, 3, 1, 0]):
                rows.append(dict(model=v, patient=f"C-{p:05d}", scan=f"C-{p:05d}-Liver-00", imager="XR1",
                                 case=f"C-{p:05d}-Liver-00-XR1-Phase-{f}0", Dice=0.95 - s / 100 + rng.normal(0, .01),
                                 HD95=6 + s + rng.normal(0, 1), COMdiff=2 + s + rng.normal(0, .5),
                                 NSD_3mm=0.8 - s / 20 + rng.normal(0, .02), HD95_diaphragm=4 + s + rng.normal(0, 1)))
    return pd.DataFrame(rows)


def test_statistics_friedman_and_holm_over_the_15_wilcoxon_tests():
    wide, patient = ablationStudy.paired(_frames(8))
    stats = ablationStudy.statistics(wide, patient)
    assert len(stats) == 5 * (1 + 6 + 1 + 3)
    row = stats[(stats.level == "case") & (stats.metric == "HD95") & (stats.test == "friedman")].iloc[0]
    assert np.isclose(row.p_value, friedmanchisquare(*[wide["HD95"][v] for v in ablationStudy.VARIANTS]).pvalue)
    w = stats[stats.test == "wilcoxon"]
    assert len(w) == 15 and stats.p_holm.notna().sum() == 15 and (w.p_holm >= w.p_value).all()
    assert np.isclose(w.p_holm.min(), min(1, w.p_value.min() * 15))


def test_main_writes_nothing_with_too_few_patients(monkeypatch, tmp_path, capsys):
    _frames(2).to_csv(tmp_path / "metrics_results.csv", index=False)
    monkeypatch.setattr(config, "path_results_analysis", str(tmp_path))
    ablationStudy.main()
    assert "Too few" in capsys.readouterr().out and sorted(os.listdir(tmp_path)) == ["metrics_results.csv"]


def test_main_writes_summary_and_statistics(monkeypatch, tmp_path):
    _frames(5).to_csv(tmp_path / "metrics_results.csv", index=False)
    monkeypatch.setattr(config, "path_results_analysis", str(tmp_path))
    ablationStudy.main()
    summary = pd.read_csv(tmp_path / "ablation_summary.csv")
    assert len(summary) == 20 and (summary[summary.variant == "nnU-Net"].delta_median == 0).all()
    assert len(pd.read_csv(tmp_path / "ablation_statistics.csv")) == 55
