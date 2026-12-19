import json
import os
import main_train_nnUNet


def test_convert_dataset_writes_three_channels_and_labels(tmp_path):
    scan = "Dummy-00001-Liver-00"
    assert main_train_nnUNet.convert_dataset([scan], tmp_path) == 6      # 2 imagers x 3 phases
    stem = f"{scan}-XR1-Phase-00"
    for ch in ("0000", "0001", "0002"):                                   # pDRR, pDRR_label, tDRR
        assert os.path.exists(tmp_path / "imagesTr" / f"{stem}_{ch}.mha")
    assert os.path.exists(tmp_path / "labelsTr" / f"{stem}.mha")
    with open(tmp_path / "dataset.json") as f:
        assert json.load(f) == {"channel_names": {"0": "pDRR", "1": "pDRR_label", "2": "tDRR"},
                                "labels": {"background": 0, "LIVER": 1},
                                "numTraining": 6, "file_ending": ".mha"}
