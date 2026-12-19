import os
import pytest
import torch
import config
import main_infer_TransMorph
import main_train_sup_TransMorph
import main_train_unsup_TransMorph
from utilities import list_images, read_image

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@needs_gpu
def test_two_stage_training_runs_one_epoch_on_the_dummy_scan(monkeypatch, tmp_path):
    # the dummy scan is both the training and the validation scan
    monkeypatch.setattr(config, "path_project_results", str(tmp_path))
    monkeypatch.setattr(config, "epoch_nr_unsup", 1)
    monkeypatch.setattr(config, "epoch_nr_sup", 1)
    run_unsup = main_train_unsup_TransMorph.main()
    assert any(f.endswith(".pth") for f in os.listdir(run_unsup))
    monkeypatch.setattr(config, "start_time_string_unsup", os.path.basename(run_unsup))
    run_sup = main_train_sup_TransMorph.main()
    assert any(f.endswith(".pth") for f in os.listdir(run_sup))


def test_training_transforms_load_what_the_inference_feeds_the_network():
    scan = config.scans()[0]
    folder = os.path.join(config.path_project_data, scan, config.imagers[0])
    tDRR_path = list_images(os.path.join(folder, "tDRR"))[0]
    tDRR_label_path = os.path.join(folder, "tDRR_label", os.path.basename(tDRR_path))
    pair = {"fixed_image": tDRR_path, "moving_image": os.path.join(folder, "pDRR.mha"),
            "fixed_seg": tDRR_label_path, "moving_seg": os.path.join(folder, "pDRR_label.mha")}
    expected = {key: main_infer_TransMorph.to_tensor(
                    main_infer_TransMorph.scale_intensity(read_image(path)[0]) if key.endswith("image")
                    else read_image(path)[0], "cpu")[0]
                for key, path in pair.items()}
    for transforms, keys in ((main_train_sup_TransMorph.get_val_transforms(), pair),
                             (main_train_unsup_TransMorph.get_val_transforms(), pair),
                             (main_train_unsup_TransMorph.get_train_transforms(), ("fixed_image", "moving_image"))):
        out = transforms(dict(pair))
        for key in keys:
            assert torch.equal(torch.as_tensor(out[key]), expected[key]), key
