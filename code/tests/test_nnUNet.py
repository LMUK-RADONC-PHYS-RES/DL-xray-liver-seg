from custom_nnUNet_predictor import CustomnnUNetPredictor


def test_predictor_settings_match_the_article():
    p = CustomnnUNetPredictor(device="cpu")
    assert p.use_mirroring is False                     # no test-time augmentation
    assert p.tile_step_size == 0.5 and p.use_gaussian is True
