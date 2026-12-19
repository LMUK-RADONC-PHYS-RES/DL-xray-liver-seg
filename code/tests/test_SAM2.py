import os
import numpy as np
import pytest
import torch
import config
import main_infer_SAM2

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.path.exists(config.path_weights_SAM2)),
                                reason="needs CUDA and the SAM2 checkpoint")


def test_static_sequence_keeps_the_prompt():
    img = np.zeros((256, 256), np.float32)
    img[64:192, 64:192] = 300
    label = (img > 0).astype(np.uint8)
    predictor = main_infer_SAM2.load_model(config.path_weights_SAM2, config.model_cfg_SAM2, config.device)
    out = main_infer_SAM2.predict(predictor, img, label, [img, img])
    assert len(out) == 2
    for m in out:
        assert m.dtype == np.uint8 and 2 * (m & label).sum() / (m.sum() + label.sum()) > 0.9
