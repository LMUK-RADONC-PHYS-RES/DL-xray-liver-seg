import numpy as np
import torch
import config_TransMorph
import main_infer_TransMorph
from TransMorph import TransMorph


def test_predict_returns_binary_label_in_input_layout(tmp_path):
    torch.save(TransMorph(config_TransMorph.get_2DTransMorph_config()).state_dict(), tmp_path / "w.pth")
    model = main_infer_TransMorph.load_model(tmp_path / "w.pth", torch.device("cpu"))
    rng = np.random.default_rng(0)
    pDRR = rng.uniform(0, 420, (768, 768)).astype(np.float32)
    label = np.zeros((768, 768), np.uint8)
    label[100:300, 200:500] = 1
    out = main_infer_TransMorph.predict(model, pDRR, label, pDRR, torch.device("cpu"))
    assert out.shape == (768, 768) and out.dtype == np.uint8 and set(np.unique(out)) <= {0, 1}
    assert np.array_equal(out, label)
