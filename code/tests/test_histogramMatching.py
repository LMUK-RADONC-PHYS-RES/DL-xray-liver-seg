import numpy as np
from histogramMatching import fast_smooth_adaptive_match


def test_matching_an_image_to_itself_is_near_identity():
    img = np.random.default_rng(0).normal(200, 40, (96, 96)).astype(np.float32)
    assert np.abs(fast_smooth_adaptive_match(img, img) - img).mean() < 0.02 * img.std()


def test_matching_moves_intensities_to_the_reference():
    rng = np.random.default_rng(1)
    out = fast_smooth_adaptive_match(rng.normal(0, 1, (96, 96)).astype(np.float32),
                                     rng.normal(300, 20, (96, 96)).astype(np.float32))
    assert abs(out.mean() - 300) < 5 and abs(out.std() - 20) < 5
