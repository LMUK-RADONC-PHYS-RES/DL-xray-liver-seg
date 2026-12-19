import numpy as np
from diaphragmOnlyAnalysis import compute_projected_SI_vector, create_line_mask_from_boundary, get_diaphragm_only_mask
from metrics import compute_case_metrics


def _square(r0, c0, size=40, shape=(128, 128)):
    m = np.zeros(shape, np.uint8)
    m[r0:r0 + size, c0:c0 + size] = 1
    return m


def test_identical_labels():
    m = _square(30, 30, 50)
    out = compute_case_metrics(m, m, pixel_spacing=0.5, si_vector=np.array([1.0, 0.0]))
    assert out["Dice"] == 1 and out["COMdiff"] == 0 and out["HD95"] == 0 and out["NSD_3mm"] == 1


def test_shifted_square_COMdiff_in_mm():
    out = compute_case_metrics(_square(30, 34), _square(30, 30), pixel_spacing=0.5, si_vector=np.array([1.0, 0.0]))
    assert np.isclose(out["COMdiff"], 2.0) and np.isclose(out["Dice"], 36 / 40)


def test_projected_SI_vector_is_minus_P_column_1_swapped_and_normalised():
    # P @ [0,0,0,0] - P @ [0,1,0,0] = -P[:, 1], then [v[1], v[0]], normalised
    P = np.array([[1.0, 3.0, 0, 0], [0, 4.0, 1.0, 0], [0, 0, 0, 1.0]])
    assert np.allclose(compute_projected_SI_vector(P), [-4 / 5, -3 / 5])


def test_diaphragm_only_mask_is_smaller_than_the_label():
    m = _square(40, 40, 50)
    d = get_diaphragm_only_mask(m, np.array([1.0, 0.0]))
    assert d.dtype == np.uint8 and 0 < d.sum() < m.sum()


def test_line_mask_from_a_single_point_does_not_crash():
    # one envelope point: no segment is drawn, only the circle at the vertex (radius 2, 8 px)
    m = create_line_mask_from_boundary(np.array([[20.4, 30.6]]), (64, 64))
    assert m.dtype == np.uint8 and m.sum() == 8
    assert create_line_mask_from_boundary(np.array([]), (64, 64)).sum() == 0
