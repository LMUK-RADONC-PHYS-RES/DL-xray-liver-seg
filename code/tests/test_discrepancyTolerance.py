import os
import sys

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for sub in ("", "inference", "training", "analysis"):
    sys.path.insert(0, os.path.join(CODE, sub))
import config  # noqa: E402,F401  (adds auxiliary/ and models/)
import numpy as np
import pandas as pd
import pytest
from discrepancyTolerance import MARGIN_MM, cutoffs, tolerance


def test_tolerance_is_where_the_line_reaches_the_margin_and_bounds_flag_the_range():
    assert tolerance(1.0, 0.5, 0, 20) == (pytest.approx(8.0), pytest.approx(8.0), "")
    # beyond the largest observed x: bound at x_max, error stays below the margin
    assert tolerance(1.0, 0.1, 0, 20)[1:] == (20, ">")
    # below the smallest observed x: bound at x_min
    assert tolerance(4.0, 2.0, 3, 20)[1:] == (3, "<")
    # falling line: above the margin everywhere, or never
    assert tolerance(6.0, -0.1, 3, 20)[1:] == (3, "<")
    assert tolerance(2.0, -0.1, 3, 20)[1:] == (20, ">")
    # SD is regressed as 1 - SD and reported as SD: value and sign flip
    assert tolerance(1.0, 5.0, 0.1, 0.9, flip=True)[1:] == (pytest.approx(0.2), "")
    assert tolerance(1.0, 0.1, 0.1, 0.9, flip=True)[1:] == (pytest.approx(0.1), "<")
    assert tolerance(4.0, 20.0, 0.2, 0.9, flip=True)[1:] == (pytest.approx(0.8), ">")


def test_cutoffs_recover_a_noiseless_line():
    x = np.linspace(1, 20, 12)
    rows = [dict(scan=f"s{i}", model="A", error="ECD", e=1.0 + 0.5 * v, HD95=v, SD=0.0, shift=v) for i, v in enumerate(x)]
    cut = cutoffs(pd.DataFrame(rows).assign(SD=lambda d: d.HD95 / 20))
    r = cut[(cut.x == "HD95") & (cut.percentile == 50)].iloc[0]
    assert np.isclose(r.a, 1.0, atol=1e-6) and np.isclose(r.b, 0.5, atol=1e-6)
    assert np.isclose(r.x_star, (MARGIN_MM - r.a) / r.b) and np.isclose(r.x_star, 8.0, atol=1e-5) and r.bound == ""
    assert len(cut) == 3 * 3  # three x, three percentiles
