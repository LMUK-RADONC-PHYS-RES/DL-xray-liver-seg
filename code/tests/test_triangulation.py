import numpy as np
from evaluateLiverCOMTriangulation import proj3d, px2world, triangulate
from liver_com import com2d


def _geometry():
    def P(a):
        a = np.deg2rad(a)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        return np.array([[1500.0, 0, 0], [0, 1500.0, 0], [0, 0, 1]]) @ np.hstack([R, [[0], [0], [1000.0]]])
    return {"P": {"XR1": P(-45), "XR2": P(45)}, "detector_origin": np.array([-153.6, -153.6]),
            "detector_spacing": np.array([0.4, 0.4])}


def test_round_trip_proj3d_then_triangulate():
    g = _geometry()
    X = np.array([12.0, -30.0, 25.0])
    p1 = px2world(proj3d(X, "XR1", g), g)[0]
    p2 = px2world(proj3d(X, "XR2", g), g)[0]
    assert np.allclose(triangulate(p1, p2, g), X, atol=1e-6)


def test_com2d():
    m = np.zeros((5, 5), bool)
    m[1:3, 2:4] = True
    assert np.allclose(com2d(m), [1.5, 2.5]) and com2d(np.zeros((3, 3))) is None
