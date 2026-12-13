import numpy as np
from vfr import solve


def test_nonpositive_variance_gives_unbounded_interval():
    V = np.diag([1.0, -0.5, 0.0, np.nan])
    h = solve.bias_aware_half(np.array([0.1, 0.1, 0.1, 0.1]), V, 0.05)
    assert np.isfinite(h[0]) and h[0] > 0
    assert np.all(np.isinf(h[1:]))


def test_infinite_bias_gives_unbounded_interval():
    h = solve.bias_aware_half(np.array([np.inf, 0.0]), np.eye(2), 0.05)
    assert np.isinf(h[0]) and abs(h[1] - 1.959964) < 1e-4
