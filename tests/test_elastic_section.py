"""Optional offline diagnostics only. No placement decisions depend on OSQP."""

import numpy as np
import pytest


def solve(*args, **kwargs):
    pytest.importorskip("osqp", minversion="1.0")
    from experiments.spatial.elastic_section import solve as study

    return study(*args, **kwargs)


def test_annulus_matches_lame_small_displacement():
    # Plane stress, free inner radius, uniform prescribed radial compression at outer radius.
    a, b, nu, compression = 1.6, 2.4, 0.35, 0.01
    ratio = (1 + nu) / (1 - nu)
    slope = compression / (b + ratio * a * a / b)
    exact_max = slope * a * (1 + ratio)
    radii = np.ones(64)
    result = solve(a * radii, b * radii, (b - compression) * radii, nu=nu, support_mm=1e6, layers=8)
    assert result["max_displacement_mm"] == pytest.approx(exact_max, rel=0.015)
    assert result["residual_mm"] < 1e-6
    assert result["rigid_drift"] < 1e-6
    assert result["min_det"] > 0


def test_smooth_clearance_and_nonconvex_bore():
    one = np.ones(32)
    assert solve(one, 2 * one, 2.1 * one)["max_displacement_mm"] == 0
    bore = 2.1 * one
    bore[0] = 1.7
    with pytest.raises(ValueError, match="Concave"):
        solve(one, 2 * one, bore)


def test_eccentric_load_cannot_recenter_shaft():
    one = np.ones(32)
    result = solve(1.6 * one, 2.4 * one, 2.4 * one, offset=(0.1, 0))
    assert result["rigid_drift"] < 1e-6
    assert result["max_displacement_mm"] >= 0.0999
    assert result["area_p95_strain"] > 0.01
