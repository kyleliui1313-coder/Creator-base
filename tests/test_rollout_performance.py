"""Regression checks for the rollout fast path and exact mesh caches."""
from types import SimpleNamespace

import numpy as np
import pytest

from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.verifier.physics_verifier import PhysicsVerifier


def box(i, x, y):
    return AssemblyPartState(
        instance_id=i, part_id=str(i), vocab_index=i, pos_mm=np.array([x, y, 0.0]),
        quat_xyzw=np.array([0., 0., 0., 1.]), bbox_size_mm=np.array([8., 8., 8.]),
    )


@pytest.mark.parametrize("depth", [0., 0.0499, 0.05, 0.0501, 1.0, 4.0])
def test_fast_placement_keeps_boundary_and_support_order(depth, monkeypatch):
    verifier = PhysicsVerifier()
    assert verifier.cfg.penetration_tolerance_mm == 0.05
    parts = [box(0, -5, 4), box(1, 2, 4), box(2, 0, 4)]
    child = box(3, 0, 12 - depth)
    ref = verifier.check_placement(child, parts, ignore_indices={2})
    calls = []
    original = verifier._pair_gap

    def record(*args):
        calls.append(args[1].instance_id)
        return original(*args)

    monkeypatch.setattr(verifier, "_pair_gap", record)
    fast = verifier.check_placement(child, parts, ignore_indices={2}, fail_fast=True)
    assert fast.valid == ref.valid
    if depth != 0.05:
        assert bool(ref.valid) == (depth < 0.05)
    if ref.valid:
        assert fast == ref and fast.support_indices == [0, 1]
    else:
        assert len(calls) == 1 and len(ref.colliding_indices) == 2
        assert fast.colliding_indices == calls


def test_exact_grid_reuse_including_crop_and_pitch(monkeypatch):
    pytest.importorskip("trimesh.ray.ray_pyembree")
    from creator_base.connectors import solid

    calls = []

    def sample(*args):
        calls.append(args)
        grid = np.arange(27).reshape(3, 3, 3) % 3 == 0
        return grid, ~grid

    monkeypatch.setattr(solid, "_occupancy", sample)
    entry = SimpleNamespace(mesh=object(), centroid_mm=np.zeros(3))
    args = (entry, np.eye(3), np.zeros(3), np.zeros((3, 3)))
    dims = np.array([3, 3, 3])
    a = solid._grid(*args, np.zeros(3), dims, 0.05)
    b = solid._grid(*args, np.zeros(3), dims, 0.05)
    assert len(calls) == 1
    for before, after in zip(a, b):
        np.testing.assert_array_equal(before, after)
        assert not np.shares_memory(before, after)
    solid._grid(*args, np.array([1e-12, 0., 0.]), dims, 0.05)
    solid._grid(*args, np.zeros(3), dims, 0.025)
    assert len(calls) == 3


def test_bvh_requires_exact_frame():
    pytest.importorskip("trimesh.ray.ray_pyembree")
    from creator_base.connectors.contact import _ray_index
    v = np.eye(3)
    f = np.array([[0, 1, 2]])
    ref = _ray_index(v, f)
    assert _ray_index(v.copy(), f.copy()) is ref
    assert _ray_index(v + 1e-10, f) is not ref
    assert _ray_index(v, f[:, ::-1]) is not ref
