"""Projection regression tests. Only the final case needs LDraw and pilot weights."""
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("embreex")
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation

from creator_base.connectors.geometry import PAD, PITCH, project


@pytest.mark.parametrize("rotated", [False, True])
def test_six_views_keep_grid_and_sample_cell_centers(rotated):
    # Simulate a tiny positive error on exact multiples of the pixel pitch.
    cells = np.array([40, 24, 12])
    mesh = trimesh.creation.box(extents=cells * PITCH + 1e-12)
    rot = Rotation.from_rotvec([0.53, -1.1, 0.75]).as_matrix() if rotated else np.eye(3)
    center = np.array([11.23, -5.71, 12.97])
    views = project(mesh.vertices @ rot.T + center, mesh.faces)
    assert len(views) == 6
    for grid, frame, start in views:
        width, height = np.rint(np.abs(frame[:2] @ rot) @ cells).astype(int)
        assert grid.shape == (3, height + 2 * PAD + 1, width + 2 * PAD + 1)
        mask = np.zeros_like(grid[0])
        mask[PAD:PAD+height, PAD:PAD+width] = 1
        np.testing.assert_array_equal(grid[0], mask)
        # The center of the hit pixels must map back to the mesh center in-plane.
        ij = np.argwhere(grid[0]).mean(axis=0)
        xy = start[:2] + PITCH * ij[::-1]
        np.testing.assert_allclose(xy, frame[:2] @ center, rtol=0, atol=1e-9)


def test_fractional_extent_still_rounds_up():
    mesh = trimesh.creation.box(extents=[16.001, 9.6, 4.8])
    views = project(mesh.vertices, mesh.faces)
    assert max(max(g.shape[1:]) for g, _, _ in views) == 41 + 2 * PAD + 1


def test_brick_pair_default_alignment():
    from creator_base.geometry.mesh_io import load_mesh
    LIB = Path("data/raw/ldraw")
    from creator_base.connectors.inference import Pilot

    folder = Path("checkpoints/connectors_v2")
    ids = ("3001", "3003")
    paths = [LIB / "parts" / (name + ".dat") for name in ids]
    if not all(f.is_file() for f in [*paths, folder / "extended.pt", folder / "nominal.pt"]):
        pytest.skip("Local connector weights and LDraw brick files required")
    meshes = [load_mesh(path, [LIB], strict=True) for path in paths]
    pilot = Pilot()
    result = pilot.align(*[(m.vertices, m.faces) for m in meshes])
    assert result is not None
    _, rotation, translation = result
    studs = np.array([[x, 0., z] for x in (-12, -4, 4, 12) for z in (-4, 4)])
    sockets = np.array([[x, -9.6, z] for x in (-4, 4) for z in (-4, 4)])
    receivers = sockets @ rotation.T + translation
    distance = np.linalg.norm(receivers[:, None] - studs, axis=-1)
    assert np.unique(distance.argmin(axis=1)).size == 4
    assert distance.min(axis=1).max() < 0.1
