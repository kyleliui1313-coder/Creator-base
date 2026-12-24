import numpy as np
import pytest
import torch

from creator_base.geometry.mesh_io import load_mesh
from creator_base.models.mesh2token import Mesh2Token, Mesh2TokenStage0AuxHeads
from train_ldraw import split


def test_missing_reference(tmp_path):
    path = tmp_path / "part.dat"
    path.write_text("3 16 0 0 0 1 0 0 0 1 0\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 missing.dat\n")
    with pytest.raises(ValueError, match="missing.dat"):
        load_mesh(path, strict=True)


def test_family_split():
    groups = split([dict(part=f"{i}{s}", family=str(i), agreement=1)
                    for i in range(10) for s in "ab"] + [dict(error="missing")])
    assert sorted(map(len, groups)) == [2, 2, 16]
    assert all(p[:-1]+"b" in group for group in groups for p in group)


def test_projection():
    encoder = Mesh2Token()
    aux = Mesh2TokenStage0AuxHeads()
    out = encoder(torch.randn(2, 32, 7), torch.randn(2, 4))
    aux.decode_part(out, torch.randn(2, 16, 3))[0].sum().backward()
    assert encoder.part_proj[0].weight.grad.norm() > 0


def test_box():
    pytest.importorskip("embreex")
    import trimesh
    from prepare_ldraw import occupancy
    inside, valid = occupancy(trimesh.creation.box(), np.array([[0., 0., 0.], [2., 0., 0.]]))
    assert valid.all() and inside.tolist() == [True, False]


def test_disjoint_probe_families():
    rows = [dict(part=str(i), family=str(i), pos_ratio=.5) for i in range(20)]
    rows.append(dict(part="1b", family="1", pos_ratio=.5))
    train, val, test = split(rows, {"1b"})
    assert {"1b", "1"} <= set(train)
    assert not (set(train) & (set(val) | set(test)))


def test_real_brick_locations():
    from pathlib import Path
    from creator_base.geometry.stage0_labels import (
        flood_fill_voxel_occupancy, exact_point_to_mesh_distance_mm)
    root = Path("data/raw/ldraw")
    path = root / "parts/3001.dat"
    if not path.exists():
        pytest.skip("requires official LDraw installation")
    m = load_mesh(path, [root], strict=True)
    # Stud, gap, roof, wall, open tube, underside cavity, exterior.
    q = np.array([[4,.8,4], [0,.8,0], [0,-.8,0], [15.2,-5,0],
                  [0,-5,0], [4,-5,4], [17,-5,0]])
    d = exact_point_to_mesh_distance_mm(m, q)
    np.testing.assert_allclose(d[:4], .8, atol=1e-5)
    assert flood_fill_voxel_occupancy(m,q,udf_mm=d).tolist() == [1,0,1,1,0,0,0]
