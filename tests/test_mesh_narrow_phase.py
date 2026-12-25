"""Narrow-phase checks using unmodified LDraw meshes, all lengths in mm."""

from pathlib import Path

import numpy as np
import pytest

LIB = Path("data/raw/ldraw")


@pytest.fixture(scope="module")
def scene():
    pytest.importorskip("trimesh.ray.ray_pyembree")
    if not (LIB.is_dir() and Path("checkpoints/connectors_v2/extended.pt").exists()):
        pytest.skip("Requires LDraw and Pilot weights")
    from creator_base.connectors import Pilot
    from creator_base.inference.engine import Creator2AssemblyEngine
    from creator_base.models.creator2 import Creator2Model
    from creator_base.vocab.dynamic_vocab import DynamicPartVocab

    model = Creator2Model()
    vocab = DynamicPartVocab(model.mesh2token, connector=Pilot())
    for name in ("2780", "3702", "43093", "64179", "4519", "99773", "3005", "3673"):
        vocab.register_file(LIB / "parts" / (name + ".dat"), name, [LIB])
    return Creator2AssemblyEngine(model, vocab)


def place(scene, name, center=(0, 0, 0), rot=None, index=0):
    from creator_base.geometry.kinematics import rotmat_to_quat_np

    rot = np.eye(3) if rot is None else rot
    entry = scene.vocab.get(name)
    pos = np.array([0.0, 50.0, 0.0]) + center + rot @ entry.centroid_mm
    return scene._make_part_state(
        entry, index, pos, rotmat_to_quat_np(rot), 0, "grey", index, True, "root"
    )


def check(scene, base, child):
    from creator_base.connectors.contact import inspect_mating_gap

    info = inspect_mating_gap(scene.vocab, child, base, 0.05)
    verdict = scene.verifier.check_placement(child, [base])
    print(base.part_id, child.part_id, verdict.reason, info)
    return verdict


def test_frame_window_and_wall(scene):
    frame = place(scene, "64179")
    window = check(scene, frame, place(scene, "3005", (0, 4, 0), index=1))
    assert not window.colliding_indices and not window.support_indices
    assert window.reason == "floating_no_contact_support"
    assert check(scene, frame, place(scene, "3005", (16, 4, 0), index=1)).colliding_indices == [0]


def test_pin_shift(scene):
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    base = place(scene, "3702")
    pin = place(scene, "2780", (9.5, -4, -4), rot, 1)
    assert check(scene, base, pin).colliding_indices == [0]


@pytest.mark.parametrize(
    "name, angle, valid", [("4519", 0, True), ("4519", 45, False), ("2780", 0, False)]
)
def test_cross_bore(scene, name, angle, valid):
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("zy", [90, angle], degrees=True).as_matrix()
    beam = place(scene, "99773")
    shaft = place(scene, name, (-16, (12 if name == "4519" else 8) - 2, 0), rot, 1)
    result = check(scene, beam, shaft)
    if valid:
        assert result.valid and result.support_indices == [0]
    else:
        assert result.colliding_indices == [0]


@pytest.mark.parametrize(
    "name,beam,origin",
    [
        ("2780", "3702", (8, -4, -4)),
        ("43093", "64179", (-12, 0, 0)),
    ],
)
def test_seated_friction_pin(scene, name, beam, origin):
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("y", 90, degrees=True).as_matrix() if name == "2780" else np.eye(3)
    pin = place(scene, name, origin, rot, 1)
    from creator_base.connectors.contact import inspect_mating_gap

    base = place(scene, beam)
    result = check(scene, base, pin)
    assert result.valid and result.support_indices == [0]
    assert result.regime == "compliant_press_fit" and result.compliant_indices == [0]
    assert scene.verifier.check_placement(pin, [base]).regime == result.regime
    info = inspect_mating_gap(scene.vocab, base, pin, 0.05)
    assert info["regime"] == result.regime
    assert info["mesh_clearance_mm"] == 0.0
    assert -0.12 <= info["axial_radial_gap_mm"] < -0.05
    assert info["press_fit_coverage"] < 0.95
    assert info["press_fit_max_fraction"] <= 0.25
    assert info["press_fit_min_median_mm"] >= -0.05
    assert info["axial_outside_gap_mm"] >= -0.05


def test_smooth_pin_and_shoulder(scene):
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    base = place(scene, "3702")
    pin = place(scene, "3673", (8, -4, -4), rot, 1)
    result = check(scene, base, pin)
    assert result.valid and result.regime == "rigid"
    pushed = place(scene, "3673", (8, -4, -3.7), rot, 1)
    assert check(scene, base, pushed).colliding_indices == [0]


@pytest.mark.parametrize("penetration", [0.0, 0.06, 0.5])
def test_generic_solid_boundary(penetration):
    from types import SimpleNamespace

    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base.connectors.solid import solid_gap

    block = SimpleNamespace(mesh=trimesh.creation.box(extents=(2, 2, 2)), centroid_mm=np.zeros(3))
    gap = solid_gap(block, block, np.eye(3), np.array([2 - penetration, 0.0, 0.0]), 0.05)
    if penetration == 0:
        assert gap == pytest.approx(0.0)
    else:
        # Unknown clearances retain the original OBB rejection.
        assert gap is None or gap < -0.05


def test_enclosed_volume_and_large_query():
    """Containment has no intersecting surface triangles. The interior must still block."""
    from types import SimpleNamespace

    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base.connectors.solid import solid_gap

    def cube(size):
        return SimpleNamespace(mesh=trimesh.creation.box(extents=(size,) * 3), centroid_mm=np.zeros(3))

    big, small = cube(20), cube(1)
    for a, b in [(big, small), (small, big)]:
        assert solid_gap(a, b, np.eye(3), np.zeros(3), 0.05) < -0.05
    # Oversized overlap must defer to OBB rejection.
    assert solid_gap(big, big, np.eye(3), np.zeros(3), 0.05) is None


@pytest.mark.parametrize("tilt", [6.0, -14.0])
def test_projected_bore_axis(tilt):
    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh
    from scipy.spatial.transform import Rotation

    from creator_base.connectors.sections import RayMeshIntersector, fit_oblique_bore

    rot = Rotation.from_euler("y", tilt, degrees=True).as_matrix()
    normal = rot[:, 2]
    origin = np.array([8.0, -5.0, 1.0])
    port = {
        "point": origin + [0, 0, 1.5],
        "normal": np.array([0.0, 0.0, 1.0]),
        "tangent": np.array([1.0, 0.0, 0.0]),
    }

    def fit(mesh, row):
        mesh.vertices = mesh.vertices @ rot.T + origin
        return fit_oblique_bore(mesh, RayMeshIntersector(mesh), row)

    def ring():
        return trimesh.creation.annulus(r_min=2, r_max=5, height=1, sections=16)

    result = fit(ring(), port)
    assert result["point"].dtype == np.float32
    np.testing.assert_allclose(result["normal"], normal, atol=1e-5)
    np.testing.assert_allclose(result["point"], origin + 0.5 * normal, atol=1e-5)
    np.testing.assert_allclose(result["normal"] @ result["tangent"], 0.0, atol=1e-6)
    twin = fit(ring(), dict(port, normal=-port["normal"], axial_flipped=True))
    np.testing.assert_allclose(twin["normal"], -normal, atol=1e-5)
    # A closed disc and an unrelated aperture are never promoted to a bore.
    assert fit(trimesh.creation.cylinder(radius=2, height=1, sections=16), port) is None
    assert fit(ring(), dict(port, point=port["point"] + [0.0, 1.0, 0.0])) is None


def test_tilted_shoulder_uses_wall_instead_of_projection(scene):
    from creator_base.train.stage1 import _pilot_ports

    scene.vocab.register_file(LIB / "parts" / "973.dat", "973", [LIB])
    torso = scene.vocab.get("973")
    ports = _pilot_ports(scene.vocab.connector, torso.mesh, torso.centroid_mm)
    # The cylinder primitive spans (1.97, -0.34, 0) in LDraw coordinates.
    # The loader flips Y. No OMR pose is needed for the geometric check.
    for sign in (-1, 1):
        center = np.array([sign * 15.528, -8.881, 0.0]) * 0.4
        expected = np.array([sign * 1.97, 0.34, 0.0])
        expected /= np.linalg.norm(expected)
        ends = [p for p in ports if np.linalg.norm(p["point"] + torso.centroid_mm - center) < 0.01]
        assert len(ends) == 2
        assert all(p["kind"] == "round_bore" for p in ends)
        np.testing.assert_allclose(sorted(p["normal"] @ expected for p in ends), [-1, 1], atol=1e-5)


def test_friction_pin_pushed_past_shoulder(scene):
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pin = place(scene, "2780", (8, -4, -3.7), rot, 1)
    result = check(scene, place(scene, "3702"), pin)
    assert result.colliding_indices == [0] and result.regime == "illegal_penetration"


@pytest.mark.parametrize("hollow", [False, True])
def test_unslotted_oversize_shaft(hollow):
    from types import SimpleNamespace

    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base.connectors.contact import _axial_mesh_gap

    def entry(mesh):
        return SimpleNamespace(mesh=mesh, centroid_mm=np.zeros(3))

    shape = (
        trimesh.creation.annulus(r_min=1.6, r_max=2.5, height=2, sections=128)
        if hollow
        else trimesh.creation.cylinder(radius=2.5, height=2, sections=128)
    )
    hole = trimesh.creation.annulus(r_min=2.4, r_max=4, height=2, sections=128)
    report = {}
    site = {"kind": "pin", "point": np.array([0.0, 0.0, -1.0]), "normal": np.array([0.0, 0.0, -1.0])}
    gap = _axial_mesh_gap(entry(shape), entry(hole), np.eye(3), np.zeros(3), site, 0.05, report)
    assert gap < -0.05
    assert report["axial_radial_gap_mm"] == pytest.approx(-0.1, abs=0.001)
    assert report["press_fit_gate"] == ("no_relief_slot" if hollow else "no_hollow_wall")


@pytest.mark.parametrize("mode", ["oversize", "outside"])
def test_real_pin_geometry_rejections(scene, monkeypatch, mode):
    import trimesh
    from scipy.spatial.transform import Rotation

    from creator_base.connectors.contact import inspect_mating_gap

    # Retain the original port features and placement to exercise the fine check.
    entry = scene.vocab.get("2780")
    vertices = entry.mesh.vertices.copy()
    faces = entry.mesh.faces.copy()
    if mode == "oversize":
        radial = np.linalg.norm(vertices[:, 1:], axis=1)
        ribs = (radial > 2.48) & (radial < 2.51)
        vertices[ribs, 1:] *= 2.6 / radial[ribs, None]
    else:
        # Append a tab crossing the beam web, beyond the radial probes.
        tab = trimesh.creation.box(extents=[2, 2, 4])
        faces = np.vstack([faces, tab.faces + len(vertices)])
        vertices = np.vstack([vertices, tab.vertices + [-4.0, 0.0, 12.0]])
    monkeypatch.setattr(entry, "mesh", trimesh.Trimesh(vertices, faces, process=False))
    base = place(scene, "3702")
    rot = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pin = place(scene, "2780", (8, -4, -4), rot, 1)
    info = inspect_mating_gap(scene.vocab, pin, base, 0.05)
    assert info["regime"] == "illegal_penetration", info
    if mode == "oversize":
        assert info["axial_radial_gap_mm"] == pytest.approx(-0.20, abs=0.002)
    else:
        assert info["press_fit_gate"] == "outside_penetration", info
    assert scene.verifier.check_placement(pin, [base]).colliding_indices == [0]


@pytest.mark.parametrize(
    "child,parent,xyz,quat",
    [
        (
            "3819",
            "973p42",
            [6.220566, -3.598797, 0.001339],
            [0.25775895, -0.0220862, 0.08236853, 0.96243854],
        ),
        ("973", "3818", [5.521231, 4.237852, 0.000114], [0, 0, 0.0851892, 0.99636479]),
        ("973", "3819", [-5.514989, 4.257478, -0.000079], [0, 0, -0.0851892, 0.99636479]),
        ("3819", "973p1u", [6.217636, -3.238617, 0], [0, 0, 0.08469459, 0.99640696]),
    ],
)
def test_raw_shoulder_overlap(scene, child, parent, xyz, quat):
    """OMR 6061-1, 6673-1 (two arms), 10156-1 in the prior part's local frame."""
    from scipy.spatial.transform import Rotation

    for name in (child, parent):
        if name not in scene.vocab:
            scene.vocab.register_file(LIB / "parts" / (name + ".dat"), name, [LIB])
    result = check(
        scene, place(scene, parent), place(scene, child, xyz, Rotation.from_quat(quat).as_matrix(), 1)
    )
    assert result.regime == "illegal_penetration" and result.colliding_indices == [0]


@pytest.mark.parametrize(
    "slot_rays,rib_rays,gate",
    [
        (8, 30, None),  # exactly 25% of 120 valid directions
        (8, 31, "broad_interference"),
        (6, 12, "no_relief_slot"),  # 122/128 is above 95%
    ],
)
def test_bounded_rib_fraction_and_slot_limits(slot_rays, rib_rays, gate):
    pytest.importorskip("trimesh.ray.ray_pyembree")
    from creator_base.connectors.contact import _press_fit_band
    from creator_base.connectors.sections import ANGLE

    inner = np.full((3, 128), 1.6)
    outer = np.full_like(inner, 2.4)
    bore = outer.copy()
    inner[:, :slot_rays] = outer[:, :slot_rays] = np.nan
    outer[1, -rib_rays:] += 0.1
    dirs = np.column_stack([np.cos(ANGLE), np.sin(ANGLE), np.zeros_like(ANGLE)])
    info = {}
    mask = _press_fit_band(
        np.array([0.025, 0.075, 0.125]),
        0,
        0.15,
        outer,
        bore,
        inner,
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        dirs,
        0.05,
        info,
    )
    assert info.get("press_fit_gate") == gate
    if gate is not None:
        assert mask is None
    else:
        # The same radius at another angle, or beyond the rib, must remain rigid.
        point = dirs[-2] * 2.45
        sample = np.array(
            [
                point + [0, 0, 0.075],
                -point + [0, 0, 0.075],
                point + [0, 0, 0.3],
                point * 1.2 + [0, 0, 0.075],
            ]
        )
        assert mask(sample, 0.05).tolist() == [True, False, False, False]
