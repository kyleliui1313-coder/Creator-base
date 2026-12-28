"""High-coverage equivalence, adversarial, BVH/dedup, and incremental contact-graph tests for PR A."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from creator_base import rollout_trace
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.kinematics import rotmat_to_quat_np
from creator_base.verifier.physics_verifier import PhysicsVerifier

LIB = Path("data/raw/ldraw")


def _box_part(i: int, x: float, y: float, z: float = 0.0, size=(8.0, 8.0, 8.0)) -> AssemblyPartState:
    return AssemblyPartState(
        instance_id=i,
        part_id=f"box_{i}",
        vocab_index=i,
        pos_mm=np.array([x, y, z], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=np.array(size, dtype=np.float32),
    )


def _edge_set(adj: dict[int, list[tuple[int, int]]]) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for u, nbrs in adj.items():
        for v, _ in nbrs:
            a, b = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
            edges.add((a, b))
    return edges


def _run_solid_gap_reference(a, b, rotation, offset, tolerance, pitch=0.05, *, rib_contacts=None):
    """Exact fine-grid reference with coarse-to-fine early exit disabled."""
    from creator_base.connectors import solid

    orig_min = solid._COARSE_MIN_VOXELS
    solid._COARSE_MIN_VOXELS = 10**12
    try:
        return solid.solid_gap(a, b, rotation, offset, tolerance, pitch=pitch, rib_contacts=rib_contacts)
    finally:
        solid._COARSE_MIN_VOXELS = orig_min


def _decision(gap: float | None, tol: float = 0.05) -> str:
    """Binary 0.05 mm placement verdict matching PhysicsVerifier._pair_gap semantics.

    Both `gap is None` (defer to OBB rejection) and `gap < -tol` reject the pair;
    `gap >= -tol` passes rigid narrow-phase clearance.
    """
    return "pass" if (gap is not None and gap >= -tol) else "reject"


@pytest.mark.parametrize(
    "penetration",
    [-0.10, 0.0, 0.02, 0.049, 0.05, 0.051, 0.06, 0.12, 0.30, 0.80, 2.00, 4.00],
)
def test_coarse_to_fine_large_box_boundary_equivalence(penetration):
    """Verify 100% 0.05 mm decision agreement on large ROIs (>200k fine voxels)."""
    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base.connectors import solid

    # Two 8x8x8 mm boxes: overlap ROI at 0.05 mm easily exceeds 200k voxels for deep overlaps.
    block = SimpleNamespace(mesh=trimesh.creation.box(extents=(8.0, 8.0, 8.0)), centroid_mm=np.zeros(3))
    off = np.array([8.0 - penetration, 0.0, 0.0], dtype=np.float64)
    ref = _run_solid_gap_reference(block, block, np.eye(3), off, 0.05)
    fast = solid.solid_gap(block, block, np.eye(3), off, 0.05)
    assert _decision(fast, 0.05) == _decision(ref, 0.05), f"pen={penetration}: ref={ref} fast={fast}"
    if penetration <= 0.0:
        assert fast == pytest.approx(ref, abs=1e-6)


def test_adversarial_subpitch_pinhole_cavity_never_false_positives():
    """Hollow box with a 0.15 mm pinhole (< coarse_pitch 0.30 mm) containing a 4 mm cube.

    Naive coarse voxelization seals the 0.15 mm pinhole and marks the cavity solid.
    Our 14-ray parity witness certification MUST reject the cavity witness and fall back
    to the exact 0.05 mm fine grid, matching the unaccelerated reference 100%.
    """
    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base.connectors import solid

    # Build a hollow box (outer 12x12x12, inner cavity 8x8x8) from 6 wall slabs,
    # leaving a narrow 0.15 mm x 8 mm slit through the +X wall (sealed at 0.30 mm, open at 0.05 mm).
    slabs = [
        trimesh.creation.box(extents=(2.0, 12.0, 12.0), transform=trimesh.transformations.translation_matrix([-5.0, 0, 0])),
        trimesh.creation.box(extents=(12.0, 2.0, 12.0), transform=trimesh.transformations.translation_matrix([0, -5.0, 0])),
        trimesh.creation.box(extents=(12.0, 2.0, 12.0), transform=trimesh.transformations.translation_matrix([0, 5.0, 0])),
        trimesh.creation.box(extents=(12.0, 12.0, 2.0), transform=trimesh.transformations.translation_matrix([0, 0, -5.0])),
        trimesh.creation.box(extents=(12.0, 12.0, 2.0), transform=trimesh.transformations.translation_matrix([0, 0, 5.0])),
        # Split +X wall into two slabs separated by a 0.15 mm gap along Y (y in [-0.075, +0.075])
        trimesh.creation.box(extents=(2.0, 5.925, 12.0), transform=trimesh.transformations.translation_matrix([5.0, -3.0375, 0])),
        trimesh.creation.box(extents=(2.0, 5.925, 12.0), transform=trimesh.transformations.translation_matrix([5.0, 3.0375, 0])),
    ]
    hollow_mesh = trimesh.util.concatenate(slabs)
    hollow = SimpleNamespace(mesh=hollow_mesh, centroid_mm=np.zeros(3))
    inner_cube = SimpleNamespace(mesh=trimesh.creation.box(extents=(4.0, 4.0, 4.0)), centroid_mm=np.zeros(3))

    ref = _run_solid_gap_reference(hollow, inner_cube, np.eye(3), np.zeros(3), 0.05)
    fast = solid.solid_gap(hollow, inner_cube, np.eye(3), np.zeros(3), 0.05)
    assert ref is not None and ref > 0.5, f"Expected non-colliding cavity, got ref={ref}"
    assert fast == pytest.approx(ref, abs=1e-6), f"False positive on sub-pitch slit cavity: ref={ref} fast={fast}"


@pytest.mark.parametrize("width", [0.06, 0.12, 0.15, 0.18])
def test_adversarial_open_slit_in_layered_watertight_walls(width, monkeypatch):
    """Layered double-wall watertight box with narrow open slits (0.06–0.18 mm) and 4 mm cube inside.

    Touching coplanar 1 mm slabs share opposite-normal interfaces that fool naive unsigned ray-count
    deduplication. Signed unmerged ray crossings + exact solid-angle winding MUST reject the empty
    cavity witness and match the exact 0.05 mm fine check (> 0.5 mm clearance).
    """
    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base.connectors import solid

    slabs = []
    for axis in range(3):
        for sign in (-1, 1):
            for depth in (4.5, 5.5):
                for side in ((-1, 1) if axis == 0 and sign == 1 else (0,)):
                    size = np.full(3, 12.0)
                    size[axis] = 1.0
                    pos = np.zeros(3)
                    pos[axis] = sign * depth
                    if side:
                        size[1] = 6.0 - width / 2.0
                        pos[1] = side * (3.0 + width / 4.0)
                    slabs.append(trimesh.creation.box(extents=size).apply_translation(pos))
    hollow_mesh = trimesh.util.concatenate(slabs)
    assert hollow_mesh.is_watertight
    hollow = SimpleNamespace(mesh=hollow_mesh, centroid_mm=np.zeros(3))
    cube_mesh = trimesh.creation.box(extents=(4.0, 4.0, 4.0))
    assert cube_mesh.is_watertight
    cube = SimpleNamespace(mesh=cube_mesh, centroid_mm=np.zeros(3))

    args = (hollow, cube, np.eye(3), np.zeros(3), 0.05)
    fast = solid.solid_gap(*args)
    monkeypatch.setattr(solid, "_COARSE_MIN_VOXELS", 10**12, raising=False)
    fine = solid.solid_gap(*args)
    assert fine is not None and fine > 0.5
    assert fast == pytest.approx(fine, abs=1e-6), (width, fast, fine)


def test_adversarial_inverted_normals_and_exact_depth_mode():
    """Verify inverted-normal meshes never trigger false-positive early exit and exact_depth matches fine."""
    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base.connectors import solid

    # 1. Exact depth mode on 4.0 mm deep box penetration matches fine-only bit-for-bit
    box = SimpleNamespace(mesh=trimesh.creation.box(extents=(8.0, 8.0, 8.0)), centroid_mm=np.zeros(3))
    off = np.array([4.0, 0.0, 0.0], dtype=np.float64)
    ref = _run_solid_gap_reference(box, box, np.eye(3), off, 0.05)
    exact = solid.solid_gap(box, box, np.eye(3), off, 0.05, exact_depth=True)
    fast = solid.solid_gap(box, box, np.eye(3), off, 0.05, exact_depth=False)
    assert exact == ref
    assert fast is not None and fast < -0.05

    # 2. Inverted-normal hollow slit box must fall back cleanly to exact 0.05 mm fine check
    slabs = [
        trimesh.creation.box(extents=(2.0, 12.0, 12.0), transform=trimesh.transformations.translation_matrix([-5.0, 0, 0])),
        trimesh.creation.box(extents=(12.0, 2.0, 12.0), transform=trimesh.transformations.translation_matrix([0, -5.0, 0])),
        trimesh.creation.box(extents=(12.0, 2.0, 12.0), transform=trimesh.transformations.translation_matrix([0, 5.0, 0])),
        trimesh.creation.box(extents=(12.0, 12.0, 2.0), transform=trimesh.transformations.translation_matrix([0, 0, -5.0])),
        trimesh.creation.box(extents=(12.0, 12.0, 2.0), transform=trimesh.transformations.translation_matrix([0, 0, 5.0])),
        trimesh.creation.box(extents=(2.0, 5.925, 12.0), transform=trimesh.transformations.translation_matrix([5.0, -3.0375, 0])),
        trimesh.creation.box(extents=(2.0, 5.925, 12.0), transform=trimesh.transformations.translation_matrix([5.0, 3.0375, 0])),
    ]
    m_inv = trimesh.util.concatenate(slabs)
    # Flip half the faces to create inconsistent winding
    m_inv.faces[: len(m_inv.faces) // 2] = m_inv.faces[: len(m_inv.faces) // 2, ::-1]
    hollow_inv = SimpleNamespace(mesh=m_inv, centroid_mm=np.zeros(3))
    cube = SimpleNamespace(mesh=trimesh.creation.box(extents=(4.0, 4.0, 4.0)), centroid_mm=np.zeros(3))
    ref_inv = _run_solid_gap_reference(hollow_inv, cube, np.eye(3), np.zeros(3), 0.05)
    fast_inv = solid.solid_gap(hollow_inv, cube, np.eye(3), np.zeros(3), 0.05)
    assert ref_inv is not None and ref_inv > 0.5
    assert fast_inv == pytest.approx(ref_inv, abs=1e-6)


def test_bvh_reuse_and_plane_dedup_on_real_ldraw_parts(tmp_path):
    """Verify BVH caching eliminates per-pose rebuilds and same-normal plane dedup reduces _mesh_gap calls."""
    pytest.importorskip("trimesh.ray.ray_pyembree")
    if not (LIB.is_dir() and Path("checkpoints/connectors_v2/extended.pt").exists()):
        pytest.skip("Requires LDraw and Pilot weights")

    from creator_base.connectors import Pilot, contact, solid
    from creator_base.models.creator2 import Creator2Model
    from creator_base.vocab.dynamic_vocab import DynamicPartVocab

    model = Creator2Model()
    vocab = DynamicPartVocab(model.mesh2token, connector=Pilot())
    for name in ("3001", "3002", "3003"):
        vocab.register_file(LIB / "parts" / f"{name}.dat", name, [LIB])

    def make_state(name, pos, rot=None, idx=0):
        e = vocab.get(name)
        r = np.eye(3) if rot is None else rot
        p = np.asarray(pos, dtype=np.float64) + r @ e.centroid_mm
        return AssemblyPartState(
            instance_id=idx,
            part_id=e.part_id,
            vocab_index=e.vocab_index,
            pos_mm=p.astype(np.float32),
            quat_xyzw=rotmat_to_quat_np(r).astype(np.float32),
            bbox_size_mm=e.bbox_size_mm.copy(),
            obb_center_offset_mm=e.obb_center_offset_mm.copy(),
            collision_boxes_local=e.collision_boxes_local,
        )

    solid._rays.clear()
    base = make_state("3001", (0.0, 50.0, 0.0), idx=0)
    # 1. Warm up BVH for 3001 and 3002 on a valid stud-aligned pose (2x3 brick shifted by +4 mm on 2x4 brick)
    child1 = make_state("3002", (4.0, 59.6, 0.0), idx=1)
    info1 = contact.inspect_mating_gap(vocab, base, child1, 0.05)
    assert info1["mesh_clearance_mm"] is not None and info1["mesh_clearance_mm"] >= -0.05

    # 2. Check multiple different poses of 3001/3002 — ZERO new BVH builds should occur!
    trace_file = tmp_path / "bvh_trace.jsonl"
    with rollout_trace.trace_step(trace_file, 0, 0) as tr:
        for dx in (4.0, -4.0, 12.0, 0.0):
            child_k = make_state("3002", (dx, 59.6, 0.0), idx=2)
            contact.inspect_mating_gap(vocab, base, child_k, 0.05)
        stats = dict(tr.stats)
    assert stats.get("bvh_builds", 0) == 0, f"Expected 0 BVH rebuilds on cached meshes, got {stats}"
    assert stats.get("bvh_hits", 0) > 0

    # 3. Multi-stud colliding brick pair (8 studs on same +Y plane, shifted horizontally by 0.25 mm
    #    within 0.35 mm stud-socket radius so multiple studs match sockets on the same plane,
    #    and _mesh_gap fails -> plane dedup skips the remaining studs on that plane!)
    child_shift = make_state("3001", (0.25, 59.4, 0.0), idx=3)
    dedup_trace = tmp_path / "dedup_trace.jsonl"
    with rollout_trace.trace_step(dedup_trace, 0, 1) as tr:
        info_shift = contact.inspect_mating_gap(vocab, base, child_shift, 0.05)
        dedup_stats = dict(tr.stats)
    assert dedup_stats.get("mesh_gap_plane_dedup_hits", 0) >= 6, f"Expected plane dedup hits, got {dedup_stats}"
    assert info_shift["mesh_clearance_mm"] is not None and info_shift["mesh_clearance_mm"] < -0.05


def test_real_ldraw_coarse_vs_exact_equivalence():
    """Compare accelerated solid_gap against exact fine-grid solid_gap on real LDraw collisions & contacts."""
    pytest.importorskip("trimesh.ray.ray_pyembree")
    if not (LIB.is_dir() and Path("checkpoints/connectors_v2/extended.pt").exists()):
        pytest.skip("Requires LDraw and Pilot weights")

    from scipy.spatial.transform import Rotation

    from creator_base.connectors import Pilot, solid
    from creator_base.models.creator2 import Creator2Model
    from creator_base.vocab.dynamic_vocab import DynamicPartVocab

    model = Creator2Model()
    vocab = DynamicPartVocab(model.mesh2token, connector=Pilot())
    for name in ("3003", "3002", "3005", "64179", "3702", "2780"):
        vocab.register_file(LIB / "parts" / f"{name}.dat", name, [LIB])

    cases = [
        ("3003", "3002", np.eye(3), np.array([4.0, 0.0, 0.0])),      # deep brick collision (-3.2 mm)
        ("3003", "3003", np.eye(3), np.array([0.0, 9.6, 0.0])),      # stacked valid bricks
        ("3003", "3003", np.eye(3), np.array([0.0, 9.5, 0.0])),      # shallow 0.1 mm vertical penetration
        ("3003", "3003", np.eye(3), np.array([16.0, 0.0, 0.0])),     # flush side-by-side touching
        ("64179", "3005", np.eye(3), np.array([0.0, 4.0, 0.0])),     # brick inside open frame window (valid!)
        ("64179", "3005", np.eye(3), np.array([16.0, 4.0, 0.0])),    # brick colliding with frame wall
        ("3702", "2780", Rotation.from_euler("y", 90, degrees=True).as_matrix(), np.array([9.5, -4.0, -4.0])),
    ]
    for na, nb, rot, off in cases:
        ea, eb = vocab.get(na), vocab.get(nb)
        # Convert relative origin offset to centroid-to-centroid offset
        rel_off = off + rot @ eb.centroid_mm - ea.centroid_mm
        ref = _run_solid_gap_reference(ea, eb, rot, rel_off, 0.05)
        fast = solid.solid_gap(ea, eb, rot, rel_off, 0.05)
        assert _decision(fast, 0.05) == _decision(ref, 0.05), (
            f"Mismatch on {na} vs {nb} off={off}: ref={ref} fast={fast}"
        )


def test_incremental_contact_graph_exact_equivalence_and_zero_rebuilds(monkeypatch):
    """Verify sync_contact_graph matches build_contact_graph across ADD/DELETE/REPLACE/reset without O(N^2) rebuilds."""
    verifier = PhysicsVerifier()
    build_calls = 0
    orig_build = verifier.build_contact_graph

    def counting_build(parts):
        nonlocal build_calls
        build_calls += 1
        return orig_build(parts)

    monkeypatch.setattr(verifier, "build_contact_graph", counting_build)

    # 1. Build a 25-part 3D brick wall step by step using check_placement + notify_contact_graph_append
    parts: list[AssemblyPartState] = []
    seed = _box_part(0, 0.0, 4.0, 0.0)
    adj = verifier.sync_contact_graph(parts)
    assert adj == {}
    parts.append(seed)
    verifier.notify_contact_graph_append(parts, 0, [])
    assert build_calls == 1

    idx = 1
    for layer in range(5):
        for col in range(5):
            if layer == 0 and col == 0:
                continue
            cand = _box_part(idx, col * 8.0, 4.0 + layer * 8.0, 0.0)
            # Sync before placing — MUST reuse cached graph (0 rebuilds!)
            cur_adj = verifier.sync_contact_graph(parts)
            assert _edge_set(cur_adj) == _edge_set(orig_build(parts))
            chk = verifier.check_placement(cand, parts, fail_fast=True)
            assert chk.valid
            parts.append(cand)
            verifier.notify_contact_graph_append(parts, len(parts) - 1, chk.support_indices)
            idx += 1

    assert build_calls == 1, f"Expected only 1 initial build_contact_graph call, got {build_calls}"
    assert _edge_set(verifier.sync_contact_graph(parts)) == _edge_set(orig_build(parts))

    # 2. Test incremental REPLACE
    rep_idx = 12
    rep_part = _box_part(999, float(parts[rep_idx].pos_mm[0]), float(parts[rep_idx].pos_mm[1]), 0.0)
    chk_rep = verifier.check_placement(rep_part, parts, ignore_indices={rep_idx})
    assert chk_rep.valid
    parts[rep_idx] = rep_part
    verifier.notify_contact_graph_replace(parts, rep_idx, chk_rep.support_indices)
    assert _edge_set(verifier.sync_contact_graph(parts)) == _edge_set(orig_build(parts))
    assert build_calls == 1

    # 3. Test incremental DELETE
    del_idx = 7
    parts.pop(del_idx)
    verifier.notify_contact_graph_remove(parts, del_idx)
    assert _edge_set(verifier.sync_contact_graph(parts)) == _edge_set(orig_build(parts))
    assert build_calls == 1

    # 4. Test external un-notified single-part append (should incrementally update without full rebuild!)
    ext_part = _box_part(1000, 0.0, 4.0 + 5 * 8.0, 0.0)
    parts.append(ext_part)
    assert _edge_set(verifier.sync_contact_graph(parts)) == _edge_set(orig_build(parts))
    assert build_calls == 1

    # 5. Test new episode reset (different parts list -> must detect mismatch and rebuild cleanly!)
    new_ep_parts = [_box_part(0, 100.0, 4.0, 0.0), _box_part(1, 108.0, 4.0, 0.0)]
    new_adj = verifier.sync_contact_graph(new_ep_parts)
    assert _edge_set(new_adj) == _edge_set(orig_build(new_ep_parts))
    assert build_calls == 2
