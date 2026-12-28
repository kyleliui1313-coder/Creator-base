"""Exact numerical parity and regression tests for vectorized 15-axis SAT & multiscale context."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
from creator_base.verifier.physics_verifier import (
    OrientedBox,
    PhysicsVerifier,
    batch_obb_penetration_and_gap_mm,
    obb_penetration_and_gap_mm,
)


def _reference_15axis_sat(box_a: OrientedBox, box_b: OrientedBox) -> tuple[float, float]:
    """Direct brute-force 15-axis SAT reference implementation for exact parity checks."""
    t_world = box_b.center - box_a.center
    axes_a = [box_a.axes[:, i] for i in range(3)]
    axes_b = [box_b.axes[:, i] for i in range(3)]
    test_axes: list[np.ndarray] = [*axes_a, *axes_b]
    for ea in axes_a:
        for eb in axes_b:
            cross = np.cross(ea, eb)
            norm = float(np.linalg.norm(cross))
            if norm > 1e-6:
                test_axes.append(cross / norm)

    min_overlap = float("inf")
    max_gap = 0.0
    for axis in test_axes:
        proj_a = sum(abs(float(np.dot(axis, axes_a[k]))) * box_a.half_extents[k] for k in range(3))
        proj_b = sum(abs(float(np.dot(axis, axes_b[k]))) * box_b.half_extents[k] for k in range(3))
        dist = abs(float(np.dot(t_world, axis)))
        overlap = proj_a + proj_b - dist
        if overlap < 0.0:
            max_gap = max(max_gap, -overlap)
        min_overlap = min(min_overlap, overlap)

    if max_gap > 0.0:
        return 0.0, float(max_gap)
    return float(max(min_overlap, 0.0)), 0.0


def test_vectorized_and_scalar_sat_exact_parity() -> None:
    rng = np.random.default_rng(2026)
    n = 400
    ca = rng.uniform(-25.0, 25.0, size=(n, 3))
    cb = ca + rng.uniform(-14.0, 14.0, size=(n, 3))
    ea = rng.uniform(1.0, 12.0, size=(n, 3))
    eb = rng.uniform(1.0, 12.0, size=(n, 3))
    Ra = Rotation.random(n, random_state=11).as_matrix()
    Rb = Rotation.random(n, random_state=22).as_matrix()

    # Include axis-aligned / touching / 90-deg edge-degenerate LEGO brick cases
    Ra[:100] = np.eye(3)
    Rb[:100] = np.eye(3)
    cb[:50] = ca[:50] + np.column_stack([ea[:50, 0] + eb[:50, 0], np.zeros(50), np.zeros(50)])

    b_pen, b_gap = batch_obb_penetration_and_gap_mm(ca, Ra, ea, cb, Rb, eb)
    for i in range(n):
        ba = OrientedBox(ca[i], Ra[i], ea[i])
        bb = OrientedBox(cb[i], Rb[i], eb[i])
        rp, rg = _reference_15axis_sat(ba, bb)
        sp, sg = obb_penetration_and_gap_mm(ba, bb)
        assert abs(sp - rp) < 1e-11
        assert abs(sg - rg) < 1e-11
        assert abs(float(b_pen[i]) - rp) < 1e-11
        assert abs(float(b_gap[i]) - rg) < 1e-11


def test_vectorized_build_contact_graph_and_multiscale_context_parity() -> None:
    rng = np.random.default_rng(7)
    quats = Rotation.random(48, random_state=7).as_quat()  # xyzw
    parts = []
    for i in range(48):
        pos = np.array([(i % 6) * 8.0, (i // 18) * 9.6, ((i // 6) % 3) * 8.0], dtype=np.float32)
        q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32) if i < 24 else quats[i].astype(np.float32)
        parts.append(
            AssemblyPartState(
                instance_id=i,
                part_id=f"p_{i % 8}",
                vocab_index=i % 8,
                pos_mm=pos,
                quat_xyzw=q,
                bbox_size_mm=np.array([8.0, 9.6, 8.0], dtype=np.float32),
                obb_center_offset_mm=rng.uniform(-0.5, 0.5, size=3).astype(np.float32),
                collision_boxes_local=[
                    (
                        np.zeros(3, dtype=np.float32),
                        np.array([8.0, 9.6, 8.0], dtype=np.float32),
                        np.eye(3, dtype=np.float32),
                    )
                ]
                if i % 2 == 0
                else None,
            )
        )

    v = PhysicsVerifier()
    adj_fast = v.build_contact_graph(parts)

    # Compare against direct scalar _pair_gap reference
    all_obbs = [v._part_obbs_and_aabb(p)[0] for p in parts]
    adj_ref: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(parts))}
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            pen, gap, _ = v._pair_gap(parts[i], parts[j], all_obbs[i], all_obbs[j])
            if pen <= v.cfg.penetration_tolerance_mm and gap <= v.cfg.contact_snap_tolerance_mm:
                adj_ref[i].append((j, 1))
                adj_ref[j].append((i, 1))
    assert {k: sorted(vals) for k, vals in adj_fast.items()} == {
        k: sorted(vals) for k, vals in adj_ref.items()
    }

    e_vocab = torch.randn(16, 448)
    ctx = build_multiscale_context(
        parts, e_vocab, adjacency=adj_fast, max_local_parts=16, num_global_blocks=16, current_step=48
    )
    assert ctx.local_indices.shape == (16,)
    assert int(ctx.macro_mask.sum()) == 16
    assert sum(len(c) for c in ctx.macro_clusters) == 32


def test_boundary_contact_agrees_with_canonical_projection():
    for rotation in Rotation.random(12, random_state=7):
        for distance in (7.95, 8.5):
            parts = [
                AssemblyPartState(i, "box", 0, rotation.apply([distance * i, 0, 0]).astype("f"),
                                  rotation.as_quat().astype("f"), np.array([8., 9.6, 32.], "f"))
                for i in range(2)
            ]
            verifier = PhysicsVerifier()
            boxes = [verifier._part_obbs_and_aabb(p)[0][0] for p in parts]
            pen, gap = _reference_15axis_sat(*boxes)
            assert bool(verifier.build_contact_graph(parts)[0]) == (pen <= 0.05 and gap <= 0.5)


def test_macro_order_singletons_and_mixed_precision():
    from creator_base.context.multiscale_window import _cluster_into_macro_blocks
    clusters = _cluster_into_macro_blocks(np.arange(65), np.arange(195).reshape(65, 3), 64)
    assert [c.tolist() for c in clusters[:2]] == [[62], [63, 64]]
    parts = [
        AssemblyPartState(i, "box", i, np.array([i, 0, 0], "f"),
                          np.array([0, 0, 0, 1], "f"), np.ones(3, "f"))
        for i in range(6)
    ]
    for dtype in (torch.float16, torch.bfloat16):
        e = torch.arange(24).reshape(6, 4).to(dtype)
        for blocks in (2, 6):
            ctx = build_multiscale_context(parts, e, max_local_parts=1, num_global_blocks=blocks)
            for k, cluster in enumerate(ctx.macro_clusters):
                torch.testing.assert_close(ctx.macro_e_part[0, k], e[cluster].float().mean(0))
