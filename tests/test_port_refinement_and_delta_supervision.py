"""Regression tests for PR #16: Mesh-exact port refinement, physics-verified zero_delta, & sharp delta loss."""

from __future__ import annotations

import importlib.util
import sys
import types

import numpy as np
import torch
import trimesh

from creator_base.config import ActionHeadsConfig, Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.action_heads import ActionHeadsOutput, ContactManifoldHead, MTPOutput
from creator_base.models.creator2 import Creator2Model
from creator_base.train.losses import assembly_decision_loss
from creator_base.train.stage1 import Stage1PartBank, filter_steps_l0_physics
from creator_base.verifier.physics_verifier import PhysicsVerifier
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


class _NumpyRayIntersector:
    """Exact pure-NumPy Moller-Trumbore ray-triangle intersector matching Embree's API for tests."""

    def __init__(self, mesh: trimesh.Trimesh) -> None:
        tris = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces, dtype=np.int64)]
        self.v0 = tris[:, 0]
        self.e1 = tris[:, 1] - self.v0
        self.e2 = tris[:, 2] - self.v0

    def intersects_id(
        self,
        ray_origins: np.ndarray,
        ray_directions: np.ndarray,
        multiple_hits: bool = False,
        return_locations: bool = False,
    ):
        orig = np.asarray(ray_origins, dtype=np.float64)
        dirs = np.asarray(ray_directions, dtype=np.float64)
        eps = 1e-9
        # Vectorized over triangles [T] per ray batch [R, T, 3]
        h = np.cross(dirs[:, None, :], self.e2[None, :, :])
        a = np.sum(self.e1[None, :, :] * h, axis=-1)
        valid = np.abs(a) > eps
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        s = orig[:, None, :] - self.v0[None, :, :]
        u = inv_a * np.sum(s * h, axis=-1)
        q = np.cross(s, self.e1[None, :, :])
        v = inv_a * np.sum(dirs[:, None, :] * q, axis=-1)
        t = inv_a * np.sum(self.e2[None, :, :] * q, axis=-1)
        hit = valid & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7) & (t > 1e-7)

        t_masked = np.where(hit, t, np.inf)
        best_tri = np.argmin(t_masked, axis=1)
        best_t = t_masked[np.arange(len(orig)), best_tri]
        ok = np.isfinite(best_t)
        ray_idx = np.flatnonzero(ok).astype(np.int64)
        tri_idx = best_tri[ok].astype(np.int64)
        locs = orig[ok] + dirs[ok] * best_t[ok, None]
        if return_locations:
            return tri_idx, ray_idx, locs
        return tri_idx, ray_idx


def _load_sections_module():
    """Import sections.py cleanly even in environments without optional pyembree."""
    try:
        from creator_base.connectors import sections as mod

        return mod
    except ImportError:
        fake_pkg = types.ModuleType("creator_base.connectors")
        fake_pkg.__path__ = []
        fake_geom = types.ModuleType("creator_base.connectors.geometry")
        fake_geom.axes = lambda mesh: np.eye(3)
        saved = {
            k: sys.modules.get(k)
            for k in (
                "trimesh.ray.ray_pyembree",
                "creator_base.connectors",
                "creator_base.connectors.geometry",
                "creator_base.connectors.sections",
            )
        }
        try:
            sys.modules["trimesh.ray.ray_pyembree"] = types.SimpleNamespace(
                RayMeshIntersector=_NumpyRayIntersector
            )
            sys.modules["creator_base.connectors"] = fake_pkg
            sys.modules["creator_base.connectors.geometry"] = fake_geom
            spec = importlib.util.spec_from_file_location(
                "creator_base.connectors.sections", "creator_base/connectors/sections.py"
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules["creator_base.connectors.sections"] = mod
            spec.loader.exec_module(mod)
            return mod
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


def test_mesh_exact_port_refinement_stud_receiver_and_bores() -> None:
    """Stud, receiver (2D & 1D slot), and round/cross bore refinement recover exact CAD centers to <0.005 mm."""
    sec = _load_sections_module()

    # 1) Stud cylinder (R=2.4 mm, H=1.6 mm) protruding along +Y from flat deck at y=0
    deck = trimesh.creation.box(extents=[8.0, 3.2, 8.0])
    deck.apply_translation([0.0, -1.6, 0.0])
    stud = trimesh.creation.cylinder(radius=2.4, height=1.6, sections=64)
    # Cylinder default axis is Z; rotate to +Y with base at y=0, top at y=1.6
    rot_z_to_y = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0])
    stud.apply_transform(rot_z_to_y)
    stud.apply_translation([0.0, 0.8, 0.0])
    stud_mesh = trimesh.util.concatenate([deck, stud])
    ray_stud = _NumpyRayIntersector(stud_mesh)

    noisy_stud = np.array([0.042, 0.025, -0.031], dtype=np.float32)
    ref_stud = sec._refine_stud_point(
        ray_stud, noisy_stud, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), 4.8
    )
    assert np.linalg.norm(ref_stud - np.array([0.0, 0.0, 0.0])) < 0.005

    # 2) 2D enclosed receiver socket (inner cavity 4.8 x 4.8 mm, bottom rim at y=0, cavity in +Y, normal=-Y)
    wall_t = 1.6
    wall_h = 3.2
    w_px = trimesh.creation.box(extents=[wall_t, wall_h, 8.0]).apply_translation([2.4 + wall_t / 2, wall_h / 2, 0.0])
    w_nx = trimesh.creation.box(extents=[wall_t, wall_h, 8.0]).apply_translation([-(2.4 + wall_t / 2), wall_h / 2, 0.0])
    w_pz = trimesh.creation.box(extents=[8.0, wall_h, wall_t]).apply_translation([0.0, wall_h / 2, 2.4 + wall_t / 2])
    w_nz = trimesh.creation.box(extents=[8.0, wall_h, wall_t]).apply_translation([0.0, wall_h / 2, -(2.4 + wall_t / 2)])
    sock_2d = trimesh.util.concatenate([w_px, w_nx, w_pz, w_nz])
    ray_2d = _NumpyRayIntersector(sock_2d)

    noisy_2d = np.array([0.038, -0.022, -0.041], dtype=np.float32)
    n_dn = np.array([0.0, -1.0, 0.0])
    u_x = np.array([1.0, 0.0, 0.0])
    r_2d = sec.section(ray_2d, noisy_2d - 0.8 * n_dn, n_dn, u_x)
    ref_2d = sec._refine_receiver_point(ray_2d, noisy_2d, n_dn, u_x, 4.8, r_2d)
    assert np.linalg.norm(ref_2d - np.array([0.0, 0.0, 0.0])) < 0.005

    # 2b) 1D open-slot receiver (walls only along +-X, open along +-Z like a 1x8 brick middle slot)
    slot_1d = trimesh.util.concatenate([w_px, w_nx])
    ray_1d = _NumpyRayIntersector(slot_1d)
    noisy_1d = np.array([0.041, -0.019, 0.120], dtype=np.float32)
    r_1d = sec.section(ray_1d, noisy_1d - 0.8 * n_dn, n_dn, u_x)
    ref_1d = sec._refine_receiver_point(ray_1d, noisy_1d, n_dn, u_x, 4.8, r_1d)
    assert abs(ref_1d[0]) < 0.005  # X centered exactly between walls
    assert abs(ref_1d[1]) < 0.005  # Y snapped exactly to bottom rim y=0
    assert abs(ref_1d[2] - 0.120) < 0.01  # Open Z coordinate preserved without drift

    # 2c) 2x2 brick receiver (3003-style: outer walls at x=+6.4, z=+6.4 + center tube at (0,0) R=3.255;
    #     zero 180-deg opposing wall pairs -> refined by 3-tangent inscribed-circle solver!)
    w2_px = trimesh.creation.box(extents=[1.6, wall_h, 16.0]).apply_translation([7.2, wall_h / 2, 0.0])
    w2_nx = trimesh.creation.box(extents=[1.6, wall_h, 16.0]).apply_translation([-7.2, wall_h / 2, 0.0])
    w2_pz = trimesh.creation.box(extents=[16.0, wall_h, 1.6]).apply_translation([0.0, wall_h / 2, 7.2])
    w2_nz = trimesh.creation.box(extents=[16.0, wall_h, 1.6]).apply_translation([0.0, wall_h / 2, -7.2])
    tube = trimesh.creation.annulus(r_min=2.4, r_max=3.255, height=wall_h, sections=64)
    tube.apply_transform(rot_z_to_y)
    tube.apply_translation([0.0, wall_h / 2, 0.0])
    brick_2x2 = trimesh.util.concatenate([w2_px, w2_nx, w2_pz, w2_nz, tube])
    ray_2x2 = _NumpyRayIntersector(brick_2x2)
    noisy_2x2 = np.array([4.045, -0.028, 3.952], dtype=np.float32)
    r_2x2 = sec.section(ray_2x2, noisy_2x2 - 0.8 * n_dn, n_dn, u_x)
    ref_2x2 = sec._refine_receiver_point(ray_2x2, noisy_2x2, n_dn, u_x, 4.8, r_2x2)
    assert np.linalg.norm(ref_2x2 - np.array([4.0, 0.0, 4.0])) < 0.01

    # 3) Straight round through-bore (annulus r_in=2.4, r_max=5.0, mouth at z=+3.0, normal=+Z)
    bore_mesh = trimesh.creation.annulus(r_min=2.4, r_max=5.0, height=6.0, sections=64)
    ray_bore = _NumpyRayIntersector(bore_mesh)
    noisy_bore = np.array([0.038, -0.029, 3.023], dtype=np.float32)
    n_z = np.array([0.0, 0.0, 1.0])
    r_b = sec.section(ray_bore, noisy_bore - 1.25 * n_z, n_z, u_x)
    ref_bore, refit = sec._refine_bore_point(ray_bore, noisy_bore, n_z, u_x, "round", 4.8, r_b)
    assert np.linalg.norm(ref_bore - np.array([0.0, 0.0, 3.0])) < 0.005
    assert refit is not None and refit[0] == "round"


def test_physics_verified_zero_delta_labels_and_sharp_delta_gradient() -> None:
    """filter_steps_l0_physics stamps exact physics-verified target_zero_delta & beta=0.05 gives crisp sub-0.1mm grad."""
    torch.manual_seed(41)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    e0 = vocab.register_mesh("brick_a", make_brick_mesh(2, 4, 3, name="brick_a"))
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    _, base_y = engine._collision_body_height_and_y_offset(e0)
    lo_b, hi_b = engine._local_collision_bounds(e0)

    # Port 0 = exact top face (+Y); Port 1 = exact bottom face (-Y);
    # Port 2 = intentionally noisy bottom port shifted +0.08 mm inside body (so delta=0 penetrates 0.08 mm!)
    bank = Stage1PartBank(
        part_ids=["brick_a"],
        e_vocab=e0.e_part.unsqueeze(0),
        entries=[
            {
                "part_id": "brick_a",
                "port_pos_mm": torch.tensor(
                    [
                        [0.0, float(hi_b[1]), 0.0],
                        [0.0, float(lo_b[1]), 0.0],
                        [0.0, float(lo_b[1]) + 0.08, 0.0],
                    ],
                    dtype=torch.float32,
                ),
                "port_normal": torch.tensor(
                    [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]],
                    dtype=torch.float32,
                ),
            }
        ],
    )
    step_flush_ok = {
        "set_id": "s1",
        "prior_vocab_idx": np.array([0], dtype=np.int64),
        "prior_pos_mm": np.array([[0.0, base_y, 0.0]], dtype=np.float32),
        "prior_quat_xyzw": np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        "prior_color_role": np.array([0], dtype=np.int64),
        "prior_step": np.array([0], dtype=np.int64),
        "focus_idx_in_prior": 0,
        "parent_port_idx": 0,
        "child_port_idx": 1,
        "target_cos_sin": np.array([1.0, 0.0], dtype=np.float32),
        "target_delta_mm": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "child_vocab_idx": 0,
        "child_pos_mm": np.array([0.0, base_y + 9.6, 0.0], dtype=np.float32),
        "child_quat_xyzw": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "child_color_role": 0,
    }
    step_needs_delta = dict(step_flush_ok)
    step_needs_delta["child_port_idx"] = 2
    step_needs_delta["target_delta_mm"] = np.array([0.0, 0.0, 0.08], dtype=np.float32)

    # Genuine large geometric offset (e.g. 0.50 mm hinge/tire) must stay target_zero_delta=0.0
    # even when delta=0 would not collide.
    step_large_offset = dict(step_flush_ok)
    step_large_offset["target_delta_mm"] = np.array([0.50, 0.0, 0.0], dtype=np.float32)

    # Regression for 3935-1/6927-1: GT angle (1.5 deg off cardinal, inside 2.0-deg cardinal bucket)
    # clears a neighboring blocker brick at delta=0, while the snapped exact cardinal angle collides!
    from creator_base.geometry.kinematics import contact_manifold_to_world_pose

    theta_gt = np.deg2rad(1.5)
    cs_gt_tilt = np.array([np.cos(theta_gt), np.sin(theta_gt)], dtype=np.float32)
    # Place child on parent via exact ports at +1.5 deg with delta=0
    pw_tilt, qw_tilt, _ = contact_manifold_to_world_pose(
        parent_pos_mm=np.array([0.0, base_y, 0.0], dtype=np.float32),
        parent_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        parent_anchor_pos_mm=bank.entries[0]["port_pos_mm"][0].numpy(),
        parent_anchor_normal=bank.entries[0]["port_normal"][0].numpy(),
        child_anchor_pos_mm=bank.entries[0]["port_pos_mm"][1].numpy(),
        child_anchor_normal=bank.entries[0]["port_normal"][1].numpy(),
        cos_theta=float(cs_gt_tilt[0]),
        sin_theta=float(cs_gt_tilt[1]),
        delta_mm=np.zeros(3, dtype=np.float32),
    )
    from creator_base.geometry.kinematics import quat_to_rotmat_np

    hx, hz = float(hi_b[0]), float(hi_b[2])
    R_tilt = quat_to_rotmat_np(qw_tilt)
    corners_local = np.array(
        [[sx * hx, 0.0, sz * hz] for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=np.float64
    )
    corners_tilt = (corners_local @ R_tilt.T) + pw_tilt
    # Find which Z-half (+Z or -Z) of the +X face retracts INWARD under R_tilt relative to +hx
    pos_x_pos_z = float(corners_tilt[3, 0])  # (+hx, +hz)
    pos_x_neg_z = float(corners_tilt[2, 0])  # (+hx, -hz)
    retracted_x = min(pos_x_pos_z, pos_x_neg_z)
    sign_z = 1.0 if pos_x_pos_z < pos_x_neg_z else -1.0
    # Place blocker brick so its -X face sits at midpoint between retracted_x and +hx
    # (at 0-deg cardinal, child's +X face at +hx penetrates blocker by >0.05 mm; at +1.5 deg,
    # the corner overlapping blocker's Z range sits at retracted_x < blocker_min_x -> clears cleanly!)
    blocker_min_x = 0.5 * (retracted_x + hx)
    assert hx - blocker_min_x > 0.08
    blocker_pos = np.array(
        [blocker_min_x + hx, base_y + 9.6, sign_z * (2.0 * hz - 0.5)], dtype=np.float32
    )
    step_cardinal_collide = {
        "set_id": "s_card",
        "prior_vocab_idx": np.array([0, 0], dtype=np.int64),
        "prior_pos_mm": np.array([[0.0, base_y, 0.0], blocker_pos], dtype=np.float32),
        "prior_quat_xyzw": np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        "prior_color_role": np.array([0, 0], dtype=np.int64),
        "prior_step": np.array([0, 1], dtype=np.int64),
        "focus_idx_in_prior": 0,
        "parent_port_idx": 0,
        "child_port_idx": 1,
        "target_cos_sin": cs_gt_tilt,
        "target_delta_mm": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "child_vocab_idx": 0,
        "child_pos_mm": pw_tilt,
        "child_quat_xyzw": qw_tilt,
        "child_color_role": 0,
    }

    kept, audit = filter_steps_l0_physics(
        [step_flush_ok, step_needs_delta, step_large_offset, step_cardinal_collide],
        bank,
        vocab,
        verifier,
        filter_failures=True,
    )
    assert len(kept) == 4
    # (1) Cardinal + delta=0 valid -> cardinal=0, zero_delta=1.0
    assert kept[0]["target_angle_mode"] == 0 and kept[0]["target_zero_delta"] == 1.0
    # (2) Cardinal + delta=0 invalid, cardinal + gt_delta valid -> cardinal=0, zero_delta=0.0
    assert kept[1]["target_angle_mode"] == 0 and kept[1]["target_zero_delta"] == 0.0
    # (2b) Large genuine offset (>0.10 mm) with cardinal + gt_delta valid -> cardinal=0, zero_delta=0.0
    assert kept[2]["target_angle_mode"] == 0 and kept[2]["target_zero_delta"] == 0.0
    # (3) Cardinal + gt_delta still collides -> forced free angle=4, zero_delta=0.0 (zero target conflict!)
    assert kept[3]["target_angle_mode"] == 4 and kept[3]["target_zero_delta"] == 0.0
    assert audit["zero_delta_checked"] == 4
    assert audit["zero_delta_valid"] == 1
    assert audit["zero_delta_cardinal_rejected"] == 1
    assert audit["angle_mode_forced_free"] == 1

    # Verify assembly_decision_loss respects explicit target_angle_mode & target_zero_delta
    cfg = ActionHeadsConfig()
    head = ContactManifoldHead(cfg).train()
    B = 2
    out_tr = head(
        torch.randn(B, cfg.d_model),
        torch.randn(B, cfg.d_model),
        torch.randn(B, 4, 3),
        torch.nn.functional.normalize(torch.randn(B, 4, 3), dim=-1),
        torch.randn(B, 4, cfg.anchor_num_types),
        torch.randn(B, 4, cfg.anchor_feat_dim),
        torch.randn(B, 4, 3),
        torch.nn.functional.normalize(torch.randn(B, 4, 3), dim=-1),
        torch.randn(B, 4, cfg.anchor_num_types),
        torch.randn(B, 4, cfg.anchor_feat_dim),
        torch.zeros(B, dtype=torch.long),
        torch.zeros(B, dtype=torch.long),
    )
    actions = ActionHeadsOutput(
        focus_logits=torch.zeros(B, 8, requires_grad=True),
        op_logits=torch.zeros(B, 5, requires_grad=True),
        vocab_query=torch.zeros(B, cfg.d_vocab),
        vocab_logits=None,
        color_logits=torch.zeros(B, cfg.num_color_roles),
        critic_scores=torch.zeros(B, 3),
        mtp=MTPOutput(
            op_logits=torch.zeros(B, cfg.mtp_steps, 5),
            color_logits=torch.zeros(B, cfg.mtp_steps, cfg.num_color_roles),
            vocab_query=torch.zeros(B, cfg.mtp_steps, cfg.d_vocab),
        ),
        contact=out_tr,
    )
    # Sample 1 has target_cos_sin within 2 deg of 0 deg, yet target_angle_mode=4 (forced free)
    # must override the 2-deg heuristic!
    bd_free = assembly_decision_loss(
        actions=actions,
        target_focus_idx=torch.zeros(B, dtype=torch.long),
        target_op=torch.zeros(B, dtype=torch.long),
        target_pair_flat_idx=torch.zeros(B, dtype=torch.long),
        target_cos_sin=torch.tensor([[1.0, 0.0], [0.99966, 0.02618]], dtype=torch.float32),
        target_angle_mode=torch.tensor([0, 4], dtype=torch.long),
        target_delta_mm=torch.tensor([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]], dtype=torch.float32),
        target_zero_delta=torch.tensor([1.0, 0.0], dtype=torch.float32),
        target_valid=torch.tensor([1.0, 1.0], dtype=torch.float32),
    )
    bd_heuristic = assembly_decision_loss(
        actions=actions,
        target_focus_idx=torch.zeros(B, dtype=torch.long),
        target_op=torch.zeros(B, dtype=torch.long),
        target_pair_flat_idx=torch.zeros(B, dtype=torch.long),
        target_cos_sin=torch.tensor([[1.0, 0.0], [0.99966, 0.02618]], dtype=torch.float32),
        target_angle_mode=None,
        target_delta_mm=torch.tensor([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]], dtype=torch.float32),
        target_zero_delta=torch.tensor([1.0, 0.0], dtype=torch.float32),
        target_valid=torch.tensor([1.0, 1.0], dtype=torch.float32),
    )
    assert abs(bd_free.terms["angle_mode_ce"] - bd_heuristic.terms["angle_mode_ce"]) > 0.1
    assert "delta_l1" in bd_free.terms and "zero_delta_bce" in bd_free.terms
    bd_free.total.backward()
    assert head.delta_head.weight.grad is not None
    assert float(head.delta_head.weight.grad.abs().sum()) > 1e-3
    assert head.zero_delta_head.weight.grad is not None
    assert float(head.zero_delta_head.weight.grad.abs().sum()) > 1e-3
