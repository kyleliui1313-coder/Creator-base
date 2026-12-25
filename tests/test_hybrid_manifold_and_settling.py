"""Regression tests for PR #15: Hybrid Discrete-Continuous Contact Manifold, Bounded Compliance Settling, & L0 Hygiene Filter."""

from __future__ import annotations

import math

import numpy as np
import torch

from creator_base.config import ActionHeadsConfig, Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.kinematics import contact_manifold_to_world_pose
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.action_heads import ActionHeadsOutput, ContactManifoldHead, MTPOutput
from creator_base.models.creator2 import Creator2Model
from creator_base.train.losses import assembly_decision_loss
from creator_base.train.stage1 import Stage1PartBank, filter_steps_l0_physics
from creator_base.verifier.physics_verifier import PhysicsVerifier
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def test_hybrid_contact_manifold_cardinal_free_and_loss() -> None:
    """Verify exact 90-deg cardinal locking, free-angle preservation, zero-delta gating, and loss supervision."""
    torch.manual_seed(11)
    cfg = ActionHeadsConfig()
    head = ContactManifoldHead(cfg)

    B, Np, Nc = 4, 6, 5
    summary = torch.randn(B, cfg.d_model)
    focus = torch.randn(B, cfg.d_model)
    p_pos = torch.randn(B, Np, 3) * 10.0
    p_nrm = torch.nn.functional.normalize(torch.randn(B, Np, 3), dim=-1)
    p_tl = torch.randn(B, Np, cfg.anchor_num_types)
    p_ft = torch.randn(B, Np, cfg.anchor_feat_dim)
    c_pos = torch.randn(B, Nc, 3) * 10.0
    c_nrm = torch.nn.functional.normalize(torch.randn(B, Nc, 3), dim=-1)
    c_tl = torch.randn(B, Nc, cfg.anchor_num_types)
    c_ft = torch.randn(B, Nc, cfg.anchor_feat_dim)
    pa_idx = torch.zeros(B, dtype=torch.long)
    ca_idx = torch.zeros(B, dtype=torch.long)

    # 1) Legacy-safe default bias in eval(): defaults to free_angle (continuous) and non-zero delta
    head.eval()
    out_default = head(summary, focus, p_pos, p_nrm, p_tl, p_ft, c_pos, c_nrm, c_tl, c_ft, pa_idx, ca_idx)
    assert out_default.angle_mode_logits is not None and out_default.angle_mode_logits.shape == (B, 5)
    assert out_default.zero_delta_logit is not None and out_default.zero_delta_logit.shape == (B,)
    assert out_default.raw_cos_sin is not None and out_default.raw_delta_mm is not None
    torch.testing.assert_close(out_default.cos_sin, out_default.raw_cos_sin, rtol=0, atol=0)
    torch.testing.assert_close(out_default.delta_mm, out_default.raw_delta_mm, rtol=0, atol=0)
    legacy = {k: v for k, v in head.state_dict().items()
              if not k.startswith(("angle_mode_head.", "zero_delta_head."))}
    with torch.no_grad():
        head.angle_mode_head.bias[0] = 50
        head.zero_delta_head.bias.fill_(10)
        head.zero_delta_head.weight.fill_(1)
    head.load_state_dict(legacy, strict=True)
    loaded = head(summary, focus, p_pos, p_nrm, p_tl, p_ft, c_pos, c_nrm, c_tl, c_ft, pa_idx, ca_idx)
    for key in ("cos_sin", "delta_mm", "p_valid", "pair_logits"):
        torch.testing.assert_close(getattr(loaded, key), getattr(out_default, key), rtol=0, atol=0)
    # With default biases (+2 on free_angle, -2 on zero_delta) and small weights, check exact composition helper:
    raw_cs = torch.tensor(
        [
            [math.cos(math.radians(3.0)), math.sin(math.radians(3.0))],     # mode 0 -> exact 0 deg
            [math.cos(math.radians(92.0)), math.sin(math.radians(92.0))],   # mode 1 -> exact 90 deg
            [math.cos(math.radians(178.0)), math.sin(math.radians(178.0))], # mode 2 -> exact 180 deg
            [math.cos(math.radians(37.0)), math.sin(math.radians(37.0))],   # mode 4 -> exact continuous 37 deg
        ],
        dtype=torch.float32,
    )
    raw_d = torch.tensor(
        [[0.12, -0.05, 0.08], [0.09, 0.04, -0.02], [0.5, 0.0, 0.0], [0.3, -0.2, 0.1]],
        dtype=torch.float32,
    )
    mode_lg = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 5.0],
        ],
        dtype=torch.float32,
    )
    zero_lg = torch.tensor([4.0, 4.0, -4.0, -4.0], dtype=torch.float32)
    comp_cs, comp_d = head._compose_pose(raw_cs, raw_d, mode_lg, zero_lg)
    torch.testing.assert_close(comp_cs[0], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(comp_cs[1], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(comp_cs[2], torch.tensor([-1.0, 0.0]))
    torch.testing.assert_close(comp_cs[3], raw_cs[3])
    torch.testing.assert_close(comp_d[0], torch.zeros(3))
    torch.testing.assert_close(comp_d[1], torch.zeros(3))
    torch.testing.assert_close(comp_d[2], raw_d[2])
    torch.testing.assert_close(comp_d[3], raw_d[3])

    # 2) Forward & decode_topk_pairs agree in eval()
    p_i, c_i, _, cs_k, d_k, pv_k = head.decode_topk_pairs(
        summary[:1], focus[:1], p_pos[:1], p_nrm[:1], p_tl[:1], p_ft[:1],
        c_pos[:1], c_nrm[:1], c_tl[:1], c_ft[:1], top_p=2,
    )
    out_single = head(
        summary[:1], focus[:1], p_pos[:1], p_nrm[:1], p_tl[:1], p_ft[:1],
        c_pos[:1], c_nrm[:1], c_tl[:1], c_ft[:1], p_i[:1], c_i[:1],
    )
    torch.testing.assert_close(cs_k[0], out_single.cos_sin[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(d_k[0], out_single.delta_mm[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pv_k[0], out_single.p_valid[0], atol=1e-5, rtol=1e-5)

    # 3) Training mode: assembly_decision_loss supervises angle_mode_ce & zero_delta_bce with gradients
    head.train()
    out_tr = head(summary, focus, p_pos, p_nrm, p_tl, p_ft, c_pos, c_nrm, c_tl, c_ft, pa_idx, ca_idx)
    dummy_actions = ActionHeadsOutput(
        focus_logits=torch.zeros(B, 10, requires_grad=True),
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
    t_cs = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [math.cos(math.radians(37.0)), math.sin(math.radians(37.0))],
            [-1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    t_delta = torch.tensor(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    # Mark sample 3 as hard negative (target_valid = 0) to confirm no leakage
    t_valid = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    bd = assembly_decision_loss(
        actions=dummy_actions,
        target_focus_idx=torch.zeros(B, dtype=torch.long),
        target_op=torch.zeros(B, dtype=torch.long),
        target_pair_flat_idx=torch.zeros(B, dtype=torch.long),
        target_cos_sin=t_cs,
        target_delta_mm=t_delta,
        target_valid=t_valid,
    )
    assert "angle_mode_ce" in bd.terms and "zero_delta_bce" in bd.terms
    bd.total.backward()
    assert head.angle_mode_head.weight.grad is not None and head.angle_mode_head.weight.grad.abs().sum() > 0
    assert head.zero_delta_head.weight.grad is not None and head.zero_delta_head.weight.grad.abs().sum() > 0
    assert head.angle_head.weight.grad is not None and head.angle_head.weight.grad.abs().sum() > 0
    assert head.delta_head.weight.grad is not None and head.delta_head.weight.grad.abs().sum() > 0

    # 4) Total inference budget stays strictly <= 40.0M
    model = Creator2Model(Creator2Config())
    audit = model.parameter_summary()
    assert audit["total_inference"] <= 40_000_000


def test_bounded_compliance_settling_accepts_small_jitter_rejects_large_error(monkeypatch) -> None:
    """Bounded settling resolves <=5 deg grazing jitter on chosen port pair, but never rescues >=30 deg errors."""
    torch.manual_seed(21)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    m_base = make_brick_mesh(2, 4, 3, name="base_2x4")
    m_child = make_brick_mesh(2, 4, 3, name="child_2x4")
    e_base = vocab.register_mesh("base_2x4", m_base)
    e_child = vocab.register_mesh("child_2x4", m_child)

    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    _, base_y = engine._collision_body_height_and_y_offset(e_base)

    # Place two side-by-side base bricks with a 0.1 mm aisle so a 2.5-deg yaw on top brick grazes the neighbor!
    p0 = engine._make_part_state(
        entry=e_base, instance_id=0,
        pos_mm=np.array([0.0, base_y, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0, color_hex="#e85d19", step_placed=0, grounded=True, subassembly_id="root",
    )
    # Neighbor wall sitting flush beside the upper brick slot (x = 16.02 mm, y = base_y + 9.6 mm)
    p1 = engine._make_part_state(
        entry=e_base, instance_id=1,
        pos_mm=np.array([16.02, base_y + 9.6, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0, color_hex="#e85d19", step_placed=1, grounded=False, subassembly_id="root",
    )
    parts = [p0, p1]

    # Synthetic exact top/bottom anchors aligned at the brick body interface
    body_h, _ = engine._collision_body_height_and_y_offset(e_base)
    lo_b, hi_b = engine._local_collision_bounds(e_base)
    p_anc = {
        "pos_mm": torch.tensor([[[0.0, float(hi_b[1]), 0.0]]], dtype=torch.float32),
        "normal": torch.tensor([[[0.0, 1.0, 0.0]]], dtype=torch.float32),
    }
    c_anc = {
        "pos_mm": torch.tensor([[[0.0, float(lo_b[1]), 0.0]]], dtype=torch.float32),
        "normal": torch.tensor([[[0.0, -1.0, 0.0]]], dtype=torch.float32),
    }

    # Verify exact 0 deg passes, while 2.5 deg yaw penetrates neighbor p1
    pos_0, quat_0, _ = contact_manifold_to_world_pose(
        p0.pos_mm, p0.quat_xyzw,
        p_anc["pos_mm"][0, 0].numpy(), p_anc["normal"][0, 0].numpy(),
        c_anc["pos_mm"][0, 0].numpy(), c_anc["normal"][0, 0].numpy(),
        cos_theta=1.0, sin_theta=0.0, delta_mm=np.zeros(3, dtype=np.float32),
    )
    chk_0 = verifier.check_placement(
        engine._make_part_state(e_child, 2, pos_0, quat_0, 0, "#e85d19", 2, False, "root"), parts
    )
    assert chk_0.valid

    th_small = math.radians(2.5)
    pos_j, quat_j, _ = contact_manifold_to_world_pose(
        p0.pos_mm, p0.quat_xyzw,
        p_anc["pos_mm"][0, 0].numpy(), p_anc["normal"][0, 0].numpy(),
        c_anc["pos_mm"][0, 0].numpy(), c_anc["normal"][0, 0].numpy(),
        cos_theta=math.cos(th_small), sin_theta=math.sin(th_small), delta_mm=np.zeros(3, dtype=np.float32),
    )
    chk_j = verifier.check_placement(
        engine._make_part_state(e_child, 2, pos_j, quat_j, 0, "#e85d19", 2, False, "root"), parts
    )
    assert not chk_j.valid and chk_j.reason.startswith("penetration")

    # 1) Settling rescues 2.5-deg grazing jitter within <= 5 deg
    settled = engine.settle_contact_pose(
        parent_part=p0, parent_anchors=p_anc, child_entry=e_child, child_anchors=c_anc,
        p_a=0, c_a=0, cos_t=math.cos(th_small), sin_t=math.sin(th_small),
        delta_mm=np.zeros(3, dtype=np.float32), parts=parts, step_id=2,
        color_role=0, color_hex="#e85d19", subassembly_id="root", max_angle_deg=5.0,
    )
    assert settled is not None
    _ps, _qs, _as, chk_s, shift_deg = settled
    assert chk_s.valid and shift_deg <= 5.0

    # 2) Settling MUST REFUSE a 30-deg wrong orientation (zero cheating!)
    th_bad = math.radians(30.0)
    refused = engine.settle_contact_pose(
        parent_part=p0, parent_anchors=p_anc, child_entry=e_child, child_anchors=c_anc,
        p_a=0, c_a=0, cos_t=math.cos(th_bad), sin_t=math.sin(th_bad),
        delta_mm=np.zeros(3, dtype=np.float32), parts=parts, step_id=2,
        color_role=0, color_hex="#e85d19", subassembly_id="root", max_angle_deg=5.0,
    )
    assert refused is None

    # A larger caller budget cannot expand the hard 5 degree bound. Verify
    # every trial preserves the actual selected pair and the model's delta.
    attempts = []
    def trace(**kwargs):
        attempts.append(kwargs)
        return contact_manifold_to_world_pose(**kwargs)

    monkeypatch.setattr("creator_base.inference.engine.contact_manifold_to_world_pose", trace)
    delta = np.array([0.2, -0.1, 0.3], dtype=np.float32)
    engine.settle_contact_pose(
        parent_part=p0, parent_anchors=p_anc, child_entry=e_child, child_anchors=c_anc,
        p_a=0, c_a=0, cos_t=math.cos(th_bad), sin_t=math.sin(th_bad), delta_mm=delta,
        parts=parts, step_id=2, color_role=0, color_hex="#e85d19", subassembly_id="root",
        max_angle_deg=90,
    )
    assert attempts
    for probe in attempts:
        assert abs(math.degrees(math.atan2(probe["sin_theta"], probe["cos_theta"]) - th_bad)) <= 5.000001
        np.testing.assert_array_equal(probe["delta_mm"], delta)
        np.testing.assert_array_equal(probe["parent_anchor_pos_mm"], p_anc["pos_mm"][0,0].numpy())
        np.testing.assert_array_equal(probe["child_anchor_pos_mm"], c_anc["pos_mm"][0,0].numpy())


def test_l0_physics_hygiene_filter_drops_dirty_train_keeps_val_test() -> None:
    """filter_steps_l0_physics removes CAD-overlapping steps from train while keeping val/test intact."""
    torch.manual_seed(33)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    e0 = vocab.register_mesh("brick_a", make_brick_mesh(2, 4, 3, name="brick_a"))
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    _, base_y = engine._collision_body_height_and_y_offset(e0)

    bank = Stage1PartBank(
        part_ids=["brick_a"],
        e_vocab=e0.e_part.unsqueeze(0),
        entries=[{"part_id": "brick_a"}],
    )
    good_step = {
        "set_id": "s1",
        "prior_vocab_idx": np.array([0], dtype=np.int64),
        "prior_pos_mm": np.array([[0.0, base_y, 0.0]], dtype=np.float32),
        "prior_quat_xyzw": np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        "prior_color_role": np.array([0], dtype=np.int64),
        "prior_step": np.array([0], dtype=np.int64),
        "child_vocab_idx": 0,
        "child_pos_mm": np.array([0.0, base_y + 9.6, 0.0], dtype=np.float32),
        "child_quat_xyzw": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "child_color_role": 0,
    }
    bad_step = dict(good_step)
    bad_step["child_pos_mm"] = np.array([0.0, base_y + 7.0, 0.0], dtype=np.float32)  # 2.6 mm overlap

    kept_train, audit_tr = filter_steps_l0_physics(
        [good_step, bad_step], bank, vocab, verifier, filter_failures=True
    )
    assert len(kept_train) == 1
    assert kept_train[0]["l0_physics_valid"] is True
    assert audit_tr["checked"] == 2 and audit_tr["passed"] == 1 and audit_tr["filtered"] == 1

    kept_val, audit_val = filter_steps_l0_physics(
        [good_step, bad_step], bank, vocab, verifier, filter_failures=False
    )
    assert len(kept_val) == 2
    assert [r["l0_physics_valid"] for r in kept_val] == [True, False]
    assert audit_val["checked"] == 2 and audit_val["passed"] == 1 and audit_val["filtered"] == 0

    floating = dict(good_step, child_pos_mm=np.array([0., base_y + 30., 0.], dtype=np.float32))
    kept, audit = filter_steps_l0_physics([floating], bank, vocab, verifier, filter_failures=True)
    assert len(kept) == 1 and not kept[0]["l0_physics_valid"] and audit["filtered"] == 0
