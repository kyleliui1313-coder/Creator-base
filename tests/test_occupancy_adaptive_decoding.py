"""Regression tests for PR #17: Occupancy-aware port deprioritization, compatibility bias & adaptive search."""

from __future__ import annotations

import numpy as np
import torch

from creator_base.config import Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.train.stage1 import evaluate_stage1_rollout
from creator_base.verifier.physics_verifier import PhysicsVerifier
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def test_port_compatibility_and_soft_occupancy_pair_bias() -> None:
    """Verify pure-geometry compatibility rules, co-located axial twin marking, and soft logit penalties."""
    torch.manual_seed(7)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    e_p = vocab.register_mesh("parent_part", make_brick_mesh(2, 4, 3, name="parent_part"))
    e_c = vocab.register_mesh("child_part", make_brick_mesh(2, 4, 3, name="child_part"))

    # Install synthetic Pilot-like ports aligned with active_anchors() (4 ports on parent, 4 on child)
    # Parent ports: 0=stud, 1=receiver, 2=round_bore (+X), 3=round_bore axial twin (-X at same point!)
    e_p.port_pos_mm = torch.tensor(
        [[0.0, 4.8, 0.0], [0.0, -4.8, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    e_p.port_normal = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    e_p.port_type_logits = torch.zeros(4, 6)
    e_p.port_feat = torch.zeros(4, 64)
    e_p.ports = [
        {"role": 1, "kind": "stud", "width": 4.8},
        {"role": 2, "kind": "receiver", "width": 4.8},
        {"role": 3, "kind": "round_bore", "section_width": 4.8},
        {"role": 3, "kind": "round_bore", "section_width": 4.8},
    ]

    # Child ports: 0=stud, 1=receiver, 2=pin (4.8mm), 3=axle (4.8mm)
    e_c.port_pos_mm = torch.tensor(
        [[0.0, 4.8, 0.0], [0.0, -4.8, 0.0], [0.0, 0.0, 4.0], [0.0, 0.0, -4.0]],
        dtype=torch.float32,
    )
    e_c.port_normal = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        dtype=torch.float32,
    )
    e_c.port_type_logits = torch.zeros(4, 6)
    e_c.port_feat = torch.zeros(4, 64)
    e_c.ports = [
        {"role": 1, "kind": "stud", "width": 4.8},
        {"role": 2, "kind": "receiver", "width": 4.8},
        {"role": 4, "kind": "pin", "width": 4.8},
        {"role": 5, "kind": "axle", "width": 4.8},
    ]

    # Mark parent port 2 (round_bore) occupied -> co-located axial twin port 3 must also be marked!
    occ: set[tuple[int, int]] = set()
    Creator2AssemblyEngine._mark_port_occupied(occ, instance_id=10, entry=e_p, port_idx=2)
    assert (10, 2) in occ and (10, 3) in occ
    assert (10, 0) not in occ and (10, 1) not in occ

    bias, occ_mask, compat_mask = Creator2AssemblyEngine._build_pair_bias(
        parent_entry=e_p,
        child_entry=e_c,
        parent_instance_id=10,
        occupied_ports=occ,
        occupied_port_penalty=8.0,
        incompatible_pair_penalty=12.0,
        device=torch.device("cpu"),
    )
    assert bias is not None and occ_mask is not None and compat_mask is not None
    # Compatible matrix checks:
    # (0=stud, 1=receiver) -> True; (0=stud, 0=stud) -> False
    assert bool(compat_mask[0, 1]) is True and bool(compat_mask[0, 0]) is False
    # (1=receiver, 0=stud) -> True; (1=receiver, 1=receiver) -> False
    assert bool(compat_mask[1, 0]) is True and bool(compat_mask[1, 1]) is False
    # (2=round_bore, 2=pin) -> True; (2=round_bore, 3=axle) -> False
    assert bool(compat_mask[2, 2]) is True and bool(compat_mask[2, 3]) is False
    # Bias values must be finite soft penalties (never -inf!)
    assert torch.isfinite(bias).all()
    assert float(bias[0, 1]) == 0.0
    assert float(bias[0, 0]) == -12.0
    assert float(bias[2, 2]) == -8.0   # compatible but occupied -> -8
    assert float(bias[2, 3]) == -20.0  # incompatible AND occupied -> -20

    # Verify decode_topk_pairs respects pair_bias cleanly
    d = model.cfg.heads.d_model
    summary = torch.randn(1, d)
    focus = torch.randn(1, d)
    p_idx, c_idx, _, _, _, _ = model.heads.contact_manifold.decode_topk_pairs(
        summary,
        focus,
        e_p.port_pos_mm.unsqueeze(0),
        e_p.port_normal.unsqueeze(0),
        e_p.port_type_logits.unsqueeze(0),
        e_p.port_feat.unsqueeze(0),
        e_c.port_pos_mm.unsqueeze(0),
        e_c.port_normal.unsqueeze(0),
        e_c.port_type_logits.unsqueeze(0),
        e_c.port_feat.unsqueeze(0),
        top_p=2,
        pair_bias=bias,
    )
    top_pairs = set(zip(p_idx.tolist(), c_idx.tolist()))
    # The only 2 zero-penalty pairs are (0, 1) and (1, 0)
    assert top_pairs == {(0, 1), (1, 0)}


def test_occupancy_deprioritization_and_adaptive_search_unblock_strict_rollout() -> None:
    """When Top-P base tier is blocked by an occupied port, occupancy bias & adaptive search rescue pure-model ADD."""
    torch.manual_seed(123)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    e0 = vocab.register_mesh("brick_a", make_brick_mesh(2, 4, 3, name="brick_a"))
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    _, base_y = engine._collision_body_height_and_y_offset(e0)
    lo_b, hi_b = engine._local_collision_bounds(e0)

    # Port 0: bottom receiver (valid child port); Ports 1..4: studs pointing into ground (-Y -> fail);
    # Port 5: exact top stud (+Y -> valid parent port).
    p_pos = torch.tensor(
        [
            [0.0, float(lo_b[1]), 0.0],
            [1.0, float(lo_b[1]), 0.0],
            [-1.0, float(lo_b[1]), 0.0],
            [2.0, float(lo_b[1]), 0.0],
            [-2.0, float(lo_b[1]), 0.0],
            [0.0, float(hi_b[1]), 0.0],  # port 5: exact top face (+Y)
        ],
        dtype=torch.float32,
    )
    p_nrm = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    e0.port_pos_mm = p_pos
    e0.port_normal = p_nrm
    e0.port_type_logits = torch.zeros(6, 6)
    e0.port_feat = torch.zeros(6, 64)
    e0.ports = [
        {"role": 2, "kind": "receiver", "width": 4.8},  # port 0: bottom receiver (valid child port)
        {"role": 1, "kind": "stud", "width": 4.8},
        {"role": 1, "kind": "stud", "width": 4.8},
        {"role": 1, "kind": "stud", "width": 4.8},
        {"role": 1, "kind": "stud", "width": 4.8},
        {"role": 1, "kind": "stud", "width": 4.8},      # port 5: top stud (valid parent port)
    ]

    with torch.no_grad():
        # Lock hybrid pose head to exact 0-deg cardinal + zero delta
        model.heads.contact_manifold.angle_mode_head.weight.zero_()
        model.heads.contact_manifold.angle_mode_head.bias.copy_(
            torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0])
        )
        model.heads.contact_manifold.zero_delta_head.weight.zero_()
        model.heads.contact_manifold.zero_delta_head.bias.fill_(5.0)

    seed = engine._make_part_state(
        entry=e0,
        instance_id=0,
        pos_mm=np.array([0.0, base_y, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0,
        color_hex="#e85d19",
        step_placed=0,
        grounded=True,
        subassembly_id="root",
    )

    # First mark port 5 occupied so with top_p=1 & adaptive_search=False it is deprioritized below ports 1..4
    # -> base tier stalls (ir is None); turning adaptive_search=True expands Pair and STILL rescues (5, 0)
    # because occupancy penalty is soft (never hard-masked to -inf)!
    parts_base = [seed]
    ir_stall, _ = engine.step_build(
        parts=parts_base,
        step_id=1,
        top_k_candidates=1,
        top_f_focus=1,
        top_p_pairs=1,
        force_op="ADD",
        allow_fallback=False,
        prefer_model_pose=True,
        occupied_ports={(0, 5)},
        occupied_port_penalty=8.0,
        incompatible_pair_penalty=12.0,
        adaptive_search=False,
        enable_compliance_settling=False,
    )
    assert ir_stall is None

    parts_rescue = [seed]
    ir_rescue, _ = engine.step_build(
        parts=parts_rescue,
        step_id=1,
        top_k_candidates=1,
        top_f_focus=1,
        top_p_pairs=1,
        force_op="ADD",
        allow_fallback=False,
        prefer_model_pose=True,
        occupied_ports={(0, 5)},
        occupied_port_penalty=8.0,
        incompatible_pair_penalty=12.0,
        adaptive_search=True,
        adaptive_max_focus=2,
        adaptive_max_vocab=2,
        adaptive_max_pairs=36,
        enable_compliance_settling=False,
    )
    assert ir_rescue is not None and engine.last_placement_source == "model_contact"
    assert engine.last_step_diagnostics["accepted_search_tier"] == 1
    assert engine.last_step_diagnostics["accepted_parent_port_idx"] == 5

    # Fresh scene: adaptive_search=True + occupied_ports tracking places (5, 0) and marks BOTH ports occupied
    parts_adapt = [seed]
    occ_adapt: set[tuple[int, int]] = set()
    ir, _ = engine.step_build(
        parts=parts_adapt,
        step_id=1,
        top_k_candidates=1,
        top_f_focus=1,
        top_p_pairs=1,
        force_op="ADD",
        allow_fallback=False,
        prefer_model_pose=True,
        occupied_ports=occ_adapt,
        occupied_port_penalty=8.0,
        incompatible_pair_penalty=12.0,
        adaptive_search=True,
        adaptive_max_focus=2,
        adaptive_max_vocab=2,
        adaptive_max_pairs=36,
        enable_compliance_settling=False,
    )
    assert ir is not None and engine.last_placement_source == "model_contact"
    assert len(parts_adapt) == 2
    assert engine.last_step_diagnostics["accepted_parent_port_idx"] == 5
    assert engine.last_step_diagnostics["accepted_child_port_idx"] == 0
    # Both parent port (0, 5) and child port (1, 0) must now be tracked as occupied!
    assert (0, 5) in occ_adapt and (1, 0) in occ_adapt
    assert engine.last_step_diagnostics["accepted_parent_is_support"] is True
    assert engine.last_step_diagnostics["accepted_pair_compatible"] is True
    assert engine.last_step_diagnostics["occupied_marked_this_step"] is True

    # P0 guard: if accepted placement uses an INCOMPATIBLE port pair (e.g. stud-to-stud),
    # do NOT taint occupied_ports!
    e0.ports[0] = {"role": 1, "kind": "stud", "width": 4.8}  # now (5=stud, 0=stud) is incompatible
    parts_incompat = [seed]
    occ_incompat: set[tuple[int, int]] = set()
    ir_inc, _ = engine.step_build(
        parts=parts_incompat,
        step_id=1,
        top_k_candidates=1,
        top_f_focus=1,
        top_p_pairs=1,
        force_op="ADD",
        allow_fallback=False,
        prefer_model_pose=True,
        occupied_ports=occ_incompat,
        occupied_port_penalty=8.0,
        incompatible_pair_penalty=0.0,
        adaptive_search=True,
        adaptive_max_focus=2,
        adaptive_max_vocab=2,
        adaptive_max_pairs=36,
        enable_compliance_settling=False,
    )
    assert ir_inc is not None
    assert engine.last_step_diagnostics["accepted_pair_compatible"] is False
    assert engine.last_step_diagnostics["occupied_marked_this_step"] is False
    assert len(occ_incompat) == 0

    # Restore valid receiver role on port 0, then verify P0 non-supporting parent guard:
    # place a distant neighbor brick at x=+100 mm; give parent port 5 an offset at x=+100 mm so
    # the child lands on top of the neighbor (support_indices=[1]) rather than selected parent (instance 0)!
    e0.ports[0] = {"role": 2, "kind": "receiver", "width": 4.8}
    e0.port_pos_mm[5] = torch.tensor([100.0, float(hi_b[1]), 0.0], dtype=torch.float32)
    neighbor = engine._make_part_state(
        entry=e0,
        instance_id=99,
        pos_mm=np.array([100.0, base_y, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0,
        color_hex="#e85d19",
        step_placed=1,
        grounded=True,
        subassembly_id="root",
    )
    parts_other_sup = [seed, neighbor]
    occ_other_sup: set[tuple[int, int]] = set()
    ir_other, _ = engine.step_build(
        parts=parts_other_sup,
        step_id=2,
        focus_hint_idx=0,
        top_k_candidates=1,
        top_f_focus=2,
        top_p_pairs=10,
        force_op="ADD",
        allow_fallback=False,
        prefer_model_pose=True,
        occupied_ports=occ_other_sup,
        incompatible_pair_penalty=12.0,
        adaptive_search=False,
        enable_compliance_settling=False,
    )
    assert ir_other is not None
    assert engine.last_step_diagnostics["accepted_parent_is_support"] is False
    assert engine.last_step_diagnostics["occupied_marked_this_step"] is False
    assert len(occ_other_sup) == 0

    # Restore port 5 back to exact top face of brick_a
    e0.port_pos_mm[5] = torch.tensor([0.0, float(hi_b[1]), 0.0], dtype=torch.float32)

    # P1: verify production assemble() entry point syncs occupancy tracking & adaptive search
    res_asm = engine.assemble(
        num_steps=3,
        top_f_focus=1,
        top_k_candidates=1,
        top_p_pairs=1,
        force_op="ADD",
        allow_fallback=False,
        prefer_model_pose=True,
        adaptive_search=True,
        adaptive_max_focus=2,
        adaptive_max_vocab=2,
        adaptive_max_pairs=36,
    )
    assert len(res_asm.parts) == 3
    assert engine.last_step_diagnostics["occupied_ports_tracked"] >= 4

    # Verify evaluate_stage1_rollout surfaces all new tier & occupancy audit fields cleanly
    metrics = evaluate_stage1_rollout(
        model=model,
        vocab=vocab,
        num_episodes=1,
        num_steps=2,
        top_k_candidates=1,
        top_f_focus=1,
        top_p_pairs=1,
        allow_fallback=False,
        adaptive_search=True,
        adaptive_max_focus=2,
        adaptive_max_vocab=2,
        adaptive_max_pairs=36,
        enable_compliance_settling=False,
        device="cpu",
    )
    assert metrics["adaptive_search"] == 1.0
    assert metrics["completion_rate"] == 1.0
    assert metrics["fallback_rate"] == 0.0
    assert "tier0_accept_rate" in metrics and "tier1_accept_rate" in metrics and "tier2_accept_rate" in metrics
    assert "occupied_candidates_tried_rate" in metrics and "incompatible_candidates_tried_rate" in metrics
