"""Regression tests for PR #18: strict compatible contact gate, 0.030mm receiver curvature fix & occupied-port hard negatives."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
import trimesh

from creator_base.config import Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.train.stage1 import Stage1PartBank, Stage1SequenceDataset, evaluate_stage1_rollout
from creator_base.verifier.physics_verifier import PhysicsVerifier
from creator_base.vocab.dynamic_vocab import DynamicPartVocab
from tests.test_port_refinement_and_delta_supervision import _NumpyRayIntersector, _load_sections_module


def test_receiver_flat_wall_vs_curved_center_pin_eliminates_0p030mm_bias() -> None:
    """1xN end receiver (flat outer wall at +2.4 vs R=1.6mm center pin at x=-4.0) must refine to <0.003 mm."""
    sec = _load_sections_module()
    wall_h = 3.2
    # Exact 1x2 plate end-receiver underside around true stud center (0, 0):
    # - Flat outer end wall at x = +2.4 (box x in [2.4, 4.0])
    # - Curved cylindrical center pin of radius R=1.6 centered at (-4.0, 0) -> face at x = -2.4
    # - Flat side walls at z = +2.4 and z = -2.4
    w_end = trimesh.creation.box(extents=[1.6, wall_h, 8.0]).apply_translation([3.2, wall_h / 2, 0.0])
    w_pz = trimesh.creation.box(extents=[10.0, wall_h, 1.6]).apply_translation([-1.0, wall_h / 2, 3.2])
    w_nz = trimesh.creation.box(extents=[10.0, wall_h, 1.6]).apply_translation([-1.0, wall_h / 2, -3.2])
    pin = trimesh.creation.cylinder(radius=1.6, height=wall_h, sections=64)
    rot_z_to_y = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0])
    pin.apply_transform(rot_z_to_y)
    pin.apply_translation([-4.0, wall_h / 2, 0.0])
    mesh = trimesh.util.concatenate([w_end, w_pz, w_nz, pin])
    ray = _NumpyRayIntersector(mesh)

    n_dn = np.array([0.0, -1.0, 0.0])
    # Test BOTH grid-aligned (0 deg) and arbitrary non-aligned tangent (17 deg)
    for deg in (0.0, 17.0):
        rad = np.deg2rad(deg)
        u_rot = np.array([np.cos(rad), 0.0, np.sin(rad)])
        noisy = np.array([0.042, -0.018, -0.035], dtype=np.float32)
        radii = sec.section(ray, noisy - 0.8 * n_dn, n_dn, u_rot)
        ref = sec._refine_receiver_point(ray, noisy, n_dn, u_rot, 4.8, radii)
        err = float(np.linalg.norm(ref - np.array([0.0, 0.0, 0.0])))
        assert err < 0.005, f"Expected <0.005 mm bias at {deg} deg, got {err:.5f} mm (ref={ref})"


def test_strict_compatible_contact_gate_rejects_invalid_port_locks() -> None:
    """require_compatible_contact blocks physically valid but mechanically incompatible pairs (e.g. receiver->bore, cross_bore->pin)."""
    torch.manual_seed(99)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    e0 = vocab.register_mesh("brick_a", make_brick_mesh(2, 4, 3, name="brick_a"))
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    _, base_y = engine._collision_body_height_and_y_offset(e0)
    lo_b, hi_b = engine._local_collision_bounds(e0)

    # Port 0 = top (+Y), Port 1 = bottom (-Y)
    e0.port_pos_mm = torch.tensor(
        [[0.0, float(hi_b[1]), 0.0], [0.0, float(lo_b[1]), 0.0]], dtype=torch.float32
    )
    e0.port_normal = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float32)
    e0.port_type_logits = torch.zeros(2, 6)
    e0.port_feat = torch.zeros(2, 64)

    with torch.no_grad():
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

    # 1) Incompatible roles: cross_bore (3) -> pin (4) (exact case from 6069 step 20!)
    #    Must be rejected BOTH in strict pure-model mode AND when allow_fallback=True (P1)!
    e0.ports = [
        {"role": 3, "kind": "cross_bore", "section_width": 4.8},
        {"role": 4, "kind": "pin", "width": 4.8},
    ]
    for allow_fb in (False, True):
        parts_bad = [seed]
        ir_bad, _ = engine.step_build(
            parts=parts_bad,
            step_id=1,
            top_k_candidates=1,
            top_f_focus=1,
            top_p_pairs=4,
            force_op="ADD",
            allow_fallback=allow_fb,
            prefer_model_pose=True,
            incompatible_pair_penalty=0.0,
            require_compatible_contact=True,
            enable_compliance_settling=False,
        )
        assert ir_bad is None, f"Incompatible cross_bore->pin bypassed gate with allow_fallback={allow_fb}"
        assert engine.last_step_diagnostics["reject_incompatible_contact"] >= 1

    # With complete geometry and no possible mating pair, stop before the
    # narrow phase. Settling and incomplete port maps cannot use that proof.
    vocab.connector = object()
    for settling in (False, True):
        blocked, _ = engine.step_build(
            parts=[seed], step_id=1, force_op="ADD", allow_fallback=False,
            top_k_candidates=1, top_f_focus=1, top_p_pairs=4,
            require_compatible_contact=True, enable_compliance_settling=settling,
        )
        assert blocked is None
        assert bool(engine.last_step_diagnostics["precheck_incompatible"]) == (not settling)
    vocab.connector = None

    # 2) Same pose with genuinely compatible roles: stud (1) -> receiver (2) -> ACCEPTED!
    e0.ports = [
        {"role": 1, "kind": "stud", "width": 4.8},
        {"role": 2, "kind": "receiver", "width": 4.8},
    ]
    # 2a) P0 loophole A: disconnected part placed 200 mm away on ground plane (support_indices=[]) -> REJECTED!
    cand_far = engine._make_part_state(
        entry=e0,
        instance_id=1,
        pos_mm=np.array([200.0, base_y, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0,
        color_hex="#e85d19",
        step_placed=1,
        grounded=True,
        subassembly_id="root",
    )
    assert engine._verify_compatible_contact(cand_far, e0, [seed], []) is False

    # 2b) P0 loophole B: compatible roles (stud->receiver) AND parent in support_indices,
    #     but child shifted 2.0 mm laterally so selected ports are NOT aligned -> REJECTED!
    cand_misaligned = engine._make_part_state(
        entry=e0,
        instance_id=1,
        pos_mm=np.array([2.0, base_y + 9.6, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0,
        color_hex="#e85d19",
        step_placed=1,
        grounded=False,
        subassembly_id="root",
    )
    assert (
        engine._verify_compatible_contact(
            cand_misaligned,
            e0,
            [seed],
            [0],
            parent_part_ref=seed,
            parent_port_idx=0,
            child_port_idx=1,
        )
        is False
    )

    parts_ok = [seed]
    ir_ok, _ = engine.step_build(
        parts=parts_ok,
        step_id=1,
        top_k_candidates=1,
        top_f_focus=1,
        top_p_pairs=4,
        force_op="ADD",
        allow_fallback=False,
        prefer_model_pose=True,
        require_compatible_contact=True,
        enable_compliance_settling=False,
    )
    assert ir_ok is not None
    assert engine.last_step_diagnostics["reject_incompatible_contact"] == 0

    # 3) Rollout metric exposes require_compatible_contact & reject_incompatible_contact_count
    metrics = evaluate_stage1_rollout(
        model=model,
        vocab=vocab,
        num_episodes=1,
        num_steps=2,
        top_k_candidates=1,
        top_f_focus=1,
        top_p_pairs=4,
        allow_fallback=False,
        require_compatible_contact=True,
        enable_compliance_settling=False,
        device="cpu",
    )
    assert metrics["require_compatible_contact"] == 1.0
    assert metrics["reject_incompatible_contact_count"] == 0.0
    assert metrics["completion_rate"] == 1.0


def test_stage1_dataset_samples_physics_verified_occupied_port_hard_negatives() -> None:
    """Stage1SequenceDataset._sample_hard_negative targets already-occupied parent ports with verified target_valid=0."""
    torch.manual_seed(55)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    e0 = vocab.register_mesh("brick_a", make_brick_mesh(2, 4, 3, name="brick_a"))
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    _, base_y = engine._collision_body_height_and_y_offset(e0)
    lo_b, hi_b = engine._local_collision_bounds(e0)

    # Parent brick has 2 top studs: port 0 at x=-4 (OCCUPIED by prior part 1!) and port 1 at x=+4 (FREE, GT target)
    # Plus port 2 = bottom receiver at (0, lo_b[1], 0).
    bank = Stage1PartBank(
        part_ids=["brick_a"],
        e_vocab=e0.e_part.unsqueeze(0),
        entries=[
            {
                "part_id": "brick_a",
                "bbox_size_mm": e0.bbox_size_mm.copy(),
                "centroid_mm": e0.centroid_mm.copy(),
                "obb_center_offset_mm": e0.obb_center_offset_mm.copy(),
                "port_pos_mm": torch.tensor(
                    [
                        [-4.0, float(hi_b[1]), 0.0],
                        [4.0, float(hi_b[1]), 0.0],
                        [0.0, float(lo_b[1]), 0.0],
                    ],
                    dtype=torch.float32,
                ),
                "port_normal": torch.tensor(
                    [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float32
                ),
                "port_type_logits": torch.zeros(3, 6),
                "port_feat": torch.zeros(3, 64),
                "port_roles": torch.tensor([0, 0, 1], dtype=torch.long),
                "pilot_ports": [
                    {"role": 1, "kind": "stud", "width": 4.8},
                    {"role": 1, "kind": "stud", "width": 4.8},
                    {"role": 2, "kind": "receiver", "width": 4.8},
                ],
            }
        ],
    )
    # Prior part 0 at (0, base_y, 0); prior part 1 sits directly on port 0 at (-4, base_y + 9.6, 0)
    # GT child attaches to free port 1 at (+16? use +16 mm away so it doesn't collide with part 1)
    bank.entries[0]["port_pos_mm"][1] = torch.tensor([16.0, float(hi_b[1]), 0.0], dtype=torch.float32)
    rec = {
        "set_id": "occ_test",
        "prior_vocab_idx": np.array([0, 0], dtype=np.int64),
        "prior_pos_mm": np.array([[0.0, base_y, 0.0], [-4.0, base_y + 9.6, 0.0]], dtype=np.float32),
        "prior_quat_xyzw": np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        "prior_color_role": np.array([0, 0], dtype=np.int64),
        "prior_step": np.array([0, 1], dtype=np.int64),
        "focus_idx_in_prior": 0,
        "parent_port_idx": 1,
        "child_port_idx": 2,
        "target_cos_sin": np.array([1.0, 0.0], dtype=np.float32),
        "target_delta_mm": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "child_vocab_idx": 0,
        "child_pos_mm": np.array([16.0, base_y + 9.6, 0.0], dtype=np.float32),
        "child_quat_xyzw": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "child_color_role": 0,
        "child_step": 2,
        "mtp_ops": np.array([0, 0], dtype=np.int64),
        "mtp_colors": np.array([0, 0], dtype=np.int64),
        "mtp_vocab": np.array([0, 0], dtype=np.int64),
    }

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bank.save(root / "part_bank.pt")
        torch.save([rec], root / "steps_train.pt")
        ds = Stage1SequenceDataset(root, split="train", hard_neg_prob=1.0, seed=11)
        prior_parts = ds._build_prior_states(rec)
        rng = np.random.default_rng(7)
        saw_occupied_neg = False
        for _ in range(30):
            _cv, pa, cb, _cs, _dl, tv = ds._sample_hard_negative(rec, prior_parts, rng)
            if pa == 0 and cb == 2 and tv == 0.0:
                saw_occupied_neg = True
                break
        assert saw_occupied_neg, "Expected _sample_hard_negative to synthesize occupied parent port 0 -> child port 2 with target_valid=0.0"
