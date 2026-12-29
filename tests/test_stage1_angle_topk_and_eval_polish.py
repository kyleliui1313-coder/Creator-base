"""Tests for PR #21: pure-model angle Top-K, vocab diversity decoding, buildable-seed audit & stratified diagnosis."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch

from creator_base.config import Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.train.stage1 import (
    Stage1PartBank,
    diagnose_stage1_pose,
    evaluate_stage1_rollout,
    rank_part_ids_by_frequency,
    select_stratified_steps,
)
from creator_base.verifier.physics_verifier import AssemblyPartState, PhysicsVerifier
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def _attach_stud_receiver_ports(entry, engine: Creator2AssemblyEngine) -> None:
    """Attach exact top (+Y stud) and bottom (-Y receiver) ports matching collision bounds."""
    lo_b, hi_b = engine._local_collision_bounds(entry)
    entry.port_pos_mm = torch.tensor(
        [
            [0.0, float(lo_b[1]), 0.0],
            [0.0, float(hi_b[1]), 0.0],
        ],
        dtype=torch.float32,
    )
    entry.port_normal = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    entry.port_type_logits = torch.zeros(2, 6, dtype=torch.float32)
    entry.port_feat = torch.zeros(2, 64, dtype=torch.float32)
    entry.ports = [
        {"role": 2, "kind": "receiver", "width": 4.8},
        {"role": 1, "kind": "stud", "width": 4.8},
    ]


def test_decode_topk_pairs_multi_angle_parity_and_distinct_modes() -> None:
    """Verify top_a=1 parity with decode_topk_pairs, multi-angle distinct modes, and 0 new params."""
    torch.manual_seed(11)
    model = Creator2Model(Creator2Config()).eval()
    summary = model.parameter_summary()
    assert summary["total_inference"] == 39_500_693
    assert summary["mesh2token"] == 4_483_924

    cm = model.heads.contact_manifold
    d = model.cfg.heads.d_model
    s_tok = torch.randn(1, d)
    f_tok = torch.randn(1, d)
    p_pos = torch.randn(1, 5, 3)
    p_nrm = torch.nn.functional.normalize(torch.randn(1, 5, 3), dim=-1)
    p_typ = torch.randn(1, 5, 6)
    p_fet = torch.randn(1, 5, 64)
    c_pos = torch.randn(1, 4, 3)
    c_nrm = torch.nn.functional.normalize(torch.randn(1, 4, 3), dim=-1)
    c_typ = torch.randn(1, 4, 6)
    c_fet = torch.randn(1, 4, 64)

    ref = cm.decode_topk_pairs(
        s_tok, f_tok, p_pos, p_nrm, p_typ, p_fet, c_pos, c_nrm, c_typ, c_fet, top_p=3
    )
    ma1 = cm.decode_topk_pairs_multi_angle(
        s_tok, f_tok, p_pos, p_nrm, p_typ, p_fet, c_pos, c_nrm, c_typ, c_fet, top_p=3, top_a=1
    )
    assert torch.equal(ref[0], ma1[0])
    assert torch.equal(ref[1], ma1[1])
    assert torch.allclose(ref[2], ma1[2], atol=1e-6)
    assert torch.allclose(ref[3], ma1[3], atol=1e-6)
    assert torch.allclose(ref[4], ma1[4], atol=1e-6)
    assert torch.allclose(ref[5], ma1[5], atol=1e-6)
    assert ma1[6].tolist() == [0, 0, 0]

    ma4 = cm.decode_topk_pairs_multi_angle(
        s_tok, f_tok, p_pos, p_nrm, p_typ, p_fet, c_pos, c_nrm, c_typ, c_fet, top_p=2, top_a=4
    )
    p_idx, c_idx, pair_sc, cs, delta, p_val, a_ranks, a_lps = ma4
    assert p_idx.shape == (8,)
    assert c_idx.shape == (8,)
    assert cs.shape == (8, 2)
    assert delta.shape == (8, 3)
    assert p_val.shape == (8,)
    assert a_ranks.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    assert torch.all(a_lps <= 1e-6)
    norms = torch.linalg.norm(cs, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    # Within the first pair, the 4 angle candidates must span distinct orientations
    first_pair_angles = {
        (round(float(cs[i, 0]), 3), round(float(cs[i, 1]), 3)) for i in range(4)
    }
    assert len(first_pair_angles) >= 3


def test_angle_topk_tier1a_rescues_colliding_top1_angle() -> None:
    """When Top-1 angle collides with a neighbor brick, Tier 1a angle expansion rescues via Top-2 angle."""
    torch.manual_seed(42)
    model = Creator2Model(Creator2Config()).eval()
    # Force contact_manifold to rank angle_mode 0 (0 deg) #1, mode 1 (90 deg) #2, and zero delta
    with torch.no_grad():
        cm = model.heads.contact_manifold
        for p in cm.angle_mode_head.parameters():
            p.zero_()
        cm.angle_mode_head.bias.copy_(torch.tensor([5.0, 4.0, -5.0, -5.0, -5.0]))
        for p in cm.zero_delta_head.parameters():
            p.zero_()
        cm.zero_delta_head.bias.fill_(10.0)

    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    # 2x6 long brick (16mm along X, 48mm along Z) so 0 deg vs 90 deg has strong geometric clearance difference
    e_long = vocab.register_mesh("long_2x6", make_brick_mesh(2, 6, 3, name="long_2x6"))
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    _attach_stud_receiver_ports(e_long, engine)
    h_long, base_y = engine._collision_body_height_and_y_offset(e_long)

    # Parent grounded at origin (X in [-8, 8], Z in [-24, 24])
    parent = engine._make_part_state(
        entry=e_long,
        instance_id=0,
        pos_mm=np.array([0.0, base_y, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0,
        color_hex="#e85d19",
        step_placed=0,
        grounded=True,
        subassembly_id="root",
    )
    # Blocker sitting at y = base_y + h_long (same elevation as child) at Z = +20 mm:
    # A child stacked on parent at 0 deg extends to Z = +24 mm -> collides with blocker!
    # A child rotated 90 deg extends along X = [-24, 24], Z = [-8, 8] -> clears Z = +20 mm!
    blocker_entry = vocab.register_mesh("blocker_1x1", make_brick_mesh(1, 1, 3, name="blocker_1x1"))
    _attach_stud_receiver_ports(blocker_entry, engine)
    blocker = engine._make_part_state(
        entry=blocker_entry,
        instance_id=1,
        pos_mm=np.array([0.0, base_y + h_long, 18.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=1,
        color_hex="#222222",
        step_placed=1,
        grounded=False,
        subassembly_id="root",
    )

    # Restrict step_build to focus on parent (index 0) and place e_long (vocab 0) by biasing logits
    orig_forward = model.forward_step

    def _biased_forward(*args, **kwargs):
        out = orig_forward(*args, **kwargs)
        n_macro = model.cfg.backbone.num_global_blocks
        out.actions.focus_logits.fill_(-50.0)
        out.actions.focus_logits[0, n_macro + 0] = 50.0  # focus strictly on parent (slot 0)
        if out.actions.vocab_logits is not None:
            out.actions.vocab_logits.fill_(-50.0)
            out.actions.vocab_logits[0, 0] = 50.0  # choose long_2x6
        return out

    model.forward_step = _biased_forward  # type: ignore[method-assign]

    # 1. Without angle expansion (top_a_angles=1, adaptive_search=False), 0 deg collides -> stalls!
    parts_no_expand = [parent, blocker]
    ir_fail, _ = engine.step_build(
        parts=parts_no_expand,
        step_id=2,
        num_loops=1,
        top_f_focus=1,
        top_k_candidates=1,
        top_p_pairs=2,
        top_a_angles=1,
        adaptive_search=False,
        force_op="ADD",
        allow_fallback=False,
        enable_compliance_settling=False,
    )
    assert ir_fail is None
    assert not engine.last_step_diagnostics["budget_exhausted"]
    with pytest.raises(ValueError, match="positive"):
        engine.step_build(parts=[parent, blocker], step_id=2, max_model_candidates=0)
    limited, _ = engine.step_build(
        parts=[parent, blocker], step_id=2, num_loops=1, top_f_focus=1,
        top_k_candidates=1, top_p_pairs=2, top_a_angles=1, adaptive_search=True,
        force_op="ADD", allow_fallback=False, max_model_candidates=1,
    )
    assert limited is None
    assert engine.last_step_diagnostics["budget_exhausted"]
    assert engine.last_step_diagnostics["model_candidates_tried"] == 1

    # 2. With adaptive angle expansion (top_a_angles=1, adaptive_max_angles=4), Tier 1a rescues via 90 deg!
    # Compare against the actual unexpanded ordering, not a hardcoded
    # winning port pair (the two orientations may have different scores).
    proposals = []
    decode = engine._predict_contact_poses_topk_detailed

    def capture(*args, **kwargs):
        result = decode(*args, **kwargs)
        proposals.append(result)
        return result

    engine._predict_contact_poses_topk_detailed = capture
    parts_expand = [parent, blocker]
    ir_ok, _ = engine.step_build(
        parts=parts_expand,
        step_id=2,
        num_loops=1,
        top_f_focus=1,
        top_k_candidates=1,
        top_p_pairs=2,
        top_a_angles=1,
        adaptive_search=True,
        adaptive_max_focus=1,
        adaptive_max_vocab=1,
        adaptive_max_pairs=2,
        adaptive_max_angles=4,
        force_op="ADD",
        allow_fallback=False,
        enable_compliance_settling=False,
    )
    assert ir_ok is not None
    assert engine.last_placement_source == "model_contact"
    assert engine.last_step_diagnostics["accepted_search_tier"] == 1
    assert int(engine.last_step_diagnostics["accepted_angle_rank"]) == 1
    diag = engine.last_step_diagnostics
    pair = (diag["accepted_parent_port_idx"], diag["accepted_child_port_idx"])
    baseline_pairs = [row[5:7] for row in proposals[0]]
    assert diag["accepted_pair_rank"] == baseline_pairs.index(pair)
    selected = proposals[-1][diag["accepted_joint_rank"]]
    assert selected[5:7] == pair and selected[11] == diag["accepted_angle_rank"]
    assert all(row[12] == baseline_pairs.index(row[5:7]) for row in proposals[-1])
    assert len(parts_expand) == 3


def test_vocab_repeat_penalty_and_temperature_reproducibility() -> None:
    """Verify recency repeat penalty breaks 1-part fixed points and Gumbel-Top-K is seed-reproducible."""
    logits = torch.tensor([10.0, 9.2, 8.5, 4.0], dtype=torch.float32)

    def _dummy_part(vidx: int) -> AssemblyPartState:
        return AssemblyPartState(
            instance_id=vidx,
            part_id=f"p{vidx}",
            vocab_index=vidx,
            pos_mm=np.zeros(3, dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=np.ones(3, dtype=np.float32) * 8.0,
            color_role=0,
            step_placed=0,
        )

    # Zero penalty / zero temp -> exact argmax ordering
    parts_rep = [_dummy_part(0), _dummy_part(0), _dummy_part(0)]
    base = Creator2AssemblyEngine._select_vocab_candidates(
        logits, k=3, parts=parts_rep, repeat_penalty=0.0, temperature=0.0
    )
    assert base == [0, 1, 2]

    # Penalty 0.5 * 3 = 1.5 -> vidx 0 drops from 10.0 to 8.5, behind vidx 1 (9.2)
    penalized = Creator2AssemblyEngine._select_vocab_candidates(
        logits, k=3, parts=parts_rep, repeat_penalty=0.5, repeat_window=4, temperature=0.0
    )
    assert penalized[0] == 1
    combined = [
        Creator2AssemblyEngine._select_vocab_candidates(
            logits, k=3, parts=parts_rep, repeat_penalty=0.5, repeat_window=4,
            temperature=0.3, rng=torch.Generator().manual_seed(42),
        )
        for _ in range(2)
    ]
    assert combined[0] == combined[1]
    assert len(set(combined[0])) == 3

    # Parts older than repeat_window are NOT penalized
    parts_old = [_dummy_part(0), _dummy_part(0), _dummy_part(0), _dummy_part(3), _dummy_part(3)]
    windowed = Creator2AssemblyEngine._select_vocab_candidates(
        logits, k=2, parts=parts_old, repeat_penalty=1.0, repeat_window=2, temperature=0.0
    )
    assert windowed[0] == 0

    # Temperature > 0 with same seed is 100% deterministic
    g1 = torch.Generator(device="cpu").manual_seed(1234)
    g2 = torch.Generator(device="cpu").manual_seed(1234)
    s1 = Creator2AssemblyEngine._select_vocab_candidates(
        logits, k=4, parts=[], temperature=1.5, rng=g1
    )
    s2 = Creator2AssemblyEngine._select_vocab_candidates(
        logits, k=4, parts=[], temperature=1.5, rng=g2
    )
    assert s1 == s2


def test_is_seed_part_buildable_and_dual_rollout_reporting(tmp_path) -> None:
    """Verify pure-geometry buildability audit detects floor tiles & low pins and reports dual rollout stats."""
    torch.manual_seed(5)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")

    # 0: Smooth studless flat tile (only bottom downward anti-stud on y=0)
    e_tile = vocab.register_mesh("flat_tile", make_brick_mesh(1, 2, 1, name="flat_tile"))
    # 1: Thin horizontal floor pin (only horizontal axis ports at y ~ 2.4 mm)
    e_pin = vocab.register_mesh("floor_pin", make_brick_mesh(1, 2, 1, name="floor_pin"))
    # 2: Standard buildable 2x4 brick (top studs at y ~ 9.6 mm)
    e_brick = vocab.register_mesh("std_brick", make_brick_mesh(2, 4, 3, name="std_brick"))

    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    lo_t, _ = engine._local_collision_bounds(e_tile)

    e_tile.port_pos_mm = torch.tensor([[0.0, float(lo_t[1]), 0.0]], dtype=torch.float32)
    e_tile.port_normal = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32)
    e_tile.port_type_logits = torch.zeros(1, 6)
    e_tile.port_feat = torch.zeros(1, 64)
    e_tile.ports = [{"role": 2, "kind": "receiver", "width": 4.8}]

    e_pin.port_pos_mm = torch.tensor(
        [[-4.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=torch.float32
    )
    e_pin.port_normal = torch.tensor(
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32
    )
    e_pin.port_type_logits = torch.zeros(2, 6)
    e_pin.port_feat = torch.zeros(2, 64)
    e_pin.ports = [
        {"role": 4, "kind": "pin", "width": 4.8},
        {"role": 4, "kind": "pin", "width": 4.8},
    ]

    _attach_stud_receiver_ports(e_brick, engine)

    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    _, y_tile = engine._collision_body_height_and_y_offset(e_tile)
    ok_t, _, reason_t = engine.is_seed_part_buildable(
        e_tile, np.array([0.0, y_tile, 0.0], dtype=np.float32), q_id
    )
    assert ok_t is False and reason_t == "no_exposed_non_ground_ports"

    _, y_pin = engine._collision_body_height_and_y_offset(e_pin)
    ok_p, _, reason_p = engine.is_seed_part_buildable(
        e_pin, np.array([0.0, y_pin, 0.0], dtype=np.float32), q_id
    )
    assert ok_p is False and reason_p == "low_horizontal_axis_ground_clearance"

    _, y_brick = engine._collision_body_height_and_y_offset(e_brick)
    ok_b, n_exp_b, reason_b = engine.is_seed_part_buildable(
        e_brick, np.array([0.0, y_brick, 0.0], dtype=np.float32), q_id
    )
    assert ok_b is True and n_exp_b >= 1 and reason_b == "buildable"

    # Run rollout across all 3 seeds -> dual reporting flags 2 non-buildable + 1 buildable
    res_all = evaluate_stage1_rollout(
        model=model,
        vocab=vocab,
        num_episodes=3,
        num_steps=2,
        num_loops=1,
        allow_fallback=False,
        enable_compliance_settling=False,
        buildable_seeds_only=False,
        device="cpu",
    )
    assert res_all["non_buildable_seed_count"] == 2
    assert res_all["buildable_seed_episodes"] == 1
    assert {s["part_id"] for s in res_all["non_buildable_seeds"]} == {"flat_tile", "floor_pin"}
    assert "global_unique_parts_used" in res_all
    assert "top4_part_share" in res_all
    assert "single_part_episode_count" in res_all
    assert "angle_top2_plus_accept_rate" in res_all
    assert len(res_all["episode_summaries"]) == 3
    sentinel = tmp_path / "rollout_ep01.jsonl"
    sentinel.write_text("previous episode")
    replay = evaluate_stage1_rollout(
        model, vocab, episode_start=2, num_episodes=1, num_steps=2, num_loops=1,
        enable_compliance_settling=False, export_dir=tmp_path, trace_steps=True,
    )
    assert replay["episode_summaries"] == res_all["episode_summaries"][2:]
    assert sentinel.read_text() == "previous episode"
    assert (tmp_path / "rollout_ep02.jsonl").exists()
    assert not list(tmp_path.glob("*.tmp"))
    events = [json.loads(line) for line in (tmp_path / "trace_ep02.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "end"
    assert all(event["episode"] == 2 for event in events)
    assert replay["step_seconds"]["p99"] >= replay["step_seconds"]["p50"]
    assert not replay["budget_exhausted_steps"]

    # Run rollout with buildable_seeds_only=True -> skips tile & pin
    with pytest.raises(ValueError, match="No buildable seeds"):
        evaluate_stage1_rollout(model, vocab, num_episodes=2, buildable_seeds_only=True)
    res_buildable = evaluate_stage1_rollout(
        model=model,
        vocab=vocab,
        num_episodes=3,
        num_steps=2,
        num_loops=1,
        allow_fallback=False,
        enable_compliance_settling=False,
        buildable_seeds_only=True,
        device="cpu",
    )
    assert res_buildable["non_buildable_seed_count"] == 0
    assert res_buildable["buildable_seed_episodes"] == 1
    assert res_buildable["requested_episodes"] == 3
    assert res_buildable["episodes"] == 1
    assert res_buildable["episode_summaries"][0]["episode"] == 2
    assert [s["episode"] for s in res_buildable["skipped_seeds"]] == [0, 1]
    assert res_all["cohort"] == "all_requested" and res_all["episodes"] == 3
    assert all(ep["seed_part_id"] == "std_brick" for ep in res_buildable["episode_summaries"])


def test_rank_part_ids_by_frequency_and_stratified_diagnosis() -> None:
    """Verify frequency vocab ordering, stratified round-robin sampling, and L2 multi-angle diagnosis."""
    torch.manual_seed(19)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(encoder=model.mesh2token, device="cpu")
    e0 = vocab.register_mesh("part_a", make_brick_mesh(2, 4, 3, name="part_a"))
    e1 = vocab.register_mesh("part_b", make_brick_mesh(2, 2, 3, name="part_b"))
    e2 = vocab.register_mesh("part_c", make_brick_mesh(1, 2, 3, name="part_c"))
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device="cpu")
    for ent in (e0, e1, e2):
        _attach_stud_receiver_ports(ent, engine)

    entries = []
    for ent in (e0, e1, e2):
        entries.append(
            {
                "part_id": ent.part_id,
                "bbox_size_mm": ent.bbox_size_mm,
                "obb_center_offset_mm": ent.obb_center_offset_mm,
                "port_pos_mm": ent.port_pos_mm,
                "port_normal": ent.port_normal,
                "port_type_logits": ent.port_type_logits,
                "port_feat": ent.port_feat,
                "port_roles": [1, 0],
                "pilot_ports": ent.ports,
            }
        )
    bank = Stage1PartBank(
        part_ids=["part_a", "part_b", "part_c"],
        e_vocab=vocab.e_vocab.detach().cpu(),
        entries=entries,
    )

    _, base_y = engine._collision_body_height_and_y_offset(e0)
    h0, _ = engine._collision_body_height_and_y_offset(e0)

    def _make_step(set_id: str, child_vidx: int, step_idx: int) -> dict:
        return {
            "set_id": set_id,
            "prior_vocab_idx": [0],
            "prior_pos_mm": np.array([[0.0, base_y, 0.0]], dtype=np.float32),
            "prior_quat_xyzw": np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            "prior_color_role": [0],
            "prior_step": [0],
            "focus_idx_in_prior": 0,
            "child_vocab_idx": child_vidx,
            "child_color_role": 0,
            "child_step": step_idx,
            "parent_port_idx": 1,  # top stud (+Y)
            "child_port_idx": 0,   # bottom receiver (-Y)
            "target_cos_sin": np.array([1.0, 0.0], dtype=np.float32),
            "target_delta_mm": np.zeros(3, dtype=np.float32),
            "child_pos_mm": np.array([0.0, base_y + h0, 0.0], dtype=np.float32),
            "child_quat_xyzw": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }

    # Unbalanced ordering: 5 steps from set_1, 5 from set_2, 5 from set_3
    # Frequencies: child_vidx=2 (7 times), child_vidx=1 (5 times), child_vidx=0 (3 times)
    steps = (
        [_make_step("set_1", 2, i + 1) for i in range(5)]
        + [_make_step("set_2", 1, i + 1) for i in range(5)]
        + [_make_step("set_3", 0, i + 1) for i in range(3)]
        + [_make_step("set_3", 2, i + 4) for i in range(2)]
    )

    ranked = rank_part_ids_by_frequency(bank, steps)
    assert ranked == ["part_c", "part_b", "part_a"]

    strat = select_stratified_steps(steps, max_steps=6, steps_per_set=2, seed=7)
    assert len(strat) == 6
    assert {r["set_id"] for r in strat} == {"set_1", "set_2", "set_3"}
    # Round-robin order: first 3 steps cover all 3 distinct sets
    assert sorted(r["set_id"] for r in strat[:3]) == ["set_1", "set_2", "set_3"]
    rng = random.Random(7)
    reference = [i for start in (0, 5, 10) for i in rng.sample(range(start, start + 5), 2)]
    assert {id(r) for r in strat} == {id(steps[i]) for i in reference}
    # Determinism check
    assert strat == select_stratified_steps(steps, max_steps=6, steps_per_set=2, seed=7)

    diag = diagnose_stage1_pose(
        model=model,
        vocab=vocab,
        steps=steps,
        part_bank=bank,
        max_steps=6,
        num_loops=1,
        top_f_focus=1,
        top_k_candidates=2,
        top_p_pairs=2,
        top_a_angles=4,
        stratified=True,
        steps_per_set=2,
        seed=7,
        device="cpu",
    )
    assert diag["steps_evaluated"] == 6
    assert [steps[i] for i in diag["sample_indices"]] == strat
    assert diag["sets_covered"] == 3
    assert diag["stratified"] is True
    assert diag["L2_angle_top2"]["pass_rate"] >= diag["L2_gt_ports_model_pose"]["pass_rate"]
    assert diag["L2_angle_top4"]["pass_rate"] >= diag["L2_angle_top2"]["pass_rate"]
    assert "L2_gt_angle_model_delta" in diag
    assert "L3_gt_part_model_pair_topp_multi_angle" in diag
    assert diag["L0_pass_subset"] is not None
    assert diag["L0_pass_subset"]["count"] == diag["L0_raw_omr"]["pass"]
    assert diag["L1_pass_subset"]["count"] == diag["L1_gt_all"]["pass"]
