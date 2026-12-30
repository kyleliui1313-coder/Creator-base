"""Regression tests for PR-C: hard physical success gate, adaptive/kickstart recurrence, yaw_aug & stochastic R."""

from __future__ import annotations

import numpy as np
import torch

from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
from creator_base.inference.search import (
    VerifiedTrajectoryResult,
    compute_trajectory_score,
    run_adaptive_recurrence_rollout,
    run_verifier_beam_search,
)
from creator_base.models.creator2 import Creator2Model
from creator_base.train.stages import Stage1MicrostructureTrainer, StageTrainConfig
from creator_base.verifier.physics_verifier import AssemblyMetrics


def test_hard_physical_success_gate_rejects_illegal_trajectories() -> None:
    """GPT #3 regression: penetrating or disconnected trajectories never count as strict success or beat valid ones."""
    pts = [
        AssemblyPartState(
            i, f"p{i}", i,
            np.array([i * 8.0, 4.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            np.array([8.0, 9.6, 8.0], dtype=np.float32),
        )
        for i in range(6)
    ]
    m_valid = AssemblyMetrics(True, 0.02, 1, True, 0.95, 0.70, 6)
    m_pen = AssemblyMetrics(False, 0.12, 1, True, 0.95, 0.70, 6)
    m_disc = AssemblyMetrics(True, 0.02, 2, False, 0.95, 0.70, 6)

    s_valid, u_v, sp_v = compute_trajectory_score(pts[:5], 18, 20, m_valid, mean_n_support=1.5)
    s_pen, u_p, sp_p = compute_trajectory_score(pts, 20, 20, m_pen, mean_n_support=2.0)
    s_disc, _, _ = compute_trajectory_score(pts, 20, 20, m_disc, mean_n_support=2.0)
    assert s_valid > s_pen and s_valid > s_disc

    r_valid = VerifiedTrajectoryResult(pts[:5], 18, 20, m_valid, u_v, sp_v, 1.5, 40, 1.0, s_valid, 1)
    r_pen = VerifiedTrajectoryResult(pts, 20, 20, m_pen, u_p, sp_p, 2.0, 40, 1.0, s_pen, 2)
    assert r_valid.is_physically_valid and not r_valid.strict_success
    assert not r_pen.is_physically_valid and not r_pen.strict_success

    best = max(
        [r_pen, r_valid],
        key=lambda r: (r.is_physically_valid, r.strict_success, r.steps_succeeded, r.composite_score),
    )
    assert best is r_valid


def test_adaptive_and_kickstart_enforce_strict_matched_candidate_budget() -> None:
    """Verify Adaptive & Kickstart never exceed max_model_candidates per step across R=1 + R=2."""
    seen_calls: list[tuple[int, int, int]] = []

    class _FakeVerifier:
        _cg_adj = None
        _cg_sigs = None

        def evaluate_assembly(self, parts):
            return AssemblyMetrics(True, 0.0, 1, True, 1.0, 0.8, len(parts))

    class _FakeEngine:
        device = torch.device("cpu")
        verifier = _FakeVerifier()
        last_step_diagnostics: dict = {}

        def step_build(self, *, parts, step_id, num_loops, max_model_candidates, **kwargs):
            seen_calls.append((step_id, num_loops, int(max_model_candidates)))
            self.last_step_diagnostics = {"model_candidates_tried": int(max_model_candidates)}
            # Force R=1 failure on odd steps so R=2 escalation is exercised
            if num_loops == 1 and step_id % 2 == 1:
                return None, (1.0, 1.0, 1.0)
            p_new = AssemblyPartState(
                step_id, "3001.dat", 0,
                np.array([step_id * 8.0, 4.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                np.array([8.0, 9.6, 8.0], dtype=np.float32),
            )
            parts.append(p_new)
            return type("IR", (), {"n_support": 2})(), (1.0, 1.0, 1.0)

    seed = AssemblyPartState(0, "3001.dat", 0, np.zeros(3, dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([8.0, 9.6, 8.0], dtype=np.float32))

    # Full adaptive: R=1 gets 4, R=2 gets 60 -> sum <= 64 on every step!
    res = run_adaptive_recurrence_rollout(_FakeEngine(), seed, num_steps=6, fast_cand_budget=4, max_model_candidates=64)
    assert res.strict_success and res.r1_accepts == 3 and res.r2_escalations == 3
    per_step_budget: dict[int, int] = {}
    for sid, _nl, b in seen_calls:
        per_step_budget[sid] = per_step_budget.get(sid, 0) + b
    assert all(tot <= 64 for tot in per_step_budget.values())

    # Kickstart K=2: steps 3..6 run pure R=2 (64) with zero R=1 calls and only step 1 escalated!
    seen_calls.clear()
    res_k = run_adaptive_recurrence_rollout(_FakeEngine(), seed, num_steps=6, fast_cand_budget=4, max_model_candidates=64, kickstart_steps=2)
    assert res_k.strict_success and res_k.r1_accepts == 1 and res_k.r2_escalations == 1
    assert all(nl == 2 and b == 64 for sid, nl, b in seen_calls if sid > 2)

    # Budget=1 edge case: when max_model_candidates=1, NEVER escalate to a 2nd pass (>1 candidate)
    seen_calls.clear()
    res_b1 = run_adaptive_recurrence_rollout(
        _FakeEngine(), seed, num_steps=4, fast_cand_budget=4, max_model_candidates=1, max_consecutive_stalls=2
    )
    assert res_b1.r2_escalations == 0
    per_step_b1: dict[int, int] = {}
    for sid, _nl, b in seen_calls:
        per_step_b1[sid] = per_step_b1.get(sid, 0) + b
    assert per_step_b1 and all(tot <= 1 for tot in per_step_b1.values())


def test_beam_and_best_of_n_isolate_action_queue_and_beam_times_final_verify() -> None:
    """Pruned beam / losing Best-of-N branches must never pollute engine.action_queue,
    and beam search wall_seconds must include final evaluate_assembly() duration."""
    import time

    from creator_base.inference.search import run_best_of_n_verified_rollout
    from creator_base.ir.action_ir import AsyncAssemblyQueue

    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    class _SlowVerifyVerifier:
        _cg_adj = None
        _cg_sigs = None

        def evaluate_assembly(self, parts):
            time.sleep(0.025)
            # Favor branches where EVERY placed part is "winner.dat"
            is_winner = bool(parts[1:]) and all(p.part_id == "winner.dat" for p in parts[1:])
            return AssemblyMetrics(True, 0.0, 1, True, 1.0 if is_winner else 0.1, 0.8, len(parts))

    class _QueueTrackingEngine:
        device = torch.device("cpu")
        verifier = _SlowVerifyVerifier()
        last_step_diagnostics: dict = {"model_candidates_tried": 1}

        def __init__(self) -> None:
            self.action_queue = AsyncAssemblyQueue()

        def step_build(self, *, parts, step_id, vocab_temperature, **kwargs):
            tag = "winner.dat" if vocab_temperature == 0.0 else "pruned.dat"
            x = step_id * 8.0 if tag == "winner.dat" else step_id * 16.0
            parts.append(
                AssemblyPartState(
                    step_id, tag, 0 if tag == "winner.dat" else 1,
                    np.array([x, 4.0, 0.0], dtype=np.float32),
                    q0.copy(),
                    np.array([8.0, 9.6, 8.0], dtype=np.float32),
                )
            )
            ir = type("IR", (), {"n_support": 2 if tag == "winner.dat" else 1, "part_id": tag, "step_id": step_id})()
            self.action_queue.push(ir)
            return ir, (1.0, 1.0, 1.0)

    seed = AssemblyPartState(0, "seed.dat", 0, np.zeros(3, dtype=np.float32), q0.copy(), np.array([8.0, 9.6, 8.0], dtype=np.float32))

    # Beam search: 2+4=6 candidate expansions across 2 steps -> only winning branch's 2 actions in engine.action_queue
    eng_beam = _QueueTrackingEngine()
    res_beam = run_verifier_beam_search(eng_beam, seed, beam_width=2, branch_factor=2, num_steps=2, vocab_temperature=0.35)
    assert res_beam.strict_success
    assert res_beam.wall_seconds >= 0.025
    assert len(eng_beam.action_queue.history) == 2
    assert [act.part_id for act in eng_beam.action_queue.history] == [p.part_id for p in res_beam.parts[1:]]
    assert [act.step_id for act in eng_beam.action_queue.history] == [1, 2]

    # Best-of-N: 3 rollouts (6 total step_builds) -> only winning rollout's 2 actions in engine.action_queue
    eng_bon = _QueueTrackingEngine()
    best_bon, all_bon = run_best_of_n_verified_rollout(
        eng_bon, seed, num_rollouts=3, num_steps=2, vocab_temperature=0.35, include_greedy_anchor=True
    )
    assert len(all_bon) == 3 and best_bon.strict_success
    assert len(eng_bon.action_queue.history) == 2
    assert [act.part_id for act in eng_bon.action_queue.history] == [p.part_id for p in best_bon.parts[1:]]
    assert all(act.part_id == "winner.dat" for act in eng_bon.action_queue.history)


def test_beam_search_dedup_preserves_distinct_orientations_and_histories() -> None:
    """Beam search deduplication must distinguish 90-deg rotated poses & distinct parent histories,
    while collapsing identical assemblies (including q vs -q double-cover)."""
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    q90 = np.array([0.0, np.sin(np.pi / 4.0), 0.0, np.cos(np.pi / 4.0)], dtype=np.float32)
    seen_step2_orientations: list[tuple[float, float]] = []

    class _FakeVerifier:
        _cg_adj = None
        _cg_sigs = None

        def evaluate_assembly(self, parts):
            return AssemblyMetrics(True, 0.0, 1, True, 1.0, 0.8, len(parts))

    class _OrientationEngine:
        device = torch.device("cpu")
        verifier = _FakeVerifier()
        last_step_diagnostics: dict = {"model_candidates_tried": 1}

        def step_build(self, *, parts, step_id, vocab_temperature, **kwargs):
            if step_id == 1:
                # Greedy branch places at (8, 4, 0) with q0; stochastic branch places at SAME pos with q90
                q = q0.copy() if vocab_temperature == 0.0 else q90.copy()
                parts.append(
                    AssemblyPartState(1, "3001.dat", 0, np.array([8.0, 4.0, 0.0], dtype=np.float32), q, np.array([32.0, 9.6, 16.0], dtype=np.float32))
                )
                return type("IR", (), {"n_support": 2})(), (1.0, 1.0, 1.0)
            # Step 2: both surviving step-1 branches place the EXACT same final part at (16, 4, 0)
            # (even using -q0 on one branch), yet histories differ because part 1 had q0 vs q90.
            seen_step2_orientations.append((float(parts[1].quat_xyzw[1]), float(vocab_temperature)))
            q_step2 = (-q0).copy() if vocab_temperature == 0.0 else q0.copy()
            parts.append(
                AssemblyPartState(2, "3001.dat", 0, np.array([16.0, 4.0, 0.0], dtype=np.float32), q_step2, np.array([32.0, 9.6, 16.0], dtype=np.float32))
            )
            return type("IR", (), {"n_support": 2})(), (1.0, 1.0, 1.0)

    seed = AssemblyPartState(0, "3001.dat", 0, np.zeros(3, dtype=np.float32), q0.copy(), np.array([32.0, 9.6, 16.0], dtype=np.float32))
    res = run_verifier_beam_search(_OrientationEngine(), seed, beam_width=2, branch_factor=2, num_steps=2, vocab_temperature=0.35)
    assert res.strict_success
    # Both q0 (y=0.0) and q90 (y~0.707) step-1 branches must have survived into step 2!
    step1_ys = {round(y, 2) for y, _ in seen_step2_orientations}
    assert step1_ys == {0.0, 0.71}



def test_yaw_aug_macro_bbox_swap_and_stochastic_recurrence() -> None:
    """P0-3 yaw_aug macro_meta dx/dz swap + Exp 5A stochastic recurrence R=1..4 & deep supervision."""
    d = 16
    e_vocab = torch.randn(4, d)
    parts = [
        AssemblyPartState(
            i, "3001.dat", i % 4,
            np.array([i * 12.0, float(i % 3) * 9.6, (i % 2) * 4.0], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            np.array([32.0, 9.6, 16.0], dtype=np.float32),
            step_placed=i,
        )
        for i in range(40)
    ]
    adj = {i: ([(i - 1, 1)] if i > 0 else []) + ([(i + 1, 1)] if i < 39 else []) for i in range(40)}
    ctx_base = build_multiscale_context(parts=parts, e_vocab=e_vocab, adjacency=adj, focus_idx=39, max_local_parts=8, num_global_blocks=4)
    mm_base = ctx_base.macro_mask[0].bool()
    assert bool(mm_base.any())

    for k_yaw in (1, 2, 3):
        theta = 0.5 * np.pi * k_yaw
        c_y, s_y = float(np.cos(theta)), float(np.sin(theta))
        r_y = np.array([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=np.float64)
        qy = np.array([0.0, np.sin(0.5 * theta), 0.0, np.cos(0.5 * theta)], dtype=np.float32)
        rot_parts = [
            AssemblyPartState(
                p.instance_id, p.part_id, p.vocab_index,
                (r_y @ p.pos_mm.astype(np.float64)).astype(np.float32),
                qy.copy(),
                np.array([p.bbox_size_mm[2], p.bbox_size_mm[1], p.bbox_size_mm[0]], dtype=np.float32) if k_yaw in (1, 3) else p.bbox_size_mm.copy(),
                step_placed=p.step_placed,
            )
            for p in parts
        ]
        ctx_rot = build_multiscale_context(parts=rot_parts, e_vocab=e_vocab, adjacency=adj, focus_idx=39, max_local_parts=8, num_global_blocks=4)
        r_t = torch.tensor([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=torch.float32)
        aug_meta = ctx_base.macro_meta[0].clone()
        aug_meta[mm_base, 0:3] = aug_meta[mm_base, 0:3] @ r_t.T
        if k_yaw in (1, 3):
            dx_col = aug_meta[mm_base, 3].clone()
            aug_meta[mm_base, 3] = aug_meta[mm_base, 5]
            aug_meta[mm_base, 5] = dx_col
        aug_meta[mm_base, 6:9] = aug_meta[mm_base, 6:9] @ r_t.T
        ref_act = ctx_rot.macro_meta[0][ctx_rot.macro_mask[0].bool()]
        aug_act = aug_meta[mm_base]
        ref_ord = ref_act[torch.argsort(ref_act[:, 0] * 1e3 + ref_act[:, 2])]
        aug_ord = aug_act[torch.argsort(aug_act[:, 0] * 1e3 + aug_act[:, 2])]
        assert float((ref_ord[:, 0:9] - aug_ord[:, 0:9]).abs().max()) < 1e-4

    # Stochastic recurrence R=4 + deep supervision updates loop_step_emb[0] and [3]
    torch.manual_seed(11)
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    dm = cfg.backbone.d_model
    trainer = Stage1MicrostructureTrainer(
        model,
        StageTrainConfig(
            device="cpu", muon_lr=1e-3, adamw_lr=1e-3, freeze_mesh2token=True,
            stochastic_recurrence=True, recurrence_probs=(0.0, 0.0, 0.0, 1.0), deep_supervision_weight=0.25,
        ),
    )
    B, L = 2, 4
    batch = {
        "macro_e_part": torch.zeros(B, 64, dm), "macro_meta": torch.zeros(B, 64, 13),
        "macro_mask": torch.zeros(B, 64, dtype=torch.bool),
        "local_e_part": torch.randn(B, L, dm), "local_meta": torch.zeros(B, L, 16),
        "local_pos_mm": torch.randn(B, L, 3) * 10.0,
        "local_quat_xyzw": torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(B, L, 4).clone(),
        "local_mask": torch.ones(B, L, dtype=torch.bool),
        "local_contact_types": torch.zeros(B, L, L, dtype=torch.long),
        "e_vocab": torch.randn(8, dm),
        "target_focus_idx": torch.full((B,), 64, dtype=torch.long),
        "target_op": torch.zeros(B, dtype=torch.long),
        "target_vocab_idx": torch.tensor([1, 2], dtype=torch.long),
        "target_color_role": torch.tensor([0, 1], dtype=torch.long),
        "parent_anchors": {"pos_mm": torch.randn(B, 4, 3), "normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand(B, 4, 3).clone(), "type_logits": torch.zeros(B, 4, 6), "feat": torch.randn(B, 4, 64)},
        "child_anchors": {"pos_mm": torch.randn(B, 4, 3), "normal": torch.tensor([0.0, -1.0, 0.0]).view(1, 1, 3).expand(B, 4, 3).clone(), "type_logits": torch.zeros(B, 4, 6), "feat": torch.randn(B, 4, 64)},
        "parent_anchor_idx": torch.zeros(B, dtype=torch.long), "child_anchor_idx": torch.zeros(B, dtype=torch.long),
        "target_pair_flat_idx": torch.zeros(B, dtype=torch.long), "target_angle_mode": torch.tensor([0, 1], dtype=torch.long),
        "target_valid": torch.ones(B),
    }
    emb_before = model.backbone.loop_step_emb.detach().clone()
    bd = trainer.train_step(batch, num_loops=2)
    assert bd.terms["num_loops"] == 4.0 and "deep_sup_r1" in bd.terms
    emb_delta = (model.backbone.loop_step_emb.detach() - emb_before).norm(dim=-1)
    assert float(emb_delta[3]) > 0.0 and float(emb_delta[0]) > 0.0
