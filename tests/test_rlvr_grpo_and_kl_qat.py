"""Regression tests for PR-D: aligned GRPO behavior logp, episode advantages, critic mask & clean KL-QAT."""

from __future__ import annotations

import torch

from creator_base.config import Creator2Config
from creator_base.models.creator2 import Creator2Model
from creator_base.train.rlvr import RLVRStepRecord, _collate_rlvr_records
from creator_base.train.stages import (
    Stage3RLVRGRPOTrainer,
    StageTrainConfig,
    run_kl_anchored_per_channel_qat,
)


def _make_dummy_batch(cfg: Creator2Config, B: int = 2, L: int = 4) -> dict:
    d = cfg.backbone.d_model
    n_macro = cfg.backbone.num_global_blocks
    return {
        "macro_e_part": torch.zeros(B, n_macro, d),
        "macro_meta": torch.zeros(B, n_macro, 13),
        "macro_mask": torch.zeros(B, n_macro, dtype=torch.bool),
        "local_e_part": torch.randn(B, L, d),
        "local_meta": torch.zeros(B, L, 16),
        "local_pos_mm": torch.randn(B, L, 3) * 10.0,
        "local_quat_xyzw": torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(B, L, 4).clone(),
        "local_mask": torch.ones(B, L, dtype=torch.bool),
        "local_contact_types": torch.zeros(B, L, L, dtype=torch.long),
        "e_vocab": torch.randn(16, d),
        "target_focus_idx": torch.full((B,), n_macro, dtype=torch.long),
        "parent_anchors": {
            "pos_mm": torch.randn(B, 4, 3),
            "normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand(B, 4, 3).clone(),
            "type_logits": torch.zeros(B, 4, 6),
            "feat": torch.randn(B, 4, 64),
        },
        "child_anchors": {
            "pos_mm": torch.randn(B, 4, 3),
            "normal": torch.tensor([0.0, -1.0, 0.0]).view(1, 1, 3).expand(B, 4, 3).clone(),
            "type_logits": torch.zeros(B, 4, 6),
            "feat": torch.randn(B, 4, 64),
        },
        "parent_anchor_idx": torch.zeros(B, dtype=torch.long),
        "child_anchor_idx": torch.zeros(B, dtype=torch.long),
    }


def test_grpo_behavior_logp_alignment_anchor_mask_episode_adv_and_critic_mask() -> None:
    """P0-1 + GPT #2 regression: tempered/penalized/masked behavior logp yields exact step-0 ratio=1.0
    and blind-box critic_mask=[1,1,0] protects Stage 2 visual_aesthetics dim 2."""
    torch.manual_seed(17)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    d = cfg.backbone.d_model
    e_vocab = torch.randn(16, d)
    n_macro = cfg.backbone.num_global_blocks
    temp = 0.35

    def _make_rec(n_p: int, n_c: int, pa: int, ca: int) -> RLVRStepRecord:
        L = 3
        p_anc = {
            "pos_mm": torch.randn(1, n_p, 3),
            "normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand(1, n_p, 3).clone(),
            "type_logits": torch.zeros(1, n_p, 6),
            "feat": torch.randn(1, n_p, 64),
        }
        c_anc = {
            "pos_mm": torch.randn(1, n_c, 3),
            "normal": torch.tensor([0.0, -1.0, 0.0]).view(1, 1, 3).expand(1, n_c, 3).clone(),
            "type_logits": torch.zeros(1, n_c, 6),
            "feat": torch.randn(1, n_c, 64),
        }
        ctx = {
            "macro_e_part": torch.zeros(1, n_macro, d),
            "macro_meta": torch.zeros(1, n_macro, 13),
            "macro_mask": torch.zeros(1, n_macro, dtype=torch.bool),
            "local_e_part": torch.randn(1, L, d),
            "local_meta": torch.zeros(1, L, 16),
            "local_pos_mm": torch.randn(1, L, 3) * 10.0,
            "local_quat_xyzw": torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(1, L, 4).clone(),
            "local_mask": torch.ones(1, L, dtype=torch.bool),
            "local_contact_types": torch.zeros(1, L, L, dtype=torch.long),
        }
        f_allowed = torch.zeros(n_macro + L, dtype=torch.bool)
        f_allowed[n_macro : n_macro + 2] = True  # top_f=2 focus subset
        v_bias = torch.zeros(16, dtype=torch.float32)
        v_bias[1] = -0.5  # repeat penalty applied during sampling
        with torch.no_grad():
            out = model.forward_step(
                **ctx,
                e_vocab=e_vocab,
                focus_index=torch.tensor([n_macro], dtype=torch.long),
                parent_anchors=p_anc,
                child_anchors=c_anc,
                parent_anchor_idx=torch.tensor([pa]),
                child_anchor_idx=torch.tensor([ca]),
                num_loops=1,
            )
            act_kw = dict(
                chosen_focus=torch.tensor([n_macro]),
                chosen_op=torch.tensor([0]),
                chosen_vocab=torch.tensor([1]),
                chosen_color=torch.tensor([0]),
                chosen_pair=torch.tensor([pa * n_c + ca]),
                chosen_angle_mode=torch.tensor([0]),
            )
            beh_lp = Stage3RLVRGRPOTrainer._compute_joint_action_logp(
                out.actions,
                **act_kw,
                focus_allowed_mask=f_allowed.unsqueeze(0),
                op_forced=True,
                vocab_temperature=temp,
                vocab_logit_bias=v_bias.unsqueeze(0),
            )
            raw_lp = Stage3RLVRGRPOTrainer._compute_joint_action_logp(out.actions, **act_kw)
        assert abs(float(beh_lp[0]) - float(raw_lp[0])) > 0.1  # behavior != raw when tempered/forced/masked!
        return RLVRStepRecord(
            macro_e_part=ctx["macro_e_part"][0],
            macro_meta=ctx["macro_meta"][0],
            macro_mask=ctx["macro_mask"][0],
            local_e_part=ctx["local_e_part"][0],
            local_meta=ctx["local_meta"][0],
            local_pos_mm=ctx["local_pos_mm"][0],
            local_quat_xyzw=ctx["local_quat_xyzw"][0],
            local_mask=ctx["local_mask"][0],
            local_contact_types=ctx["local_contact_types"][0],
            parent_anchors={k: v[0] for k, v in p_anc.items()},
            child_anchors={k: v[0] for k, v in c_anc.items()},
            parent_anchor_idx=pa,
            child_anchor_idx=ca,
            chosen_focus=n_macro,
            chosen_op=0,
            chosen_vocab=1,
            chosen_color=0,
            chosen_pair=pa * n_c + ca,
            chosen_angle_mode=0,
            old_log_prob=float(beh_lp[0].item()),
            raw_policy_log_prob=float(raw_lp[0].item()),
            focus_allowed_mask=f_allowed,
            vocab_logit_bias=v_bias,
            used_num_loops=1,
        )

    rec_small = _make_rec(4, 4, pa=1, ca=2)
    rec_large = _make_rec(16, 16, pa=5, ca=7)
    grp = _collate_rlvr_records(
        [rec_small, rec_large],
        rewards_per_record=[5.0, 2.0],
        advantages_per_record=[1.0, -1.0],  # symmetric zero-mean episode-level advantages
        critic_targets=[[0.9, 0.8, 0.0], [0.5, 0.4, 0.0]],
        e_vocab=e_vocab,
        max_local_parts=3,
        op_forced=True,
        vocab_temperature=temp,
        blind_box_critic_mask=True,
    )
    grpo = Stage3RLVRGRPOTrainer(model, cfg=StageTrainConfig(device="cpu", muon_lr=1e-4, adamw_lr=1e-4))
    assert grp.batch["num_loops"] == 1
    # Calling grpo_update_step WITHOUT explicit num_loops must inherit grp.batch["num_loops"] (=1)
    # so step-0 ratio == 1.0 is preserved automatically!
    bd = grpo.grpo_update_step(
        grp.batch,
        rewards=grp.rewards,
        old_log_probs=grp.old_log_probs,
        advantages=grp.advantages,
    )
    # Exact step-0 ratio == 1.0 under heterogeneous anchors + tempered/penalized/forced behavior policy!
    assert abs(float(bd.terms["grpo_policy"])) < 1e-4
    # angle_mode_head receives non-zero gradient
    assert model.heads.contact_manifold.angle_mode_head.weight.grad is not None
    assert float(model.heads.contact_manifold.angle_mode_head.weight.grad.abs().sum()) > 0.0
    # Critic dim 2 (visual_aesthetics) receives ZERO gradient when blind_box_critic_mask=[1,1,0]!
    critic_out_w = model.heads.critic.net[-1].weight
    assert critic_out_w.grad is not None
    assert float(critic_out_w.grad[2].abs().max()) == 0.0
    assert float(critic_out_w.grad[:2].abs().sum()) > 0.0


def test_clean_kl_anchored_per_channel_ste_qat() -> None:
    """GPT #1 regression: dedicated KL-anchored STE QAT uses fresh optimizer, restores requires_grad/mode,
    masks padded anchor pairs, and anchors p_valid/cos_sin heads."""
    torch.manual_seed(23)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    batches = []
    for _ in range(3):
        b = _make_dummy_batch(cfg, B=2, L=4)
        b["parent_anchor_mask"] = torch.tensor([[True, True, False, False], [True, True, True, True]])
        b["child_anchor_mask"] = torch.tensor([[True, True, False, False], [True, True, True, True]])
        batches.append(b)
    w_m2t_before = model.mesh2token.point_mlp[0].weight.detach().clone()
    w_core_before = model.backbone.core[0].attn.q_proj.weight.detach().clone()
    w_pvalid_before = model.heads.contact_manifold.valid_head.weight.detach().clone()

    rep = run_kl_anchored_per_channel_qat(
        model, batches, device="cpu", lr=1e-4, loop_schedule=(2, 1, 2), freeze_mesh2token=True, freeze_vision_stem=True
    )
    assert rep["steps"] == 3.0 and rep["kl_start"] >= 0.0 and rep["kl_end"] >= 0.0
    # Frozen Mesh2Token untouched; Backbone & p_valid Linear weights cleanly updated via exact STE
    assert torch.equal(model.mesh2token.point_mlp[0].weight.detach(), w_m2t_before)
    assert not torch.equal(model.backbone.core[0].attn.q_proj.weight.detach(), w_core_before)
    assert not torch.equal(model.heads.contact_manifold.valid_head.weight.detach(), w_pvalid_before)
    # Caller's requires_grad flags and eval() mode must be restored on exit
    assert not model.training
    assert all(p.requires_grad for p in model.mesh2token.parameters())
    assert all(p.requires_grad for p in model.vision_stem.parameters())


def test_collect_grpo_rejects_single_surviving_episode_and_applies_step1_repeat_penalty() -> None:
    """collect_grpo_rollout_group skips contrast-free single-episode groups and matches step-1 repeat penalty."""
    import numpy as np
    from creator_base.context.multiscale_window import AssemblyPartState
    from creator_base.train.rlvr import collect_grpo_rollout_group
    from creator_base.verifier.physics_verifier import AssemblyMetrics

    torch.manual_seed(31)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    d = cfg.backbone.d_model

    class _FakeVocab:
        e_vocab = torch.randn(8, d)

    class _FakeVerifier:
        _cg_adj = None
        _cg_sigs = None

        def sync_contact_graph(self, parts):
            return {i: [] for i in range(len(parts))}

        def evaluate_assembly(self, parts):
            return AssemblyMetrics(True, 0.0, 1, True, 0.9, 0.8, len(parts))

    ep_counter = {"n": 0}
    step_in_ep = {"s": 0}

    class _StubEngine:
        def __init__(self, succeed_episodes: int) -> None:
            self.model = model
            self.vocab = _FakeVocab()
            self.verifier = _FakeVerifier()
            self.device = torch.device("cpu")
            self.last_step_diagnostics: dict = {}
            self._succeed_episodes = succeed_episodes

        def _pack_anchors(self, _vidx: int):
            return {
                "pos_mm": torch.zeros(1, 4, 3),
                "normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand(1, 4, 3).clone(),
                "type_logits": torch.zeros(1, 4, 6),
                "feat": torch.zeros(1, 4, 64),
            }

        def step_build(self, *, parts, step_id, **kwargs):
            if step_id == 1:
                ep_counter["n"] += 1
                step_in_ep["s"] = 0
            if ep_counter["n"] > self._succeed_episodes:
                return None, (0.5, 0.5, 0.0)
            step_in_ep["s"] += 1
            parts.append(
                AssemblyPartState(
                    step_id, "3001.dat", 2,
                    np.array([step_id * 8.0, 4.0, 0.0], dtype=np.float32),
                    np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                    np.array([8.0, 9.6, 8.0], dtype=np.float32),
                )
            )
            self.last_step_diagnostics = {
                "accepted_parent_port_idx": 0,
                "accepted_child_port_idx": 0,
                "accepted_parent_instance_id": 0,
                "accepted_angle_rank": 0,
                "model_candidates_tried": 1,
            }
            return type("IR", (), {"n_support": 1})(), (0.9, 0.8, 0.0)

    seed = AssemblyPartState(0, "3001.dat", 1, np.zeros(3, dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([8.0, 9.6, 8.0], dtype=np.float32))

    # Only 1 of 3 episodes produces transitions -> must return None (no single-episode all-positive batch!)
    ep_counter["n"] = 0
    grp_one = collect_grpo_rollout_group(_StubEngine(succeed_episodes=1), seed, group_size=3, num_steps=3, num_loops=1)
    assert grp_one is None

    # 2 episodes produce transitions -> returns valid group with step-1 seed repeat penalty applied & num_loops stored
    ep_counter["n"] = 0
    grp_two = collect_grpo_rollout_group(
        _StubEngine(succeed_episodes=2), seed, group_size=2, num_steps=1, num_loops=1, vocab_repeat_penalty=0.5
    )
    assert grp_two is not None
    assert grp_two.batch["num_loops"] == 1
    assert grp_two.batch["color_deterministic"] is True
    assert float(grp_two.batch["vocab_logit_bias"][0, 1]) == -0.5
    assert float(grp_two.advantages.abs().max()) == 0.0  # identical episode scores -> exact zero advantages


def test_grpo_deterministic_color_prob_and_equal_trajectory_weighting() -> None:
    """Deterministic argmax color must contribute logp=0 (prob=100%, zero color grad),
    and unequal-length episodes must receive equal total trajectory gradient weight."""
    import numpy as np
    from creator_base.context.multiscale_window import AssemblyPartState
    from creator_base.train.losses import grpo_policy_loss
    from creator_base.train.rlvr import collect_grpo_rollout_group
    from creator_base.verifier.physics_verifier import AssemblyMetrics

    torch.manual_seed(41)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    d = cfg.backbone.d_model
    n_macro = cfg.backbone.num_global_blocks

    # 1. Exact deterministic-color check on the 73.11% vs 100% softmax counterexample:
    #    logits = [1, 0, -1e4, ...] => softmax[0] = 0.7311, yet deterministic argmax has prob 1.0 (logp=0).
    fake_actions = type(
        "FakeActions",
        (),
        {
            "focus_logits": torch.zeros(1, n_macro + 2),
            "op_logits": torch.zeros(1, 5),
            "vocab_logits": torch.zeros(1, 8),
            "color_logits": torch.tensor([[1.0, 0.0, -1e4, -1e4, -1e4, -1e4, -1e4, -1e4]]),
            "contact": None,
        },
    )()
    lp_det = Stage3RLVRGRPOTrainer._compute_joint_action_logp(
        fake_actions,
        chosen_focus=torch.tensor([n_macro]),
        chosen_op=torch.tensor([0]),
        chosen_vocab=torch.tensor([0]),
        chosen_color=torch.tensor([0]),
        op_forced=True,
        color_deterministic=True,
    )
    lp_no_color = Stage3RLVRGRPOTrainer._compute_joint_action_logp(
        fake_actions,
        chosen_focus=torch.tensor([n_macro]),
        chosen_op=torch.tensor([0]),
        chosen_vocab=torch.tensor([0]),
        chosen_color=None,
        op_forced=True,
    )
    lp_soft = Stage3RLVRGRPOTrainer._compute_joint_action_logp(
        fake_actions,
        chosen_focus=torch.tensor([n_macro]),
        chosen_op=torch.tensor([0]),
        chosen_vocab=torch.tensor([0]),
        chosen_color=torch.tensor([0]),
        op_forced=True,
        color_deterministic=False,
    )
    # color_deterministic=True adds exact 0.0 (exp(0)=100%), while softmax would subtract ~0.3133 (73.11%)
    assert abs(float(lp_det[0]) - float(lp_no_color[0])) < 1e-6
    assert abs(float(torch.exp(lp_soft[0] - lp_det[0])) - 0.7310586) < 1e-4

    # 2. Unequal-length episodes (1 step vs 4 steps) via collect_grpo_rollout_group & grpo_policy_loss:
    class _FakeVocab:
        e_vocab = torch.randn(8, d)

    class _FakeVerifier:
        _cg_adj = None
        _cg_sigs = None

        def sync_contact_graph(self, parts):
            return {i: [] for i in range(len(parts))}

        def evaluate_assembly(self, parts):
            return AssemblyMetrics(True, 0.0, 1, True, 0.9, 0.8, len(parts))

    ep_lens = [1, 4]
    ep_idx = {"i": -1}

    class _UnequalLenEngine:
        def __init__(self) -> None:
            self.model = model
            self.vocab = _FakeVocab()
            self.verifier = _FakeVerifier()
            self.device = torch.device("cpu")
            self.last_step_diagnostics: dict = {}

        def _pack_anchors(self, _vidx: int):
            return {
                "pos_mm": torch.zeros(1, 4, 3),
                "normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand(1, 4, 3).clone(),
                "type_logits": torch.zeros(1, 4, 6),
                "feat": torch.zeros(1, 4, 64),
            }

        def step_build(self, *, parts, step_id, **kwargs):
            if step_id == 1:
                ep_idx["i"] += 1
            if step_id > ep_lens[ep_idx["i"]]:
                return None, (0.5, 0.5, 0.0)
            parts.append(
                AssemblyPartState(
                    step_id, "3001.dat", 2,
                    np.array([step_id * 8.0, 4.0, 0.0], dtype=np.float32),
                    np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                    np.array([8.0, 9.6, 8.0], dtype=np.float32),
                )
            )
            self.last_step_diagnostics = {
                "accepted_parent_port_idx": 0,
                "accepted_child_port_idx": 0,
                "accepted_parent_instance_id": 0,
                "accepted_angle_rank": 0,
                "model_candidates_tried": 1,
            }
            return type("IR", (), {"n_support": 1})(), (0.9, 0.8, 0.0)

    seed = AssemblyPartState(0, "3001.dat", 1, np.zeros(3, dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([8.0, 9.6, 8.0], dtype=np.float32))
    grp = collect_grpo_rollout_group(
        _UnequalLenEngine(), seed, group_size=2, num_steps=4, num_loops=1, max_transitions_per_episode=4
    )
    assert grp is not None
    assert grp.num_transitions == 6
    assert grp.episode_steps == [1, 4]
    assert grp.batch["proposal_order"].shape == (6, 8)
    assert all(len(set(row)) == 8 for row in grp.batch["proposal_order"].tolist())
    # Replay includes the unsuccessful final proposal of episode 0.
    assert torch.isfinite(grp.old_log_probs).all()
    assert grp.sample_weights is not None
    # Episode 0 (one success plus one rejected slate) total weight = 0.5; Episode 1 (4 transitions) weights = [0.125]*4 (sum = 0.5)
    assert abs(float(grp.sample_weights[:2].sum()) - 0.5) < 1e-6
    assert abs(float(grp.sample_weights[2:].sum()) - 0.5) < 1e-6

    # Verify exact 1:1 trajectory gradient balance in grpo_policy_loss:
    lp = torch.zeros(6, requires_grad=True)
    bd_loss = grpo_policy_loss(
        log_probs=lp,
        old_log_probs=lp.detach().clone(),
        ref_log_probs=lp.detach().clone(),
        rewards=grp.rewards,
        precomputed_advantages=grp.advantages,
        sample_weights=grp.sample_weights,
    )
    # At ratio=1 with symmetric episode advantages (-1, +1) and equal episode weights (0.5, 0.5),
    # policy_loss is exact 0.0 (unbiased!) instead of -0.6!
    assert abs(float(bd_loss.terms["grpo_policy"])) < 1e-6
    bd_loss.total.backward()
    assert lp.grad is not None
    # Total gradient magnitude on short episode (idx 0..1) equals sum of gradient magnitudes on long episode (idx 2..5)
    assert abs(float(lp.grad[:2].abs().sum()) - float(lp.grad[2:].abs().sum())) < 1e-6

    # Verify color_head receives ZERO gradient during grpo_update_step when color_deterministic=True
    grpo = Stage3RLVRGRPOTrainer(model, cfg=StageTrainConfig(device="cpu", muon_lr=1e-4, adamw_lr=1e-4))
    bd_step = grpo.grpo_update_step(
        grp.batch, rewards=grp.rewards, old_log_probs=grp.old_log_probs, advantages=grp.advantages
    )
    assert abs(float(bd_step.terms["grpo_policy"])) < 1e-4
    col_grad = model.heads.vocab_color.color_head.weight.grad
    assert col_grad is None or float(col_grad.abs().max()) == 0.0




def test_ranked_order_probability_includes_rejected_first_draw():
    from creator_base.train.stages import ranked_proposal_logp
    from creator_base.train.rlvr import _draw_order

    scores = torch.tensor([[0.5, 0.3, 0.2]]).log().requires_grad_()
    orders = torch.tensor([[0, 1], [2, 1]])
    lp = ranked_proposal_logp(scores.expand(2, -1), orders)
    # Same accepted second choice, different rejected first proposals.
    torch.testing.assert_close(lp.exp(), torch.tensor([0.5 * 0.3 / 0.5, 0.2 * 0.3 / 0.8]))
    lp.sum().backward()
    assert torch.isfinite(scores.grad).all() and scores.grad.abs().sum() > 0
    draws = _draw_order(scores.detach().expand(4096, -1), 2, torch.Generator().manual_seed(42))
    assert (draws[:, 0] != draws[:, 1]).all()
    freq = (draws == orders[0]).all(1).float().mean()
    assert abs(freq.item() - 0.3) < 0.035


def test_aligned_visual_goal_distinguishes_missing_geometry(monkeypatch):
    import numpy as np
    from creator_base.train.rlvr import VisualGoal
    from creator_base.vision import metrics
    from creator_base.vision.renderer import build_canonical_cameras

    cams = build_canonical_cameras(np.zeros(3), np.ones(3), width=64, height=64)
    ref = np.full((64, 64, 3), 240, dtype=np.uint8)
    ref[16:48, 16:48] = 0
    goal = VisualGoal([ref], cams[:1])
    imgs, params = goal.inputs()
    assert imgs.shape == (1, 1, 3, 64, 64) and params.shape == (1, 1, 16)
    monkeypatch.setattr(metrics, "render_assembly_states", lambda *args: [ref])
    assert goal.score([], None) > 0.99
    monkeypatch.setattr(metrics, "render_assembly_states", lambda *args: [np.full_like(ref, 240)])
    assert goal.score([], None) == 0.0


def test_visual_bonus_cannot_override_physical_gate():
    from types import SimpleNamespace
    from creator_base.train.rlvr import _visual_bonus

    goal = SimpleNamespace(score=lambda parts, vocab: 0.75)
    for clear, connected in [(False, True), (True, False), (False, False), (True, True)]:
        metrics = SimpleNamespace(zero_penetration=clear, single_connected=connected)
        bonus = _visual_bonus(goal, [], None, metrics, 0.5, 2.0)
        assert bonus == (0.5 if clear and connected else 0.0)
