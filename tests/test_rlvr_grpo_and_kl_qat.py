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
    bd = grpo.grpo_update_step(
        grp.batch,
        rewards=grp.rewards,
        old_log_probs=grp.old_log_probs,
        advantages=grp.advantages,
        num_loops=1,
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
    """GPT #1 regression: dedicated KL-anchored STE QAT uses fresh optimizer and updates Linear cleanly."""
    torch.manual_seed(23)
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    batches = [_make_dummy_batch(cfg, B=2, L=4) for _ in range(3)]
    w_m2t_before = model.mesh2token.point_mlp[0].weight.detach().clone()
    w_core_before = model.backbone.core[0].attn.q_proj.weight.detach().clone()

    rep = run_kl_anchored_per_channel_qat(
        model, batches, device="cpu", lr=1e-4, loop_schedule=(2, 1, 2), freeze_mesh2token=True, freeze_vision_stem=True
    )
    assert rep["steps"] == 3.0 and rep["kl_start"] >= 0.0 and rep["kl_end"] >= 0.0
    # Frozen Mesh2Token untouched; Backbone Linear weights cleanly updated via exact STE
    assert torch.equal(model.mesh2token.point_mlp[0].weight.detach(), w_m2t_before)
    assert not torch.equal(model.backbone.core[0].attn.q_proj.weight.detach(), w_core_before)
