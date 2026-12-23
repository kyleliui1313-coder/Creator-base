"""Loss functions for Stage 0 (Mesh2Token), Stage 1-2 (Decision + MTP + 2D-3D), and Stage 3 (GRPO)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from creator_base.config import PHYSICAL_SCALE_MM
from creator_base.models.action_heads import ActionHeadsOutput
from creator_base.models.mesh2token import Mesh2TokenOutput


@dataclass
class LossBreakdown:
    """Scalar total loss plus detached per-term dictionary for logging."""

    total: torch.Tensor
    terms: dict[str, float]


def stage0_mesh2token_loss(
    out_a: Mesh2TokenOutput,
    occ_logits: torch.Tensor,
    occ_targets: torch.Tensor,
    udf_pred: torch.Tensor | None = None,
    udf_targets: torch.Tensor | None = None,
    target_anchor_pos_mm: torch.Tensor | None = None,
    target_anchor_normal: torch.Tensor | None = None,
    target_anchor_type: torch.Tensor | None = None,
    contact_heatmap_logits: torch.Tensor | None = None,
    contact_heatmap_targets: torch.Tensor | None = None,
    dice_weight: float = 0.5,
    udf_weight: float = 2.0,
) -> LossBreakdown:
    """Stage 0 geometric supervision: Occupancy (BCE + Soft Dice) + Truncated UDF + Anchors + Contact."""
    terms: dict[str, float] = {}
    occ_y = occ_targets.float()
    loss_occ = F.binary_cross_entropy_with_logits(occ_logits, occ_y)
    total = loss_occ
    terms["occ_bce"] = float(loss_occ.detach().item())

    # Soft Dice directly optimizes IoU on natural imbalanced distributions without 50/50 prior shift
    if dice_weight > 0.0:
        probs = torch.sigmoid(occ_logits)
        inter = (probs * occ_y).sum(dim=-1)
        denom = probs.sum(dim=-1) + occ_y.sum(dim=-1)
        loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
        total = total + float(dice_weight) * loss_dice
        terms["occ_dice"] = float(loss_dice.detach().item())

    # Truncated UDF loss (100% immune to non-watertight LDraw meshes & overlapping sub-solids)
    if udf_pred is not None and udf_targets is not None:
        loss_udf = F.smooth_l1_loss(udf_pred, udf_targets.float(), beta=0.05)
        total = total + float(udf_weight) * loss_udf
        terms["udf_l1"] = float(loss_udf.detach().item())

    if target_anchor_pos_mm is not None:
        loss_pos = F.smooth_l1_loss(
            out_a.anchor_pos_mm / PHYSICAL_SCALE_MM,
            target_anchor_pos_mm / PHYSICAL_SCALE_MM,
        )
        total = total + loss_pos
        terms["anchor_pos"] = float(loss_pos.detach().item())

    if target_anchor_normal is not None:
        cos_sim = (out_a.anchor_normal * F.normalize(target_anchor_normal, p=2, dim=-1)).sum(dim=-1)
        loss_norm = (1.0 - cos_sim).mean()
        total = total + 0.5 * loss_norm
        terms["anchor_normal"] = float(loss_norm.detach().item())

    if target_anchor_type is not None:
        loss_type = F.cross_entropy(
            out_a.anchor_type_logits.reshape(-1, out_a.anchor_type_logits.shape[-1]),
            target_anchor_type.reshape(-1),
        )
        total = total + 0.5 * loss_type
        terms["anchor_type"] = float(loss_type.detach().item())

    if contact_heatmap_logits is not None and contact_heatmap_targets is not None:
        loss_hm = F.binary_cross_entropy_with_logits(
            contact_heatmap_logits, contact_heatmap_targets.float()
        )
        total = total + loss_hm
        terms["contact_heatmap"] = float(loss_hm.detach().item())

    terms["total"] = float(total.detach().item())
    return LossBreakdown(total=total, terms=terms)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(dtype=values.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (values * mask_f).sum() / denom


def assembly_decision_loss(
    actions: ActionHeadsOutput,
    target_focus_idx: torch.Tensor,
    target_op: torch.Tensor,
    target_vocab_idx: torch.Tensor | None = None,
    target_color_role: torch.Tensor | None = None,
    target_pair_flat_idx: torch.Tensor | None = None,
    target_cos_sin: torch.Tensor | None = None,
    target_delta_mm: torch.Tensor | None = None,
    target_valid: torch.Tensor | None = None,
    target_critic: torch.Tensor | None = None,
    target_mtp_ops: torch.Tensor | None = None,
    target_mtp_colors: torch.Tensor | None = None,
    target_mtp_vocab: torch.Tensor | None = None,
    proj_uv: torch.Tensor | None = None,
    proj_vis_logit: torch.Tensor | None = None,
    target_proj_uv: torch.Tensor | None = None,
    target_proj_vis: torch.Tensor | None = None,
    local_mask: torch.Tensor | None = None,
    mtp_weight: float = 0.2,
    proj_weight: float = 0.3,
) -> LossBreakdown:
    """Unified Stage 1 & Stage 2 supervised loss across Focus, Op, Open Vocab, Contact, MTP, Critic.

    Applies op-conditional masking (DELETE/FOLD skip part-selection & contact losses)
    and exact valid/visible token masking for 2D-3D projection alignment.
    """
    terms: dict[str, float] = {}

    loss_focus = F.cross_entropy(actions.focus_logits, target_focus_idx)
    loss_op = F.cross_entropy(actions.op_logits, target_op)
    total = loss_focus + loss_op
    terms["focus_ce"] = float(loss_focus.detach().item())
    terms["op_ce"] = float(loss_op.detach().item())

    # Ops: 0=ADD, 1=MERGE, 2=REPLACE, 3=DELETE, 4=FOLD
    needs_part_mask = (target_op <= 2)  # ADD / MERGE / REPLACE select a target part & color
    needs_contact_mask = (target_op == 0)  # ADD uses contact manifold pose synthesis

    if actions.vocab_logits is not None and target_vocab_idx is not None and needs_part_mask.any():
        per_vocab = F.cross_entropy(actions.vocab_logits, target_vocab_idx, reduction="none")
        loss_vocab = _masked_mean(per_vocab, needs_part_mask)
        total = total + loss_vocab
        terms["vocab_ce"] = float(loss_vocab.detach().item())

    if target_color_role is not None and needs_part_mask.any():
        per_color = F.cross_entropy(actions.color_logits, target_color_role, reduction="none")
        loss_color = _masked_mean(per_color, needs_part_mask)
        total = total + 0.5 * loss_color
        terms["color_ce"] = float(loss_color.detach().item())

    if actions.contact is not None and needs_contact_mask.any():
        c = actions.contact
        if target_pair_flat_idx is not None:
            per_pair = F.cross_entropy(c.pair_logits.flatten(1), target_pair_flat_idx, reduction="none")
            loss_pair = _masked_mean(per_pair, needs_contact_mask)
            total = total + loss_pair
            terms["contact_pair_ce"] = float(loss_pair.detach().item())
        if target_cos_sin is not None:
            t_cs = F.normalize(target_cos_sin, p=2, dim=-1)
            per_ang = 1.0 - (c.cos_sin * t_cs).sum(dim=-1)
            loss_ang = _masked_mean(per_ang, needs_contact_mask)
            total = total + loss_ang
            terms["angle_cos"] = float(loss_ang.detach().item())
        if target_delta_mm is not None:
            per_delta = F.smooth_l1_loss(c.delta_mm, target_delta_mm, reduction="none").mean(dim=-1)
            loss_delta = _masked_mean(per_delta, needs_contact_mask)
            total = total + 0.5 * loss_delta
            terms["delta_l1"] = float(loss_delta.detach().item())
        if target_valid is not None:
            per_val = F.binary_cross_entropy_with_logits(
                c.p_valid_logit, target_valid.float(), reduction="none"
            )
            loss_val = _masked_mean(per_val, needs_contact_mask)
            total = total + 0.5 * loss_val
            terms["p_valid_bce"] = float(loss_val.detach().item())

    if target_critic is not None:
        loss_critic = F.mse_loss(actions.critic_scores, target_critic.float())
        total = total + 0.5 * loss_critic
        terms["critic_mse"] = float(loss_critic.detach().item())

    # Lightweight MTP k=2 lookahead loss (low weight = 0.2 per spec)
    mtp_loss = actions.op_logits.new_tensor(0.0)
    has_mtp = False
    if target_mtp_ops is not None:
        mtp_loss = mtp_loss + F.cross_entropy(
            actions.mtp.op_logits.reshape(-1, actions.mtp.op_logits.shape[-1]),
            target_mtp_ops.reshape(-1),
        )
        has_mtp = True
    if target_mtp_colors is not None:
        mtp_loss = mtp_loss + 0.5 * F.cross_entropy(
            actions.mtp.color_logits.reshape(-1, actions.mtp.color_logits.shape[-1]),
            target_mtp_colors.reshape(-1),
        )
        has_mtp = True
    if actions.mtp.vocab_logits is not None and target_mtp_vocab is not None:
        mtp_loss = mtp_loss + F.cross_entropy(
            actions.mtp.vocab_logits.reshape(-1, actions.mtp.vocab_logits.shape[-1]),
            target_mtp_vocab.reshape(-1),
        )
        has_mtp = True
    if has_mtp:
        total = total + mtp_weight * mtp_loss
        terms["mtp"] = float(mtp_loss.detach().item())

    # Stage 2 training-only 2D-3D projection alignment auxiliary loss (strictly masked to valid/visible parts)
    if (
        proj_uv is not None
        and proj_vis_logit is not None
        and target_proj_uv is not None
        and target_proj_vis is not None
    ):
        valid_tok = (
            local_mask.to(dtype=proj_uv.dtype)
            if local_mask is not None
            else torch.ones_like(target_proj_vis, dtype=proj_uv.dtype)
        )
        vis_tok = (target_proj_vis > 0.5).to(dtype=proj_uv.dtype) * valid_tok

        raw_uv = F.smooth_l1_loss(proj_uv, target_proj_uv, reduction="none").mean(dim=-1)
        uv_err = (raw_uv * vis_tok).sum() / vis_tok.sum().clamp_min(1.0)

        raw_vis = F.binary_cross_entropy_with_logits(
            proj_vis_logit, target_proj_vis.float(), reduction="none"
        )
        vis_err = (raw_vis * valid_tok).sum() / valid_tok.sum().clamp_min(1.0)

        loss_proj = uv_err + 0.5 * vis_err
        total = total + proj_weight * loss_proj
        terms["proj_2d3d"] = float(loss_proj.detach().item())

    terms["total"] = float(total.detach().item())
    return LossBreakdown(total=total, terms=terms)


def grpo_policy_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    critic_pred: torch.Tensor | None = None,
    critic_target: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> LossBreakdown:
    """Stage 3 RLVR Group Relative Policy Optimization (GRPO) loss on deterministic Verifier rewards.

    Args:
        log_probs:     [G] current policy log-prob per rollout in a group of size G
        old_log_probs: [G] rollout behavior policy log-prob (detached)
        ref_log_probs: [G] frozen SFT reference policy log-prob (detached)
        rewards:       [G] deterministic PhysicsVerifier RLVR scalar rewards
    """
    mean_r = rewards.mean()
    std_r = rewards.std().clamp_min(1e-5)
    advantages = ((rewards - mean_r) / std_r).detach()

    ratio = torch.exp((log_probs - old_log_probs.detach()).clamp(-20.0, 20.0))
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # Exact low-variance Schulman KL approximation (clamped against exp overflow)
    log_ratio_ref = (ref_log_probs.detach() - log_probs).clamp(-20.0, 20.0)
    kl = (torch.exp(log_ratio_ref) - log_ratio_ref - 1.0).mean()

    total = policy_loss + kl_beta * kl
    terms = {
        "grpo_policy": float(policy_loss.detach().item()),
        "grpo_kl": float(kl.detach().item()),
        "mean_reward": float(mean_r.detach().item()),
    }

    if critic_pred is not None and critic_target is not None:
        c_loss = F.mse_loss(critic_pred, critic_target.float())
        total = total + 0.5 * c_loss
        terms["critic_mse"] = float(c_loss.detach().item())

    terms["total"] = float(total.detach().item())
    return LossBreakdown(total=total, terms=terms)
