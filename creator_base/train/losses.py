"""Loss functions for Stage 0 (Mesh2Token), Stage 1-2 (Decision + MTP + 2D-3D), and Stage 3 (GRPO)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from creator_base.config import PHYSICAL_SCALE_MM
from creator_base.models.action_heads import ActionHeadsOutput
from creator_base.models.mesh2token import Mesh2TokenOutput
from creator_base.models.vision_stem import PureVisionAuxOutput


@dataclass
class LossBreakdown:
    """Scalar total loss plus detached per-term dictionary for logging."""

    total: torch.Tensor
    terms: dict[str, float]


def class_balanced_masked_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute 50/50 class-balanced BCE over valid masked cells.

    Prevents trivial all-positive or all-negative collapse when positive/negative
    connector pairs are skewed within a batch.
    """
    valid = mask.to(dtype=torch.bool)
    if not bool(valid.any()):
        return logits.new_tensor(0.0)
    tgt_f = targets.to(dtype=logits.dtype)
    raw = F.binary_cross_entropy_with_logits(logits, tgt_f, reduction="none")
    pos = valid & (tgt_f > 0.5)
    neg = valid & (tgt_f <= 0.5)
    has_pos = bool(pos.any())
    has_neg = bool(neg.any())
    if has_pos and has_neg:
        return 0.5 * (raw[pos].mean() + raw[neg].mean())
    return raw[valid].mean()


@torch.no_grad()
def match_anchors_hungarian(
    pred_pos_mm: torch.Tensor,
    pred_normal: torch.Tensor,
    pred_type_logits: torch.Tensor,
    target_pos_mm: torch.Tensor,
    target_normal: torch.Tensor,
    target_type: torch.Tensor,
    target_valid: torch.Tensor | None = None,
    pos_cost_scale_mm: float = 10.0,
    normal_cost_weight: float = 0.5,
    type_cost_weight: float = 0.3,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Optimal 1-to-1 Hungarian bipartite matching between 16 predicted anchors and valid GT anchors.

    Returns a list of length B where entry b is `(pred_idx, gt_idx)` (1D LongTensors on
    `pred_pos_mm.device`) pairing each valid GT anchor with its optimal predicted slot.
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        linear_sum_assignment = None

    B, K, _ = pred_pos_mm.shape
    device = pred_pos_mm.device
    tgt_n = F.normalize(target_normal.float(), p=2, dim=-1, eps=1e-6)
    pred_n = F.normalize(pred_normal.float(), p=2, dim=-1, eps=1e-6)
    log_probs = F.log_softmax(pred_type_logits.float(), dim=-1)  # [B, K, C]

    matches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for b in range(B):
        if target_valid is not None:
            valid_gt = torch.nonzero(target_valid[b].to(torch.bool), as_tuple=False).squeeze(-1)
        else:
            valid_gt = torch.arange(target_pos_mm.shape[1], device=device)

        m = int(valid_gt.numel())
        if m == 0:
            empty = torch.zeros(0, dtype=torch.long, device=device)
            matches.append((empty, empty))
            continue

        p_pos = pred_pos_mm[b].float()              # [K, 3]
        t_pos = target_pos_mm[b, valid_gt].float()  # [M, 3]
        pos_cost = torch.cdist(p_pos, t_pos, p=2) / float(pos_cost_scale_mm)  # [K, M]

        cos = torch.matmul(pred_n[b], tgt_n[b, valid_gt].transpose(0, 1)).clamp(-1.0, 1.0)
        norm_cost = 1.0 - cos  # [K, M]

        t_cls = target_type[b, valid_gt].long()  # [M]
        type_cost = (-log_probs[b][:, t_cls]).clamp(0.0, 5.0)  # [K, M]

        cost = (pos_cost + normal_cost_weight * norm_cost + type_cost_weight * type_cost).cpu().numpy()
        if linear_sum_assignment is not None:
            row_ind, col_ind = linear_sum_assignment(cost)
            p_idx = torch.as_tensor(row_ind, dtype=torch.long, device=device)
            g_idx = valid_gt[torch.as_tensor(col_ind, dtype=torch.long, device=device)]
        else:
            # Deterministic greedy fallback if scipy is unavailable
            used_r: set[int] = set()
            used_c: set[int] = set()
            p_list: list[int] = []
            c_list: list[int] = []
            flat_order = cost.reshape(-1).argsort()
            n_cols = cost.shape[1]
            for flat_i in flat_order:
                r = int(flat_i // n_cols)
                c = int(flat_i % n_cols)
                if r in used_r or c in used_c:
                    continue
                used_r.add(r)
                used_c.add(c)
                p_list.append(r)
                c_list.append(c)
                if len(p_list) == min(K, m):
                    break
            p_idx = torch.as_tensor(p_list, dtype=torch.long, device=device)
            g_idx = valid_gt[torch.as_tensor(c_list, dtype=torch.long, device=device)]
        matches.append((p_idx, g_idx))
    return matches


def align_contact_heatmap_targets(
    contact_targets: torch.Tensor,
    matches_a: list[tuple[torch.Tensor, torch.Tensor]],
    matches_b: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Remap GT 16x16 contact targets from (gt_a, gt_b) into Hungarian-matched (pred_a, pred_b) slots."""
    B, Ka, Kb = contact_targets.shape
    aligned = torch.zeros_like(contact_targets, dtype=torch.float32)
    for b in range(B):
        pa, ga = matches_a[b]
        pb, gb = matches_b[b]
        if pa.numel() == 0 or pb.numel() == 0:
            continue
        sub = contact_targets[b].float()[ga][:, gb]  # [Ma, Mb]
        aligned[b, pa[:, None], pb[None, :]] = sub
    return aligned


def _anchor_set_loss(
    out: Mesh2TokenOutput,
    target_pos_mm: torch.Tensor,
    target_normal: torch.Tensor | None,
    target_type: torch.Tensor | None,
    target_valid: torch.Tensor | None,
    use_hungarian: bool,
    unmatched_chamfer_weight: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    list[tuple[torch.Tensor, torch.Tensor]] | None,
]:
    """Compute matched (pos, normal, type) anchor losses + optional unmatched Chamfer grounding."""
    B, K, _ = out.anchor_pos_mm.shape
    device = out.anchor_pos_mm.device

    if not use_hungarian:
        loss_pos = F.smooth_l1_loss(
            out.anchor_pos_mm / PHYSICAL_SCALE_MM,
            target_pos_mm / PHYSICAL_SCALE_MM,
        )
        loss_norm = None
        if target_normal is not None:
            cos_sim = (out.anchor_normal * F.normalize(target_normal, p=2, dim=-1)).sum(dim=-1)
            loss_norm = (1.0 - cos_sim).mean()
        loss_type = None
        if target_type is not None:
            loss_type = F.cross_entropy(
                out.anchor_type_logits.reshape(-1, out.anchor_type_logits.shape[-1]),
                target_type.reshape(-1),
            )
        return loss_pos, loss_norm, loss_type, None

    t_norm = (
        target_normal
        if target_normal is not None
        else torch.zeros_like(out.anchor_normal)
    )
    t_type = (
        target_type
        if target_type is not None
        else torch.zeros((B, K), dtype=torch.long, device=device)
    )
    matches = match_anchors_hungarian(
        pred_pos_mm=out.anchor_pos_mm,
        pred_normal=out.anchor_normal,
        pred_type_logits=out.anchor_type_logits,
        target_pos_mm=target_pos_mm,
        target_normal=t_norm,
        target_type=t_type,
        target_valid=target_valid,
    )

    pos_losses: list[torch.Tensor] = []
    norm_losses: list[torch.Tensor] = []
    type_losses: list[torch.Tensor] = []
    chamfer_losses: list[torch.Tensor] = []

    for b in range(B):
        p_idx, g_idx = matches[b]
        if p_idx.numel() == 0:
            continue
        pos_losses.append(
            F.smooth_l1_loss(
                out.anchor_pos_mm[b, p_idx] / PHYSICAL_SCALE_MM,
                target_pos_mm[b, g_idx] / PHYSICAL_SCALE_MM,
                beta=0.02,  # 1.0 mm L2->L1 transition for sub-mm anchor precision
            )
        )
        if target_normal is not None:
            tn = F.normalize(target_normal[b, g_idx].float(), p=2, dim=-1, eps=1e-6)
            cos = (out.anchor_normal[b, p_idx] * tn).sum(dim=-1)
            norm_losses.append((1.0 - cos).mean())
        if target_type is not None:
            type_losses.append(
                F.cross_entropy(out.anchor_type_logits[b, p_idx], target_type[b, g_idx].long())
            )

        # Keep unmatched predicted slots grounded on real connectors (prevents drift to infinity)
        if unmatched_chamfer_weight > 0.0 and p_idx.numel() < K:
            matched_mask = torch.zeros(K, dtype=torch.bool, device=device)
            matched_mask[p_idx] = True
            unmatched_pos = out.anchor_pos_mm[b, ~matched_mask] / PHYSICAL_SCALE_MM
            gt_valid_pos = target_pos_mm[b, g_idx] / PHYSICAL_SCALE_MM
            dists = torch.cdist(unmatched_pos, gt_valid_pos, p=2)  # [U, M]
            chamfer_losses.append(dists.min(dim=-1).values.mean())

    zero = out.anchor_pos_mm.new_tensor(0.0)
    loss_pos = torch.stack(pos_losses).mean() if pos_losses else zero
    if chamfer_losses:
        loss_pos = loss_pos + float(unmatched_chamfer_weight) * torch.stack(chamfer_losses).mean()
    loss_norm = torch.stack(norm_losses).mean() if norm_losses else None
    loss_type = torch.stack(type_losses).mean() if type_losses else None
    return loss_pos, loss_norm, loss_type, matches


def stage0_mesh2token_loss(
    out_a: Mesh2TokenOutput,
    occ_logits: torch.Tensor | None = None,
    occ_targets: torch.Tensor | None = None,
    udf_pred: torch.Tensor | None = None,
    udf_targets: torch.Tensor | None = None,
    target_anchor_pos_mm: torch.Tensor | None = None,
    target_anchor_normal: torch.Tensor | None = None,
    target_anchor_type: torch.Tensor | None = None,
    target_anchor_valid: torch.Tensor | None = None,
    out_b: Mesh2TokenOutput | None = None,
    target_anchor_pos_mm_b: torch.Tensor | None = None,
    target_anchor_normal_b: torch.Tensor | None = None,
    target_anchor_type_b: torch.Tensor | None = None,
    target_anchor_valid_b: torch.Tensor | None = None,
    contact_heatmap_logits: torch.Tensor | None = None,
    contact_heatmap_targets: torch.Tensor | None = None,
    compat_logits: torch.Tensor | None = None,
    compat_targets: torch.Tensor | None = None,
    compat_mask: torch.Tensor | None = None,
    e_part_geo_pred: torch.Tensor | None = None,
    target_e_part_geo: torch.Tensor | None = None,
    e_part_view2: torch.Tensor | None = None,
    occ_weight: float = 1.0,
    dice_weight: float = 0.5,
    udf_weight: float = 2.0,
    anchor_pos_weight: float = 2.0,
    anchor_normal_weight: float = 0.5,
    anchor_type_weight: float = 0.5,
    contact_weight: float = 1.5,
    contact_pos_weight: float = 12.0,
    compat_weight: float = 0.5,
    e_part_geo_weight: float = 0.5,
    e_part_inv_weight: float = 0.25,
    use_hungarian: bool = False,
    unmatched_chamfer_weight: float = 0.15,
) -> LossBreakdown:
    """Unified Stage 0A (Occupancy + UDF) and Stage 0B (Hungarian Anchors + Contact + Compat + e_part) loss."""
    terms: dict[str, float] = {}
    total = out_a.e_part.new_tensor(0.0)

    # 1) Stage 0A spatial Occupancy (BCE + Soft Dice) & Truncated UDF (also used for Stage 0B replay)
    if occ_logits is not None and occ_targets is not None and occ_weight > 0.0:
        occ_y = occ_targets.float()
        loss_occ = F.binary_cross_entropy_with_logits(occ_logits, occ_y)
        total = total + float(occ_weight) * loss_occ
        terms["occ_bce"] = float(loss_occ.detach().item())

        if dice_weight > 0.0:
            probs = torch.sigmoid(occ_logits)
            inter = (probs * occ_y).sum(dim=-1)
            denom = probs.sum(dim=-1) + occ_y.sum(dim=-1)
            loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
            total = total + float(occ_weight) * float(dice_weight) * loss_dice
            terms["occ_dice"] = float(loss_dice.detach().item())

    if udf_pred is not None and udf_targets is not None and udf_weight > 0.0:
        loss_udf = F.smooth_l1_loss(udf_pred, udf_targets.float(), beta=0.05)
        total = total + float(udf_weight) * loss_udf
        terms["udf_l1"] = float(loss_udf.detach().item())

    # 2) Stage 0B Local Contact Anchors (part A, and optionally part B)
    matches_a: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    matches_b: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    pos_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []
    type_parts: list[torch.Tensor] = []

    if target_anchor_pos_mm is not None:
        lp_a, ln_a, lt_a, matches_a = _anchor_set_loss(
            out=out_a,
            target_pos_mm=target_anchor_pos_mm,
            target_normal=target_anchor_normal,
            target_type=target_anchor_type,
            target_valid=target_anchor_valid,
            use_hungarian=use_hungarian,
            unmatched_chamfer_weight=unmatched_chamfer_weight,
        )
        pos_parts.append(lp_a)
        if ln_a is not None:
            norm_parts.append(ln_a)
        if lt_a is not None:
            type_parts.append(lt_a)

    if out_b is not None and target_anchor_pos_mm_b is not None:
        lp_b, ln_b, lt_b, matches_b = _anchor_set_loss(
            out=out_b,
            target_pos_mm=target_anchor_pos_mm_b,
            target_normal=target_anchor_normal_b,
            target_type=target_anchor_type_b,
            target_valid=target_anchor_valid_b,
            use_hungarian=use_hungarian,
            unmatched_chamfer_weight=unmatched_chamfer_weight,
        )
        pos_parts.append(lp_b)
        if ln_b is not None:
            norm_parts.append(ln_b)
        if lt_b is not None:
            type_parts.append(lt_b)

    if pos_parts:
        loss_pos = torch.stack(pos_parts).mean()
        total = total + float(anchor_pos_weight) * loss_pos
        terms["anchor_pos"] = float(loss_pos.detach().item())
    if norm_parts:
        loss_norm = torch.stack(norm_parts).mean()
        total = total + float(anchor_normal_weight) * loss_norm
        terms["anchor_normal"] = float(loss_norm.detach().item())
    if type_parts:
        loss_type = torch.stack(type_parts).mean()
        total = total + float(anchor_type_weight) * loss_type
        terms["anchor_type"] = float(loss_type.detach().item())

    # 3) Stage 0B 16x16 Pairwise Contact Affinity Heatmap (Hungarian-slot-aligned when matched!)
    if contact_heatmap_logits is not None and contact_heatmap_targets is not None and contact_weight > 0.0:
        hm_targets = contact_heatmap_targets.float()
        if use_hungarian and matches_a is not None and matches_b is not None:
            hm_targets = align_contact_heatmap_targets(hm_targets, matches_a, matches_b)
        pos_w = contact_heatmap_logits.new_tensor(float(contact_pos_weight))
        loss_hm = F.binary_cross_entropy_with_logits(
            contact_heatmap_logits, hm_targets, pos_weight=pos_w
        )
        total = total + float(contact_weight) * loss_hm
        terms["contact_heatmap"] = float(loss_hm.detach().item())

    # 3b) Dedicated SE(3) Pose-Free Connector Compatibility Loss (50/50 class-balanced over valid cells)
    if compat_logits is not None and compat_targets is not None and compat_weight > 0.0:
        c_tgt = compat_targets.float()
        c_msk = (
            compat_mask.float()
            if compat_mask is not None
            else torch.ones_like(c_tgt)
        )
        if use_hungarian and matches_a is not None and matches_b is not None:
            c_tgt = align_contact_heatmap_targets(c_tgt, matches_a, matches_b)
            c_msk = align_contact_heatmap_targets(c_msk, matches_a, matches_b)
        if bool((c_msk > 0.5).any()):
            loss_compat = class_balanced_masked_bce(compat_logits, c_tgt, c_msk > 0.5)
            total = total + float(compat_weight) * loss_compat
            terms["compat_bce"] = float(loss_compat.detach().item())

    # 4) Global 448D e_part geometric & resampling-invariance supervision (for E_vocab retrieval)
    if e_part_geo_pred is not None and target_e_part_geo is not None and e_part_geo_weight > 0.0:
        loss_eg = F.smooth_l1_loss(e_part_geo_pred, target_e_part_geo.float(), beta=0.05)
        total = total + float(e_part_geo_weight) * loss_eg
        terms["e_part_geo"] = float(loss_eg.detach().item())

    if e_part_view2 is not None and e_part_inv_weight > 0.0:
        z1 = F.normalize(out_a.e_part, p=2, dim=-1)
        z2 = F.normalize(e_part_view2, p=2, dim=-1)
        if z1.shape[0] >= 2:
            # Symmetric InfoNCE across batch encourages part discrimination + sampling invariance
            logits_12 = torch.matmul(z1, z2.transpose(0, 1)) / 0.1
            labels = torch.arange(z1.shape[0], device=z1.device)
            loss_inv = 0.5 * (
                F.cross_entropy(logits_12, labels) + F.cross_entropy(logits_12.transpose(0, 1), labels)
            )
        else:
            loss_inv = (1.0 - (z1 * z2).sum(dim=-1)).mean()
        total = total + float(e_part_inv_weight) * loss_inv
        terms["e_part_inv"] = float(loss_inv.detach().item())

    terms["total"] = float(total.detach().item())
    return LossBreakdown(total=total, terms=terms)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(dtype=values.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (values * mask_f).sum() / denom


def _cross_entropy_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample cross-entropy with optional padding-aware label smoothing.

    When `valid_mask` is supplied (e.g. padded focus slots or anchor pairs masked to -1e4),
    smoothing probability mass is distributed strictly across valid unmasked entries so masked
    padding slots never receive smoothing weight or inflate CE.
    """
    eps = float(label_smoothing)
    if eps <= 0.0:
        return F.cross_entropy(logits, target, reduction="none")
    if valid_mask is None:
        return F.cross_entropy(logits, target, reduction="none", label_smoothing=eps)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    nll = -log_probs.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)
    vm = valid_mask.to(dtype=torch.bool)
    safe_lp = torch.where(vm, log_probs, torch.zeros_like(log_probs))
    denom = vm.to(dtype=log_probs.dtype).sum(dim=-1).clamp_min(1.0)
    smooth = -safe_lp.sum(dim=-1) / denom
    return ((1.0 - eps) * nll + eps * smooth).to(dtype=logits.dtype)


def assembly_decision_loss(
    actions: ActionHeadsOutput,
    target_focus_idx: torch.Tensor,
    target_op: torch.Tensor,
    target_vocab_idx: torch.Tensor | None = None,
    target_color_role: torch.Tensor | None = None,
    target_pair_flat_idx: torch.Tensor | None = None,
    target_cos_sin: torch.Tensor | None = None,
    target_angle_mode: torch.Tensor | None = None,
    target_delta_mm: torch.Tensor | None = None,
    target_zero_delta: torch.Tensor | None = None,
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
    parent_anchor_mask: torch.Tensor | None = None,
    child_anchor_mask: torch.Tensor | None = None,
    mtp_weight: float = 0.2,
    proj_weight: float = 0.3,
    label_smoothing: float = 0.0,
    vision_aux: PureVisionAuxOutput | None = None,
    target_vis_bow: torch.Tensor | None = None,
    target_vis_color_hist: torch.Tensor | None = None,
    target_vis_bbox_mm: torch.Tensor | None = None,
    vis_aux_valid_mask: torch.Tensor | None = None,
    vis_aux_label_valid_mask: torch.Tensor | None = None,
    vis_aux_weight: float = 0.5,
) -> LossBreakdown:
    """Unified Stage 1 & Stage 2 supervised loss across Focus, Op, Open Vocab, Contact, MTP, Critic.

    Applies op-conditional masking (DELETE/FOLD skip part-selection & contact losses),
    hard-negative validity masking (invalid negative contact samples supervise ONLY p_valid_bce,
    never pulling focus/op/vocab/pair/angle/delta toward invalid poses), variable-length
    parent/child port pair masking for padded real-port batches, and exact valid/visible
    token masking for 2D-3D projection alignment.
    """
    terms: dict[str, float] = {}
    total = actions.op_logits.new_tensor(0.0)
    ls = float(label_smoothing)

    # Hard-negative samples (target_valid == 0) only train p_valid_bce so invalid actions
    # never corrupt positive imitation targets.
    is_pos_sample = (
        (target_valid > 0.5)
        if target_valid is not None
        else torch.ones_like(target_op, dtype=torch.bool)
    )

    if is_pos_sample.any():
        focus_valid = actions.focus_logits.detach() > -1e3 if ls > 0.0 else None
        loss_focus = _masked_mean(
            _cross_entropy_loss(
                actions.focus_logits,
                target_focus_idx,
                label_smoothing=ls,
                valid_mask=focus_valid,
            ),
            is_pos_sample,
        )
        loss_op = _masked_mean(
            _cross_entropy_loss(actions.op_logits, target_op, label_smoothing=ls),
            is_pos_sample,
        )
        total = total + loss_focus + loss_op
        terms["focus_ce"] = float(loss_focus.detach().item())
        terms["op_ce"] = float(loss_op.detach().item())

    # Ops: 0=ADD, 1=MERGE, 2=REPLACE, 3=DELETE, 4=FOLD
    needs_part_mask = (target_op <= 2) & is_pos_sample  # positive ADD / MERGE / REPLACE
    needs_contact_mask = (target_op == 0)                # all ADD samples (positive + hard negative)
    pos_contact_mask = needs_contact_mask & is_pos_sample

    if actions.vocab_logits is not None and target_vocab_idx is not None and needs_part_mask.any():
        per_vocab = _cross_entropy_loss(actions.vocab_logits, target_vocab_idx, label_smoothing=ls)
        loss_vocab = _masked_mean(per_vocab, needs_part_mask)
        total = total + loss_vocab
        terms["vocab_ce"] = float(loss_vocab.detach().item())

    if target_color_role is not None and needs_part_mask.any():
        per_color = _cross_entropy_loss(actions.color_logits, target_color_role, label_smoothing=ls)
        loss_color = _masked_mean(per_color, needs_part_mask)
        total = total + 0.5 * loss_color
        terms["color_ce"] = float(loss_color.detach().item())

    if actions.contact is not None and needs_contact_mask.any():
        c = actions.contact
        if pos_contact_mask.any():
            if target_pair_flat_idx is not None:
                pair_logits = c.pair_logits
                pair_valid: torch.Tensor | None = None
                if parent_anchor_mask is not None or child_anchor_mask is not None:
                    pa_m = (
                        parent_anchor_mask.to(dtype=torch.bool)
                        if parent_anchor_mask is not None
                        else torch.ones(
                            pair_logits.shape[:2], dtype=torch.bool, device=pair_logits.device
                        )
                    )
                    ca_m = (
                        child_anchor_mask.to(dtype=torch.bool)
                        if child_anchor_mask is not None
                        else torch.ones(
                            (pair_logits.shape[0], pair_logits.shape[2]),
                            dtype=torch.bool,
                            device=pair_logits.device,
                        )
                    )
                    valid_2d = pa_m.unsqueeze(2) & ca_m.unsqueeze(1)
                    pair_logits = pair_logits.masked_fill(~valid_2d, -1e4)
                    pair_valid = valid_2d.flatten(1)
                per_pair = _cross_entropy_loss(
                    pair_logits.flatten(1),
                    target_pair_flat_idx,
                    label_smoothing=ls,
                    valid_mask=pair_valid,
                )
                loss_pair = _masked_mean(per_pair, pos_contact_mask)
                total = total + loss_pair
                terms["contact_pair_ce"] = float(loss_pair.detach().item())
            if target_cos_sin is not None:
                t_cs = F.normalize(target_cos_sin, p=2, dim=-1, eps=1e-6)
                pred_cs_cont = c.raw_cos_sin if c.raw_cos_sin is not None else c.cos_sin
                per_ang = 1.0 - (pred_cs_cont * t_cs).sum(dim=-1)
                loss_ang = _masked_mean(per_ang, pos_contact_mask)
                total = total + loss_ang
                terms["angle_cos"] = float(loss_ang.detach().item())
                if c.angle_mode_logits is not None:
                    if target_angle_mode is not None:
                        t_mode = target_angle_mode.long()
                    else:
                        card_cs = t_cs.new_tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
                        dots = torch.matmul(t_cs, card_cs.transpose(0, 1))  # [B, 4]
                        best_dot, best_card = dots.max(dim=-1)
                        # Within 2.0 deg of a 90-deg cardinal (cos(2 deg) = 0.99939) -> cardinal class 0..3; else 4=free
                        t_mode = torch.where(best_dot >= 0.99939, best_card, torch.full_like(best_card, 4))
                    per_mode = _cross_entropy_loss(c.angle_mode_logits, t_mode, label_smoothing=ls)
                    loss_mode = _masked_mean(per_mode, pos_contact_mask)
                    total = total + 0.5 * loss_mode
                    terms["angle_mode_ce"] = float(loss_mode.detach().item())
            if target_delta_mm is not None:
                pred_delta_cont = c.raw_delta_mm if c.raw_delta_mm is not None else c.delta_mm
                if target_zero_delta is not None:
                    z_known = target_zero_delta >= -0.5
                    t_zero = torch.where(
                        z_known,
                        target_zero_delta.to(dtype=pred_delta_cont.dtype).clamp(0.0, 1.0),
                        (torch.norm(target_delta_mm.float(), dim=-1) <= 0.005).to(
                            dtype=pred_delta_cont.dtype
                        ),
                    )
                    z_sup_mask = pos_contact_mask & z_known
                else:
                    t_zero = (torch.norm(target_delta_mm.float(), dim=-1) <= 0.005).to(
                        dtype=pred_delta_cont.dtype
                    )
                    z_sup_mask = pos_contact_mask
                # beta=0.05 prevents 20x quadratic gradient attenuation inside the sub-0.1 mm contact zone;
                # emphasize samples where zero-delta fails physics (t_zero < 0.5).
                per_delta = F.smooth_l1_loss(
                    pred_delta_cont, target_delta_mm, beta=0.05, reduction="none"
                ).mean(dim=-1)
                delta_w = torch.where(t_zero < 0.5, 2.0, 1.0)
                loss_delta = _masked_mean(per_delta * delta_w, pos_contact_mask)
                total = total + 2.0 * loss_delta
                terms["delta_l1"] = float(loss_delta.detach().item())
                if c.zero_delta_logit is not None and z_sup_mask.any():
                    per_z = F.binary_cross_entropy_with_logits(
                        c.zero_delta_logit, t_zero.to(dtype=c.zero_delta_logit.dtype), reduction="none"
                    )
                    loss_z = _masked_mean(per_z, z_sup_mask)
                    total = total + 0.5 * loss_z
                    terms["zero_delta_bce"] = float(loss_z.detach().item())
        if target_valid is not None:
            valid_sup_mask = needs_contact_mask & (target_valid >= -0.5)
            if valid_sup_mask.any():
                per_val = F.binary_cross_entropy_with_logits(
                    c.p_valid_logit,
                    target_valid.float().clamp(0.0, 1.0),
                    reduction="none",
                )
                loss_val = _masked_mean(per_val, valid_sup_mask)
                total = total + 0.5 * loss_val
                terms["p_valid_bce"] = float(loss_val.detach().item())

    if target_critic is not None:
        loss_critic = F.mse_loss(actions.critic_scores, target_critic.float())
        total = total + 0.5 * loss_critic
        terms["critic_mse"] = float(loss_critic.detach().item())

    # Lightweight MTP k=2 lookahead loss (low weight = 0.2 per spec)
    mtp_loss = actions.op_logits.new_tensor(0.0)
    has_mtp = False
    if actions.mtp is not None:
        if target_mtp_ops is not None:
            mtp_loss = mtp_loss + F.cross_entropy(
                actions.mtp.op_logits.reshape(-1, actions.mtp.op_logits.shape[-1]),
                target_mtp_ops.reshape(-1),
                label_smoothing=ls,
            )
            has_mtp = True
        if target_mtp_colors is not None:
            mtp_loss = mtp_loss + 0.5 * F.cross_entropy(
                actions.mtp.color_logits.reshape(-1, actions.mtp.color_logits.shape[-1]),
                target_mtp_colors.reshape(-1),
                label_smoothing=ls,
            )
            has_mtp = True
        if actions.mtp.vocab_logits is not None and target_mtp_vocab is not None:
            mtp_loss = mtp_loss + F.cross_entropy(
                actions.mtp.vocab_logits.reshape(-1, actions.mtp.vocab_logits.shape[-1]),
                target_mtp_vocab.reshape(-1),
                label_smoothing=ls,
            )
            has_mtp = True
    if has_mtp:
        total = total + mtp_weight * mtp_loss
        terms["mtp"] = float(mtp_loss.detach().item())

    # Stage 2 training-only 2D-3D projection alignment auxiliary loss (strictly masked to valid/visible parts)
    # Supports both single-view [B, L, 2] and multi-view [B, V, L, 2] projections.
    if (
        proj_uv is not None
        and proj_vis_logit is not None
        and target_proj_uv is not None
        and target_proj_vis is not None
    ):
        p_uv = proj_uv
        p_vis = proj_vis_logit
        t_uv = target_proj_uv.to(dtype=p_uv.dtype)
        t_vis = target_proj_vis.to(dtype=p_uv.dtype)
        # Align single-view [B, L, 2] vs [B, 1, L, 2] cleanly
        if p_uv.ndim == 3 and t_uv.ndim == 4 and t_uv.shape[1] == 1:
            t_uv = t_uv[:, 0]
            t_vis = t_vis[:, 0]
        elif p_uv.ndim == 4 and t_uv.ndim == 3:
            t_uv = t_uv.unsqueeze(1).expand(-1, p_uv.shape[1], -1, -1)
            t_vis = t_vis.unsqueeze(1).expand(-1, p_vis.shape[1], -1)

        if local_mask is not None:
            lm = local_mask.to(dtype=p_uv.dtype)
            valid_tok = lm.unsqueeze(1).expand_as(t_vis) if t_vis.ndim == 3 else lm
        else:
            valid_tok = torch.ones_like(t_vis, dtype=p_uv.dtype)

        # Allow per-sample/per-view masking via negative target_proj_vis (< -0.5, e.g. dropped images)
        known_vis = (t_vis >= -0.5).to(dtype=p_uv.dtype)
        valid_tok = valid_tok * known_vis
        if bool((valid_tok > 0.5).any()):
            vis_tok = (t_vis > 0.5).to(dtype=p_uv.dtype) * valid_tok

            raw_uv = F.smooth_l1_loss(p_uv, t_uv, reduction="none").mean(dim=-1)
            if bool((vis_tok > 0.5).any()):
                uv_err = (raw_uv * vis_tok).sum() / vis_tok.sum().clamp_min(1.0)
            else:
                uv_err = p_uv.new_tensor(0.0)

            raw_vis = F.binary_cross_entropy_with_logits(
                p_vis, t_vis.clamp(0.0, 1.0).float(), reduction="none"
            )
            vis_err = (raw_vis * valid_tok).sum() / valid_tok.sum().clamp_min(1.0)

            loss_proj = uv_err + 0.5 * vis_err
            total = total + proj_weight * loss_proj
            terms["proj_2d3d"] = float(loss_proj.detach().item())

    # Stage 2 training-only non-cheatable pure-vision auxiliary losses (conditioned strictly on vision_tokens)
    if vision_aux is not None and float(vis_aux_weight) > 0.0:
        B_vis = int(vision_aux.color_hist_logits.shape[0])
        v_mask = (
            vis_aux_valid_mask.to(device=vision_aux.color_hist_logits.device, dtype=torch.bool)
            if vis_aux_valid_mask is not None
            else torch.ones(B_vis, dtype=torch.bool, device=vision_aux.color_hist_logits.device)
        )
        v_label_mask = (
            v_mask & vis_aux_label_valid_mask.to(device=v_mask.device, dtype=torch.bool)
            if vis_aux_label_valid_mask is not None
            else v_mask
        )
        if bool(v_mask.any()):
            vis_aux_total = vision_aux.color_hist_logits.new_tensor(0.0)
            has_vis_aux = False
            if vision_aux.bow_logits is not None and target_vis_bow is not None and bool(v_label_mask.any()):
                t_bow = target_vis_bow.to(
                    device=vision_aux.bow_logits.device, dtype=torch.float32
                ).clamp(0.0, 1.0)
                # Class-imbalance pos_weight (typical set uses ~5-15% of 512 vocab parts)
                pos_w = vision_aux.bow_logits.new_tensor(8.0, dtype=torch.float32)
                per_bow = F.binary_cross_entropy_with_logits(
                    vision_aux.bow_logits.float(), t_bow, pos_weight=pos_w, reduction="none"
                ).mean(dim=-1)
                loss_bow = _masked_mean(per_bow, v_label_mask)
                vis_aux_total = vis_aux_total + loss_bow
                terms["vis_bow_bce"] = float(loss_bow.detach().item())
                has_vis_aux = True

            if target_vis_color_hist is not None and bool(v_label_mask.any()):
                t_ch = target_vis_color_hist.to(
                    device=vision_aux.color_hist_logits.device, dtype=torch.float32
                ).clamp_min(0.0)
                t_ch = t_ch / t_ch.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                log_p = F.log_softmax(vision_aux.color_hist_logits.float(), dim=-1)
                per_col = -(t_ch * log_p).sum(dim=-1)
                loss_col = _masked_mean(per_col, v_label_mask)
                vis_aux_total = vis_aux_total + loss_col
                terms["vis_color_kl"] = float(loss_col.detach().item())
                has_vis_aux = True

            if target_vis_bbox_mm is not None:
                t_bb = (
                    target_vis_bbox_mm.to(
                        device=vision_aux.bbox_extents_scaled.device, dtype=torch.float32
                    )
                    / float(PHYSICAL_SCALE_MM)
                )
                per_bb = F.smooth_l1_loss(
                    vision_aux.bbox_extents_scaled.float(), t_bb, beta=0.2, reduction="none"
                ).mean(dim=-1)
                loss_bb = _masked_mean(per_bb, v_mask)
                vis_aux_total = vis_aux_total + loss_bb
                terms["vis_bbox_l1"] = float(loss_bb.detach().item())
                has_vis_aux = True

            if has_vis_aux:
                total = total + float(vis_aux_weight) * vis_aux_total.to(dtype=total.dtype)
                terms["vis_aux"] = float(vis_aux_total.detach().item())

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
    precomputed_advantages: torch.Tensor | None = None,
    critic_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
) -> LossBreakdown:
    """Stage 3 RLVR Group Relative Policy Optimization (GRPO) loss on deterministic Verifier rewards.

    Args:
        log_probs:              [G] current policy log-prob per rollout transition
        old_log_probs:          [G] rollout behavior policy log-prob (detached)
        ref_log_probs:          [G] frozen SFT reference policy log-prob (detached)
        rewards:                [G] deterministic PhysicsVerifier RLVR scalar rewards
        precomputed_advantages: Optional [G] episode-level normalized advantages (avoids length bias)
        critic_mask:            Optional [..., 3] mask (e.g. [1, 1, 0] to protect Stage 2 visual dim)
        sample_weights:         Optional [G] non-negative per-transition weights (e.g. 1 / (M * T_m))
                                so each active episode contributes equal total weight regardless of length
    """
    sw: torch.Tensor | None = None
    if sample_weights is not None:
        sw = sample_weights.to(device=log_probs.device, dtype=log_probs.dtype).clamp_min(0.0).detach()
        sw = sw / sw.sum().clamp_min(1e-8)

    mean_r = (rewards * sw).sum() if sw is not None else rewards.mean()
    if precomputed_advantages is not None:
        advantages = precomputed_advantages.to(device=log_probs.device, dtype=log_probs.dtype).detach()
    else:
        std_r = rewards.std().clamp_min(1e-5)
        advantages = ((rewards - mean_r) / std_r).detach()

    ratio = torch.exp((log_probs - old_log_probs.detach()).clamp(-20.0, 20.0))
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    per_policy = -torch.min(surr1, surr2)

    # Exact low-variance Schulman KL approximation (clamped against exp overflow)
    log_ratio_ref = (ref_log_probs.detach() - log_probs).clamp(-20.0, 20.0)
    per_kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

    if sw is not None:
        policy_loss = (per_policy * sw).sum()
        kl = (per_kl * sw).sum()
    else:
        policy_loss = per_policy.mean()
        kl = per_kl.mean()

    total = policy_loss + kl_beta * kl
    terms = {
        "grpo_policy": float(policy_loss.detach().item()),
        "grpo_kl": float(kl.detach().item()),
        "mean_reward": float(mean_r.detach().item()),
    }

    if critic_pred is not None and critic_target is not None:
        sq_err = (critic_pred.float() - critic_target.float()).pow(2)
        if critic_mask is not None:
            cm = critic_mask.to(device=sq_err.device, dtype=sq_err.dtype)
        else:
            cm = torch.ones_like(sq_err)
        if sw is not None:
            cw = cm * sw.float().unsqueeze(-1)
            c_loss = (sq_err * cw).sum() / cw.sum().clamp_min(1e-8)
        else:
            c_loss = (sq_err * cm).sum() / cm.sum().clamp_min(1.0)
        total = total + 0.5 * c_loss.to(dtype=total.dtype)
        terms["critic_mse"] = float(c_loss.detach().item())

    terms["total"] = float(total.detach().item())
    return LossBreakdown(total=total, terms=terms)
