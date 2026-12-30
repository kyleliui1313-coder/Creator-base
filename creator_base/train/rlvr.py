"""Stage 3 RLVR / GRPO Verified Rollout Collector & Critic Value Trainer.

Connects `Creator2AssemblyEngine` + deterministic 0.05 mm `PhysicsVerifier` directly into
`Stage3RLVRGRPOTrainer.grpo_update_step`, recording:
  - Exact step-level action tuples `(focus, op, vocab, color, pair, angle_mode)`
  - Exact pre-rejection behavior proposal `old_log_prob` aligned with `force_op`, `top_f_focus`,
    `vocab_temperature`, and `vocab_repeat_penalty` (plus raw policy log-prob & rejection counts)
  - Unbiased episode-level group advantages (preventing long trajectories from dominating)
  - Masked 3D `critic_target` with `critic_mask = [1, 1, 0]` for blind-box rollouts so Stage 2's
    `visual_aesthetics` critic dimension is never overwritten.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.train.stages import Stage3RLVRGRPOTrainer
from creator_base.verifier.physics_verifier import AssemblyMetrics


def _score_rlvr_trajectory(
    parts: Sequence[AssemblyPartState],
    steps_succeeded: int,
    steps_requested: int,
    metrics: AssemblyMetrics,
    mean_n_support: float = 1.0,
) -> float:
    """Deterministic PhysicsVerifier RLVR reward with hard physical validity penalty."""
    if not (metrics.zero_penetration and metrics.single_connected):
        pen = -100.0 if not metrics.zero_penetration else 0.0
        disc = -50.0 if not metrics.single_connected else 0.0
        return float(pen + disc)
    completion = float(steps_succeeded) / float(max(steps_requested, 1))
    placed = parts[1:] if len(parts) > 1 else parts
    unique_placed = len({p.part_id for p in placed}) if placed else 0
    if len(parts) >= 2:
        pts = np.stack([p.pos_mm for p in parts], axis=0)
        bbox_span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    else:
        bbox_span = 0.0
    diversity_term = min(float(unique_placed) / max(min(float(steps_requested) * 0.5, 12.0), 1.0), 1.0)
    span_term = min(bbox_span / 160.0, 1.0)
    support_term = min(max(float(mean_n_support) - 1.0, 0.0) / 1.5, 1.0)
    return float(
        2.5 * completion
        + 1.0
        + 0.6 * float(metrics.stability_score)
        + 0.3 * float(metrics.parsimony_score)
        + 0.5 * diversity_term
        + 0.25 * span_term
        + 0.25 * support_term
    )


@dataclass
class RLVRStepRecord:
    """Single verified decision transition sampled during an RLVR rollout."""

    macro_e_part: torch.Tensor
    macro_meta: torch.Tensor
    macro_mask: torch.Tensor
    local_e_part: torch.Tensor
    local_meta: torch.Tensor
    local_pos_mm: torch.Tensor
    local_quat_xyzw: torch.Tensor
    local_mask: torch.Tensor
    local_contact_types: torch.Tensor
    parent_anchors: dict[str, torch.Tensor]
    child_anchors: dict[str, torch.Tensor]
    chosen_focus: int
    chosen_op: int
    chosen_vocab: int
    chosen_color: int
    chosen_pair: int
    chosen_angle_mode: int
    parent_anchor_idx: int
    child_anchor_idx: int
    old_log_prob: float
    raw_policy_log_prob: float = 0.0
    focus_allowed_mask: torch.Tensor | None = None
    vocab_logit_bias: torch.Tensor | None = None
    rejection_count: int = 0
    used_num_loops: int = 2


@dataclass
class RLVRGroupBatch:
    """Group of G verified rollout transitions ready for `Stage3RLVRGRPOTrainer.grpo_update_step`."""

    batch: dict[str, Any]
    rewards: torch.Tensor
    advantages: torch.Tensor
    old_log_probs: torch.Tensor
    raw_policy_log_probs: torch.Tensor
    rejection_counts: list[int]
    episode_scores: list[float]
    episode_steps: list[int]
    num_transitions: int
    sample_weights: torch.Tensor | None = None


def _collate_rlvr_records(
    records: list[RLVRStepRecord],
    rewards_per_record: list[float],
    advantages_per_record: list[float],
    critic_targets: list[list[float]],
    e_vocab: torch.Tensor,
    max_local_parts: int,
    *,
    op_forced: bool = True,
    color_deterministic: bool = False,
    vocab_temperature: float = 1.0,
    blind_box_critic_mask: bool = True,
    sample_weights_per_record: list[float] | None = None,
) -> RLVRGroupBatch:
    """Pad variable-length local windows & port tables into one aligned GRPO batch."""
    G = len(records)
    d = int(e_vocab.shape[-1])
    V = int(e_vocab.shape[0])
    n_macro = int(records[0].macro_e_part.shape[0])
    L = max(int(r.local_e_part.shape[0]) for r in records)
    max_p = max(int(r.parent_anchors["pos_mm"].shape[0]) for r in records)
    max_c = max(int(r.child_anchors["pos_mm"].shape[0]) for r in records)
    d_type = int(records[0].parent_anchors["type_logits"].shape[-1])
    d_feat = int(records[0].parent_anchors["feat"].shape[-1])

    loc_e = torch.zeros(G, L, d, dtype=torch.float32)
    loc_m = torch.zeros(G, L, records[0].local_meta.shape[-1], dtype=torch.float32)
    loc_p = torch.zeros(G, L, 3, dtype=torch.float32)
    loc_q = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).view(1, 1, 4).expand(G, L, 4).clone()
    loc_mask = torch.zeros(G, L, dtype=torch.bool)
    loc_ct = torch.zeros(G, L, L, dtype=torch.long)

    p_pos = torch.zeros(G, max_p, 3, dtype=torch.float32)
    p_nrm = torch.zeros(G, max_p, 3, dtype=torch.float32)
    p_typ = torch.zeros(G, max_p, d_type, dtype=torch.float32)
    p_fea = torch.zeros(G, max_p, d_feat, dtype=torch.float32)
    p_mask = torch.zeros(G, max_p, dtype=torch.bool)

    c_pos = torch.zeros(G, max_c, 3, dtype=torch.float32)
    c_nrm = torch.zeros(G, max_c, 3, dtype=torch.float32)
    c_typ = torch.zeros(G, max_c, d_type, dtype=torch.float32)
    c_fea = torch.zeros(G, max_c, d_feat, dtype=torch.float32)
    c_mask = torch.zeros(G, max_c, dtype=torch.bool)

    has_f_mask = any(r.focus_allowed_mask is not None for r in records)
    focus_allowed = torch.ones(G, n_macro + L, dtype=torch.bool) if has_f_mask else None
    has_v_bias = any(r.vocab_logit_bias is not None for r in records)
    vocab_bias = torch.zeros(G, V, dtype=torch.float32) if has_v_bias else None

    chosen_pair_padded: list[int] = []
    for i, r in enumerate(records):
        li = int(r.local_e_part.shape[0])
        loc_e[i, :li] = r.local_e_part
        loc_m[i, :li] = r.local_meta
        loc_p[i, :li] = r.local_pos_mm
        loc_q[i, :li] = r.local_quat_xyzw
        loc_mask[i, :li] = r.local_mask
        loc_ct[i, :li, :li] = r.local_contact_types

        np_i = int(r.parent_anchors["pos_mm"].shape[0])
        nc_i = int(r.child_anchors["pos_mm"].shape[0])
        p_pos[i, :np_i] = r.parent_anchors["pos_mm"]
        p_nrm[i, :np_i] = r.parent_anchors["normal"]
        p_typ[i, :np_i] = r.parent_anchors["type_logits"]
        p_fea[i, :np_i] = r.parent_anchors["feat"]
        p_mask[i, :np_i] = True
        c_pos[i, :nc_i] = r.child_anchors["pos_mm"]
        c_nrm[i, :nc_i] = r.child_anchors["normal"]
        c_typ[i, :nc_i] = r.child_anchors["type_logits"]
        c_fea[i, :nc_i] = r.child_anchors["feat"]
        c_mask[i, :nc_i] = True

        if focus_allowed is not None:
            focus_allowed[i] = False
            if r.focus_allowed_mask is not None:
                fm_len = min(int(r.focus_allowed_mask.shape[0]), n_macro + L)
                focus_allowed[i, :fm_len] = r.focus_allowed_mask[:fm_len]
            else:
                focus_allowed[i, n_macro : n_macro + li] = True
        if vocab_bias is not None and r.vocab_logit_bias is not None:
            vocab_bias[i] = r.vocab_logit_bias

        chosen_pair_padded.append(int(r.parent_anchor_idx) * max_c + int(r.child_anchor_idx))

    critic_mask = (
        torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32).view(1, 3).expand(G, 3).clone()
        if blind_box_critic_mask
        else torch.ones(G, 3, dtype=torch.float32)
    )
    sw_tensor = (
        torch.tensor(sample_weights_per_record, dtype=torch.float32)
        if sample_weights_per_record is not None
        else torch.full((G,), 1.0 / float(max(G, 1)), dtype=torch.float32)
    )

    batch: dict[str, Any] = {
        "macro_e_part": torch.stack([r.macro_e_part for r in records], dim=0),
        "macro_meta": torch.stack([r.macro_meta for r in records], dim=0),
        "macro_mask": torch.stack([r.macro_mask for r in records], dim=0),
        "local_e_part": loc_e,
        "local_meta": loc_m,
        "local_pos_mm": loc_p,
        "local_quat_xyzw": loc_q,
        "local_mask": loc_mask,
        "local_contact_types": loc_ct,
        "e_vocab": e_vocab.detach().cpu(),
        "parent_anchors": {"pos_mm": p_pos, "normal": p_nrm, "type_logits": p_typ, "feat": p_fea},
        "child_anchors": {"pos_mm": c_pos, "normal": c_nrm, "type_logits": c_typ, "feat": c_fea},
        "parent_anchor_mask": p_mask,
        "child_anchor_mask": c_mask,
        "parent_anchor_idx": torch.tensor([r.parent_anchor_idx for r in records], dtype=torch.long),
        "child_anchor_idx": torch.tensor([r.child_anchor_idx for r in records], dtype=torch.long),
        "chosen_focus": torch.tensor([r.chosen_focus for r in records], dtype=torch.long),
        "chosen_op": torch.tensor([r.chosen_op for r in records], dtype=torch.long),
        "chosen_vocab": torch.tensor([r.chosen_vocab for r in records], dtype=torch.long),
        "chosen_color": torch.tensor([r.chosen_color for r in records], dtype=torch.long),
        "chosen_pair": torch.tensor(chosen_pair_padded, dtype=torch.long),
        "chosen_angle_mode": torch.tensor([r.chosen_angle_mode for r in records], dtype=torch.long),
        "critic_target": torch.tensor(critic_targets, dtype=torch.float32),
        "critic_mask": critic_mask,
        "sample_weights": sw_tensor,
        "op_forced": bool(op_forced),
        "color_deterministic": bool(color_deterministic),
        "vocab_temperature": float(vocab_temperature),
        "num_loops": int(records[0].used_num_loops),
    }
    if focus_allowed is not None:
        batch["focus_allowed_mask"] = focus_allowed
    if vocab_bias is not None:
        batch["vocab_logit_bias"] = vocab_bias

    return RLVRGroupBatch(
        batch=batch,
        rewards=torch.tensor(rewards_per_record, dtype=torch.float32),
        advantages=torch.tensor(advantages_per_record, dtype=torch.float32),
        old_log_probs=torch.tensor([r.old_log_prob for r in records], dtype=torch.float32),
        raw_policy_log_probs=torch.tensor([r.raw_policy_log_prob for r in records], dtype=torch.float32),
        rejection_counts=[int(r.rejection_count) for r in records],
        episode_scores=[],
        episode_steps=[],
        num_transitions=G,
        sample_weights=sw_tensor,
    )


@torch.no_grad()
def collect_grpo_rollout_group(
    engine: Creator2AssemblyEngine,
    seed_part: AssemblyPartState,
    *,
    group_size: int = 4,
    num_steps: int = 8,
    num_loops: int = 2,
    top_f_focus: int = 3,
    vocab_temperature: float = 0.35,
    vocab_repeat_penalty: float = 0.5,
    vocab_repeat_window: int = 8,
    max_model_candidates: int = 48,
    max_transitions_per_episode: int = 4,
    base_seed: int = 42,
) -> RLVRGroupBatch | None:
    """Roll out G verified trajectories and pack behavior-aligned transitions for GRPO + Critic update."""
    engine.model.eval()
    e_vocab = engine.vocab.e_vocab.to(engine.device)
    V = int(e_vocab.shape[0])
    n_macro = int(engine.model.cfg.backbone.num_global_blocks)
    max_loc_cfg = int(engine.model.cfg.backbone.max_local_parts)
    eff_temp = float(vocab_temperature) if float(vocab_temperature) > 0.0 else 1.0

    ep_records_list: list[list[RLVRStepRecord]] = []
    ep_scores: list[float] = []
    ep_steps: list[int] = []
    ep_critic_targets: list[list[float]] = []

    orig_queue = getattr(engine, "action_queue", None)
    try:
        for g in range(max(2, int(group_size))):
            if orig_queue is not None:
                from creator_base.ir.action_ir import AsyncAssemblyQueue

                engine.action_queue = AsyncAssemblyQueue()
            parts: list[AssemblyPartState] = [copy.deepcopy(seed_part)]
            engine.verifier._cg_adj = None
            engine.verifier._cg_sigs = None
            occupied_ports: set[tuple[int, int]] = set()
            failed_actions: set[tuple] = set()
            rng = torch.Generator(device=engine.device).manual_seed(int(base_seed) + g * 997)

            ep_recs: list[RLVRStepRecord] = []
            n_supports: list[int] = []
            steps_ok = 0

            for step_id in range(1, int(num_steps) + 1):
                adj = engine.verifier.sync_contact_graph(parts)
                eff_loc = max(1, min(len(parts), max_loc_cfg))
                ctx = build_multiscale_context(
                    parts=parts,
                    e_vocab=e_vocab,
                    adjacency=adj,
                    focus_idx=len(parts) - 1,
                    max_local_parts=eff_loc,
                    num_global_blocks=n_macro,
                    current_step=step_id,
                    device=engine.device,
                )
                # Capture exact repeat-penalty logit bias BEFORE placement (matching engine._select_vocab_candidates)
                v_bias = torch.zeros(V, dtype=torch.float32)
                if float(vocab_repeat_penalty) > 0.0 and len(parts) > 0 and int(vocab_repeat_window) > 0:
                    recent = parts[-int(vocab_repeat_window) :]
                    for rp in recent:
                        if 0 <= int(rp.vocab_index) < V:
                            v_bias[int(rp.vocab_index)] -= float(vocab_repeat_penalty)

                ir, _ = engine.step_build(
                    parts=parts,
                    step_id=step_id,
                    num_loops=num_loops,
                    top_f_focus=top_f_focus,
                    allow_fallback=False,
                    prefer_model_pose=True,
                    force_op="ADD",
                    occupied_ports=occupied_ports,
                    failed_actions=failed_actions,
                    adaptive_search=True,
                    require_compatible_contact=True,
                    enable_compliance_settling=False,
                    top_a_angles=1,
                    adaptive_max_angles=4,
                    vocab_repeat_penalty=vocab_repeat_penalty,
                    vocab_repeat_window=vocab_repeat_window,
                    vocab_temperature=float(vocab_temperature),
                    rng=rng,
                    max_model_candidates=max_model_candidates,
                )
                if ir is None:
                    break
                steps_ok += 1
                n_supports.append(int(ir.n_support))
                diag = engine.last_step_diagnostics
                pa_i = diag.get("accepted_parent_port_idx")
                ca_i = diag.get("accepted_child_port_idx")
                if pa_i is None or ca_i is None:
                    continue

                placed_part = parts[-1]
                acc_parent_inst = diag.get("accepted_parent_instance_id")
                parent_local_slot: int | None = None
                if acc_parent_inst is not None:
                    for l_i, g_i in enumerate(ctx.local_indices):
                        if int(parts[int(g_i)].instance_id) == int(acc_parent_inst):
                            parent_local_slot = int(l_i)
                            break
                if parent_local_slot is None:
                    continue
                parent_scene_idx = int(ctx.local_indices[parent_local_slot])
                parent_vidx = int(parts[parent_scene_idx].vocab_index)
                child_vidx = int(placed_part.vocab_index)
                p_anc = engine._pack_anchors(parent_vidx)
                c_anc = engine._pack_anchors(child_vidx)
                if int(pa_i) >= int(p_anc["pos_mm"].shape[1]) or int(ca_i) >= int(c_anc["pos_mm"].shape[1]):
                    continue

                chosen_focus = n_macro + parent_local_slot
                chosen_color = int(placed_part.color_role) % 8
                n_c = int(c_anc["pos_mm"].shape[1])
                chosen_pair = int(pa_i) * n_c + int(ca_i)

                out_beh = engine.model.forward_step(
                    macro_e_part=ctx.macro_e_part,
                    macro_meta=ctx.macro_meta,
                    macro_mask=ctx.macro_mask,
                    local_e_part=ctx.local_e_part,
                    local_meta=ctx.local_meta,
                    local_pos_mm=ctx.local_pos_mm,
                    local_quat_xyzw=ctx.local_quat_xyzw,
                    local_mask=ctx.local_mask,
                    local_contact_types=ctx.local_contact_types,
                    e_vocab=e_vocab,
                    num_loops=num_loops,
                    focus_index=torch.tensor([chosen_focus], dtype=torch.long, device=engine.device),
                    parent_anchors=p_anc,
                    child_anchors=c_anc,
                    parent_anchor_idx=torch.tensor([int(pa_i)], dtype=torch.long, device=engine.device),
                    child_anchor_idx=torch.tensor([int(ca_i)], dtype=torch.long, device=engine.device),
                )

                # Build exact allowed focus mask (top_f_focus local slots, always including realized chosen_focus)
                n_loc_cur = int(ctx.local_e_part.shape[1])
                f_allowed = torch.zeros(n_macro + n_loc_cur, dtype=torch.bool)
                loc_scores = out_beh.actions.focus_logits[0, n_macro : n_macro + len(ctx.local_indices)].detach().cpu()
                k_f = min(max(1, int(top_f_focus)), len(ctx.local_indices))
                top_f_idx = torch.topk(loc_scores, k=k_f).indices.tolist()
                for sl in top_f_idx:
                    f_allowed[n_macro + int(sl)] = True
                f_allowed[chosen_focus] = True

                if out_beh.actions.contact is not None and out_beh.actions.contact.angle_mode_logits is not None:
                    a_rank = int(diag.get("accepted_angle_rank") or 0)
                    top_modes = out_beh.actions.contact.angle_mode_logits[0].topk(
                        min(5, out_beh.actions.contact.angle_mode_logits.shape[-1])
                    ).indices.tolist()
                    chosen_am = int(top_modes[min(a_rank, len(top_modes) - 1)])
                else:
                    chosen_am = 0

                common_act = dict(
                    chosen_focus=torch.tensor([chosen_focus], dtype=torch.long, device=engine.device),
                    chosen_op=torch.tensor([0], dtype=torch.long, device=engine.device),
                    chosen_vocab=torch.tensor([child_vidx], dtype=torch.long, device=engine.device),
                    chosen_color=torch.tensor([chosen_color], dtype=torch.long, device=engine.device),
                    chosen_pair=torch.tensor([chosen_pair], dtype=torch.long, device=engine.device),
                    chosen_angle_mode=torch.tensor([chosen_am], dtype=torch.long, device=engine.device),
                )
                # 1. Exact pre-rejection behavior proposal log-prob:
                #    matches force_op="ADD", deterministic argmax color (prob=1.0 -> logp=0.0),
                #    top_f focus mask, vocab_temperature, and repeat penalty.
                beh_lp = Stage3RLVRGRPOTrainer._compute_joint_action_logp(
                    out_beh.actions,
                    **common_act,
                    focus_allowed_mask=f_allowed.unsqueeze(0).to(engine.device),
                    op_forced=True,
                    color_deterministic=True,
                    vocab_temperature=eff_temp,
                    vocab_logit_bias=v_bias.unsqueeze(0).to(engine.device),
                )
                # 2. Raw unmasked/untempered policy log-prob (for diagnostics / off-policy ratio tracking)
                raw_lp = Stage3RLVRGRPOTrainer._compute_joint_action_logp(out_beh.actions, **common_act)
                rej_cnt = max(0, int(diag.get("model_candidates_tried", 1)) - 1)

                ep_recs.append(
                    RLVRStepRecord(
                        macro_e_part=ctx.macro_e_part[0].detach().cpu(),
                        macro_meta=ctx.macro_meta[0].detach().cpu(),
                        macro_mask=ctx.macro_mask[0].detach().cpu(),
                        local_e_part=ctx.local_e_part[0].detach().cpu(),
                        local_meta=ctx.local_meta[0].detach().cpu(),
                        local_pos_mm=ctx.local_pos_mm[0].detach().cpu(),
                        local_quat_xyzw=ctx.local_quat_xyzw[0].detach().cpu(),
                        local_mask=ctx.local_mask[0].detach().cpu(),
                        local_contact_types=ctx.local_contact_types[0].detach().cpu(),
                        parent_anchors={k: v[0].detach().cpu() for k, v in p_anc.items()},
                        child_anchors={k: v[0].detach().cpu() for k, v in c_anc.items()},
                        chosen_focus=chosen_focus,
                        chosen_op=0,
                        chosen_vocab=child_vidx,
                        chosen_color=chosen_color,
                        chosen_pair=chosen_pair,
                        chosen_angle_mode=chosen_am,
                        parent_anchor_idx=int(pa_i),
                        child_anchor_idx=int(ca_i),
                        old_log_prob=float(beh_lp[0].item()),
                        raw_policy_log_prob=float(raw_lp[0].item()),
                        focus_allowed_mask=f_allowed,
                        vocab_logit_bias=v_bias,
                        rejection_count=rej_cnt,
                        used_num_loops=int(num_loops),
                    )
                )

            metrics = engine.verifier.evaluate_assembly(parts)
            mean_sup = float(np.mean(n_supports)) if n_supports else 0.0
            ep_score = _score_rlvr_trajectory(parts, steps_ok, int(num_steps), metrics, mean_n_support=mean_sup)
            ep_scores.append(ep_score)
            ep_steps.append(steps_ok)
            ep_critic_targets.append([float(metrics.stability_score), float(metrics.parsimony_score), 0.0])

            if ep_recs:
                keep = ep_recs[-max(1, int(max_transitions_per_episode)) :]
                ep_records_list.append(keep)
            else:
                ep_records_list.append([])
    finally:
        if orig_queue is not None:
            engine.action_queue = orig_queue

    # Require at least 2 episodes with recorded transitions so a lone surviving episode cannot
    # produce an all-positive, contrast-free advantage batch when all other episodes fail at step 1.
    active_episodes = sum(1 for recs in ep_records_list if recs)
    if active_episodes < 2:
        return None

    # Compute UNBIASED episode-level group advantages across the G rollouts (not transition-count biased!)
    ep_arr = np.asarray(ep_scores, dtype=np.float64)
    raw_std = float(ep_arr.std())
    if raw_std < 1e-6:
        ep_advs = [0.0 for _ in ep_scores]
    else:
        ep_advs = ((ep_arr - float(ep_arr.mean())) / raw_std).tolist()

    # Equal total weight 1 / active_episodes per active trajectory regardless of step count.
    all_records: list[RLVRStepRecord] = []
    all_rewards: list[float] = []
    all_advs: list[float] = []
    all_critic_targets: list[list[float]] = []
    all_weights: list[float] = []
    for recs, sc, adv, ct in zip(ep_records_list, ep_scores, ep_advs, ep_critic_targets):
        if not recs:
            continue
        w_step = 1.0 / float(active_episodes * len(recs))
        for r in recs:
            all_records.append(r)
            all_rewards.append(float(sc))
            all_advs.append(float(adv))
            all_critic_targets.append(list(ct))
            all_weights.append(w_step)

    if len(all_records) < 2:
        return None
    grp = _collate_rlvr_records(
        all_records,
        all_rewards,
        all_advs,
        all_critic_targets,
        e_vocab=e_vocab,
        max_local_parts=max_loc_cfg,
        op_forced=True,
        color_deterministic=True,
        vocab_temperature=eff_temp,
        blind_box_critic_mask=True,
        sample_weights_per_record=all_weights,
    )
    grp.episode_scores = ep_scores
    grp.episode_steps = ep_steps
    return grp
