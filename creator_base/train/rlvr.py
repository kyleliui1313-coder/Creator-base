"""Verified GRPO over sampled part rankings. Physical search is deterministic
given the ranking. No synthetic action probabilities for deterministic heads.
Legacy joint-action collation is retained for explicitly sampled action batches.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.train.stages import ranked_proposal_logp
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


@dataclass
class VisualGoal:
    """Aligned uint8 RGB views and CameraViews, in the seed part's coordinate frame."""
    rgbs: Sequence[np.ndarray]
    cameras: Sequence[Any]

    def inputs(self):
        from creator_base.vision.renderer import normalize_rgb_tensor
        if not self.cameras or len(self.cameras) != len(self.rgbs):
            raise ValueError("Need one aligned camera per RGB view")
        for im, c in zip(self.rgbs, self.cameras):
            if im.dtype != np.uint8 or im.shape != (c.height, c.width, 3):
                raise ValueError("Expected uint8 RGB matching the camera resolution")
        images = torch.from_numpy(np.stack(self.rgbs)).permute(0, 3, 1, 2).contiguous()
        params = torch.from_numpy(np.stack([c.params_16d() for c in self.cameras])).float()
        return normalize_rgb_tensor(images)[None], params[None]

    def score(self, parts, vocab):
        from creator_base.vision.metrics import render_assembly_states, compare_multiview_renders
        renders = render_assembly_states(parts, vocab, self.cameras)
        return float(compare_multiview_renders(renders, self.rgbs).silhouette_iou)


def _visual_bonus(goal, parts, vocab, metrics, initial, weight):
    if goal is None or not (metrics.zero_penetration and metrics.single_connected):
        return 0.0
    return weight * (goal.score(parts, vocab) - initial)


def _draw_order(logits, k, rng):
    # Sequential categorical draws avoid quantized ties and re-normalize after each removal.
    result = []
    for _ in range(k):
        index = torch.multinomial(logits.softmax(-1), 1, generator=rng)
        result.append(index)
        logits = logits.scatter(1, index, float("-inf"))
    return torch.cat(result, dim=1)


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
    visual_goal: VisualGoal | None = None,
    visual_weight: float = 2.0,
) -> RLVRGroupBatch | None:
    """The policy action is an ordered shortlist, not the post-verifier winner.

    A stalled search is also a policy outcome. Keep its proposal in the update.
    With a goal, reward improvement in aligned silhouette IoU only on legal assemblies.
    """
    if not np.isfinite(vocab_temperature) or vocab_temperature <= 0:
        raise ValueError("GRPO requires positive sampling temperature")
    if not np.isfinite(visual_weight) or visual_weight < 0:
        raise ValueError("Invalid visual reward weight")
    was_training = engine.model.training
    dev = engine.device
    e_vocab = engine.vocab.e_vocab.to(dev)
    k = min(8, e_vocab.shape[0])
    if k == 0:
        raise ValueError("Empty proposal vocabulary")
    vision = {}
    initial = 0.0
    if visual_goal is not None:
        images, cams = visual_goal.inputs()
        vision = dict(images=images.to(dev), camera_params=cams.to(dev),
                      mode_id=torch.tensor([2 if images.size(1) > 1 else 1], device=dev))
        initial = visual_goal.score([seed_part], engine.vocab)
    episodes, scores, lengths, targets = [], [], [], []
    orig_queue = getattr(engine, "action_queue", None)
    try:
        engine.model.eval()
        pyramid = engine.model.vision_stem.encode_pyramid(vision["images"]) if vision else None
        for g in range(max(2, int(group_size))):
            if orig_queue is not None:
                from creator_base.ir.action_ir import AsyncAssemblyQueue
                engine.action_queue = AsyncAssemblyQueue()
            parts = [copy.deepcopy(seed_part)]
            # step_build assigns instance IDs starting at one.
            parts[0].instance_id = 0
            engine.verifier._cg_adj = engine.verifier._cg_sigs = None
            occupied, failed = set(), set()
            rng = torch.Generator(device=dev).manual_seed(int(base_seed) + g * 997)
            records, supports = [], []
            for step in range(1, num_steps + 1):
                ctx = build_multiscale_context(
                    parts=parts, e_vocab=e_vocab, adjacency=engine.verifier.sync_contact_graph(parts),
                    focus_idx=len(parts) - 1,
                    max_local_parts=min(len(parts), engine.model.cfg.backbone.max_local_parts),
                    num_global_blocks=engine.model.cfg.backbone.num_global_blocks,
                    current_step=step, device=dev,
                )
                state = {key: getattr(ctx, key) for key in (
                    "macro_e_part", "macro_meta", "macro_mask", "local_e_part", "local_meta",
                    "local_pos_mm", "local_quat_xyzw", "local_mask", "local_contact_types",
                )}
                actions = engine.model.forward_step(**state, e_vocab=e_vocab, num_loops=num_loops, **vision).actions
                raw = actions.vocab_logits.float()
                bias = torch.zeros_like(raw)
                if vocab_repeat_window > 0 and vocab_repeat_penalty > 0:
                    for part in parts[-vocab_repeat_window:]:
                        if 0 <= part.vocab_index < bias.size(1):
                            bias[0, part.vocab_index] -= vocab_repeat_penalty
                logits = (raw + bias) / vocab_temperature
                order = _draw_order(logits, k, rng)
                old = ranked_proposal_logp(logits, order)
                unscaled = ranked_proposal_logp(raw, order)
                ir, _ = engine.step_build(
                    parts=parts, step_id=step, num_loops=num_loops, top_f_focus=top_f_focus,
                    allow_fallback=False, prefer_model_pose=True, force_op="ADD",
                    occupied_ports=occupied, failed_actions=failed, adaptive_search=True,
                    require_compatible_contact=True, enable_compliance_settling=False,
                    top_a_angles=1, adaptive_max_angles=4, max_model_candidates=max_model_candidates,
                    proposal_order=tuple(order[0].tolist()), adaptive_max_vocab=k,
                    cached_pyramid=pyramid, camera_params=vision.get("camera_params"),
                )
                tries = engine.last_step_diagnostics.get("model_candidates_tried", 0)
                records.append((state, order, bias, old, unscaled, max(0, int(tries) - int(ir is not None))))
                if ir is None:
                    break
                supports.append(int(ir.n_support))
            metrics = engine.verifier.evaluate_assembly(parts)
            score = _score_rlvr_trajectory(parts, len(supports), num_steps, metrics,
                                           float(np.mean(supports)) if supports else 0.0)
            score += _visual_bonus(visual_goal, parts, engine.vocab, metrics, initial, visual_weight)
            scores.append(score)
            lengths.append(len(supports))
            targets.append([float(metrics.stability_score), float(metrics.parsimony_score), 0.0])
            episodes.append(records[-max(1, max_transitions_per_episode):])
    finally:
        engine.model.train(was_training)
        if orig_queue is not None:
            engine.action_queue = orig_queue

    if sum(n > 0 for n in lengths) < 2:
        return None
    rows = [(i, r) for i, episode in enumerate(episodes) for r in episode]
    ids = [i for i, _ in rows]
    states, orders, biases, old, raw, rejects = zip(*(r for _, r in rows))
    n = len(rows)
    weights = torch.tensor([1.0 / (len(episodes) * len(episodes[i])) for i in ids])
    batch = {}
    for key in states[0]:
        tensors = [state[key][0] for state in states]
        if key == "local_contact_types":
            width = max(t.size(0) for t in tensors)
            tensors = [torch.nn.functional.pad(t, (0, width-t.size(1), 0, width-t.size(0))) for t in tensors]
        batch[key] = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True).cpu()
    batch.update({key: val.cpu().expand(n, *val.shape[1:]) for key, val in vision.items()})
    batch.update(
        e_vocab=e_vocab.cpu(), proposal_order=torch.cat(orders).cpu(),
        vocab_logit_bias=torch.cat(biases).cpu(), vocab_temperature=vocab_temperature,
        num_loops=num_loops, color_deterministic=True, op_forced=True,
        critic_mask=torch.tensor([[1., 1., 0.]]).expand(n, 3),
        critic_target=torch.tensor(targets)[ids], sample_weights=weights,
    )
    rewards = torch.tensor(scores, dtype=torch.float32)
    std = rewards.std(unbiased=False)
    adv = (rewards - rewards.mean()) / std if std >= 1e-6 else torch.zeros_like(rewards)
    return RLVRGroupBatch(
        batch=batch, rewards=rewards[ids], advantages=adv[ids],
        old_log_probs=torch.cat(old).cpu(), raw_policy_log_probs=torch.cat(raw).cpu(),
        rejection_counts=list(rejects), episode_scores=scores, episode_steps=lengths,
        num_transitions=n, sample_weights=weights,
    )
