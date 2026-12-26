"""Online Stage 3 PLACE self-play with matched multi-view rewards and trajectory GRPO."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from creator_base.config import Creator2Config, SEMANTIC_COLOR_ROLES
from creator_base.context.multiscale_window import AssemblyPartState, MultiScaleContext, build_multiscale_context
from creator_base.geometry.kinematics import contact_manifold_to_world_pose, quat_to_rotmat_np
from creator_base.inference.engine import Creator2AssemblyEngine, SEMANTIC_ROLE_COLORS
from creator_base.models.creator2 import Creator2Model
from creator_base.verifier.physics_verifier import _part_world_aabb, part_to_obbs
from creator_base.vision.renderer import (
    CameraView, decode_camera_params_16d, load_rgb_image_tensor,
    rasterize_assembly_view, transform_camera_params_se3,
)
from .losses import grpo_loss_with_advantages
from .stage1 import Stage1PartBank
from .stages import Stage3RLVRGRPOTrainer, StageTrainConfig, _make_autocast


@dataclass
class Target:
    seed: AssemblyPartState
    images: torch.Tensor
    cameras: torch.Tensor
    role_maps: np.ndarray
    count: int


@dataclass
class Decision:
    context: MultiScaleContext
    parents: tuple[int, ...]
    indices: tuple[int, ...]  # local focus, vocabulary, color, flattened pair, angle mode, flush
    old_logp: torch.Tensor


def _part(engine, entry, pos, quat, color, index):
    return engine._make_part_state(
        entry, index, pos, quat, color, SEMANTIC_ROLE_COLORS[SEMANTIC_COLOR_ROLES[color]],
        index, index == 0, "stage3",
    )


def make_target(engine, vm, root, views, image_size):
    """Provide a single grounded seed. Keep the target render fixed under the same frame shift."""
    data = vm["stage3"]
    if len(vm["image_relpaths"]) < views:
        raise ValueError("Not enough target views")
    candidates = []
    for i, pid in enumerate(data["part_ids"]):
        if pid not in engine.vocab:
            continue
        entry = engine.vocab.get(pid)
        part = _part(engine, entry, vm["part_pos_mm"][i].copy(), data["quats"][i], int(data["roles"][i]), 0)
        bottom = float(_part_world_aabb(part_to_obbs(part))[0][1])
        candidates.append((bottom, part))
    if not candidates:
        raise ValueError("Target has no seed with mesh and Pilot ports in the training vocabulary")
    bottom, seed = min(candidates, key=lambda x: x[0])
    shift = np.array([0, -bottom, 0], dtype=np.float32)
    seed.pos_mm += shift
    cams = transform_camera_params_se3(vm["camera_params"][:views], np.eye(3), shift)
    images = torch.stack([load_rgb_image_tensor(root / p, image_size) for p in vm["image_relpaths"][:views]])
    return Target(seed, images[None].to(engine.device), torch.from_numpy(cams)[None].to(engine.device),
                  data["role_maps"][:views], int(vm["num_parts"]))


def visual_score(vocab, parts, target):
    """Foreground IoU and visible semantic color matches, both normalized by foreground union."""
    meshes = []
    for part in parts:
        entry = vocab.get_by_index(part.vocab_index)
        rot = quat_to_rotmat_np(part.quat_xyzw)
        meshes.append(entry.mesh.transformed(rot, part.pos_mm - rot @ entry.centroid_mm))
    roles = np.array([p.color_role + 1 for p in parts] + [0])
    centers = np.stack([p.pos_mm for p in parts])
    scores = []
    for cam, truth in zip(target.cameras[0].cpu().numpy(), target.role_maps):
        h, w = truth.shape
        view = CameraView(*decode_camera_params_16d(cam, w, h), width=w, height=h)
        result = rasterize_assembly_view(meshes, [(128, 128, 128)] * len(parts), centers, view)
        pred = roles[result.part_id_buf]
        union = max(1, np.count_nonzero((pred > 0) | (truth > 0)))
        overlap = np.count_nonzero((pred > 0) & (truth > 0))
        matches = np.count_nonzero((pred == truth) & (truth > 0))
        scores.append((overlap / union, matches / union))
    return np.mean(scores, axis=0)


def _policy(model, engine, target, ctx, parents, loops, choices=None):
    """Same conditional distributions for sampling, gradient replay and frozen reference."""
    dev = engine.device
    vocab = engine.vocab.e_vocab
    args = {k: getattr(ctx, k) for k in (
        "macro_e_part", "macro_meta", "macro_mask", "local_e_part", "local_meta",
        "local_pos_mm", "local_quat_xyzw", "local_mask", "local_contact_types",
    )}
    out = model.forward_step(
        **args, e_vocab=vocab, images=target.images, camera_params=target.cameras,
        mode_id=torch.tensor([2 if target.images.size(1) > 1 else 1], device=dev),
        num_loops=loops, vision_chunk_size=1, gradient_checkpointing=torch.is_grad_enabled(),
    )
    bb = out.backbone
    terms = []

    def pick(logits):
        lp = F.log_softmax(logits.float().flatten(), dim=0)
        idx = int(torch.multinomial(lp.exp(), 1).item()) if choices is None else choices[len(terms)]
        terms.append(lp[idx])
        return idx

    offset = ctx.macro_mask.shape[1]
    focus = pick(out.actions.focus_logits[0, offset:offset + len(parents)])
    feat = bb.local_tokens[:, focus]
    _, vl, cl = model.heads.vocab_color(bb.summary_token, feat, e_vocab=vocab)
    child = pick(vl)
    color = pick(cl)
    pa, ca = engine._pack_anchors(parents[focus]), engine._pack_anchors(child)
    kwargs = {f"{prefix}_anchor_{k}": v for prefix, anchors in (("parent", pa), ("child", ca))
              for k, v in anchors.items()}
    head = model.heads.contact_manifold
    pair = pick(head(bb.summary_token, feat, **kwargs).pair_logits)
    pi, ci = divmod(pair, ca["pos_mm"].shape[1])
    pose = head(bb.summary_token, feat, **kwargs, parent_anchor_idx=torch.tensor([pi], device=dev),
                child_anchor_idx=torch.tensor([ci], device=dev))
    mode = pick(pose.angle_mode_logits)
    flush = pick(torch.stack([torch.zeros_like(pose.zero_delta_logit), pose.zero_delta_logit]))
    indices = (focus, child, color, pair, mode, flush)
    logp = torch.stack(terms).sum()
    if choices is not None:
        return logp, model.heads.critic(bb.summary_token, feat)
    pose.cos_sin = head.cardinal_cos_sin[mode:mode + 1] if mode < 4 else pose.raw_cos_sin
    pose.delta_mm = torch.zeros_like(pose.raw_delta_mm) if flush else pose.raw_delta_mm
    return Decision(ctx, parents, indices, logp.detach()), (pa, ca, pi, ci, pose)


def _place(engine, parts, occupied, decision, decoded):
    focus, child, color, *_ = decision.indices
    parent_idx = decision.context.local_indices[focus]
    parent = parts[parent_idx]
    pe, ce = engine.vocab.get_by_index(parent.vocab_index), engine.vocab.get_by_index(child)
    pa, ca, pi, ci, pose = decoded
    if (parent.instance_id, pi) in occupied:
        return "occupied"
    if not engine._pilot_ports_compatible(pe.ports[pi], ce.ports[ci]):
        return "incompatible"
    cs = pose.cos_sin[0].float().cpu().numpy()
    pos, quat, _ = contact_manifold_to_world_pose(
        parent.pos_mm, parent.quat_xyzw, pa["pos_mm"][0, pi].cpu().numpy(),
        pa["normal"][0, pi].cpu().numpy(), ca["pos_mm"][0, ci].cpu().numpy(),
        ca["normal"][0, ci].cpu().numpy(), float(cs[0]), float(cs[1]),
        pose.delta_mm[0].float().cpu().numpy(),
    )
    if not (np.isfinite(pos).all() and np.isfinite(quat).all()):
        raise FloatingPointError("Non-finite placement")
    # The selected contact itself must align. A different touching neighbor cannot rescue it.
    if float(pose.delta_mm.float().norm()) > 0.35:
        return "misaligned"
    part = _part(engine, ce, pos, quat, color, len(parts))
    check = engine.verifier.check_placement(part, parts)
    if not check.valid:
        return check.reason.split(" ")[0]
    if parent_idx not in check.support_indices or not engine._verify_compatible_contact(
        part, ce, parts, check.support_indices
    ):
        return "no_contact"
    part.grounded = check.grounded
    parts.append(part)
    engine._mark_port_occupied(occupied, parent.instance_id, pe, pi)
    engine._mark_port_occupied(occupied, part.instance_id, ce, ci)
    return "accepted"


@torch.no_grad()
def rollout(engine, target, horizon, loops):
    parts = [target.seed]
    occupied, trace, reasons = set(), [], Counter()
    cfg = engine.model.cfg.backbone
    for step in range(1, horizon + 1):
        ctx = build_multiscale_context(
            parts=parts, e_vocab=engine.vocab.e_vocab, adjacency=engine.verifier.build_contact_graph(parts),
            focus_idx=len(parts) - 1, max_local_parts=cfg.max_local_parts,
            num_global_blocks=cfg.num_global_blocks, current_step=step, device=engine.device,
        )
        parents = tuple(parts[i].vocab_index for i in ctx.local_indices)
        decision, decoded = _policy(engine.model, engine, target, ctx, parents, loops)
        reasons[_place(engine, parts, occupied, decision, decoded)] += 1
        trace.append(decision)
    metrics = engine.verifier.evaluate_assembly(parts, reference_part_count=target.count)
    iou, color = visual_score(engine.vocab, parts, target)
    success = reasons["accepted"] / horizon
    visual = float(0.75 * iou + 0.25 * color)
    valid = metrics.zero_penetration and metrics.single_connected
    # An unchanged seed or failed assembly must never earn a positive physics reward.
    reward = -1.0
    if valid and success > 0:
        reward = success + engine.verifier.compute_rlvr_reward(metrics, visual) + visual
    critic = [float(success if valid else 0), float(metrics.stability_score), visual]
    return trace, reward, critic, reasons, float(iou)


def run_group(trainer, engine, target, group_size, horizon, loops, *, update):
    if group_size < 2 or min(horizon, loops) < 1:
        raise ValueError("Need >=2 sibling rollouts and positive horizon/loops")
    model = trainer.model.eval()  # deterministic replay, gradients remain enabled
    if model is not engine.model:
        raise ValueError("Rollout and update must share one policy")
    saved = trainer._fake_quantize_weights(model) if trainer.qat_enabled else []
    dev = trainer.device
    try:
        with _make_autocast(dev, trainer.cfg.fp16):
            group = [rollout(engine, target, horizon, loops) for _ in range(group_size)]
        rewards = torch.tensor([r[1] for r in group], device=dev)
        if not torch.isfinite(rewards).all():
            raise FloatingPointError("Non-finite verifier reward")
        advantages = (rewards - rewards.mean()) / rewards.std().clamp_min(1e-5)
        reasons = sum((r[3] for r in group), Counter())
        n = group_size * horizon
        report = dict(reward=float(rewards.mean()), reward_std=float(rewards.std()),
                      acceptance=reasons["accepted"] / n, reasons=dict(reasons),
                      complete_rate=sum(r[3]["accepted"] == horizon for r in group) / group_size,
                      silhouette_iou=float(np.mean([r[4] for r in group])))
        if not update:
            return report
        trainer.optimizer.zero_grad()
        for i, (trace, _, critic, _, _) in enumerate(group):
            for action in trace:
                args = (engine, target, action.context, action.parents, loops, action.indices)
                with _make_autocast(dev, trainer.cfg.fp16):
                    with torch.no_grad():
                        ref, _ = _policy(trainer.ref_model, *args)
                    logp, pred = _policy(model, *args)
                error = float((logp.detach() - action.old_logp).abs())
                report["replay_error"] = max(report.get("replay_error", 0), error)
                if not math.isfinite(error) or error > 0.05:
                    raise RuntimeError(f"Behavior log probability mismatch: {error}")
                loss = grpo_loss_with_advantages(
                    logp, action.old_logp, ref, advantages[i], rewards.mean(),
                    pred.float(), torch.tensor([critic], device=dev),
                )
                for key, val in loss.terms.items():
                    report[key] = report.get(key, 0) + val / n
                scaled = loss.total / n
                if trainer.scaler is not None:
                    scaled = trainer.scaler.scale(scaled)
                scaled.backward()
    finally:
        with torch.no_grad():
            for weight, fp in saved:
                weight.copy_(fp)
    if trainer.scaler is None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    report["updated"] = trainer.optimizer.clip_and_step(trainer.cfg.max_grad_norm, trainer.scaler)
    return report


def load_policy(path, cfg):
    """Accept a complete Stage 2 or Stage 3 policy. Ignore training-only auxiliary heads."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if "stage2_cfg" not in raw and "stage3_cfg" not in raw:
        raise ValueError("Expected a Stage 2 or Stage 3 checkpoint")
    model = Creator2Model(cfg)
    weights = {k: v for k, v in raw["model"].items()
               if not k.startswith(("stage0_aux.", "proj_2d3d_aux."))}
    # ContactManifoldHead has a legacy fallback that inserts missing mode heads.
    # Reject partial files before that hook can initialize random/default weights.
    if weights.keys() != model.state_dict().keys():
        raise ValueError("Incomplete or incompatible Stage 2/3 policy")
    model.load_state_dict(weights, strict=True)
    return model


def _datasets(root, cache):
    meta = json.loads((root / "stage1_meta.json").read_text(encoding="utf8"))
    splits = meta.get("set_ids") or meta["set_splits"]
    views = torch.load(cache / "views_meta.pt", map_location="cpu", weights_only=False)
    seen, result = set(), {}
    for split in ("train", "val", "test"):
        ids = set(map(str, splits.get(split, [])))
        if seen & ids:
            raise ValueError("Overlapping Stage 1 splits")
        seen.update(ids)
        result[split] = {}
        for sid in sorted(ids & views.keys()):
            vm = views[sid]
            if vm["split"] != split or "stage3" not in vm:
                raise ValueError(f"Check split and rebuild prep-stage2 --stage3-targets for {sid}")
            result[split][sid] = vm
    return result


def run_stage3(args):
    from creator_base.connectors import Pilot

    train = args.command == "train-stage3"
    split = "train" if train else args.split
    if args.group_size < 2 or min(args.horizon, args.num_loops) < 1:
        raise ValueError("Need >=2 sibling rollouts and positive horizon/loops")
    if min(args.steps, args.views, args.save_every, args.image_size) <= 0:
        raise ValueError("Steps, views, image size and save interval must be positive")
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    root, cache = Path(args.stage1_data_dir), Path(args.vision_cache_dir)
    data = _datasets(root, cache)
    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    if cfg.verifier.penetration_tolerance_mm != 0.05:
        raise ValueError("Stage 3 requires the 0.05 mm verifier")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = load_policy(args.ckpt, cfg)
    trainer = Stage3RLVRGRPOTrainer(model, cfg=StageTrainConfig(device=args.device, fp16=args.fp16))
    bank = Stage1PartBank.load(root / "part_bank.pt")
    # Fixed global training vocabulary, never a per-target oracle list.
    ids = sorted({pid for vm in data["train"].values() for pid in vm["stage3"]["part_ids"]})
    vocab = bank.to_dynamic_vocab(model.mesh2token, args.device, part_ids=ids,
                                  ldraw_dir=args.ldraw_dir, connector=Pilot(args.connector_dir))
    entries = [vocab.get_by_index(i) for i in range(len(vocab))]
    usable = [e for e in entries if e.mesh is not None and e.ports
              and len(e.ports) == e.active_anchors()[0].shape[0]]
    if not usable:
        raise ValueError("No verified mesh/port entries")
    vocab._entries = usable
    vocab._id_to_idx = {e.part_id: i for i, e in enumerate(usable)}
    for i, e in enumerate(usable):
        e.vocab_index = i
    vocab._e_vocab_cache = None
    engine = Creator2AssemblyEngine(model, vocab, verifier=trainer.verifier, device=args.device)
    scenes = {sid: vm for sid, vm in data[split].items() if any(p in vocab for p in vm["stage3"]["part_ids"])}
    if not scenes:
        raise ValueError(f"No eligible {split} scenes")
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(vars(args), eligible_sets=len(scenes), cached_sets=len(data[split]),
                    usable_parts=len(vocab), train_parts=len(ids))
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    sequence, visited, totals, reasons = [], set(), Counter(), Counter()
    for step in range(1, args.steps + 1):
        if not sequence:
            sequence = list(rng.permutation(sorted(scenes)))
        sid = str(sequence.pop())
        target = make_target(engine, scenes[sid], cache, args.views, args.image_size)
        if train and step > args.steps - math.ceil(args.steps * trainer.cfg.qat_final_fraction):
            trainer.enable_fake_qat()
        row = run_group(trainer, engine, target, args.group_size, args.horizon, args.num_loops, update=train)
        row.update(step=step, split=split, set_id=sid, qat=trainer.qat_enabled)
        visited.add(sid)
        totals.update({k: row[k] for k in ("acceptance", "complete_rate", "silhouette_iou", "reward")})
        totals["groups_with_reward_signal"] += int(row["reward_std"] > 0)
        reasons.update(row["reasons"])
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (out / "history.jsonl").open("a", encoding="utf8") as f:
            f.write(line + "\n")
        if train and (step % args.save_every == 0 or step == args.steps):
            tmp = out / "stage3.tmp"
            torch.save(dict(model=model.state_dict(), stage3_cfg=settings, step=step, metrics=row), tmp)
            tmp.replace(out / "last_stage3.pt")
    summary = {key: value / args.steps for key, value in totals.items()}
    summary.update(split=split, groups=args.steps, unique_sets=len(visited), reasons=dict(reasons))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
