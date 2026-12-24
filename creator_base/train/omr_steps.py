"""Stage 1 OMR step extraction with full action supervision & hard negative generation.

Extracts verified local ADD steps from real OMR `.ldr`/`.mpd` assemblies with complete
Creator 2 supervision:
  - `target_focus_idx`, `target_op`, `target_vocab_idx`, `target_color_role`
  - `parent_anchor_idx`, `child_anchor_idx`, `target_pair_flat_idx`
  - `target_cos_sin` & `target_delta_mm` via exact inverse `world_pose_to_contact_manifold`
  - `target_valid` (`1.0` for verified positive OMR placements, `0.0` for hard negatives)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
from creator_base.geometry.kinematics import (
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    world_pose_to_contact_manifold,
)
from creator_base.geometry.stage0b_contacts import (
    COMPATIBLE_ROLE_PAIRS,
    INCOMPATIBLE_ROLE_PAIRS,
    parse_ldraw_assembly,
)
from creator_base.train.losses import match_anchors_hungarian

# LDraw color-code groups mapped into Creator 2's 8 SEMANTIC_COLOR_ROLES:
# 0: primary, 1: secondary, 2: racing_stripe, 3: carbon_structural,
# 4: glass, 5: headlight, 6: taillight, 7: interior
_LDRAW_CARBON_STRUCTURAL = {0, 8, 72, 71, 256, 320, 308}
_LDRAW_GLASS = {47, 41, 43, 33, 40, 42, 44, 52, 34}
_LDRAW_HEADLIGHT = {46, 54, 182, 234}
_LDRAW_TAILLIGHT = {36, 57, 38, 39}
_LDRAW_INTERIOR = {19, 28, 70, 6, 84, 86, 484}


def ldraw_color_to_semantic_role(
    color_id: int,
    primary_color: int | None = None,
    secondary_color: int | None = None,
) -> int:
    """Map an LDraw color code into Creator 2's 8 semantic color roles (`0..7`)."""
    cid = int(color_id)
    if cid in _LDRAW_GLASS:
        return 4
    if cid in _LDRAW_HEADLIGHT:
        return 5
    if cid in _LDRAW_TAILLIGHT:
        return 6
    if cid in _LDRAW_CARBON_STRUCTURAL:
        return 3
    if cid in _LDRAW_INTERIOR:
        return 7
    if primary_color is not None and cid == int(primary_color):
        return 0
    if secondary_color is not None and cid == int(secondary_color):
        return 1
    return 2 if (primary_color is not None and secondary_color is not None) else 0


@dataclass
class LocalStep:
    set_id: str
    prior: list[AssemblyPartState]
    focus: int
    child: AssemblyPartState
    teacher_pair: tuple[int, int]
    color_id: int = 16
    color_role: int = 0


def _contact_pair(
    a: AssemblyPartState,
    b: AssemblyPartState,
    cache: dict,
    dist_tol_mm: float = 1.0,
    normal_dot_max: float = -0.95,
    stud_only: bool = False,
) -> tuple[int, int] | None:
    """Find best physically compatible anchor pair between two placed OMR parts."""
    pa, pb = cache[a.part_id], cache[b.part_id]
    va = np.asarray(pa["anchor_valid"], dtype=bool)
    vb = np.asarray(pb["anchor_valid"], dtype=bool)
    ta = np.asarray(pa["anchor_type"], dtype=np.int64)
    tb = np.asarray(pb["anchor_type"], dtype=np.int64)

    if stud_only:
        ia = np.flatnonzero(va & (ta == 0))
        ib = np.flatnonzero(vb & (tb == 1))
    else:
        ia = np.flatnonzero(va)
        ib = np.flatnonzero(vb)
    if not len(ia) or not len(ib):
        return None

    ra, rb = quat_to_rotmat_np(a.quat_xyzw), quat_to_rotmat_np(b.quat_xyzw)
    p = pa["anchor_pos_mm"][ia] @ ra.T + a.pos_mm
    q = pb["anchor_pos_mm"][ib] @ rb.T + b.pos_mm
    na = pa["anchor_normal"][ia] @ ra.T
    nb = pb["anchor_normal"][ib] @ rb.T
    dot = na @ nb.T
    dist = np.linalg.norm(p[:, None] - q[None], axis=-1)

    best_pair: tuple[int, int] | None = None
    best_dist = float("inf")
    for idx_i, gi in enumerate(ia):
        role_a = int(ta[gi])
        for idx_j, gj in enumerate(ib):
            role_b = int(tb[gj])
            if (role_a, role_b) not in COMPATIBLE_ROLE_PAIRS:
                continue
            d = float(dist[idx_i, idx_j])
            c = float(dot[idx_i, idx_j])
            # Direct opposing mating or coaxial axle/hole insertion
            is_opposing = d <= dist_tol_mm and c <= normal_dot_max
            is_coaxial = (role_a in (1, 3) and role_b in (1, 3) and d <= 1.5 and abs(c) >= 0.95)
            if (is_opposing or is_coaxial) and d < best_dist:
                best_dist = d
                best_pair = (int(gi), int(gj))
    return best_pair


# Backward-compatible alias
def _stud_pair(a, b, cache):
    return _contact_pair(a, b, cache, dist_tol_mm=0.1, normal_dot_max=-0.999, stud_only=True)


def verified_steps(
    path: Path,
    cache,
    engine,
    lib: Path,
    *,
    limit: int = 4,
    stud_only: bool = True,
    require_mapped: bool = True,
) -> Iterator[LocalStep]:
    """Select local verified OMR ADD steps with color roles and zero target-location leakage."""
    if engine.vocab.connector is None:
        raise ValueError("Local STEP verification needs the connector detector")
    raw_insts = parse_ldraw_assembly(path)
    # Estimate dominant body colors for primary / secondary semantic color role mapping
    body_colors = Counter(
        inst.color_id
        for inst in raw_insts
        if inst.color_id not in (16, 24)
        and inst.color_id not in _LDRAW_CARBON_STRUCTURAL
        and inst.color_id not in _LDRAW_GLASS
        and inst.color_id not in _LDRAW_HEADLIGHT
        and inst.color_id not in _LDRAW_TAILLIGHT
        and inst.color_id not in _LDRAW_INTERIOR
    )
    top_colors = [c for c, _ in body_colors.most_common(2)]
    primary_c = top_colors[0] if len(top_colors) >= 1 else None
    secondary_c = top_colors[1] if len(top_colors) >= 2 else None

    prior: dict = {}
    emitted = 0
    for i, ins in enumerate(raw_insts):
        if ins.part_id not in cache:
            continue
        item = cache[ins.part_id]
        c_role = ldraw_color_to_semantic_role(ins.color_id, primary_c, secondary_c)
        state = AssemblyPartState(
            instance_id=i,
            part_id=ins.part_id,
            vocab_index=-1,
            pos_mm=ins.rotation @ item["centroid_mm"] + ins.translation_mm,
            quat_xyzw=rotmat_to_quat_np(ins.rotation),
            bbox_size_mm=item["bbox_size_mm"],
            color_role=c_role,
            step_placed=ins.step_index,
        )
        scope = prior.setdefault(ins.scope, [])
        earlier = [p for p in scope if p.step_placed < state.step_placed]
        scope.append(state)
        if not earlier:
            continue
        # Pick recent context independent of the target to avoid leaking its location.
        earlier = earlier[-8:]
        for j in reversed(range(len(earlier))):
            pair = (
                _stud_pair(earlier[j], state, cache)
                if stud_only
                else _contact_pair(earlier[j], state, cache)
            )
            if pair is None:
                continue
            local = []
            for p in [*earlier, state]:
                if p.part_id not in engine.vocab:
                    engine.vocab.register_file(lib / "parts" / p.part_id, p.part_id, [lib])
                e = engine.vocab.get(p.part_id)
                local.append(
                    replace(
                        p,
                        vocab_index=e.vocab_index,
                        obb_center_offset_mm=e.obb_center_offset_mm,
                        collision_boxes_local=e.collision_boxes_local,
                    )
                )
            # LDraw's origin has no relationship to the virtual ground plane.
            y0 = min(p.pos_mm[1] - np.linalg.norm(p.bbox_size_mm) for p in local[:-1])
            delta = np.array([0, 1 - y0, 0], dtype=np.float32)
            for p in local:
                p.pos_mm = p.pos_mm + delta
            child = local.pop()
            check = engine.verifier.check_placement(child, local)
            if check.valid and j in check.support_indices:
                if require_mapped and any(
                    idx not in _slots(engine.vocab.get(part.part_id), cache[part.part_id])
                    for part, idx in zip((local[j], child), pair)
                ):
                    continue
                yield LocalStep(
                    set_id=path.stem,
                    prior=local,
                    focus=j,
                    child=child,
                    teacher_pair=pair,
                    color_id=int(ins.color_id),
                    color_role=int(c_role),
                )
                emitted += 1
                if emitted >= limit:
                    return
                break


def _slots(entry, target):
    pos, normals, _, _ = entry.active_anchors()
    if pos is entry.port_pos_mm:
        # Map teacher sites to the exact runtime slots, independently of learned logits.
        # A missing site must never silently inherit a nearby slot on another stud.
        candidates = []
        for g in np.flatnonzero(target["anchor_valid"]):
            d = np.linalg.norm(pos.numpy() - target["anchor_pos_mm"][g], axis=1)
            dot = normals.numpy() @ target["anchor_normal"][g]
            for i in np.flatnonzero((d <= .1) & (dot >= .999)):
                role = int(target["anchor_type"][g])
                if role == 0 and entry.ports[i]["role"] != 1:
                    continue
                if role == 1 and entry.ports[i]["role"] not in (2, 3):
                    continue
                candidates.append((float(d[i]), int(g), int(i)))
        mapped = {}
        used = set()
        for _, g, i in sorted(candidates):
            if g not in mapped and i not in used:
                mapped[g] = i
                used.add(i)
        return mapped
    indices = match_anchors_hungarian(
        entry.anchor_pos_mm[None],
        entry.anchor_normal[None],
        entry.anchor_type_logits[None],
        *[
            torch.from_numpy(target[k])[None]
            for k in ("anchor_pos_mm", "anchor_normal", "anchor_type", "anchor_valid")
        ],
    )
    pred, gt = indices[0]
    return dict(zip(gt.tolist(), pred.tolist()))


def step_batch(
    step: LocalStep,
    cache,
    engine,
    *,
    max_delta_mm: float = 2.0,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """Build a complete Stage 1 teacher-forced ADD batch with exact inverse manifold pose targets."""
    parent = step.prior[step.focus]
    child = step.child
    vocab = engine.vocab
    p_entry = vocab.get(parent.part_id)
    c_entry = vocab.get(child.part_id)

    a = _slots(p_entry, cache[parent.part_id])[step.teacher_pair[0]]
    b = _slots(c_entry, cache[child.part_id])[step.teacher_pair[1]]
    pp, pn, _, _ = p_entry.active_anchors()
    cp, cn, _, _ = c_entry.active_anchors()

    # Exact analytical inverse in the EXACT predicted anchor coordinate frames used at inference!
    target_cs, target_delta = world_pose_to_contact_manifold(
        parent_pos_mm=parent.pos_mm,
        parent_quat_xyzw=parent.quat_xyzw,
        parent_anchor_pos_mm=pp[a].detach().cpu().numpy(),
        parent_anchor_normal=pn[a].detach().cpu().numpy(),
        child_pos_mm=child.pos_mm,
        child_quat_xyzw=child.quat_xyzw,
        child_anchor_pos_mm=cp[b].detach().cpu().numpy(),
        child_anchor_normal=cn[b].detach().cpu().numpy(),
    )
    target_delta = np.clip(target_delta, -float(max_delta_mm), float(max_delta_mm)).astype(np.float32)

    graph = engine.verifier.build_contact_graph(step.prior)
    ctx = build_multiscale_context(
        step.prior,
        vocab.e_vocab,
        adjacency=graph,
        max_local_parts=8,
        current_step=child.step_placed,
    )
    k = int(np.flatnonzero(ctx.local_indices == step.focus)[0])
    batch: dict = {
        name: getattr(ctx, name)
        for name in (
            "local_e_part",
            "local_meta",
            "local_pos_mm",
            "local_quat_xyzw",
            "local_mask",
            "local_contact_types",
            "macro_e_part",
            "macro_meta",
            "macro_mask",
        )
    }
    batch.update(
        e_vocab=vocab.e_vocab,
        target_focus_idx=torch.tensor([64 + k], dtype=torch.long),
        target_op=torch.tensor([0], dtype=torch.long),
        target_vocab_idx=torch.tensor([child.vocab_index], dtype=torch.long),
        target_color_role=torch.tensor([int(step.color_role)], dtype=torch.long),
        parent_anchors=engine._pack_anchors(parent.vocab_index),
        child_anchors=engine._pack_anchors(child.vocab_index),
        parent_anchor_idx=torch.tensor([a], dtype=torch.long),
        child_anchor_idx=torch.tensor([b], dtype=torch.long),
        target_pair_flat_idx=torch.tensor([len(cp) * a + b], dtype=torch.long),
        target_cos_sin=torch.from_numpy(target_cs[None]),
        target_delta_mm=torch.from_numpy(target_delta[None]),
        candidate_cos_sin=torch.from_numpy(target_cs[None].copy()),
        candidate_delta_mm=torch.from_numpy(target_delta[None].copy()),
        target_valid=torch.tensor([1.0], dtype=torch.float32),
    )
    return batch


def _check_candidate_placement_invalid(
    step: LocalStep,
    engine,
    p_entry,
    c_entry,
    a: int,
    b: int,
    cos_sin: np.ndarray,
    delta_mm: np.ndarray,
) -> bool:
    """Synthesize world pose for (p_entry[a], c_entry[b], cos_sin, delta_mm) and verify invalidity."""
    from creator_base.geometry.kinematics import contact_manifold_to_world_pose

    parent = step.prior[step.focus]
    pp, pn, _, _ = p_entry.active_anchors()
    cp, cn, _, _ = c_entry.active_anchors()
    pos, quat, _ = contact_manifold_to_world_pose(
        parent_pos_mm=parent.pos_mm,
        parent_quat_xyzw=parent.quat_xyzw,
        parent_anchor_pos_mm=pp[a].detach().cpu().numpy(),
        parent_anchor_normal=pn[a].detach().cpu().numpy(),
        child_anchor_pos_mm=cp[b].detach().cpu().numpy(),
        child_anchor_normal=cn[b].detach().cpu().numpy(),
        cos_theta=float(cos_sin[0]),
        sin_theta=float(cos_sin[1]),
        delta_mm=delta_mm,
    )
    cand = AssemblyPartState(
        instance_id=step.child.instance_id,
        part_id=c_entry.part_id,
        vocab_index=c_entry.vocab_index,
        pos_mm=pos,
        quat_xyzw=quat,
        bbox_size_mm=c_entry.bbox_size_mm,
        obb_center_offset_mm=c_entry.obb_center_offset_mm,
        collision_boxes_local=c_entry.collision_boxes_local,
        color_role=step.color_role,
        step_placed=step.child.step_placed,
    )
    res = engine.verifier.check_placement(cand, step.prior)
    return not bool(res.valid)


def make_hard_negative_step_batch(
    step: LocalStep,
    cache,
    engine,
    *,
    kind: str = "wrong_anchor",
    seed: int = 0,
    max_delta_mm: float = 2.0,
    verify: bool = True,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]] | None:
    """Create a PhysicsVerifier-verified Stage 1 hard-negative ADD sample (`target_valid = 0.0`).

    Every hard negative explicitly passes `(candidate_cos_sin, candidate_delta_mm)` and the
    actual candidate `(child_anchors, parent_anchor_idx, child_anchor_idx)` so `valid_head`
    never receives identical inputs with contradictory positive/negative labels.

    Returns `None` if `verify=True` and no physically invalid candidate of `kind` is found
    (for example, rotating a symmetric 1x1 brick or having only 1 part in vocab for `wrong_part`).
    """
    batch = step_batch(step, cache, engine, max_delta_mm=max_delta_mm)
    rng = np.random.default_rng(seed)

    parent = step.prior[step.focus]
    p_entry = engine.vocab.get(parent.part_id)
    c_entry = engine.vocab.get(step.child.part_id)

    pos_a = int(batch["parent_anchor_idx"][0].item())
    pos_b = int(batch["child_anchor_idx"][0].item())
    base_cs = batch["candidate_cos_sin"][0].numpy().copy()
    base_delta = batch["candidate_delta_mm"][0].numpy().copy()

    p_types = cache[parent.part_id]["anchor_type"]
    c_types = cache[step.child.part_id]["anchor_type"]
    p_valid = cache[parent.part_id]["anchor_valid"]
    c_valid = cache[step.child.part_id]["anchor_valid"]

    if kind == "wrong_anchor":
        p_map = _slots(p_entry, cache[parent.part_id])
        c_map = _slots(c_entry, cache[step.child.part_id])
        incompat = [
            (p_map[ga], c_map[gb])
            for ga in p_map
            for gb in c_map
            if p_valid[ga]
            and c_valid[gb]
            and (int(p_types[ga]), int(c_types[gb])) in INCOMPATIBLE_ROLE_PAIRS
            and (p_map[ga] != pos_a or c_map[gb] != pos_b)
        ]
        fallback = [
            (na, nb)
            for na in range(len(p_entry.active_anchors()[0]))
            for nb in range(len(c_entry.active_anchors()[0]))
            if (na != pos_a or nb != pos_b)
        ]
        rng.shuffle(incompat)
        rng.shuffle(fallback)
        chosen = None
        for na, nb in (incompat + fallback)[:32]:
            if not verify or _check_candidate_placement_invalid(
                step, engine, p_entry, c_entry, na, nb, base_cs, base_delta
            ):
                chosen = (na, nb)
                break
        if chosen is None:
            return None
        neg_a, neg_b = chosen
        batch["parent_anchor_idx"] = torch.tensor([neg_a], dtype=torch.long)
        batch["child_anchor_idx"] = torch.tensor([neg_b], dtype=torch.long)
        batch["target_pair_flat_idx"] = torch.tensor([len(c_entry.active_anchors()[0]) * neg_a + neg_b], dtype=torch.long)

    elif kind == "wrong_angle":
        base_theta = float(np.arctan2(base_cs[1], base_cs[0]))
        offsets_deg = [45.0, 90.0, 135.0, 180.0, 30.0, 60.0, -45.0, -90.0]
        rng.shuffle(offsets_deg)
        chosen_cs = None
        for deg in offsets_deg:
            th = base_theta + float(np.deg2rad(deg))
            cand_cs = np.array([np.cos(th), np.sin(th)], dtype=np.float32)
            if not verify or _check_candidate_placement_invalid(
                step, engine, p_entry, c_entry, pos_a, pos_b, cand_cs, base_delta
            ):
                chosen_cs = cand_cs
                break
        if chosen_cs is None:
            return None
        batch["target_cos_sin"] = torch.from_numpy(chosen_cs[None].copy())
        batch["candidate_cos_sin"] = torch.from_numpy(chosen_cs[None].copy())

    elif kind == "wrong_offset":
        lim = float(max_delta_mm)
        # Try penetrating shifts along -normal first, then opposite/lateral shifts strictly distinct from base_delta
        candidates_delta = [
            np.array([base_delta[0], base_delta[1], -lim], dtype=np.float32),
            np.array([base_delta[0], base_delta[1], -0.75 * lim], dtype=np.float32),
            np.array([base_delta[0], base_delta[1], lim], dtype=np.float32),
            np.array([lim if base_delta[0] <= 0 else -lim, base_delta[1], base_delta[2]], dtype=np.float32),
            np.array([base_delta[0], lim if base_delta[1] <= 0 else -lim, base_delta[2]], dtype=np.float32),
        ]
        chosen_delta = None
        for cand_delta in candidates_delta:
            cand_delta = np.clip(cand_delta, -lim, lim).astype(np.float32)
            if float(np.linalg.norm(cand_delta - base_delta)) < 0.5:
                continue
            if not verify or _check_candidate_placement_invalid(
                step, engine, p_entry, c_entry, pos_a, pos_b, base_cs, cand_delta
            ):
                chosen_delta = cand_delta
                break
        if chosen_delta is None:
            return None
        batch["target_delta_mm"] = torch.from_numpy(chosen_delta[None].copy())
        batch["candidate_delta_mm"] = torch.from_numpy(chosen_delta[None].copy())

    elif kind == "wrong_part":
        other_entries = [
            engine.vocab.get_by_index(idx)
            for idx in range(len(engine.vocab))
            if engine.vocab.get_by_index(idx).part_id != step.child.part_id
        ]
        if not other_entries:
            return None
        rng.shuffle(other_entries)
        chosen_part = None
        for alt in other_entries[:16]:
            # Test up to 4 anchor slots on the swapped part
            cand_slots = list(range(len(alt.active_anchors()[0])))
            rng.shuffle(cand_slots)
            for nb in cand_slots[:4]:
                if not verify or _check_candidate_placement_invalid(
                    step, engine, p_entry, alt, pos_a, nb, base_cs, base_delta
                ):
                    chosen_part = (alt, nb)
                    break
            if chosen_part is not None:
                break
        if chosen_part is None:
            return None
        alt_entry, alt_b = chosen_part
        batch["child_anchors"] = engine._pack_anchors(alt_entry.vocab_index)
        batch["target_vocab_idx"] = torch.tensor([alt_entry.vocab_index], dtype=torch.long)
        batch["child_anchor_idx"] = torch.tensor([alt_b], dtype=torch.long)
        batch["target_pair_flat_idx"] = torch.tensor([len(alt_entry.active_anchors()[0]) * pos_a + alt_b], dtype=torch.long)

    else:
        raise ValueError(f"Unknown hard-negative kind: {kind!r}")

    batch["target_valid"] = torch.tensor([0.0], dtype=torch.float32)
    return batch
