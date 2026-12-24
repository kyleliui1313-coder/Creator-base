"""Stage 1 pilot. Local ADD steps from earlier STEP groups in real OMR submodels."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
from creator_base.geometry.kinematics import rotmat_to_quat_np, quat_to_rotmat_np
from creator_base.geometry.stage0b_contacts import parse_ldraw_assembly
from creator_base.train.losses import match_anchors_hungarian


@dataclass
class LocalStep:
    set_id: str
    prior: list[AssemblyPartState]
    focus: int
    child: AssemblyPartState
    teacher_pair: tuple[int, int]


def _stud_pair(a, b, cache):
    """Cheap OMR contact-label prefilter before testing the actual meshes."""
    pa, pb = cache[a.part_id], cache[b.part_id]
    ia = np.flatnonzero(pa["anchor_valid"] & (pa["anchor_type"] == 0))
    ib = np.flatnonzero(pb["anchor_valid"] & (pb["anchor_type"] == 1))
    if not len(ia) or not len(ib):
        return None
    ra, rb = quat_to_rotmat_np(a.quat_xyzw), quat_to_rotmat_np(b.quat_xyzw)
    p = pa["anchor_pos_mm"][ia] @ ra.T + a.pos_mm
    q = pb["anchor_pos_mm"][ib] @ rb.T + b.pos_mm
    dot = (pa["anchor_normal"][ia] @ ra.T) @ (pb["anchor_normal"][ib] @ rb.T).T
    dist = np.linalg.norm(p[:, None] - q[None], axis=-1)
    ids = np.argwhere((dist <= .1) & (dot < -.999))
    if not len(ids):
        return None
    i, j = ids[0]
    return int(ia[i]), int(ib[j])


def verified_steps(path: Path, cache, engine, lib: Path, *, limit=4) -> Iterator[LocalStep]:
    """Select local contexts only. Do not label a whole set verified from a local check."""
    if engine.vocab.connector is None:
        raise ValueError("Local STEP verification needs the connector detector")
    prior = {}
    emitted = 0
    for i, ins in enumerate(parse_ldraw_assembly(path)):
        if ins.part_id not in cache:
            continue
        item = cache[ins.part_id]
        state = AssemblyPartState(
            instance_id=i, part_id=ins.part_id, vocab_index=-1,
            pos_mm=ins.rotation @ item["centroid_mm"] + ins.translation_mm,
            quat_xyzw=rotmat_to_quat_np(ins.rotation), bbox_size_mm=item["bbox_size_mm"],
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
            pair = _stud_pair(earlier[j], state, cache)
            if pair is None:
                continue
            local = []
            for p in [*earlier, state]:
                if p.part_id not in engine.vocab:
                    engine.vocab.register_file(lib / "parts" / p.part_id, p.part_id, [lib])
                e = engine.vocab.get(p.part_id)
                local.append(replace(p, vocab_index=e.vocab_index,
                                     obb_center_offset_mm=e.obb_center_offset_mm,
                                     collision_boxes_local=e.collision_boxes_local))
            # LDraw's origin has no relationship to the virtual ground plane.
            y0 = min(p.pos_mm[1] - np.linalg.norm(p.bbox_size_mm) for p in local[:-1])
            delta = np.array([0, 1 - y0, 0], dtype=np.float32)
            for p in local:
                p.pos_mm = p.pos_mm + delta
            child = local.pop()
            check = engine.verifier.check_placement(child, local)
            if check.valid and j in check.support_indices:
                yield LocalStep(path.stem, local, j, child, pair)
                emitted += 1
                if emitted >= limit:
                    return
                break


def _slots(entry, target):
    indices = match_anchors_hungarian(
        entry.anchor_pos_mm[None], entry.anchor_normal[None], entry.anchor_type_logits[None],
        *[torch.from_numpy(target[k])[None] for k in
          ("anchor_pos_mm", "anchor_normal", "anchor_type", "anchor_valid")])
    pred, gt = indices[0]
    return dict(zip(gt.tolist(), pred.tolist()))


def step_batch(step: LocalStep, cache, engine):
    """A single teacher-forced ADD, using frozen vocabulary geometry."""
    parent = step.prior[step.focus]
    child = step.child
    vocab = engine.vocab
    a = _slots(vocab.get(parent.part_id), cache[parent.part_id])[step.teacher_pair[0]]
    b = _slots(vocab.get(child.part_id), cache[child.part_id])[step.teacher_pair[1]]
    graph = engine.verifier.build_contact_graph(step.prior)
    ctx = build_multiscale_context(step.prior, vocab.e_vocab, adjacency=graph,
                                   max_local_parts=8, current_step=child.step_placed)
    k = int(np.flatnonzero(ctx.local_indices == step.focus)[0])
    batch = {name: getattr(ctx, name) for name in (
        "local_e_part", "local_meta", "local_pos_mm", "local_quat_xyzw", "local_mask",
        "local_contact_types", "macro_e_part", "macro_meta", "macro_mask")}
    batch.update(e_vocab=vocab.e_vocab, target_focus_idx=torch.tensor([64+k]),
                 target_op=torch.tensor([0]), target_vocab_idx=torch.tensor([child.vocab_index]),
                 parent_anchors=engine._pack_anchors(parent.vocab_index),
                 child_anchors=engine._pack_anchors(child.vocab_index),
                 target_pair_flat_idx=torch.tensor([16*a+b]))
    return batch
