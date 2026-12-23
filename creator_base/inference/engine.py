"""System 1 (fast build) & System 2 (Critic-guided slow refinement) 3D Assembly Engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from creator_base.config import ASSEMBLY_OPS, SEMANTIC_COLOR_ROLES
from creator_base.context.multiscale_window import (
    AssemblyPartState,
    build_multiscale_context,
)
from creator_base.geometry.kinematics import contact_manifold_to_world_pose
from creator_base.ir.action_ir import AssemblyActionIR, AsyncAssemblyQueue, GraspHint
from creator_base.models.creator2 import Creator2Model
from creator_base.models.vision_stem import CachedVisionPyramid
from creator_base.verifier.physics_verifier import PhysicsVerifier
from creator_base.vocab.dynamic_vocab import DynamicPartVocab

# Default semantic palette for the 8 semantic color roles
SEMANTIC_ROLE_COLORS: dict[str, str] = {
    "primary": "#e85d19",
    "secondary": "#f4f4f6",
    "racing_stripe": "#1b6ec2",
    "carbon_structural": "#232528",
    "glass": "#87ceeb",
    "headlight": "#fff6c2",
    "taillight": "#d92121",
    "interior": "#5c4a3d",
}


@dataclass
class AssemblySessionResult:
    """Result of a System 1 + System 2 assembly rollout."""

    parts: list[AssemblyPartState]
    actions: list[AssemblyActionIR]
    critic_scores: tuple[float, float, float]
    folded_subassemblies: list[str]


class Creator2AssemblyEngine:
    """Autonomous 3D assembly engine implementing System 1 -> System 2 closed loop.

    - System 1 (fast build): R = 1..2 loops, top-K dynamic vocab search, arbitrary-angle
      contact manifold pose synthesis + 0.05 mm PhysicsVerifier safety net + MTP speculative drafting.
    - System 2 (slow refinement): R = 3..4 loops triggered when 3D Critic scores indicate
      room for structural/parsimony/aesthetic improvement (MERGE / REPLACE / DELETE / FOLD).
    - Emits hardware-agnostic AssemblyActionIR into AsyncAssemblyQueue on every verified step.
    """

    def __init__(
        self,
        model: Creator2Model,
        vocab: DynamicPartVocab,
        verifier: PhysicsVerifier | None = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.vocab = vocab
        self.verifier = verifier or PhysicsVerifier(model.cfg.verifier)
        self.action_queue = AsyncAssemblyQueue()

    def _pack_anchors(self, vocab_idx: int) -> dict[str, torch.Tensor]:
        entry = self.vocab.get_by_index(vocab_idx)
        return {
            "pos_mm": entry.anchor_pos_mm.unsqueeze(0).to(self.device),
            "normal": entry.anchor_normal.unsqueeze(0).to(self.device),
            "type_logits": entry.anchor_type_logits.unsqueeze(0).to(self.device),
            "feat": entry.anchor_feat.unsqueeze(0).to(self.device),
        }

    @staticmethod
    def _compute_grasp_hint(bbox_size_mm: np.ndarray) -> GraspHint:
        axis_idx = int(np.argmin(bbox_size_mm))
        axis_name = ("X", "Y", "Z")[axis_idx]
        width = float(np.clip(bbox_size_mm[axis_idx], 2.0, 80.0))
        return GraspHint(axis=axis_name, width_mm=round(width, 2), clearance_ok=True)

    @torch.no_grad()
    def step_build(
        self,
        parts: list[AssemblyPartState],
        step_id: int,
        cached_pyramid: CachedVisionPyramid | None = None,
        current_render_pyramid: CachedVisionPyramid | None = None,
        num_loops: int = 1,
        top_k_candidates: int = 4,
        subassembly_id: str = "root",
    ) -> tuple[AssemblyActionIR | None, tuple[float, float, float]]:
        """Execute a single verified decision step with arbitrary-angle contact manifold."""
        if len(self.vocab) == 0:
            raise ValueError("DynamicPartVocab is empty; register at least one 3D part first.")

        e_vocab = self.vocab.e_vocab.to(self.device)
        adj = self.verifier.build_contact_graph(parts)

        # Bootstrap first seed part on the ground plane if scene is empty
        if len(parts) == 0:
            seed_entry = self.vocab.get_by_index(0)
            pos = np.array([0.0, float(seed_entry.bbox_size_mm[1] * 0.5), 0.0], dtype=np.float32)
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            seed_part = AssemblyPartState(
                instance_id=step_id,
                part_id=seed_entry.part_id,
                vocab_index=0,
                pos_mm=pos,
                quat_xyzw=quat,
                bbox_size_mm=seed_entry.bbox_size_mm.copy(),
                color_role=0,
                color_hex=SEMANTIC_ROLE_COLORS["primary"],
                is_folded=seed_entry.is_folded,
                step_placed=step_id,
                grounded=True,
                subassembly_id=subassembly_id,
            )
            parts.append(seed_part)
            ir = AssemblyActionIR(
                step_id=step_id,
                subassembly_id=subassembly_id,
                op="PLACE",
                part_id=seed_part.part_id,
                color=seed_part.color_hex,
                target_pose_mm_quat=[float(x) for x in pos] + [float(x) for x in quat],
                approach_vec=[0.0, -1.0, 0.0],
                n_support=1,
                press_force_n=10.0,
                grasp_hint=self._compute_grasp_hint(seed_part.bbox_size_mm),
                depends_on=[],
            )
            self.action_queue.push(ir)
            return ir, (1.0, 1.0, 0.5)

        ctx = build_multiscale_context(
            parts=parts,
            e_vocab=e_vocab,
            adjacency=adj,
            focus_idx=len(parts) - 1,
            max_local_parts=self.model.cfg.backbone.max_local_parts,
            num_global_blocks=self.model.cfg.backbone.num_global_blocks,
            current_step=step_id,
            device=self.device,
        )

        out = self.model.forward_step(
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
            cached_pyramid=cached_pyramid,
            current_render_pyramid=current_render_pyramid,
            num_loops=num_loops,
        )

        critic = tuple(float(x) for x in out.actions.critic_scores[0].cpu().tolist())

        # Resolve focus local part index
        n_macro = self.model.cfg.backbone.num_global_blocks
        local_focus_logits = out.actions.focus_logits[0, n_macro : n_macro + len(ctx.local_indices)]
        local_slot = int(torch.argmax(local_focus_logits).item())
        parent_scene_idx = int(ctx.local_indices[local_slot])
        parent_part = parts[parent_scene_idx]

        # Select operation & semantic color
        op_idx = int(torch.argmax(out.actions.op_logits[0]).item())
        op_name = ASSEMBLY_OPS[op_idx]
        color_idx = int(torch.argmax(out.actions.color_logits[0]).item())
        color_role_name = SEMANTIC_COLOR_ROLES[color_idx]
        color_hex = SEMANTIC_ROLE_COLORS[color_role_name]

        # Handle FOLD (3D BPE recursive subassembly folding)
        if op_name == "FOLD" and len(parts) >= 2 and self.verifier.verify_subassembly_rigid(parts[-2:]):
            sub_id = f"folded_sub_{step_id}"
            sub_specs = [
                {
                    "part_id": p.part_id,
                    "pos_mm": p.pos_mm,
                    "quat_xyzw": p.quat_xyzw,
                    "color": p.color_hex,
                }
                for p in parts[-2:]
            ]
            self.vocab.fold_subassembly(sub_id, sub_specs)
            ir = AssemblyActionIR(
                step_id=step_id,
                subassembly_id=sub_id,
                op="FOLD",
                part_id=sub_id,
                color=color_hex,
                target_pose_mm_quat=[float(x) for x in parent_part.pos_mm] + [float(x) for x in parent_part.quat_xyzw],
                approach_vec=[0.0, -1.0, 0.0],
                n_support=len(sub_specs),
                press_force_n=0.0,
                grasp_hint=self._compute_grasp_hint(parent_part.bbox_size_mm),
                depends_on=[p.step_placed for p in parts[-2:]],
            )
            self.action_queue.push(ir)
            return ir, critic

        # Handle DELETE (only if remaining structure stays connected)
        if op_name == "DELETE" and len(parts) > 2:
            remaining = [p for i, p in enumerate(parts) if i != parent_scene_idx]
            metrics = self.verifier.evaluate_assembly(remaining)
            if metrics.single_connected and metrics.zero_penetration:
                removed = parts.pop(parent_scene_idx)
                ir = AssemblyActionIR(
                    step_id=step_id,
                    subassembly_id=subassembly_id,
                    op="DELETE",
                    part_id=removed.part_id,
                    color=removed.color_hex,
                    target_pose_mm_quat=[float(x) for x in removed.pos_mm] + [float(x) for x in removed.quat_xyzw],
                    approach_vec=[0.0, 1.0, 0.0],
                    n_support=0,
                    press_force_n=0.0,
                    grasp_hint=self._compute_grasp_hint(removed.bbox_size_mm),
                    depends_on=[removed.step_placed],
                )
                self.action_queue.push(ir)
                return ir, critic

        # ADD / REPLACE / MERGE: retrieve Top-K candidate parts from dynamic E_vocab
        vocab_logits = out.actions.vocab_logits[0]
        k = min(top_k_candidates, len(self.vocab))
        top_vocab_indices = torch.topk(vocab_logits, k=k).indices.cpu().tolist()
        parent_anchors = self._pack_anchors(parent_part.vocab_index)

        for cand_vidx in top_vocab_indices:
            child_entry = self.vocab.get_by_index(cand_vidx)
            child_anchors = self._pack_anchors(cand_vidx)

            # Query arbitrary-angle contact manifold head
            focus_feat = out.backbone.local_tokens[:, local_slot]
            cm = self.model.heads.contact_manifold(
                summary_token=out.backbone.summary_token,
                focus_feat=focus_feat,
                parent_anchor_pos_mm=parent_anchors["pos_mm"],
                parent_anchor_normal=parent_anchors["normal"],
                parent_anchor_type_logits=parent_anchors["type_logits"],
                parent_anchor_feat=parent_anchors["feat"],
                child_anchor_pos_mm=child_anchors["pos_mm"],
                child_anchor_normal=child_anchors["normal"],
                child_anchor_type_logits=child_anchors["type_logits"],
                child_anchor_feat=child_anchors["feat"],
            )
            flat_idx = int(torch.argmax(cm.pair_logits[0].flatten()).item())
            p_a = flat_idx // 16
            c_a = flat_idx % 16

            cos_t, sin_t = float(cm.cos_sin[0, 0].item()), float(cm.cos_sin[0, 1].item())
            delta = cm.delta_mm[0].cpu().numpy()

            # Compute exact 6-DoF pose via contact manifold kinematics
            child_pos, child_quat, approach = contact_manifold_to_world_pose(
                parent_pos_mm=parent_part.pos_mm,
                parent_quat_xyzw=parent_part.quat_xyzw,
                parent_anchor_pos_mm=parent_anchors["pos_mm"][0, p_a].cpu().numpy(),
                parent_anchor_normal=parent_anchors["normal"][0, p_a].cpu().numpy(),
                child_anchor_pos_mm=child_anchors["pos_mm"][0, c_a].cpu().numpy(),
                child_anchor_normal=child_anchors["normal"][0, c_a].cpu().numpy(),
                cos_theta=cos_t,
                sin_theta=sin_t,
                delta_mm=delta,
            )

            # Try predicted contact pose first, then deterministic top-stack snap fallback
            candidate_poses = [
                (child_pos, child_quat, approach),
                (
                    parent_part.pos_mm
                    + np.array(
                        [0.0, 0.5 * (parent_part.bbox_size_mm[1] + child_entry.bbox_size_mm[1]), 0.0],
                        dtype=np.float32,
                    ),
                    parent_part.quat_xyzw.copy(),
                    np.array([0.0, -1.0, 0.0], dtype=np.float32),
                ),
            ]

            for pos_try, quat_try, app_try in candidate_poses:
                cand_part = AssemblyPartState(
                    instance_id=step_id,
                    part_id=child_entry.part_id,
                    vocab_index=cand_vidx,
                    pos_mm=pos_try,
                    quat_xyzw=quat_try,
                    bbox_size_mm=child_entry.bbox_size_mm.copy(),
                    color_role=color_idx,
                    color_hex=color_hex,
                    is_folded=child_entry.is_folded,
                    step_placed=step_id,
                    grounded=False,
                    subassembly_id=subassembly_id,
                )
                check = self.verifier.check_placement(cand_part, parts)
                if check.valid:
                    cand_part.grounded = check.grounded
                    parts.append(cand_part)
                    deps = [parts[i].step_placed for i in check.support_indices]
                    ir = AssemblyActionIR(
                        step_id=step_id,
                        subassembly_id=subassembly_id,
                        op="PLACE",
                        part_id=cand_part.part_id,
                        color=color_hex,
                        target_pose_mm_quat=[float(x) for x in pos_try] + [float(x) for x in quat_try],
                        approach_vec=[float(x) for x in app_try],
                        n_support=max(len(check.support_indices), 1 if check.grounded else 0),
                        press_force_n=10.0,
                        grasp_hint=self._compute_grasp_hint(cand_part.bbox_size_mm),
                        depends_on=deps,
                    )
                    self.action_queue.push(ir)
                    return ir, critic

        return None, critic

    @torch.no_grad()
    def assemble(
        self,
        num_steps: int = 8,
        reference_image: torch.Tensor | None = None,
        system2_critic_threshold: float = 0.65,
    ) -> AssemblySessionResult:
        """Run System 1 fast assembly -> System 2 slow refinement (R=3..4) closed loop."""
        cached_pyramid = (
            self.model.vision_stem.encode_pyramid(reference_image.to(self.device))
            if reference_image is not None
            else None
        )
        parts: list[AssemblyPartState] = []
        actions: list[AssemblyActionIR] = []
        last_critic = (0.5, 0.5, 0.5)

        for step in range(1, num_steps + 1):
            # Adaptive recurrence depth R=1..2 for System 1, R=3..4 when Critic flags low score
            needs_slow_think = min(last_critic) < system2_critic_threshold and step > 2
            loops = 3 if needs_slow_think else 1
            ir, last_critic = self.step_build(
                parts=parts,
                step_id=step,
                cached_pyramid=cached_pyramid,
                num_loops=loops,
            )
            if ir is not None:
                actions.append(ir)

        folded = [e.part_id for e in self.vocab._entries if e.is_folded]
        return AssemblySessionResult(
            parts=parts,
            actions=actions,
            critic_scores=last_critic,
            folded_subassemblies=folded,
        )
