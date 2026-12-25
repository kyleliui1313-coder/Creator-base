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
from creator_base.geometry.kinematics import (
    contact_manifold_to_world_pose,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
)
from creator_base.ir.action_ir import AssemblyActionIR, AsyncAssemblyQueue, GraspHint
from creator_base.models.creator2 import Creator2Model
from creator_base.models.vision_stem import CachedVisionPyramid
from creator_base.verifier.physics_verifier import PhysicsVerifier, part_to_obbs
from creator_base.vocab.dynamic_vocab import DynamicPartVocab, VocabPartEntry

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

    - System 1 (fast build): R = 1..2 loops, top-K dynamic vocab search, 2-stage
      anchor-conditioned arbitrary-angle contact manifold + 0.05 mm multi-OBB
      PhysicsVerifier safety net + MTP speculative multi-step drafting.
    - System 2 (slow refinement): R = 3..4 loops triggered when 3D Critic scores indicate
      room for structural/parsimony/aesthetic improvement (MERGE / REPLACE / DELETE / FOLD)
      with cross-region 64-macro-block focus jumping.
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
        if self.vocab.connector is not None:
            self.verifier.bind_connector_vocab(self.vocab)
        self.action_queue = AsyncAssemblyQueue()
        self.last_placement_source: str | None = None
        self.last_step_diagnostics: dict[str, object] = {}

    def connector_pose(self, parent: AssemblyPartState, child: VocabPartEntry):
        """Map a cached local stud/socket proposal into the parent's world frame."""
        if self.vocab.connector is None:
            return None
        base = self.vocab.get_by_index(parent.vocab_index)
        result = self.vocab.connector.align_ports(base.ports, child.ports)
        if result is None:
            return None
        _, rotation, translation = result
        world = quat_to_rotmat_np(parent.quat_xyzw)
        # Use the normal of an actual aligned site, including side-facing studs.
        for a in base.ports:
            if a["role"] != 1:
                continue
            for b in child.ports:
                if (b["role"] == 2 and a["normal"] @ rotation @ b["normal"] < -0.999
                        and np.linalg.norm(a["point"] - rotation @ b["point"] - translation) < 0.2):
                    return (parent.pos_mm + world @ translation,
                            rotmat_to_quat_np(world @ rotation), -world @ a["normal"])
        return None

    def _pack_anchors(self, vocab_idx: int) -> dict[str, torch.Tensor]:
        entry = self.vocab.get_by_index(vocab_idx)
        pos_mm, normal, type_logits, feat = entry.active_anchors()
        return {
            "pos_mm": pos_mm.unsqueeze(0).to(self.device),
            "normal": normal.unsqueeze(0).to(self.device),
            "type_logits": type_logits.unsqueeze(0).to(self.device),
            "feat": feat.unsqueeze(0).to(self.device),
        }

    @staticmethod
    def _compute_grasp_hint(bbox_size_mm: np.ndarray) -> GraspHint:
        axis_idx = int(np.argmin(bbox_size_mm))
        axis_name = ("X", "Y", "Z")[axis_idx]
        width = float(np.clip(bbox_size_mm[axis_idx], 2.0, 80.0))
        return GraspHint(axis=axis_name, width_mm=round(width, 2), clearance_ok=True)

    @staticmethod
    def _make_part_state(
        entry: VocabPartEntry,
        instance_id: int,
        pos_mm: np.ndarray,
        quat_xyzw: np.ndarray,
        color_role: int,
        color_hex: str,
        step_placed: int,
        grounded: bool,
        subassembly_id: str,
    ) -> AssemblyPartState:
        return AssemblyPartState(
            instance_id=instance_id,
            part_id=entry.part_id,
            vocab_index=entry.vocab_index,
            pos_mm=np.asarray(pos_mm, dtype=np.float32),
            quat_xyzw=np.asarray(quat_xyzw, dtype=np.float32),
            bbox_size_mm=entry.bbox_size_mm.copy(),
            color_role=color_role,
            color_hex=color_hex,
            is_folded=entry.is_folded,
            step_placed=step_placed,
            grounded=grounded,
            subassembly_id=subassembly_id,
            obb_center_offset_mm=entry.obb_center_offset_mm.copy(),
            collision_boxes_local=entry.collision_boxes_local,
        )

    @staticmethod
    def _local_collision_bounds(entry: VocabPartEntry) -> tuple[np.ndarray, np.ndarray]:
        """Return (lo_xyz, hi_xyz) of collision boxes in the part's local centroid frame."""
        if entry.collision_boxes_local:
            lo = np.min([c - 0.5 * sz for c, sz, _ in entry.collision_boxes_local], axis=0)
            hi = np.max([c + 0.5 * sz for c, sz, _ in entry.collision_boxes_local], axis=0)
            return lo.astype(np.float32), hi.astype(np.float32)
        half = 0.5 * entry.bbox_size_mm
        return (entry.obb_center_offset_mm - half).astype(np.float32), (entry.obb_center_offset_mm + half).astype(np.float32)

    @staticmethod
    def _collision_body_height_and_y_offset(entry: VocabPartEntry) -> tuple[float, float]:
        """Return (collision_height_mm, local_bottom_to_centroid_mm) from entry collision boxes."""
        lo, hi = Creator2AssemblyEngine._local_collision_bounds(entry)
        return float(hi[1] - lo[1]), float(-lo[1])

    def _top_stack_fallback_pose(
        self,
        parent_part: AssemblyPartState,
        child_entry: VocabPartEntry,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute flush rotated top-stack pose aligned with parent's local +Y normal."""
        return self._fallback_contact_poses(parent_part, child_entry)[0]

    def _fallback_contact_poses(
        self,
        parent_part: AssemblyPartState,
        child_entry: VocabPartEntry,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Compute flush local-frame contact poses along +Y, +X, -X, +Z, -Z faces."""
        parent_entry = self.vocab.get_by_index(parent_part.vocab_index)
        p_lo, p_hi = self._local_collision_bounds(parent_entry)
        c_lo, c_hi = self._local_collision_bounds(child_entry)
        R_p = quat_to_rotmat_np(parent_part.quat_xyzw)
        quat = parent_part.quat_xyzw.copy()

        # (axis_idx, sign): align child opposite face flush against parent face
        face_specs = [(1, 1.0), (0, 1.0), (0, -1.0), (2, 1.0), (2, -1.0)]
        poses: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for ax, sgn in face_specs:
            offset_local = np.zeros(3, dtype=np.float32)
            if sgn > 0:
                offset_local[ax] = float(p_hi[ax] - c_lo[ax])
            else:
                offset_local[ax] = float(p_lo[ax] - c_hi[ax])
            pos = (parent_part.pos_mm + R_p @ offset_local).astype(np.float32)
            app = (-sgn * R_p[:, ax]).astype(np.float32)
            poses.append((pos, quat.copy(), app))
        return poses

    def _predict_contact_poses_topk_detailed(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        parent_part: AssemblyPartState,
        parent_anchors: dict[str, torch.Tensor],
        child_anchors: dict[str, torch.Tensor],
        top_p_pairs: int = 4,
    ) -> list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
            int,
            int,
            tuple[int, int, int, int],
            float,
            float,
            np.ndarray,
        ]
    ]:
        """Decode Top-P pure-model contact poses + raw `(cos_t, sin_t, delta_i)` for bounded settling."""
        p_idx, c_idx, _scores, cos_sin, delta_mm, p_valid = (
            self.model.heads.contact_manifold.decode_topk_pairs(
                summary_token=summary_token,
                focus_feat=focus_feat,
                parent_anchor_pos_mm=parent_anchors["pos_mm"],
                parent_anchor_normal=parent_anchors["normal"],
                parent_anchor_type_logits=parent_anchors["type_logits"],
                parent_anchor_feat=parent_anchors["feat"],
                child_anchor_pos_mm=child_anchors["pos_mm"],
                child_anchor_normal=child_anchors["normal"],
                child_anchor_type_logits=child_anchors["type_logits"],
                child_anchor_feat=child_anchors["feat"],
                top_p=max(1, int(top_p_pairs)),
            )
        )
        scores_np = _scores.cpu().numpy()
        p_pos_all = parent_anchors["pos_mm"][0].cpu().numpy()
        p_nrm_all = parent_anchors["normal"][0].cpu().numpy()
        c_pos_all = child_anchors["pos_mm"][0].cpu().numpy()
        c_nrm_all = child_anchors["normal"][0].cpu().numpy()
        cs_np = cos_sin.cpu().numpy()
        delta_np = delta_mm.cpu().numpy()
        pv_np = p_valid.cpu().numpy()
        p_idx_list = p_idx.cpu().tolist()
        c_idx_list = c_idx.cpu().tolist()

        # Rank Top-P pairs by joint log-score: pair_logit + log(p_valid)
        order = sorted(
            range(len(p_idx_list)),
            key=lambda i: float(scores_np[i]) + float(np.log(max(float(pv_np[i]), 1e-4))),
            reverse=True,
        )

        results = []
        for i in order:
            p_a = int(p_idx_list[i])
            c_a = int(c_idx_list[i])
            delta_i = delta_np[i].astype(np.float32)
            cos_t = float(cs_np[i, 0])
            sin_t = float(cs_np[i, 1])
            child_pos, child_quat, approach = contact_manifold_to_world_pose(
                parent_pos_mm=parent_part.pos_mm,
                parent_quat_xyzw=parent_part.quat_xyzw,
                parent_anchor_pos_mm=p_pos_all[p_a],
                parent_anchor_normal=p_nrm_all[p_a],
                child_anchor_pos_mm=c_pos_all[c_a],
                child_anchor_normal=c_nrm_all[c_a],
                cos_theta=cos_t,
                sin_theta=sin_t,
                delta_mm=delta_i,
            )
            theta_bin = int(round(float(np.degrees(np.arctan2(sin_t, cos_t))) / 5.0)) % 72
            pose_bin = (
                theta_bin,
                int(round(float(delta_i[0]) * 10.0)),
                int(round(float(delta_i[1]) * 10.0)),
                int(round(float(delta_i[2]) * 10.0)),
            )
            results.append(
                (
                    child_pos,
                    child_quat,
                    approach,
                    float(pv_np[i]),
                    float(np.linalg.norm(delta_i)),
                    p_a,
                    c_a,
                    pose_bin,
                    cos_t,
                    sin_t,
                    delta_i,
                )
            )
        return results

    def _predict_contact_poses_topk(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        parent_part: AssemblyPartState,
        parent_anchors: dict[str, torch.Tensor],
        child_anchors: dict[str, torch.Tensor],
        top_p_pairs: int = 4,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, int, tuple[int, int, int, int]]]:
        """Decode Top-P pure-model contact poses in a single vectorized pass over `pair_logits`."""
        return [
            row[:8]
            for row in self._predict_contact_poses_topk_detailed(
                summary_token=summary_token,
                focus_feat=focus_feat,
                parent_part=parent_part,
                parent_anchors=parent_anchors,
                child_anchors=child_anchors,
                top_p_pairs=top_p_pairs,
            )
        ]

    def settle_contact_pose(
        self,
        *,
        parent_part: AssemblyPartState,
        parent_anchors: dict[str, torch.Tensor],
        child_entry: VocabPartEntry,
        child_anchors: dict[str, torch.Tensor],
        p_a: int,
        c_a: int,
        cos_t: float,
        sin_t: float,
        delta_mm: np.ndarray,
        parts: list[AssemblyPartState],
        step_id: int,
        color_role: int,
        color_hex: str,
        subassembly_id: str,
        max_angle_deg: float = 5.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, float] | None:
        """Bounded local mechanical compliance settling strictly around the model's chosen port & angle.

        Mimics passive wrist/finger compliance during insertion: NEVER changes parent part, child part,
        or port pair `(p_a, c_a)`, and NEVER rotates beyond `max_angle_deg` from the predicted angle.
        """
        max_ang = max(0.0, float(max_angle_deg))
        p_pos = parent_anchors["pos_mm"][0, p_a].cpu().numpy()
        p_nrm = parent_anchors["normal"][0, p_a].cpu().numpy()
        c_pos = child_anchors["pos_mm"][0, c_a].cpu().numpy()
        c_nrm = child_anchors["normal"][0, c_a].cpu().numpy()
        theta = float(np.arctan2(sin_t, cos_t))
        zero_d = np.zeros(3, dtype=np.float32)

        # Ordered strictly bounded probes: (candidate_theta_rad, shift_deg, candidate_delta)
        probes: list[tuple[float, float, np.ndarray]] = []
        if float(np.linalg.norm(delta_mm)) > 1e-4:
            probes.append((theta, 0.0, zero_d))

        if max_ang > 0.0:
            nearest_90 = round(theta / (0.5 * np.pi)) * (0.5 * np.pi)
            diff_90_deg = abs(
                float(np.degrees(np.arctan2(np.sin(nearest_90 - theta), np.cos(nearest_90 - theta))))
            )
            if 1e-4 < diff_90_deg <= max_ang:
                probes.append((float(nearest_90), diff_90_deg, zero_d))
            for off_deg in (1.0, -1.0, 2.5, -2.5, 5.0, -5.0):
                if abs(off_deg) <= max_ang + 1e-6:
                    probes.append((theta + float(np.radians(off_deg)), abs(off_deg), zero_d))

        for cand_theta, shift_deg, cand_d in probes:
            pos_s, quat_s, app_s = contact_manifold_to_world_pose(
                parent_pos_mm=parent_part.pos_mm,
                parent_quat_xyzw=parent_part.quat_xyzw,
                parent_anchor_pos_mm=p_pos,
                parent_anchor_normal=p_nrm,
                child_anchor_pos_mm=c_pos,
                child_anchor_normal=c_nrm,
                cos_theta=float(np.cos(cand_theta)),
                sin_theta=float(np.sin(cand_theta)),
                delta_mm=cand_d,
            )
            cand_part = self._make_part_state(
                entry=child_entry,
                instance_id=step_id,
                pos_mm=pos_s,
                quat_xyzw=quat_s,
                color_role=color_role,
                color_hex=color_hex,
                step_placed=step_id,
                grounded=False,
                subassembly_id=subassembly_id,
            )
            chk = self.verifier.check_placement(cand_part, parts)
            if chk.valid:
                return pos_s, quat_s, app_s, chk, float(shift_deg)
        return None

    def _predict_contact_pose(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        parent_part: AssemblyPartState,
        parent_anchors: dict[str, torch.Tensor],
        child_anchors: dict[str, torch.Tensor],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """2-stage anchor-conditioned Top-1 contact manifold prediction."""
        pos, quat, approach, p_valid, _dnorm, _pa, _ca, _pbin = self._predict_contact_poses_topk(
            summary_token=summary_token,
            focus_feat=focus_feat,
            parent_part=parent_part,
            parent_anchors=parent_anchors,
            child_anchors=child_anchors,
            top_p_pairs=1,
        )[0]
        return pos, quat, approach, p_valid

    @torch.no_grad()
    def step_build(
        self,
        parts: list[AssemblyPartState],
        step_id: int,
        cached_pyramid: CachedVisionPyramid | None = None,
        current_render_pyramid: CachedVisionPyramid | None = None,
        camera_params: torch.Tensor | None = None,
        current_camera_params: torch.Tensor | None = None,
        num_loops: int = 1,
        top_k_candidates: int = 4,
        subassembly_id: str = "root",
        focus_hint_idx: int | None = None,
        force_op: str | None = None,
        allow_fallback: bool = True,
        prefer_model_pose: bool = False,
        top_f_focus: int = 2,
        top_p_pairs: int = 4,
        failed_actions: set[tuple] | None = None,
        enable_compliance_settling: bool = True,
        settling_max_angle_deg: float = 5.0,
    ) -> tuple[AssemblyActionIR | None, tuple[float, float, float]]:
        """Execute a single verified decision step supporting ADD/MERGE/REPLACE/DELETE/FOLD."""
        self.last_placement_source = None
        self.last_step_diagnostics = {
            "model_candidates_tried": 0,
            "skipped_failed_memory": 0,
            "settled_accepts": 0,
            "settled_angle_shift_deg": None,
            "reject_penetration": 0,
            "reject_penetration_delta_gt_0p1mm": 0,
            "reject_floating": 0,
            "reject_below_ground": 0,
            "model_delta_mm_samples": [],
            "accepted_focus_rank": None,
            "accepted_vocab_rank": None,
            "accepted_pair_rank": None,
        }
        if len(self.vocab) == 0:
            raise ValueError("DynamicPartVocab is empty; register at least one 3D part first.")

        e_vocab = self.vocab.e_vocab.to(self.device)
        adj = self.verifier.build_contact_graph(parts)

        # Model-driven seed placement when scene is empty (respects reference image / mode / style)
        if len(parts) == 0:
            empty_ctx = build_multiscale_context(
                parts=[],
                e_vocab=e_vocab,
                adjacency={},
                max_local_parts=self.model.cfg.backbone.max_local_parts,
                num_global_blocks=self.model.cfg.backbone.num_global_blocks,
                current_step=step_id,
                device=self.device,
            )
            seed_out = self.model.forward_step(
                macro_e_part=empty_ctx.macro_e_part,
                macro_meta=empty_ctx.macro_meta,
                macro_mask=empty_ctx.macro_mask,
                local_e_part=empty_ctx.local_e_part,
                local_meta=empty_ctx.local_meta,
                local_pos_mm=empty_ctx.local_pos_mm,
                local_quat_xyzw=empty_ctx.local_quat_xyzw,
                local_mask=empty_ctx.local_mask,
                e_vocab=e_vocab,
                cached_pyramid=cached_pyramid,
                current_render_pyramid=current_render_pyramid,
                camera_params=camera_params,
                current_camera_params=current_camera_params,
                num_loops=num_loops,
            )
            seed_vidx = int(torch.argmax(seed_out.actions.vocab_logits[0]).item())
            seed_entry = self.vocab.get_by_index(seed_vidx)
            color_idx = int(torch.argmax(seed_out.actions.color_logits[0]).item())
            color_hex = SEMANTIC_ROLE_COLORS[SEMANTIC_COLOR_ROLES[color_idx]]
            _, bottom_to_centroid = self._collision_body_height_and_y_offset(seed_entry)
            pos = np.array([0.0, bottom_to_centroid, 0.0], dtype=np.float32)
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            seed_part = self._make_part_state(
                entry=seed_entry,
                instance_id=step_id,
                pos_mm=pos,
                quat_xyzw=quat,
                color_role=color_idx,
                color_hex=color_hex,
                step_placed=step_id,
                grounded=True,
                subassembly_id=subassembly_id,
            )
            parts.append(seed_part)
            critic = tuple(float(x) for x in seed_out.actions.critic_scores[0].cpu().tolist())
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
            return ir, critic

        active_focus = focus_hint_idx if (focus_hint_idx is not None and 0 <= focus_hint_idx < len(parts)) else len(parts) - 1
        ctx = build_multiscale_context(
            parts=parts,
            e_vocab=e_vocab,
            adjacency=adj,
            focus_idx=active_focus,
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
            camera_params=camera_params,
            current_camera_params=current_camera_params,
            num_loops=num_loops,
        )

        # Full focus pointer across [64 global macro-blocks | <=256 local parts]:
        # If the model focuses on a valid out-of-window macro-block, jump local window there!
        n_macro = self.model.cfg.backbone.num_global_blocks
        best_global_slot = int(torch.argmax(out.actions.focus_logits[0]).item())
        if best_global_slot < n_macro and best_global_slot < len(ctx.macro_clusters):
            cluster_indices = ctx.macro_clusters[best_global_slot]
            if len(cluster_indices) > 0:
                cl_pts = np.stack([parts[int(i)].pos_mm for i in cluster_indices], axis=0)
                cl_center = cl_pts.mean(axis=0)
                nearest_in_cl = int(cluster_indices[int(np.argmin(np.linalg.norm(cl_pts - cl_center, axis=1)))])
                ctx = build_multiscale_context(
                    parts=parts,
                    e_vocab=e_vocab,
                    adjacency=adj,
                    focus_idx=nearest_in_cl,
                    max_local_parts=self.model.cfg.backbone.max_local_parts,
                    num_global_blocks=n_macro,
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
                    camera_params=camera_params,
                    current_camera_params=current_camera_params,
                    num_loops=num_loops,
                )

        critic = tuple(float(x) for x in out.actions.critic_scores[0].cpu().tolist())

        local_focus_logits = out.actions.focus_logits[0, n_macro : n_macro + len(ctx.local_indices)]
        local_slot = int(torch.argmax(local_focus_logits).item())
        parent_scene_idx = int(ctx.local_indices[local_slot])
        parent_part = parts[parent_scene_idx]

        # Select operation & semantic color
        op_idx = int(torch.argmax(out.actions.op_logits[0]).item())
        op_name = force_op if force_op in ASSEMBLY_OPS else ASSEMBLY_OPS[op_idx]
        color_idx = int(torch.argmax(out.actions.color_logits[0]).item())
        color_role_name = SEMANTIC_COLOR_ROLES[color_idx]
        color_hex = SEMANTIC_ROLE_COLORS[color_role_name]

        # 1. Handle FOLD (3D BPE recursive folding of connected local cluster around parent_part)
        if op_name == "FOLD" and len(parts) >= 2:
            cluster_idxs = [parent_scene_idx]
            for nbr_idx, _ in adj.get(parent_scene_idx, ()):
                if nbr_idx not in cluster_idxs and len(cluster_idxs) < 6:
                    cluster_idxs.append(nbr_idx)
            cluster_parts = [parts[i] for i in cluster_idxs]
            if len(cluster_parts) >= 2 and self.verifier.verify_subassembly_rigid(cluster_parts):
                sub_id = f"folded_sub_{step_id}"
                sub_specs = [
                    {
                        "part_id": p.part_id,
                        "pos_mm": p.pos_mm,
                        "quat_xyzw": p.quat_xyzw,
                        "color": p.color_hex,
                    }
                    for p in cluster_parts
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
                    depends_on=[p.step_placed for p in cluster_parts],
                )
                self.action_queue.push(ir)
                return ir, critic

        # 2. Handle DELETE (only if remaining structure stays connected & valid)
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

        vocab_logits = out.actions.vocab_logits[0]
        k = min(top_k_candidates, len(self.vocab))
        top_vocab_indices = torch.topk(vocab_logits, k=k).indices.cpu().tolist()

        # 3. Handle REPLACE (swap parent_part in-place while preserving zero penetration & connectivity)
        if op_name == "REPLACE":
            for cand_vidx in top_vocab_indices:
                child_entry = self.vocab.get_by_index(cand_vidx)
                cand_part = self._make_part_state(
                    entry=child_entry,
                    instance_id=step_id,
                    pos_mm=parent_part.pos_mm.copy(),
                    quat_xyzw=parent_part.quat_xyzw.copy(),
                    color_role=color_idx,
                    color_hex=color_hex,
                    step_placed=step_id,
                    grounded=parent_part.grounded,
                    subassembly_id=parent_part.subassembly_id,
                )
                check = self.verifier.check_placement(cand_part, parts, ignore_indices={parent_scene_idx})
                if check.valid:
                    trial = list(parts)
                    cand_part.grounded = check.grounded
                    trial[parent_scene_idx] = cand_part
                    metrics = self.verifier.evaluate_assembly(trial)
                    if metrics.zero_penetration and (len(trial) == 1 or metrics.single_connected):
                        parts[parent_scene_idx] = cand_part
                        ir = AssemblyActionIR(
                            step_id=step_id,
                            subassembly_id=cand_part.subassembly_id,
                            op="REPLACE",
                            part_id=cand_part.part_id,
                            color=color_hex,
                            target_pose_mm_quat=[float(x) for x in cand_part.pos_mm] + [float(x) for x in cand_part.quat_xyzw],
                            approach_vec=[0.0, -1.0, 0.0],
                            n_support=max(len(check.support_indices), 1 if check.grounded else 0),
                            press_force_n=10.0,
                            grasp_hint=self._compute_grasp_hint(cand_part.bbox_size_mm),
                            depends_on=[parent_part.step_placed],
                        )
                        self.action_queue.push(ir)
                        return ir, critic

        # 4. Handle MERGE (consolidate parent_part + adjacent co-aligned neighbor into 1 larger part)
        if op_name == "MERGE" and len(parts) >= 2:
            nbrs = [nbr_i for nbr_i, _ in adj.get(parent_scene_idx, ())]
            for nbr_idx in nbrs:
                nbr_part = parts[nbr_idx]
                merged_center = (0.5 * (parent_part.pos_mm + nbr_part.pos_mm)).astype(np.float32)
                ignore_set = {parent_scene_idx, nbr_idx}
                for cand_vidx in top_vocab_indices:
                    child_entry = self.vocab.get_by_index(cand_vidx)
                    cand_part = self._make_part_state(
                        entry=child_entry,
                        instance_id=step_id,
                        pos_mm=merged_center,
                        quat_xyzw=parent_part.quat_xyzw.copy(),
                        color_role=color_idx,
                        color_hex=color_hex,
                        step_placed=step_id,
                        grounded=parent_part.grounded or nbr_part.grounded,
                        subassembly_id=parent_part.subassembly_id,
                    )
                    check = self.verifier.check_placement(cand_part, parts, ignore_indices=ignore_set)
                    if check.valid:
                        trial = [p for i, p in enumerate(parts) if i not in ignore_set]
                        cand_part.grounded = check.grounded
                        trial.append(cand_part)
                        metrics = self.verifier.evaluate_assembly(trial)
                        if metrics.zero_penetration and (len(trial) == 1 or metrics.single_connected):
                            for rm_idx in sorted(ignore_set, reverse=True):
                                parts.pop(rm_idx)
                            parts.append(cand_part)
                            ir = AssemblyActionIR(
                                step_id=step_id,
                                subassembly_id=cand_part.subassembly_id,
                                op="MERGE",
                                part_id=cand_part.part_id,
                                color=color_hex,
                                target_pose_mm_quat=[float(x) for x in cand_part.pos_mm] + [float(x) for x in cand_part.quat_xyzw],
                                approach_vec=[0.0, -1.0, 0.0],
                                n_support=max(len(check.support_indices), 1 if check.grounded else 0),
                                press_force_n=10.0,
                                grasp_hint=self._compute_grasp_hint(cand_part.bbox_size_mm),
                                depends_on=[parent_part.step_placed, nbr_part.step_placed],
                            )
                            self.action_queue.push(ir)
                            return ir, critic

        # 5. ADD (default or fallback): pure-model Top-F focus x Top-K vocab x Top-P port-pair search
        diag = self.last_step_diagnostics
        f_k = max(1, min(int(top_f_focus), len(ctx.local_indices)))
        top_focus_slots = torch.topk(local_focus_logits, k=f_k).indices.cpu().tolist()
        p_k = max(1, int(top_p_pairs))

        def _commit_valid(
            child_entry: VocabPartEntry,
            c_idx: int,
            c_hex: str,
            src_name: str,
            pos_try: np.ndarray,
            quat_try: np.ndarray,
            app_try: np.ndarray,
            check,
            f_rank: int | None = None,
            v_rank: int | None = None,
            p_rank: int | None = None,
        ) -> tuple[AssemblyActionIR, tuple[float, float, float]]:
            cand_part = self._make_part_state(
                entry=child_entry,
                instance_id=step_id,
                pos_mm=pos_try,
                quat_xyzw=quat_try,
                color_role=c_idx,
                color_hex=c_hex,
                step_placed=step_id,
                grounded=check.grounded,
                subassembly_id=subassembly_id,
            )
            parts.append(cand_part)
            self.last_placement_source = src_name
            diag["accepted_focus_rank"] = f_rank
            diag["accepted_vocab_rank"] = v_rank
            diag["accepted_pair_rank"] = p_rank
            deps = [parts[i].step_placed for i in check.support_indices]
            ir = AssemblyActionIR(
                step_id=step_id,
                subassembly_id=subassembly_id,
                op="PLACE",
                part_id=cand_part.part_id,
                color=c_hex,
                target_pose_mm_quat=[float(x) for x in pos_try] + [float(x) for x in quat_try],
                approach_vec=[float(x) for x in app_try],
                n_support=max(len(check.support_indices), 1 if check.grounded else 0),
                press_force_n=10.0,
                grasp_hint=self._compute_grasp_hint(cand_part.bbox_size_mm),
                depends_on=deps,
            )
            self.action_queue.push(ir)
            return ir, critic

        # Prepare per-focus candidate metadata (reuse top-1 vocab/color; re-query vocab_color only if needed)
        focus_bundles: list[tuple[int, AssemblyPartState, torch.Tensor, list[int], int, str]] = []
        for f_rank, f_slot in enumerate(top_focus_slots):
            f_slot_i = int(f_slot)
            p_part_f = parts[int(ctx.local_indices[f_slot_i])]
            f_feat_f = out.backbone.local_tokens[:, f_slot_i]
            if f_rank == 0:
                v_indices_f = top_vocab_indices
                c_idx_f = color_idx
                c_hex_f = color_hex
            else:
                _, v_lg_f, c_lg_f = self.model.heads.vocab_color(
                    out.backbone.summary_token, f_feat_f, e_vocab=e_vocab
                )
                v_indices_f = torch.topk(v_lg_f[0], k=k).indices.cpu().tolist()
                c_idx_f = int(torch.argmax(c_lg_f[0]).item())
                c_hex_f = SEMANTIC_ROLE_COLORS[SEMANTIC_COLOR_ROLES[c_idx_f]]
            focus_bundles.append((f_rank, p_part_f, f_feat_f, v_indices_f, c_idx_f, c_hex_f))

        # Legacy connector-first path ONLY when allow_fallback=True and prefer_model_pose=False
        if allow_fallback and not prefer_model_pose and self.vocab.connector is not None:
            f_rank, p_part_0, _, v_indices_0, c_idx_0, c_hex_0 = focus_bundles[0]
            for v_rank, cand_vidx in enumerate(v_indices_0):
                child_entry = self.vocab.get_by_index(cand_vidx)
                proposed = self.connector_pose(p_part_0, child_entry)
                if proposed is None:
                    continue
                pos_c, quat_c, app_c = proposed
                cand_part = self._make_part_state(
                    entry=child_entry,
                    instance_id=step_id,
                    pos_mm=pos_c,
                    quat_xyzw=quat_c,
                    color_role=c_idx_0,
                    color_hex=c_hex_0,
                    step_placed=step_id,
                    grounded=False,
                    subassembly_id=subassembly_id,
                )
                check = self.verifier.check_placement(cand_part, parts)
                if check.valid:
                    return _commit_valid(
                        child_entry, c_idx_0, c_hex_0, "connector_align", pos_c, quat_c, app_c,
                        check, f_rank=f_rank, v_rank=v_rank, p_rank=None,
                    )

        # Pass 1: 100% pure-model Top-F focus x Top-K vocab x Top-P port-pair decoding
        for f_rank, p_part_f, f_feat_f, v_indices_f, c_idx_f, c_hex_f in focus_bundles:
            parent_anchors_f = self._pack_anchors(p_part_f.vocab_index)
            for v_rank, cand_vidx in enumerate(v_indices_f):
                child_entry = self.vocab.get_by_index(cand_vidx)
                child_anchors = self._pack_anchors(cand_vidx)
                proposals = self._predict_contact_poses_topk_detailed(
                    summary_token=out.backbone.summary_token,
                    focus_feat=f_feat_f,
                    parent_part=p_part_f,
                    parent_anchors=parent_anchors_f,
                    child_anchors=child_anchors,
                    top_p_pairs=p_k,
                )
                for p_rank, (
                    pos_try,
                    quat_try,
                    app_try,
                    _pv,
                    dnorm_mm,
                    pa_i,
                    ca_i,
                    pose_bin,
                    cos_t,
                    sin_t,
                    delta_i,
                ) in enumerate(proposals):
                    action_key = (int(p_part_f.instance_id), int(cand_vidx), int(pa_i), int(ca_i), pose_bin)
                    if failed_actions is not None and action_key in failed_actions:
                        diag["skipped_failed_memory"] = int(diag["skipped_failed_memory"]) + 1
                        continue
                    diag["model_candidates_tried"] = int(diag["model_candidates_tried"]) + 1
                    diag["model_delta_mm_samples"].append(float(dnorm_mm))
                    cand_part = self._make_part_state(
                        entry=child_entry,
                        instance_id=step_id,
                        pos_mm=pos_try,
                        quat_xyzw=quat_try,
                        color_role=c_idx_f,
                        color_hex=c_hex_f,
                        step_placed=step_id,
                        grounded=False,
                        subassembly_id=subassembly_id,
                    )
                    check = self.verifier.check_placement(cand_part, parts)
                    if check.valid:
                        return _commit_valid(
                            child_entry, c_idx_f, c_hex_f, "model_contact",
                            pos_try, quat_try, app_try, check,
                            f_rank=f_rank, v_rank=v_rank, p_rank=p_rank,
                        )
                    if enable_compliance_settling and check.reason.startswith("penetration"):
                        settled = self.settle_contact_pose(
                            parent_part=p_part_f,
                            parent_anchors=parent_anchors_f,
                            child_entry=child_entry,
                            child_anchors=child_anchors,
                            p_a=pa_i,
                            c_a=ca_i,
                            cos_t=cos_t,
                            sin_t=sin_t,
                            delta_mm=delta_i,
                            parts=parts,
                            step_id=step_id,
                            color_role=c_idx_f,
                            color_hex=c_hex_f,
                            subassembly_id=subassembly_id,
                            max_angle_deg=settling_max_angle_deg,
                        )
                        if settled is not None:
                            pos_s, quat_s, app_s, chk_s, shift_deg = settled
                            diag["settled_accepts"] = int(diag["settled_accepts"]) + 1
                            diag["settled_angle_shift_deg"] = float(shift_deg)
                            return _commit_valid(
                                child_entry, c_idx_f, c_hex_f, "model_contact_settled",
                                pos_s, quat_s, app_s, chk_s,
                                f_rank=f_rank, v_rank=v_rank, p_rank=p_rank,
                            )
                    if failed_actions is not None:
                        failed_actions.add(action_key)
                    if check.reason.startswith("below_ground_plane"):
                        diag["reject_below_ground"] = int(diag["reject_below_ground"]) + 1
                    elif check.reason.startswith("penetration"):
                        diag["reject_penetration"] = int(diag["reject_penetration"]) + 1
                        if dnorm_mm > 0.1:
                            diag["reject_penetration_delta_gt_0p1mm"] = (
                                int(diag["reject_penetration_delta_gt_0p1mm"]) + 1
                            )
                    else:
                        diag["reject_floating"] = int(diag["reject_floating"]) + 1

        # Pass 2: Rule-based / connector fallback (strictly disabled when allow_fallback=False)
        if allow_fallback:
            for f_rank, p_part_f, _, v_indices_f, c_idx_f, c_hex_f in focus_bundles:
                for v_rank, cand_vidx in enumerate(v_indices_f):
                    child_entry = self.vocab.get_by_index(cand_vidx)
                    fb_poses: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
                    if prefer_model_pose and self.vocab.connector is not None:
                        proposed = self.connector_pose(p_part_f, child_entry)
                        if proposed is not None:
                            fb_poses.append(("connector_align", *proposed))
                    for pos_fb, quat_fb, app_fb in self._fallback_contact_poses(p_part_f, child_entry):
                        fb_poses.append(("fallback_face", pos_fb, quat_fb, app_fb))
                    for src_name, pos_try, quat_try, app_try in fb_poses:
                        cand_part = self._make_part_state(
                            entry=child_entry,
                            instance_id=step_id,
                            pos_mm=pos_try,
                            quat_xyzw=quat_try,
                            color_role=c_idx_f,
                            color_hex=c_hex_f,
                            step_placed=step_id,
                            grounded=False,
                            subassembly_id=subassembly_id,
                        )
                        check = self.verifier.check_placement(cand_part, parts)
                        if check.valid:
                            return _commit_valid(
                                child_entry, c_idx_f, c_hex_f, src_name,
                                pos_try, quat_try, app_try, check,
                                f_rank=f_rank, v_rank=v_rank, p_rank=None,
                            )

        return None, critic

    @torch.no_grad()
    def step_build_speculative(
        self,
        parts: list[AssemblyPartState],
        start_step_id: int,
        cached_pyramid: CachedVisionPyramid | None = None,
        num_loops: int = 1,
        subassembly_id: str = "root",
    ) -> tuple[list[AssemblyActionIR], tuple[float, float, float]]:
        """MTP k=2 speculative parallel drafting: draft current + future steps, verify sequentially.

        Runs ONE backbone forward pass; commits the primary step and greedily verifies
        up to k=2 MTP lookahead `ADD` steps against the deterministic 0.05 mm PhysicsVerifier.
        """
        emitted: list[AssemblyActionIR] = []
        if len(parts) == 0:
            ir, critic = self.step_build(
                parts=parts,
                step_id=start_step_id,
                cached_pyramid=cached_pyramid,
                num_loops=num_loops,
                subassembly_id=subassembly_id,
            )
            if ir is not None:
                emitted.append(ir)
            return emitted, critic

        e_vocab = self.vocab.e_vocab.to(self.device)
        adj = self.verifier.build_contact_graph(parts)
        ctx = build_multiscale_context(
            parts=parts,
            e_vocab=e_vocab,
            adjacency=adj,
            focus_idx=len(parts) - 1,
            max_local_parts=self.model.cfg.backbone.max_local_parts,
            num_global_blocks=self.model.cfg.backbone.num_global_blocks,
            current_step=start_step_id,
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
            num_loops=num_loops,
        )
        critic = tuple(float(x) for x in out.actions.critic_scores[0].cpu().tolist())

        # Primary step via standard verified step_build
        ir0, critic = self.step_build(
            parts=parts,
            step_id=start_step_id,
            cached_pyramid=cached_pyramid,
            num_loops=num_loops,
            subassembly_id=subassembly_id,
        )
        if ir0 is None:
            return emitted, critic
        emitted.append(ir0)

        # Speculative verify up to k MTP lookahead steps when predicted op is ADD
        mtp = out.actions.mtp
        if mtp.vocab_logits is None:
            return emitted, critic

        for k_idx in range(mtp.op_logits.shape[1]):
            op_k = ASSEMBLY_OPS[int(torch.argmax(mtp.op_logits[0, k_idx]).item())]
            if op_k != "ADD":
                break
            v_idx = int(torch.argmax(mtp.vocab_logits[0, k_idx]).item())
            c_idx = int(torch.argmax(mtp.color_logits[0, k_idx]).item())
            c_hex = SEMANTIC_ROLE_COLORS[SEMANTIC_COLOR_ROLES[c_idx]]
            child_entry = self.vocab.get_by_index(v_idx)
            anchor_parent = parts[-1]
            pos_try, quat_try, app_try = self._top_stack_fallback_pose(anchor_parent, child_entry)
            step_k = start_step_id + len(emitted)
            cand_part = self._make_part_state(
                entry=child_entry,
                instance_id=step_k,
                pos_mm=pos_try,
                quat_xyzw=quat_try,
                color_role=c_idx,
                color_hex=c_hex,
                step_placed=step_k,
                grounded=False,
                subassembly_id=subassembly_id,
            )
            check = self.verifier.check_placement(cand_part, parts)
            if not check.valid:
                break
            cand_part.grounded = check.grounded
            parts.append(cand_part)
            deps = [parts[i].step_placed for i in check.support_indices]
            ir_k = AssemblyActionIR(
                step_id=step_k,
                subassembly_id=subassembly_id,
                op="PLACE",
                part_id=cand_part.part_id,
                color=c_hex,
                target_pose_mm_quat=[float(x) for x in pos_try] + [float(x) for x in quat_try],
                approach_vec=[float(x) for x in app_try],
                n_support=max(len(check.support_indices), 1 if check.grounded else 0),
                press_force_n=10.0,
                grasp_hint=self._compute_grasp_hint(cand_part.bbox_size_mm),
                depends_on=deps,
            )
            self.action_queue.push(ir_k)
            emitted.append(ir_k)

        return emitted, critic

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
