"""System 1 (fast build) & System 2 (Critic-guided slow refinement) 3D Assembly Engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from creator_base import rollout_trace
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
        inference_backend: Any | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.vocab = vocab
        self.verifier = verifier or PhysicsVerifier(model.cfg.verifier)
        if self.vocab.connector is not None:
            self.verifier.bind_connector_vocab(self.vocab)
        self.inference_backend = inference_backend
        self.action_queue = AsyncAssemblyQueue()
        self.last_placement_source: str | None = None
        self.last_step_diagnostics: dict[str, object] = {}

    def _run_forward_step(self, **kwargs):
        """Dispatch single-step forward to pluggable ORT backend when attached & compatible, else PyTorch."""
        cached_pyr = kwargs.get("cached_pyramid")
        single_view_ok = cached_pyr is None or int(cached_pyr.feat_40x40.shape[1]) == 1
        if (
            self.inference_backend is not None
            and kwargs.get("current_render_pyramid") is None
            and single_view_ok
        ):
            out = self.inference_backend.forward_step(device=self.device, **kwargs)
            self.last_step_diagnostics["backend_timings_ms"] = dict(
                getattr(self.inference_backend, "last_timings_ms", {})
            )
            return out
        return self.model.forward_step(**kwargs)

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

    @staticmethod
    def _pilot_ports_compatible(port_a: dict, port_b: dict) -> bool:
        """Pure-geometry Pilot port role/kind/width compatibility check (no part IDs, no Embree import)."""
        ra = int(port_a.get("role", 0))
        rb = int(port_b.get("role", 0))
        if ra in (1, 2) and rb in (1, 2):
            return ra != rb
        a, b = port_a, port_b
        if ra == 3:
            a, b = b, a
            ra, rb = rb, ra
        if ra not in (4, 5) or rb != 3:
            return False
        ka = str(a.get("kind") or "")
        kb = str(b.get("kind") or "")
        expected_bore = {"pin": "round_bore", "axle": "cross_bore"}.get(ka)
        if not expected_bore:
            return True  # Unresolved shaft kind -> never falsely penalize
        if kb == "unknown_bore" or not kb:
            return True  # Unresolved bore kind -> keep eligible
        if kb != expected_bore:
            return False
        wa = float(a.get("width", float("nan")))
        wb = float(b.get("section_width", float("nan")))
        if np.isfinite(wa) and np.isfinite(wb):
            return abs(wa - wb) <= 0.4
        return True

    @staticmethod
    def _mark_port_occupied(
        occupied_ports: set[tuple[int, int]] | None,
        instance_id: int,
        entry: VocabPartEntry,
        port_idx: int,
    ) -> None:
        """Record an explicitly used `(instance_id, port_idx)` plus any exact co-located axial twin."""
        if occupied_ports is None or port_idx < 0:
            return
        inst = int(instance_id)
        p_idx = int(port_idx)
        occupied_ports.add((inst, p_idx))
        pos_all = entry.active_anchors()[0]
        n_ports = int(pos_all.shape[0])
        if 0 <= p_idx < n_ports:
            p0 = pos_all[p_idx].detach().cpu().numpy().astype(np.float64)
            pts = pos_all.detach().cpu().numpy().astype(np.float64)
            dists = np.linalg.norm(pts - p0[None, :], axis=1)
            for j in np.flatnonzero(dists < 1e-3):
                occupied_ports.add((inst, int(j)))

    @staticmethod
    def _encode_pilot_port_arrays(ports: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode Pilot port list into vectorized `(roles, kind_codes, widths)` arrays in O(N)."""
        n = len(ports)
        roles = np.zeros(n, dtype=np.int8)
        kinds = np.zeros(n, dtype=np.int8)
        widths = np.full(n, np.nan, dtype=np.float32)
        kind_map = {
            "round_bore": 1,
            "cross_bore": 2,
            "unknown_bore": 3,
            "pin": 4,
            "axle": 5,
        }
        for i, p in enumerate(ports):
            r = int(p.get("role", 0))
            roles[i] = r
            kinds[i] = kind_map.get(str(p.get("kind") or ""), 0)
            w = p.get("section_width", np.nan) if r == 3 else p.get("width", np.nan)
            try:
                widths[i] = float(w)
            except (TypeError, ValueError):
                widths[i] = np.nan
        return roles, kinds, widths

    @classmethod
    def _build_pair_bias(
        cls,
        parent_entry: VocabPartEntry,
        child_entry: VocabPartEntry,
        parent_instance_id: int,
        occupied_ports: set[tuple[int, int]] | None,
        occupied_port_penalty: float,
        incompatible_pair_penalty: float,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, np.ndarray | None, np.ndarray | None]:
        """Build soft additive logit bias `[Np, Nc]` deprioritizing occupied & incompatible port pairs.

        Vectorized over `[Np, Nc]` so large baseplates (700+ ports) execute in sub-millisecond time.
        Never hard-masks ports to `-inf` so valid fallback or multi-contact geometries remain reachable.
        """
        n_p = int(parent_entry.active_anchors()[0].shape[0])
        n_c = int(child_entry.active_anchors()[0].shape[0])
        occ_mask: np.ndarray | None = None
        compat_mask: np.ndarray | None = None
        bias_np: np.ndarray | None = None

        if occupied_ports:
            occ_idx = [
                p_i
                for p_i in range(n_p)
                if (int(parent_instance_id), p_i) in occupied_ports
            ]
            if occ_idx:
                occ_mask = np.zeros(n_p, dtype=bool)
                occ_mask[occ_idx] = True
                if occupied_port_penalty > 0.0:
                    bias_np = np.zeros((n_p, n_c), dtype=np.float32)
                    bias_np[occ_mask, :] -= float(occupied_port_penalty)

        if len(parent_entry.ports) == n_p and len(child_entry.ports) == n_c and n_p > 0 and n_c > 0:
            rp, kp, wp = cls._encode_pilot_port_arrays(parent_entry.ports)
            rc, kc, wc = cls._encode_pilot_port_arrays(child_entry.ports)
            ra, rb = rp[:, None], rc[None, :]
            ka, kb = kp[:, None], kc[None, :]
            wa, wb = wp[:, None], wc[None, :]

            stud_recv = ((ra == 1) & (rb == 2)) | ((ra == 2) & (rb == 1))
            width_ok = (~np.isfinite(wa)) | (~np.isfinite(wb)) | (np.abs(wa - wb) <= 0.4)

            # Shaft (parent role 4/5) <-> Bore (child role 3)
            sb_ab = (
                ((ra == 4) | (ra == 5))
                & (rb == 3)
                & width_ok
                & (
                    ((ka != 4) & (ka != 5))
                    | (kb == 0)
                    | (kb == 3)
                    | ((ka == 4) & (kb == 1))
                    | ((ka == 5) & (kb == 2))
                )
            )
            # Bore (parent role 3) <-> Shaft (child role 4/5)
            sb_ba = (
                (ra == 3)
                & ((rb == 4) | (rb == 5))
                & width_ok
                & (
                    ((kb != 4) & (kb != 5))
                    | (ka == 0)
                    | (ka == 3)
                    | ((kb == 4) & (ka == 1))
                    | ((kb == 5) & (ka == 2))
                )
            )
            compat_mask = stud_recv | sb_ab | sb_ba
            if incompatible_pair_penalty > 0.0 and not bool(compat_mask.all()):
                if bias_np is None:
                    bias_np = np.zeros((n_p, n_c), dtype=np.float32)
                bias_np[~compat_mask] -= float(incompatible_pair_penalty)

        bias_t = torch.from_numpy(bias_np).to(device=device) if bias_np is not None else None
        return bias_t, occ_mask, compat_mask

    def _verify_compatible_contact(
        self,
        cand_part: AssemblyPartState,
        child_entry: VocabPartEntry,
        parts: list[AssemblyPartState],
        support_indices: list[int],
        *,
        parent_part_ref: AssemblyPartState | None = None,
        parent_port_idx: int | None = None,
        child_port_idx: int | None = None,
        max_center_dist_mm: float = 0.35,
        min_axis_cos: float = 0.985,
    ) -> bool:
        """Verify that a physically valid placement forms a spatially aligned compatible mechanical connection.

        Returns False for any non-seed placement with no physical supporting parts (`support_indices` empty,
        e.g. dropped 200 mm away on the ground plane). When Pilot ports are present on the child and at least
        one physical supporting part, requires at least one Pilot-compatible port pair whose world centers
        align within `max_center_dist_mm` and whose normals satisfy opposing (`stud<->receiver`) or coaxial
        (`bore<->pin/axle`) alignment (`min_axis_cos`) — with no unaligned shortcut bypass.
        """
        if len(parts) > 0 and len(support_indices) == 0:
            return False

        c_pos_t, c_nrm_t, _, _ = child_entry.active_anchors()
        n_c = int(c_pos_t.shape[0])
        if len(child_entry.ports) != n_c or n_c == 0:
            return True

        sup_entries: list[tuple[AssemblyPartState, VocabPartEntry]] = []
        for s_idx in support_indices:
            if 0 <= int(s_idx) < len(parts):
                sp = parts[int(s_idx)]
                se = self.vocab.get_by_index(sp.vocab_index)
                n_s = int(se.active_anchors()[0].shape[0])
                if len(se.ports) == n_s and n_s > 0:
                    sup_entries.append((sp, se))
        if not sup_entries:
            return True

        # Unified geometric alignment + Pilot compatibility verification across all supporting parts
        R_c = quat_to_rotmat_np(cand_part.quat_xyzw).astype(np.float64)
        p_c = np.asarray(cand_part.pos_mm, dtype=np.float64)
        c_pos_w = (c_pos_t.detach().cpu().numpy().astype(np.float64) @ R_c.T) + p_c[None, :]
        c_nrm_w = c_nrm_t.detach().cpu().numpy().astype(np.float64) @ R_c.T
        c_nrm_w /= np.maximum(np.linalg.norm(c_nrm_w, axis=1, keepdims=True), 1e-8)

        for sp, se in sup_entries:
            s_pos_t, s_nrm_t, _, _ = se.active_anchors()
            R_s = quat_to_rotmat_np(sp.quat_xyzw).astype(np.float64)
            p_s = np.asarray(sp.pos_mm, dtype=np.float64)
            s_pos_w = (s_pos_t.detach().cpu().numpy().astype(np.float64) @ R_s.T) + p_s[None, :]
            s_nrm_w = s_nrm_t.detach().cpu().numpy().astype(np.float64) @ R_s.T
            s_nrm_w /= np.maximum(np.linalg.norm(s_nrm_w, axis=1, keepdims=True), 1e-8)

            dists = np.linalg.norm(s_pos_w[:, None, :] - c_pos_w[None, :, :], axis=-1)
            close_s, close_c = np.nonzero(dists <= float(max_center_dist_mm))
            for is_, ic_ in zip(close_s.tolist(), close_c.tolist()):
                pa = se.ports[is_]
                cb = child_entry.ports[ic_]
                if not self._pilot_ports_compatible(pa, cb):
                    continue
                dot_n = float(np.dot(s_nrm_w[is_], c_nrm_w[ic_]))
                ra, rb = int(pa.get("role", 0)), int(cb.get("role", 0))
                if ra in (1, 2) and rb in (1, 2):
                    if dot_n <= -float(min_axis_cos):
                        return True
                else:
                    if abs(dot_n) >= float(min_axis_cos):
                        return True
        return False

    def is_seed_part_buildable(
        self,
        entry: VocabPartEntry,
        pos_mm: np.ndarray,
        quat_xyzw: np.ndarray,
        *,
        min_port_y_mm: float = 0.5,
        min_horizontal_axis_y_mm: float = 3.5,
    ) -> tuple[bool, int, str]:
        """Audit whether a grounded seed part on `y=0` exposes any physically reachable port.

        Pure geometry (zero part-ID hardcoding):
          - Flat studless smooth tiles (e.g. 3069b/3070b/2431) only expose downward bottom
            anti-studs pointing into the `y=0` ground plane -> 0 reachable ports.
          - Thin horizontal axial pins resting flat on `y=0` (e.g. 2780, center y ~ 2.4 mm)
            have horizontal pin axes too close to the floor for standard Technic beams
            (half-height ~ 4.0 mm) to attach without `below_ground_plane`.
        """
        a_pos, a_nrm, _, _ = entry.active_anchors()
        if int(a_pos.shape[0]) == 0:
            return False, 0, "no_ports"
        a_pos_np = a_pos.detach().cpu().numpy().astype(np.float32)
        a_nrm_np = a_nrm.detach().cpu().numpy().astype(np.float32)
        rot = quat_to_rotmat_np(quat_xyzw)
        world_pos = (rot @ a_pos_np.T).T + np.asarray(pos_mm, dtype=np.float32)[None, :]
        world_nrm = (rot @ a_nrm_np.T).T
        norms = np.linalg.norm(world_nrm, axis=-1, keepdims=True)
        world_nrm = world_nrm / np.maximum(norms, 1e-6)

        exposed_non_ground = 0
        clearance_ok = 0
        for i in range(world_pos.shape[0]):
            py = float(world_pos[i, 1])
            ny = float(world_nrm[i, 1])
            # Downward-facing port sitting on or near the y=0 ground plane is blocked by the floor
            if ny < -0.85 and py <= 2.5:
                continue
            if py < float(min_port_y_mm) and ny <= 0.1:
                continue
            exposed_non_ground += 1
            # Horizontal ports (|ny| < 0.3) very close to the floor cannot clear mated beam thickness
            if abs(ny) < 0.3 and py < float(min_horizontal_axis_y_mm):
                continue
            clearance_ok += 1

        if exposed_non_ground == 0:
            return False, 0, "no_exposed_non_ground_ports"
        if clearance_ok == 0:
            return False, 0, "low_horizontal_axis_ground_clearance"
        return True, clearance_ok, "buildable"

    @staticmethod
    def _select_vocab_candidates(
        vocab_logits: torch.Tensor,
        k: int,
        parts: Sequence[AssemblyPartState],
        *,
        repeat_penalty: float = 0.0,
        repeat_window: int = 8,
        temperature: float = 0.0,
        rng: torch.Generator | None = None,
    ) -> list[int]:
        """Rank Top-K vocabulary candidates with optional recency repeat penalty & Gumbel-Top-K sampling."""
        n_v = int(vocab_logits.shape[-1])
        k_eff = max(1, min(int(k), n_v))
        adj = vocab_logits.float().clone()
        if repeat_penalty > 0.0 and len(parts) > 0 and repeat_window > 0:
            window_parts = parts[-int(repeat_window) :]
            counts: dict[int, int] = {}
            for p in window_parts:
                v_i = int(p.vocab_index)
                if 0 <= v_i < n_v:
                    counts[v_i] = counts.get(v_i, 0) + 1
            for v_i, cnt in counts.items():
                adj[v_i] = adj[v_i] - float(repeat_penalty) * float(cnt)

        if temperature > 0.0:
            t = max(float(temperature), 1e-4)
            u = torch.rand(
                adj.shape,
                generator=rng,
                device=adj.device if rng is None else rng.device,
                dtype=torch.float32,
            ).to(device=adj.device)
            u = u.clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            adj = (adj / t) + gumbel

        return torch.topk(adj, k=k_eff).indices.cpu().tolist()

    def _predict_contact_poses_topk_detailed(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        parent_part: AssemblyPartState,
        parent_anchors: dict[str, torch.Tensor],
        child_anchors: dict[str, torch.Tensor],
        top_p_pairs: int = 4,
        pair_bias: torch.Tensor | None = None,
        top_a_angles: int = 1,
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
            int,
            int,
        ]
    ]:
        """Decode Top-P port pairs x Top-A pure-model angle modes + raw `(cos_t, sin_t, delta_i, angle_rank, pair_rank)`."""
        a_k = max(1, int(top_a_angles))
        if a_k == 1:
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
                    pair_bias=pair_bias,
                )
            )
            angle_ranks_list = [0] * int(p_idx.shape[0])
            angle_lp_np = np.zeros(int(p_idx.shape[0]), dtype=np.float32)
        else:
            p_idx, c_idx, _scores, cos_sin, delta_mm, p_valid, angle_ranks, angle_lp = (
                self.model.heads.contact_manifold.decode_topk_pairs_multi_angle(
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
                    top_a=a_k,
                    pair_bias=pair_bias,
                )
            )
            angle_ranks_list = angle_ranks.cpu().tolist()
            angle_lp_np = angle_lp.cpu().numpy()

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

        # Preserve the single-angle ordering for comparable pair ranks.
        # Each pair contributes exactly one rank-zero angle before expansion.
        baseline = sorted(
            (i for i, rank in enumerate(angle_ranks_list) if rank == 0),
            key=lambda i: float(scores_np[i]) + float(np.log(max(float(pv_np[i]), 1e-4))),
            reverse=True,
        )
        pair_ranks = {
            (p_idx_list[i], c_idx_list[i]): rank for rank, i in enumerate(baseline)
        }
        # Rank Top-(P x A) candidates by joint log-score: pair_logit (+ bias) + angle_log_prob + log(p_valid)
        order = sorted(
            range(len(p_idx_list)),
            key=lambda i: (
                float(scores_np[i])
                + float(angle_lp_np[i])
                + float(np.log(max(float(pv_np[i]), 1e-4)))
            ),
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
                    int(angle_ranks_list[i]),
                    pair_ranks[p_a, c_a],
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
        top_a_angles: int = 1,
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
                top_a_angles=top_a_angles,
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
        max_ang = min(5.0, max(0.0, float(max_angle_deg)))
        p_pos = parent_anchors["pos_mm"][0, p_a].cpu().numpy()
        p_nrm = parent_anchors["normal"][0, p_a].cpu().numpy()
        c_pos = child_anchors["pos_mm"][0, c_a].cpu().numpy()
        c_nrm = child_anchors["normal"][0, c_a].cpu().numpy()
        theta = float(np.arctan2(sin_t, cos_t))
        # Keep the model's displacement. Only the spin about this port may change.
        probes: list[tuple[float, float]] = []

        if max_ang > 0.0:
            nearest_90 = round(theta / (0.5 * np.pi)) * (0.5 * np.pi)
            diff_90_deg = abs(
                float(np.degrees(np.arctan2(np.sin(nearest_90 - theta), np.cos(nearest_90 - theta))))
            )
            if 1e-4 < diff_90_deg <= max_ang:
                probes.append((float(nearest_90), diff_90_deg))
            for off_deg in (1.0, -1.0, 2.5, -2.5, 5.0, -5.0):
                if abs(off_deg) <= max_ang:
                    probes.append((theta + float(np.radians(off_deg)), abs(off_deg)))

        for cand_theta, shift_deg in probes:
            pos_s, quat_s, app_s = contact_manifold_to_world_pose(
                parent_pos_mm=parent_part.pos_mm,
                parent_quat_xyzw=parent_part.quat_xyzw,
                parent_anchor_pos_mm=p_pos,
                parent_anchor_normal=p_nrm,
                child_anchor_pos_mm=c_pos,
                child_anchor_normal=c_nrm,
                cos_theta=float(np.cos(cand_theta)),
                sin_theta=float(np.sin(cand_theta)),
                delta_mm=delta_mm,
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
            if chk.valid and any(parts[i] is parent_part for i in chk.support_indices):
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
        top_a_angles: int = 1,
        failed_actions: set[tuple] | None = None,
        occupied_ports: set[tuple[int, int]] | None = None,
        occupied_port_penalty: float = 8.0,
        incompatible_pair_penalty: float = 12.0,
        adaptive_search: bool = False,
        adaptive_max_focus: int = 6,
        adaptive_max_vocab: int = 8,
        adaptive_max_pairs: int = 16,
        adaptive_max_angles: int = 4,
        require_compatible_contact: bool = False,
        enable_compliance_settling: bool = False,
        settling_max_angle_deg: float = 5.0,
        vocab_repeat_penalty: float = 0.0,
        vocab_repeat_window: int = 8,
        vocab_temperature: float = 0.0,
        rng: torch.Generator | None = None,
        proposal_order: tuple[int, ...] | None = None,
        max_model_candidates: int | None = None,
    ) -> tuple[AssemblyActionIR | None, tuple[float, float, float]]:
        """Execute a single verified decision step supporting ADD/MERGE/REPLACE/DELETE/FOLD."""
        if max_model_candidates is not None and max_model_candidates <= 0:
            raise ValueError("max_model_candidates must be positive")
        self.last_placement_source = None
        self.last_step_diagnostics = {
            "budget_exhausted": False,
            "precheck_incompatible": 0,
            "model_candidates_tried": 0,
            "skipped_failed_memory": 0,
            "occupied_pair_candidates_tried": 0,
            "incompatible_pair_candidates_tried": 0,
            "occupied_ports_tracked": len(occupied_ports) if occupied_ports is not None else 0,
            "settled_accepts": 0,
            "settled_angle_shift_deg": None,
            "reject_penetration": 0,
            "reject_penetration_delta_gt_0p1mm": 0,
            "reject_floating": 0,
            "reject_below_ground": 0,
            "reject_incompatible_contact": 0,
            "model_delta_mm_samples": [],
            "accepted_search_tier": None,
            "accepted_focus_rank": None,
            "accepted_vocab_rank": None,
            "accepted_pair_rank": None,
            "accepted_joint_rank": None,
            "accepted_angle_rank": None,
            "accepted_parent_port_idx": None,
            "accepted_child_port_idx": None,
            "accepted_parent_is_support": None,
            "accepted_pair_compatible": None,
            "occupied_marked_this_step": False,
        }
        if len(self.vocab) == 0:
            raise ValueError("DynamicPartVocab is empty; register at least one 3D part first.")

        e_vocab = self.vocab.e_vocab.to(self.device)
        adj = self.verifier.sync_contact_graph(parts)

        if cached_pyramid is None:
            step_mode_id = torch.zeros(1, dtype=torch.long, device=self.device)
        else:
            n_ref_views = int(cached_pyramid.feat_40x40.shape[1])
            step_mode_id = torch.full(
                (1,), 2 if n_ref_views > 1 else 1, dtype=torch.long, device=self.device
            )

        # Model-driven seed placement when scene is empty (respects reference image / mode / style)
        if len(parts) == 0:
            empty_ctx = build_multiscale_context(
                parts=[],
                e_vocab=e_vocab,
                adjacency={},
                max_local_parts=1,
                num_global_blocks=self.model.cfg.backbone.num_global_blocks,
                current_step=step_id,
                device=self.device,
            )
            seed_out = self._run_forward_step(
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
                mode_id=step_mode_id,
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
            self.verifier.notify_contact_graph_append(parts, 0, [])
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
        eff_local_parts = max(1, min(len(parts), self.model.cfg.backbone.max_local_parts))
        ctx = build_multiscale_context(
            parts=parts,
            e_vocab=e_vocab,
            adjacency=adj,
            focus_idx=active_focus,
            max_local_parts=eff_local_parts,
            num_global_blocks=self.model.cfg.backbone.num_global_blocks,
            current_step=step_id,
            device=self.device,
        )

        out = self._run_forward_step(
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
            mode_id=step_mode_id,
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
                    max_local_parts=eff_local_parts,
                    num_global_blocks=n_macro,
                    current_step=step_id,
                    device=self.device,
                )
                out = self._run_forward_step(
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
                    mode_id=step_mode_id,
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
                self.verifier.notify_contact_graph_remove(parts, parent_scene_idx)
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
                        self.verifier.notify_contact_graph_replace(
                            parts, parent_scene_idx, check.support_indices
                        )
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
                            old_to_new: dict[int, int] = {}
                            new_i = 0
                            for old_i in range(len(parts)):
                                if old_i not in ignore_set:
                                    old_to_new[old_i] = new_i
                                    new_i += 1
                            mapped_supports = [
                                old_to_new[int(si)]
                                for si in check.support_indices
                                if int(si) in old_to_new
                            ]
                            for rm_idx in sorted(ignore_set, reverse=True):
                                parts.pop(rm_idx)
                                self.verifier.notify_contact_graph_remove(parts, rm_idx)
                            parts.append(cand_part)
                            self.verifier.notify_contact_graph_append(
                                parts, len(parts) - 1, mapped_supports
                            )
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

        # 5. ADD (default or fallback): pure-model tiered Top-F focus x Top-K vocab x Top-P pairs x Top-A angles
        diag = self.last_step_diagnostics
        n_local_avail = len(ctx.local_indices)
        n_vocab_avail = len(self.vocab)
        f_base = max(1, min(int(top_f_focus), n_local_avail))
        k_base = max(1, min(int(top_k_candidates), n_vocab_avail))
        p_base = max(1, int(top_p_pairs))
        a_base = max(1, min(int(top_a_angles), 5))

        if adaptive_search:
            f_max = max(f_base, min(int(adaptive_max_focus), n_local_avail))
            k_max = max(k_base, min(int(adaptive_max_vocab), n_vocab_avail))
            p_max = max(p_base, int(adaptive_max_pairs))
            a_max = max(a_base, min(int(adaptive_max_angles), 5))
            search_tiers: list[tuple[int, int, int, int, int]] = [(0, f_base, k_base, p_base, a_base)]
            # Tier 1a: cheap angle-mode expansion on base pairs before expanding pair count
            if a_max > a_base:
                search_tiers.append((1, f_base, k_base, p_base, a_max))
            # Tier 1b: expand port pairs with full adaptive angle modes
            if p_max > p_base:
                search_tiers.append((1, f_base, k_base, p_max, a_max))
            # Tier 2: expand focus & vocab candidates
            if f_max > f_base or k_max > k_base:
                search_tiers.append((2, f_max, k_max, p_max, a_max))
        else:
            f_max, k_max, p_max, a_max = f_base, k_base, p_base, a_base
            search_tiers = [(0, f_base, k_base, p_base, a_base)]

        top_focus_slots = torch.topk(local_focus_logits, k=f_max).indices.cpu().tolist()
        # Use the same sampled slate on every focus and every retry during RLVR.
        if proposal_order is not None and (
            len(proposal_order) != k_max or len(set(proposal_order)) != k_max
            or any(v < 0 or v >= n_vocab_avail for v in proposal_order)
        ):
            raise ValueError("Invalid ranked proposal")
        top_vocab_0_full = list(proposal_order) if proposal_order is not None else self._select_vocab_candidates(
            vocab_logits,
            k=k_max,
            parts=parts,
            repeat_penalty=vocab_repeat_penalty,
            repeat_window=vocab_repeat_window,
            temperature=vocab_temperature,
            rng=rng,
        )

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
            a_rank: int | None = None,
            joint_rank: int | None = None,
            search_tier: int | None = None,
            parent_part_ref: AssemblyPartState | None = None,
            parent_port_idx: int | None = None,
            child_port_idx: int | None = None,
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
            parent_is_support = (
                parent_part_ref is not None
                and any(
                    0 <= int(i) < len(parts) and parts[int(i)].instance_id == parent_part_ref.instance_id
                    for i in check.support_indices
                )
            )
            p_ent_ref = (
                self.vocab.get_by_index(parent_part_ref.vocab_index)
                if parent_part_ref is not None
                else None
            )
            pair_is_compatible = False
            if p_ent_ref is not None and parent_port_idx is not None and child_port_idx is not None:
                n_p_ref = int(p_ent_ref.active_anchors()[0].shape[0])
                n_c_ref = int(child_entry.active_anchors()[0].shape[0])
                if (
                    len(p_ent_ref.ports) == n_p_ref
                    and len(child_entry.ports) == n_c_ref
                    and 0 <= int(parent_port_idx) < n_p_ref
                    and 0 <= int(child_port_idx) < n_c_ref
                ):
                    pair_is_compatible = self._pilot_ports_compatible(
                        p_ent_ref.ports[int(parent_port_idx)],
                        child_entry.ports[int(child_port_idx)],
                    )
                else:
                    pair_is_compatible = True

            parts.append(cand_part)
            self.verifier.notify_contact_graph_append(parts, len(parts) - 1, check.support_indices)
            marked_occ = False
            if (
                occupied_ports is not None
                and parent_is_support
                and pair_is_compatible
                and p_ent_ref is not None
                and parent_part_ref is not None
                and parent_port_idx is not None
                and child_port_idx is not None
            ):
                self._mark_port_occupied(
                    occupied_ports, parent_part_ref.instance_id, p_ent_ref, parent_port_idx
                )
                self._mark_port_occupied(
                    occupied_ports, cand_part.instance_id, child_entry, child_port_idx
                )
                marked_occ = True
            if occupied_ports is not None:
                diag["occupied_ports_tracked"] = len(occupied_ports)
            self.last_placement_source = src_name
            diag["accepted_search_tier"] = search_tier
            diag["accepted_focus_rank"] = f_rank
            diag["accepted_vocab_rank"] = v_rank
            diag["accepted_pair_rank"] = p_rank
            diag["accepted_joint_rank"] = joint_rank
            diag["accepted_angle_rank"] = a_rank
            diag["accepted_parent_port_idx"] = parent_port_idx
            diag["accepted_child_port_idx"] = child_port_idx
            diag["accepted_parent_instance_id"] = (
                int(parent_part_ref.instance_id) if parent_part_ref is not None else None
            )
            diag["accepted_parent_is_support"] = bool(parent_is_support)
            diag["accepted_pair_compatible"] = bool(pair_is_compatible)
            diag["occupied_marked_this_step"] = bool(marked_occ)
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

        # Lazy per-focus metadata cache: extra focus slots pay zero compute unless Tier 2 runs
        focus_cache: dict[int, tuple[AssemblyPartState, torch.Tensor, list[int], int, str]] = {}

        def _get_focus_bundle(
            f_rank: int,
        ) -> tuple[AssemblyPartState, torch.Tensor, list[int], int, str]:
            cached = focus_cache.get(f_rank)
            if cached is not None:
                return cached
            f_slot_i = int(top_focus_slots[f_rank])
            p_part_f = parts[int(ctx.local_indices[f_slot_i])]
            f_feat_f = out.backbone.local_tokens[:, f_slot_i]
            if f_rank == 0:
                v_indices_f = top_vocab_0_full
                c_idx_f = color_idx
                c_hex_f = color_hex
            else:
                _, v_lg_f, c_lg_f = self.model.heads.vocab_color(
                    out.backbone.summary_token,
                    f_feat_f,
                    e_vocab=e_vocab,
                    vision_tokens=out.backbone.vision_tokens,
                )
                v_indices_f = top_vocab_0_full if proposal_order is not None else self._select_vocab_candidates(
                    v_lg_f[0],
                    k=k_max,
                    parts=parts,
                    repeat_penalty=vocab_repeat_penalty,
                    repeat_window=vocab_repeat_window,
                    temperature=vocab_temperature,
                    rng=rng,
                )
                c_idx_f = int(torch.argmax(c_lg_f[0]).item())
                c_hex_f = SEMANTIC_ROLE_COLORS[SEMANTIC_COLOR_ROLES[c_idx_f]]
            bundle = (p_part_f, f_feat_f, v_indices_f, c_idx_f, c_hex_f)
            focus_cache[f_rank] = bundle
            return bundle

        # Legacy connector-first path ONLY when allow_fallback=True and prefer_model_pose=False
        if allow_fallback and not prefer_model_pose and self.vocab.connector is not None:
            p_part_0, _, v_indices_0, c_idx_0, c_hex_0 = _get_focus_bundle(0)
            for v_rank, cand_vidx in enumerate(v_indices_0[:k_base]):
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
                    if (not require_compatible_contact) or self._verify_compatible_contact(
                        cand_part, child_entry, parts, check.support_indices
                    ):
                        return _commit_valid(
                            child_entry, c_idx_0, c_hex_0, "connector_align", pos_c, quat_c, app_c,
                            check, f_rank=0, v_rank=v_rank, p_rank=None,
                        )
                    diag["reject_incompatible_contact"] = (
                        int(diag["reject_incompatible_contact"]) + 1
                    )

        # Pass 1: 100% pure-model tiered decoding (Tier 0 -> Tier 1 Angle/Pair -> Tier 2 Focus/Vocab)
        anchors_cache: dict[int, dict[str, torch.Tensor]] = {}
        bias_cache: dict[
            tuple[int, int], tuple[torch.Tensor | None, np.ndarray | None, np.ndarray | None]
        ] = {}
        seen_step_actions: set[tuple] = set()

        def _get_anchors(v_idx: int) -> dict[str, torch.Tensor]:
            anc = anchors_cache.get(v_idx)
            if anc is None:
                anc = self._pack_anchors(v_idx)
                anchors_cache[v_idx] = anc
            return anc

        # The exact port gate is monotonic over nonempty support subsets
        # only when every possible support has a complete Pilot port map.
        # Missing port maps and compliant settling need the regular path.
        def has_ports(entry):
            return bool(entry.ports) and len(entry.ports) == len(entry.active_anchors()[0])

        precheck_ports = (
            require_compatible_contact and not enable_compliance_settling
            and self.vocab.connector is not None and 0 < len(parts) <= 64
            and all(0 <= p.vocab_index < len(self.vocab)
                    and has_ports(self.vocab.get_by_index(p.vocab_index)) for p in parts)
        )
        for tier_id, tier_f, tier_k, tier_p, tier_a in search_tiers:
            for f_rank in range(tier_f):
                p_part_f, f_feat_f, v_indices_f, c_idx_f, c_hex_f = _get_focus_bundle(f_rank)
                parent_entry_f = self.vocab.get_by_index(p_part_f.vocab_index)
                parent_anchors_f = _get_anchors(p_part_f.vocab_index)
                for v_rank, cand_vidx in enumerate(v_indices_f[:tier_k]):
                    child_entry = self.vocab.get_by_index(cand_vidx)
                    child_anchors = _get_anchors(cand_vidx)
                    b_key = (int(p_part_f.instance_id), int(cand_vidx))
                    if b_key not in bias_cache:
                        bias_cache[b_key] = self._build_pair_bias(
                            parent_entry=parent_entry_f,
                            child_entry=child_entry,
                            parent_instance_id=p_part_f.instance_id,
                            occupied_ports=occupied_ports,
                            occupied_port_penalty=occupied_port_penalty,
                            incompatible_pair_penalty=incompatible_pair_penalty,
                            device=self.device,
                        )
                    pair_bias, occ_mask, compat_mask = bias_cache[b_key]
                    proposals = self._predict_contact_poses_topk_detailed(
                        summary_token=out.backbone.summary_token,
                        focus_feat=f_feat_f,
                        parent_part=p_part_f,
                        parent_anchors=parent_anchors_f,
                        child_anchors=child_anchors,
                        top_p_pairs=tier_p,
                        pair_bias=pair_bias,
                        top_a_angles=tier_a,
                    )
                    for joint_rank, (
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
                        a_rank,
                        p_rank,
                    ) in enumerate(proposals):
                        action_key = (
                            int(p_part_f.instance_id),
                            int(cand_vidx),
                            int(pa_i),
                            int(ca_i),
                            pose_bin,
                        )
                        if action_key in seen_step_actions:
                            continue
                        seen_step_actions.add(action_key)
                        if failed_actions is not None and action_key in failed_actions:
                            diag["skipped_failed_memory"] = int(diag["skipped_failed_memory"]) + 1
                            continue
                        if max_model_candidates is not None and diag["model_candidates_tried"] >= max_model_candidates:
                            diag["budget_exhausted"] = True
                            return None, critic
                        rollout_trace.candidate(tier_id, p_part_f.part_id, child_entry.part_id, pa_i, ca_i, a_rank)
                        diag["model_candidates_tried"] = int(diag["model_candidates_tried"]) + 1
                        if occ_mask is not None and 0 <= pa_i < len(occ_mask) and bool(occ_mask[pa_i]):
                            diag["occupied_pair_candidates_tried"] = (
                                int(diag["occupied_pair_candidates_tried"]) + 1
                            )
                        if (
                            compat_mask is not None
                            and 0 <= pa_i < compat_mask.shape[0]
                            and 0 <= ca_i < compat_mask.shape[1]
                            and not bool(compat_mask[pa_i, ca_i])
                        ):
                            diag["incompatible_pair_candidates_tried"] = (
                                int(diag["incompatible_pair_candidates_tried"]) + 1
                            )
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
                        if precheck_ports and has_ports(child_entry) and not self._verify_compatible_contact(
                            cand_part, child_entry, parts, list(range(len(parts))),
                            parent_part_ref=p_part_f, parent_port_idx=pa_i, child_port_idx=ca_i,
                        ):
                            diag["precheck_incompatible"] += 1
                            rollout_trace.count("early_incompatible")
                            if failed_actions is not None:
                                failed_actions.add(action_key)
                            continue
                        check = self.verifier.check_placement(cand_part, parts, fail_fast=True)
                        if check.valid:
                            if (not require_compatible_contact) or self._verify_compatible_contact(
                                cand_part,
                                child_entry,
                                parts,
                                check.support_indices,
                                parent_part_ref=p_part_f,
                                parent_port_idx=pa_i,
                                child_port_idx=ca_i,
                            ):
                                return _commit_valid(
                                    child_entry, c_idx_f, c_hex_f, "model_contact",
                                    pos_try, quat_try, app_try, check,
                                    f_rank=f_rank, v_rank=v_rank, p_rank=p_rank, a_rank=a_rank, joint_rank=joint_rank,
                                    search_tier=tier_id,
                                    parent_part_ref=p_part_f,
                                    parent_port_idx=pa_i,
                                    child_port_idx=ca_i,
                                )
                            diag["reject_incompatible_contact"] = (
                                int(diag["reject_incompatible_contact"]) + 1
                            )
                            if failed_actions is not None:
                                failed_actions.add(action_key)
                            continue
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
                                cand_settled = self._make_part_state(
                                    entry=child_entry,
                                    instance_id=step_id,
                                    pos_mm=pos_s,
                                    quat_xyzw=quat_s,
                                    color_role=c_idx_f,
                                    color_hex=c_hex_f,
                                    step_placed=step_id,
                                    grounded=False,
                                    subassembly_id=subassembly_id,
                                )
                                if (not require_compatible_contact) or self._verify_compatible_contact(
                                    cand_settled,
                                    child_entry,
                                    parts,
                                    chk_s.support_indices,
                                    parent_part_ref=p_part_f,
                                    parent_port_idx=pa_i,
                                    child_port_idx=ca_i,
                                ):
                                    diag["settled_accepts"] = int(diag["settled_accepts"]) + 1
                                    diag["settled_angle_shift_deg"] = float(shift_deg)
                                    return _commit_valid(
                                        child_entry, c_idx_f, c_hex_f, "model_contact_settled",
                                        pos_s, quat_s, app_s, chk_s,
                                        f_rank=f_rank, v_rank=v_rank, p_rank=p_rank, a_rank=a_rank, joint_rank=joint_rank,
                                        search_tier=tier_id,
                                        parent_part_ref=p_part_f,
                                        parent_port_idx=pa_i,
                                        child_port_idx=ca_i,
                                    )
                                diag["reject_incompatible_contact"] = (
                                    int(diag["reject_incompatible_contact"]) + 1
                                )
                                if failed_actions is not None:
                                    failed_actions.add(action_key)
                                continue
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
            for f_rank in range(f_base):
                p_part_f, _, v_indices_f, c_idx_f, c_hex_f = _get_focus_bundle(f_rank)
                for v_rank, cand_vidx in enumerate(v_indices_f[:k_base]):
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
                            if (not require_compatible_contact) or self._verify_compatible_contact(
                                cand_part, child_entry, parts, check.support_indices
                            ):
                                return _commit_valid(
                                    child_entry, c_idx_f, c_hex_f, src_name,
                                    pos_try, quat_try, app_try, check,
                                    f_rank=f_rank, v_rank=v_rank, p_rank=None,
                                )
                            diag["reject_incompatible_contact"] = (
                                int(diag["reject_incompatible_contact"]) + 1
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
        adj = self.verifier.sync_contact_graph(parts)
        eff_local_parts = max(1, min(len(parts), self.model.cfg.backbone.max_local_parts))
        ctx = build_multiscale_context(
            parts=parts,
            e_vocab=e_vocab,
            adjacency=adj,
            focus_idx=len(parts) - 1,
            max_local_parts=eff_local_parts,
            num_global_blocks=self.model.cfg.backbone.num_global_blocks,
            current_step=start_step_id,
            device=self.device,
        )
        out = self._run_forward_step(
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
            self.verifier.notify_contact_graph_append(parts, len(parts) - 1, check.support_indices)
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
        *,
        camera_params: torch.Tensor | None = None,
        current_camera_params: torch.Tensor | None = None,
        current_render_fn: Any | None = None,
        top_f_focus: int = 3,
        top_k_candidates: int = 4,
        top_p_pairs: int = 4,
        top_a_angles: int = 1,
        force_op: str | None = None,
        allow_fallback: bool = True,
        prefer_model_pose: bool = True,
        occupied_port_penalty: float = 8.0,
        incompatible_pair_penalty: float = 12.0,
        adaptive_search: bool = True,
        adaptive_max_focus: int = 6,
        adaptive_max_vocab: int = 8,
        adaptive_max_pairs: int = 16,
        adaptive_max_angles: int = 4,
        require_compatible_contact: bool = True,
        enable_compliance_settling: bool = False,
        settling_max_angle_deg: float = 5.0,
        vocab_repeat_penalty: float = 0.0,
        vocab_repeat_window: int = 8,
        vocab_temperature: float = 0.0,
        seed: int = 42,
    ) -> AssemblySessionResult:
        """Run System 1 fast assembly -> System 2 slow refinement (R=3..4) closed loop.

        Synchronizes explicit occupied-port tracking, failed-action memory, compatibility
        pre-scoring, strict compatible mechanical contact gating, tiered pure-model
        adaptive search (including Top-A angle modes), optional diversity decoding, and
        multi-view / dual-stream vision conditioning.
        """
        if reference_image is not None:
            if self.inference_backend is not None and reference_image.ndim == 4:
                cached_pyramid = self.inference_backend.encode_vision_pyramid_cached(reference_image)
            else:
                cached_pyramid = self.model.vision_stem.encode_pyramid(reference_image.to(self.device))
        else:
            cached_pyramid = None
        cam_dev = camera_params.to(self.device) if camera_params is not None else None
        cur_cam_dev = (
            current_camera_params.to(self.device)
            if current_camera_params is not None
            else cam_dev
        )
        parts: list[AssemblyPartState] = []
        actions: list[AssemblyActionIR] = []
        last_critic = (0.5, 0.5, 0.5)
        session_occupied_ports: set[tuple[int, int]] = set()
        session_failed: set[tuple] = set()
        rng = torch.Generator(device="cpu").manual_seed(int(seed)) if vocab_temperature > 0.0 else None

        for step in range(1, num_steps + 1):
            # Adaptive recurrence depth R=1..2 for System 1, R=3..4 when Critic flags low score
            needs_slow_think = min(last_critic) < system2_critic_threshold and step > 2
            loops = 3 if needs_slow_think else 1
            current_pyramid = None
            step_cur_cam = cur_cam_dev
            if cached_pyramid is not None and current_render_fn is not None and len(parts) > 0:
                rendered = current_render_fn(parts)
                if isinstance(rendered, tuple) and len(rendered) == 2:
                    cur_img, dyn_cam = rendered
                    if dyn_cam is not None:
                        step_cur_cam = dyn_cam.to(self.device)
                else:
                    cur_img = rendered
                if cur_img is not None:
                    current_pyramid = self.model.vision_stem.encode_pyramid(cur_img.to(self.device))
                    if step_cur_cam is not None and step_cur_cam.ndim == 3:
                        if int(step_cur_cam.shape[1]) != int(current_pyramid.feat_40x40.shape[1]):
                            step_cur_cam = None
            ir, last_critic = self.step_build(
                parts=parts,
                step_id=step,
                cached_pyramid=cached_pyramid,
                current_render_pyramid=current_pyramid,
                camera_params=cam_dev,
                current_camera_params=step_cur_cam if current_pyramid is not None else None,
                num_loops=loops,
                top_k_candidates=top_k_candidates,
                top_f_focus=top_f_focus,
                top_p_pairs=top_p_pairs,
                top_a_angles=top_a_angles,
                force_op=force_op,
                allow_fallback=allow_fallback,
                prefer_model_pose=prefer_model_pose,
                failed_actions=session_failed,
                occupied_ports=session_occupied_ports,
                occupied_port_penalty=occupied_port_penalty,
                incompatible_pair_penalty=incompatible_pair_penalty,
                adaptive_search=adaptive_search,
                adaptive_max_focus=adaptive_max_focus,
                adaptive_max_vocab=adaptive_max_vocab,
                adaptive_max_pairs=adaptive_max_pairs,
                adaptive_max_angles=adaptive_max_angles,
                require_compatible_contact=require_compatible_contact,
                enable_compliance_settling=enable_compliance_settling,
                settling_max_angle_deg=settling_max_angle_deg,
                vocab_repeat_penalty=vocab_repeat_penalty,
                vocab_repeat_window=vocab_repeat_window,
                vocab_temperature=vocab_temperature,
                rng=rng,
            )
            if ir is not None:
                actions.append(ir)
                session_failed.clear()
                active_ids = {int(p.instance_id) for p in parts}
                if session_occupied_ports:
                    session_occupied_ports.intersection_update(
                        {pair for pair in session_occupied_ports if pair[0] in active_ids}
                    )

        folded = [e.part_id for e in self.vocab._entries if e.is_folded]
        return AssemblySessionResult(
            parts=parts,
            actions=actions,
            critic_scores=last_critic,
            folded_subassemblies=folded,
        )
