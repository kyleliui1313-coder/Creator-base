"""External General 3D Physics Verifier (0.05 mm safety net, connectivity, RLVR rewards)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from creator_base.config import VerifierConfig
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.kinematics import quat_to_rotmat_np


@dataclass
class OrientedBox:
    """Oriented Bounding Box (OBB) in world millimeter coordinates."""

    center: np.ndarray        # [3] mm
    axes: np.ndarray          # [3, 3] columns are unit local X, Y, Z axes in world frame
    half_extents: np.ndarray  # [3] half-sizes along local X, Y, Z in mm

    def world_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """Fast tight world-space AABB (min_xyz, max_xyz) for broadphase pruning."""
        world_half = np.abs(self.axes) @ self.half_extents
        return self.center - world_half, self.center + world_half


def part_to_obb(part: AssemblyPartState) -> OrientedBox:
    """Build primary world-space OBB for an AssemblyPartState (respecting obb_center_offset_mm)."""
    R = quat_to_rotmat_np(part.quat_xyzw).astype(np.float64)
    offset = np.asarray(part.obb_center_offset_mm, dtype=np.float64)
    center = np.asarray(part.pos_mm, dtype=np.float64) + R @ offset
    return OrientedBox(
        center=center,
        axes=R,
        half_extents=np.asarray(part.bbox_size_mm, dtype=np.float64) * 0.5,
    )


def part_to_obbs(part: AssemblyPartState) -> list[OrientedBox]:
    """Build world-space multi-OBB list for exact concave / brick-body / folded-subassembly checks."""
    R = quat_to_rotmat_np(part.quat_xyzw).astype(np.float64)
    p = np.asarray(part.pos_mm, dtype=np.float64)
    if part.collision_boxes_local:
        obbs: list[OrientedBox] = []
        for bc, bsz, brot in part.collision_boxes_local:
            bc64 = np.asarray(bc, dtype=np.float64)
            bsz64 = np.asarray(bsz, dtype=np.float64)
            brot64 = np.asarray(brot, dtype=np.float64)
            obbs.append(
                OrientedBox(
                    center=p + R @ bc64,
                    axes=R @ brot64,
                    half_extents=bsz64 * 0.5,
                )
            )
        return obbs
    return [part_to_obb(part)]


def _part_world_aabb(obbs: Sequence[OrientedBox]) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = obbs[0].world_aabb()
    if len(obbs) == 1:
        return lo, hi
    lo = lo.copy()
    hi = hi.copy()
    for b in obbs[1:]:
        b_lo, b_hi = b.world_aabb()
        np.minimum(lo, b_lo, out=lo)
        np.maximum(hi, b_hi, out=hi)
    return lo, hi


def batch_obb_penetration_and_gap_mm(
    centers_a: np.ndarray,
    axes_a: np.ndarray,
    ext_a: np.ndarray,
    centers_b: np.ndarray,
    axes_b: np.ndarray,
    ext_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact 3D OBB 15-axis Gottschalk SAT for `P` box pairs.

    Args:
        centers_a, centers_b: `[P, 3]` float64 box centers in mm.
        axes_a, axes_b:       `[P, 3, 3]` float64 rotation matrices (columns = unit local axes).
        ext_a, ext_b:         `[P, 3]` float64 half-extents in mm.

    Returns:
        (pen_mm [P], gap_mm [P]) mathematically identical to `obb_penetration_and_gap_mm`.
    """
    p = centers_a.shape[0]
    if p == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty

    # Express B in frame A: R[p, i, j] = a_i . b_j, t[p, i] = a_i . (c_b - c_a)
    t_w = centers_b - centers_a  # [P, 3]
    R = np.einsum("pji,pjk->pik", axes_a, axes_b)  # [P, 3, 3]
    t = np.einsum("pji,pj->pi", axes_a, t_w)       # [P, 3]
    absR = np.abs(R)

    # 3 face axes of A: a_0, a_1, a_2
    proj_b_on_a = np.einsum("pik,pk->pi", absR, ext_b)  # [P, 3]
    ov_a = ext_a + proj_b_on_a - np.abs(t)              # [P, 3]

    # 3 face axes of B: b_0, b_1, b_2
    proj_a_on_b = np.einsum("pki,pk->pi", absR, ext_a)  # [P, 3]
    dist_b = np.abs(np.einsum("pki,pk->pi", R, t))      # [P, 3]
    ov_b = proj_a_on_b + ext_b - dist_b                 # [P, 3]

    min_ov = np.minimum(ov_a.min(axis=1), ov_b.min(axis=1))  # [P]

    # 9 edge-edge cross-product axes: a_i x b_j
    # Cyclic index pairs: i=0 -> (1,2), i=1 -> (2,0), i=2 -> (0,1)
    i1 = np.array([1, 2, 0])
    i2 = np.array([2, 0, 1])
    # Compute all 9 norms: ||a_i x b_j|| = sqrt(R[i1, j]^2 + R[i2, j]^2) -> [P, 3, 3]
    r_i1 = R[:, i1, :]      # [P, 3, 3]
    r_i2 = R[:, i2, :]      # [P, 3, 3]
    norms = np.hypot(r_i1, r_i2)  # [P, 3, 3]
    valid = norms > 1e-6

    if np.any(valid):
        a_i1 = absR[:, i1, :]  # [P, 3, 3]
        a_i2 = absR[:, i2, :]  # [P, 3, 3]
        pa_raw = ext_a[:, i1, None] * a_i2 + ext_a[:, i2, None] * a_i1  # [P, 3, 3]

        a_j1 = absR[:, :, i1]  # [P, 3, 3]
        a_j2 = absR[:, :, i2]  # [P, 3, 3]
        pb_raw = ext_b[:, None, i1] * a_j2 + ext_b[:, None, i2] * a_j1  # [P, 3, 3]

        dist_raw = np.abs(t[:, i2, None] * r_i1 - t[:, i1, None] * r_i2)  # [P, 3, 3]
        safe_n = np.where(valid, norms, 1.0)
        ov_e = np.where(valid, (pa_raw + pb_raw - dist_raw) / safe_n, np.inf)  # [P, 3, 3]
        min_ov = np.minimum(min_ov, ov_e.reshape(p, 9).min(axis=1))

    pen = np.where(min_ov > 0.0, min_ov, 0.0)
    gap = np.where(min_ov < 0.0, -min_ov, 0.0)
    return pen, gap


def obb_penetration_and_gap_mm(box_a: OrientedBox, box_b: OrientedBox) -> tuple[float, float]:
    """Exact 3D OBB Separating Axis Theorem (SAT) test (15 axes).

    Returns:
        penetration_mm: > 0 if boxes intersect (minimum overlap depth along SAT axes), 0 if separated.
        gap_mm:         >= 0 separation gap along best separating axis (0 if intersecting).
    """
    t_world = box_b.center - box_a.center
    axes_a = [box_a.axes[:, i] for i in range(3)]
    axes_b = [box_b.axes[:, i] for i in range(3)]

    test_axes: list[np.ndarray] = []
    test_axes.extend(axes_a)
    test_axes.extend(axes_b)
    for ea in axes_a:
        for eb in axes_b:
            cross = np.cross(ea, eb)
            norm = float(np.linalg.norm(cross))
            if norm > 1e-6:
                test_axes.append(cross / norm)

    min_overlap = float("inf")
    max_gap = 0.0

    for axis in test_axes:
        proj_a = (
            abs(float(np.dot(axis, axes_a[0]))) * box_a.half_extents[0]
            + abs(float(np.dot(axis, axes_a[1]))) * box_a.half_extents[1]
            + abs(float(np.dot(axis, axes_a[2]))) * box_a.half_extents[2]
        )
        proj_b = (
            abs(float(np.dot(axis, axes_b[0]))) * box_b.half_extents[0]
            + abs(float(np.dot(axis, axes_b[1]))) * box_b.half_extents[1]
            + abs(float(np.dot(axis, axes_b[2]))) * box_b.half_extents[2]
        )
        dist = abs(float(np.dot(t_world, axis)))
        overlap = proj_a + proj_b - dist
        if overlap < 0.0:
            max_gap = max(max_gap, -overlap)
            min_overlap = min(min_overlap, overlap)
        else:
            min_overlap = min(min_overlap, overlap)

    if max_gap > 0.0:
        return 0.0, float(max_gap)
    return float(max(min_overlap, 0.0)), 0.0


def multi_obb_penetration_and_gap_mm(
    obbs_a: Sequence[OrientedBox],
    obbs_b: Sequence[OrientedBox],
) -> tuple[float, float]:
    """Compute worst-case penetration and closest contact gap across two multi-OBB parts."""
    max_pen = 0.0
    min_gap = float("inf")
    for ba in obbs_a:
        for bb in obbs_b:
            pen, gap = obb_penetration_and_gap_mm(ba, bb)
            if pen > max_pen:
                max_pen = pen
            if gap < min_gap:
                min_gap = gap
    return float(max_pen), float(min_gap if min_gap < float("inf") else 0.0)


@dataclass
class PlacementCheckResult:
    """Verification result for placing/replacing a candidate 3D part."""

    valid: bool
    max_penetration_mm: float
    min_gap_mm: float
    support_indices: list[int] = field(default_factory=list)
    colliding_indices: list[int] = field(default_factory=list)
    grounded: bool = False
    reason: str = "ok"
    compliant_indices: list[int] = field(default_factory=list)

    @property
    def regime(self) -> str:
        if self.colliding_indices or self.reason.startswith("below_ground"):
            return "illegal_penetration"
        return "compliant_press_fit" if self.compliant_indices else "rigid"


@dataclass
class AssemblyMetrics:
    """Global structural & parsimony evaluation metrics for RLVR (GRPO) & System 2 Critic."""

    zero_penetration: bool
    max_penetration_mm: float
    num_components: int
    single_connected: bool
    stability_score: float       # in [0, 1]
    parsimony_score: float       # in [0, 1]
    num_parts: int


class PhysicsVerifier:
    """Deterministic 0.05 mm general 3D multi-OBB safety net & RLVR reward engine.

    Enforces:
      - Zero penetration at 0.05 mm tolerance across arbitrary 360-deg orientations
        (vectorized AABB broadphase + multi-OBB 15-axis SAT for bricks/concave/folded parts).
      - Contact surface proximity / snapping and support tracking (n_support, depends_on).
      - Structural connectivity (single connected component + grounded support).
      - Subassembly rigidity check for 3D BPE FOLD operations.
      - Deterministic RLVR reward computation for Stage 3 GRPO self-play.
    """

    def __init__(self, cfg: VerifierConfig | None = None) -> None:
        self.cfg = cfg or VerifierConfig()
        self._connector_vocab = None
        self._mesh_gaps = {}
        self._obb_cache: dict[tuple, tuple[list[OrientedBox], np.ndarray, np.ndarray]] = {}
        self._cg_adj: dict[int, list[tuple[int, int]]] | None = None
        self._cg_sigs: list[tuple] | None = None

    def bind_connector_vocab(self, vocab) -> None:
        """Enable mesh checks only for a vocabulary with cached connectors."""
        if vocab.connector is None:
            raise ValueError("A connector detector is required")
        self._connector_vocab = vocab
        self._mesh_gaps.clear()
        self._cg_adj = None
        self._cg_sigs = None

    @staticmethod
    def _part_state_sig(part: AssemblyPartState) -> tuple:
        return (
            part.vocab_index,
            part.part_id,
            tuple(part.pos_mm),
            tuple(part.quat_xyzw),
            tuple(part.bbox_size_mm),
            tuple(part.obb_center_offset_mm),
            part.is_folded,
            id(part.collision_boxes_local),
        )

    def _part_obbs_and_aabb(
        self, part: AssemblyPartState
    ) -> tuple[list[OrientedBox], np.ndarray, np.ndarray]:
        key = self._part_state_sig(part)
        cached = self._obb_cache.get(key)
        if cached is not None:
            return cached
        if len(self._obb_cache) >= 4096:
            self._obb_cache.clear()
        obbs = part_to_obbs(part)
        lo, hi = _part_world_aabb(obbs)
        val = (obbs, lo, hi)
        self._obb_cache[key] = val
        return val

    def _pair_gap(self, a, b, boxes_a, boxes_b, *, exact_depth: bool = False):
        pen, gap = multi_obb_penetration_and_gap_mm(boxes_a, boxes_b)
        if (
            self._connector_vocab is not None
            and pen > self.cfg.penetration_tolerance_mm
        ):
            from creator_base.connectors.contact import inspect_mating_gap

            vocab = self._connector_vocab
            if not (
                0 <= a.vocab_index < len(vocab) and 0 <= b.vocab_index < len(vocab)
            ):
                return pen, gap, False

            # Relative-SE(3) invariant cache key in canonical (p0, p1) order:
            # - Tight quantization (1e-6 rad, 1e-5 mm) keeps worst-case lever-arm tip error < 0.0003 mm
            #   even on 256 mm baseplates, while hitting 100% of canonical LEGO relative poses.
            # - Strictly NEVER caches compliant_press_fit, None/unresolved verdicts, near-gate stud poses,
            #   or anything within max(5e-3 mm, 5 * lever_err) of the -tolerance boundary.
            ea = vocab.get_by_index(a.vocab_index)
            eb = vocab.get_by_index(b.vocab_index)
            if (a.vocab_index, a.part_id) <= (b.vocab_index, b.part_id):
                p0, p1, e0, e1 = a, b, ea, eb
            else:
                p0, p1, e0, e1 = b, a, eb, ea
            r0 = quat_to_rotmat_np(p0.quat_xyzw).astype(np.float64)
            r1 = quat_to_rotmat_np(p1.quat_xyzw).astype(np.float64)
            r_rel = r0.T @ r1
            t_rel = r0.T @ (np.asarray(p1.pos_mm, dtype=np.float64) - np.asarray(p0.pos_mm, dtype=np.float64))
            rel_key = (
                p0.vocab_index,
                p0.part_id,
                id(e0),
                id(e0.mesh),
                p1.vocab_index,
                p1.part_id,
                id(e1),
                id(e1.mesh),
                tuple(np.rint(r_rel.ravel() * 1e6).astype(np.int64).tolist()),
                tuple(np.rint(t_rel * 1e5).astype(np.int64).tolist()),
                self.cfg.penetration_tolerance_mm,
            )
            max_rad = 0.5 * max(
                float(np.linalg.norm(e0.bbox_size_mm)),
                float(np.linalg.norm(e1.bbox_size_mm)),
            )
            safe_margin = max(5e-3, 5.0 * (max_rad * 1e-6 + 2e-5))

            def _is_safe_to_cache(res_info: dict) -> bool:
                cl_v = res_info["mesh_clearance_mm"]
                if cl_v is None or res_info.get("regime") == "compliant_press_fit":
                    return False
                if abs(cl_v + self.cfg.penetration_tolerance_mm) <= safe_margin:
                    return False
                sel_d = res_info.get("selected_dist_mm")
                if res_info.get("method") == "stud" and sel_d is not None and sel_d > 0.35 - safe_margin:
                    return False
                return True

            exact_key = (*rel_key, True)
            fast_key = (*rel_key, False)
            if exact_depth:
                info = self._mesh_gaps.get(exact_key)
                if info is None:
                    if len(self._mesh_gaps) >= 8192:
                        self._mesh_gaps.clear()
                    info = inspect_mating_gap(
                        vocab,
                        p0,
                        p1,
                        self.cfg.penetration_tolerance_mm,
                        exact_depth=True,
                        fast_verdict_only=True,
                    )
                    if _is_safe_to_cache(info):
                        self._mesh_gaps[exact_key] = info
                        self._mesh_gaps[fast_key] = info
                else:
                    from creator_base.rollout_trace import count as _trace_count

                    _trace_count("rel_se3_pair_cache_hits")
            else:
                info = self._mesh_gaps.get(fast_key) or self._mesh_gaps.get(exact_key)
                if info is None:
                    if len(self._mesh_gaps) >= 8192:
                        self._mesh_gaps.clear()
                    info = inspect_mating_gap(
                        vocab,
                        p0,
                        p1,
                        self.cfg.penetration_tolerance_mm,
                        exact_depth=False,
                        fast_verdict_only=True,
                    )
                    if _is_safe_to_cache(info):
                        self._mesh_gaps[fast_key] = info
                else:
                    from creator_base.rollout_trace import count as _trace_count

                    _trace_count("rel_se3_pair_cache_hits")
            clearance = info["mesh_clearance_mm"]
            if clearance is not None:
                return max(0., -clearance), max(0., clearance), info["regime"] == "compliant_press_fit"
        return pen, gap, False

    def _broadphase_candidate_pairs(
        self,
        aabbs_lo: np.ndarray,
        aabbs_hi: np.ndarray,
        margin_mm: float,
    ) -> list[tuple[int, int]]:
        """Fast vectorized broadphase returning (i, j) pairs whose expanded AABBs overlap."""
        n = len(aabbs_lo)
        if n < 2:
            return []
        if n <= 128:
            # Bound quadratic scratch space to small training windows.
            overlap = aabbs_lo[:, None, 0] <= aabbs_hi[None, :, 0] + margin_mm
            for axis in (1, 2):
                overlap &= aabbs_lo[:, None, axis] <= aabbs_hi[None, :, axis] + margin_mm
            ii, jj = np.nonzero(np.triu(overlap & overlap.T, 1))
            return list(zip(ii.tolist(), jj.tolist()))
        # Sort-and-sweep along X axis for O(N log N + K) broadphase scaling to 4,000+ parts
        order = np.argsort(aabbs_lo[:, 0])
        lo_s = aabbs_lo[order]
        hi_s = aabbs_hi[order]
        pairs: list[tuple[int, int]] = []
        for a_pos in range(n):
            hi_x = hi_s[a_pos, 0] + margin_mm
            # Find upper bound in sorted lo_s[:, 0]
            end = int(np.searchsorted(lo_s[:, 0], hi_x, side="right"))
            if end <= a_pos + 1:
                continue
            cand_slice = slice(a_pos + 1, end)
            # Vectorized Y & Z overlap check
            y_ok = (lo_s[cand_slice, 1] <= hi_s[a_pos, 1] + margin_mm) & (
                hi_s[cand_slice, 1] + margin_mm >= lo_s[a_pos, 1]
            )
            z_ok = (lo_s[cand_slice, 2] <= hi_s[a_pos, 2] + margin_mm) & (
                hi_s[cand_slice, 2] + margin_mm >= lo_s[a_pos, 2]
            )
            hits = np.nonzero(y_ok & z_ok)[0]
            idx_a = int(order[a_pos])
            for h in hits:
                idx_b = int(order[a_pos + 1 + int(h)])
                if idx_a < idx_b:
                    pairs.append((idx_a, idx_b))
                else:
                    pairs.append((idx_b, idx_a))
        return pairs

    def check_placement(
        self,
        candidate: AssemblyPartState,
        existing_parts: Sequence[AssemblyPartState],
        ignore_indices: set[int] | None = None,
        *,
        fail_fast: bool = False,
    ) -> PlacementCheckResult:
        """Verify at the configured tolerance. Fast rejects have partial diagnostics.

        Only stop after the same narrow phase used by a full check proves a
        collision. Valid placements always retain all supports, in order.
        """
        ignore = ignore_indices or set()
        cand_obbs, cand_lo, cand_hi = self._part_obbs_and_aabb(candidate)

        # Ground contact check (lowest point of part near y = 0)
        bottom_y = float(cand_lo[1])
        if bottom_y < -self.cfg.penetration_tolerance_mm:
            return PlacementCheckResult(
                valid=False,
                max_penetration_mm=float(-bottom_y),
                min_gap_mm=0.0,
                grounded=False,
                reason=f"below_ground_plane ({bottom_y:.3f} mm)",
            )
        grounded = bool(bottom_y <= self.cfg.ground_y_tolerance_mm)

        max_pen = 0.0
        min_gap = float("inf")
        supports: list[int] = []
        collisions: list[int] = []
        compliant: list[int] = []
        margin = self.cfg.contact_snap_tolerance_mm + self.cfg.penetration_tolerance_mm + 1e-3

        active_count = 0
        neighbours = []
        for idx, other in enumerate(existing_parts):
            if idx in ignore:
                continue
            active_count += 1
            other_obbs, o_lo, o_hi = self._part_obbs_and_aabb(other)
            # Fast AABB broadphase rejection before 15-axis SAT
            if (
                cand_lo[0] > o_hi[0] + margin
                or o_lo[0] > cand_hi[0] + margin
                or cand_lo[1] > o_hi[1] + margin
                or o_lo[1] > cand_hi[1] + margin
                or cand_lo[2] > o_hi[2] + margin
                or o_lo[2] > cand_hi[2] + margin
            ):
                # Approximate lower bound on gap for diagnostic min_gap
                sep = np.maximum(0.0, np.maximum(cand_lo - o_hi, o_lo - cand_hi))
                approx_gap = float(np.linalg.norm(sep))
                if approx_gap < min_gap:
                    min_gap = approx_gap
                continue

            # Order only: AABB overlap must never reject a placement.
            volume = 0.0
            if fail_fast:
                extent = np.minimum(cand_hi, o_hi) - np.maximum(cand_lo, o_lo)
                volume = float(np.prod(np.maximum(extent, 0.0)))
            neighbours.append((volume, idx, other, other_obbs))

        if fail_fast:
            neighbours.sort(key=lambda row: row[0], reverse=True)
        for _, idx, other, other_obbs in neighbours:
            pen, gap, press_fit = self._pair_gap(candidate, other, cand_obbs, other_obbs)
            if press_fit:
                compliant.append(idx)
            if pen > max_pen:
                max_pen = pen
            if gap < min_gap:
                min_gap = gap
            if pen > self.cfg.penetration_tolerance_mm:
                collisions.append(idx)
                if fail_fast:
                    break
            elif gap <= self.cfg.contact_snap_tolerance_mm:
                supports.append(idx)

        if fail_fast:
            supports.sort()
            compliant.sort()
        if collisions:
            return PlacementCheckResult(
                valid=False,
                max_penetration_mm=max_pen,
                min_gap_mm=0.0,
                support_indices=supports,
                colliding_indices=collisions,
                grounded=grounded,
                reason=f"penetration_exceeds_0.05mm ({max_pen:.3f} mm)",
            )

        has_support = grounded or len(supports) >= self.cfg.min_support_contacts
        if active_count == 0:
            has_support = True
            min_gap = 0.0

        if not has_support:
            return PlacementCheckResult(
                valid=False,
                max_penetration_mm=max_pen,
                min_gap_mm=float(min_gap if min_gap < float("inf") else 999.0),
                support_indices=supports,
                colliding_indices=[],
                grounded=grounded,
                reason="floating_no_contact_support",
            )

        return PlacementCheckResult(
            valid=True,
            max_penetration_mm=max_pen,
            min_gap_mm=float(min_gap if min_gap < float("inf") else 0.0),
            support_indices=supports,
            colliding_indices=[],
            grounded=grounded,
            reason="ok",
            compliant_indices=compliant,
        )

    @staticmethod
    def _batch_single_obbs_and_aabbs(
        parts: Sequence[AssemblyPartState],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized OBB (centers, axes, half_extents) and world AABBs for single-OBB parts."""
        # Match the canonical float32 quaternion conversion used by part_to_obbs.
        R = quat_to_rotmat_np(np.stack([p.quat_xyzw for p in parts])).astype(np.float64)
        pos = np.asarray([p.pos_mm for p in parts], dtype=np.float64)  # [N, 3]
        has_box = any(p.collision_boxes_local for p in parts)
        if has_box:
            bc = np.asarray(
                [p.collision_boxes_local[0][0] if p.collision_boxes_local else p.obb_center_offset_mm for p in parts],
                dtype=np.float64,
            )
            bsz = np.asarray(
                [p.collision_boxes_local[0][1] if p.collision_boxes_local else p.bbox_size_mm for p in parts],
                dtype=np.float64,
            )
            brot = np.asarray(
                [p.collision_boxes_local[0][2] if p.collision_boxes_local else np.eye(3, dtype=np.float64) for p in parts],
                dtype=np.float64,
            )
            axes = np.einsum("nij,njk->nik", R, brot)
        else:
            bc = np.asarray([p.obb_center_offset_mm for p in parts], dtype=np.float64)
            bsz = np.asarray([p.bbox_size_mm for p in parts], dtype=np.float64)
            axes = R

        centers = pos + np.einsum("nij,nj->ni", R, bc)
        exts = bsz * 0.5
        world_half = np.einsum("nij,nj->ni", np.abs(axes), exts)
        return centers, axes, exts, centers - world_half, centers + world_half

    def build_contact_graph(
        self,
        parts: Sequence[AssemblyPartState],
    ) -> dict[int, list[tuple[int, int]]]:
        """Build undirected contact adjacency graph using O(N log N) AABB broadphase + SAT."""
        n = len(parts)
        adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
        if n < 2:
            return adj

        margin = self.cfg.contact_snap_tolerance_mm + self.cfg.penetration_tolerance_mm + 1e-3

        # Fast vectorized batch SAT path when running pure OBB checks on single-OBB parts
        # (direct SAT remains authoritative at the decision boundaries).
        if self._connector_vocab is None and all(
            (not p.collision_boxes_local) or len(p.collision_boxes_local) == 1 for p in parts
        ):
            centers, axes, exts, lo_arr, hi_arr = self._batch_single_obbs_and_aabbs(parts)
            cand_pairs = self._broadphase_candidate_pairs(lo_arr, hi_arr, margin)
            if not cand_pairs:
                return adj
            pair_arr = np.asarray(cand_pairs, dtype=np.int64)
            ia = pair_arr[:, 0]
            ib = pair_arr[:, 1]
            pens, gaps = batch_obb_penetration_and_gap_mm(
                centers[ia], axes[ia], exts[ia], centers[ib], axes[ib], exts[ib]
            )
            ok = (pens <= self.cfg.penetration_tolerance_mm) & (
                gaps <= self.cfg.contact_snap_tolerance_mm
            )
            # The reduced SAT formula assumes orthonormal axes. Recheck float32
            # rotation roundoff near either decision boundary with direct projection.
            near = (np.abs(pens - self.cfg.penetration_tolerance_mm) < 1e-3) | (
                np.abs(gaps - self.cfg.contact_snap_tolerance_mm) < 1e-3
            )
            for k in np.flatnonzero(near):
                i, j = int(ia[k]), int(ib[k])
                pen, gap = obb_penetration_and_gap_mm(part_to_obbs(parts[i])[0], part_to_obbs(parts[j])[0])
                ok[k] = pen <= self.cfg.penetration_tolerance_mm and gap <= self.cfg.contact_snap_tolerance_mm
            for idx_k in np.flatnonzero(ok):
                i = int(ia[idx_k])
                j = int(ib[idx_k])
                adj[i].append((j, 1))
                adj[j].append((i, 1))
            return adj

        cached = [self._part_obbs_and_aabb(p) for p in parts]
        all_obbs = [c[0] for c in cached]
        lo_arr = np.stack([c[1] for c in cached], axis=0)
        hi_arr = np.stack([c[2] for c in cached], axis=0)

        for i, j in self._broadphase_candidate_pairs(lo_arr, hi_arr, margin):
            pen, gap, _ = self._pair_gap(parts[i], parts[j], all_obbs[i], all_obbs[j])
            if pen <= self.cfg.penetration_tolerance_mm and gap <= self.cfg.contact_snap_tolerance_mm:
                adj[i].append((j, 1))
                adj[j].append((i, 1))
        return adj

    def update_contact_graph_append(
        self,
        adj: dict[int, list[tuple[int, int]]],
        parts: Sequence[AssemblyPartState],
        new_idx: int,
        support_indices: Sequence[int],
    ) -> dict[int, list[tuple[int, int]]]:
        """O(deg) incremental adjacency update after appending parts[new_idx]."""
        adj[new_idx] = []
        seen: set[int] = set()
        for s_idx in support_indices:
            si = int(s_idx)
            if 0 <= si < len(parts) and si != new_idx and si not in seen:
                seen.add(si)
                adj[new_idx].append((si, 1))
                adj.setdefault(si, []).append((new_idx, 1))
        return adj

    def update_contact_graph_remove(
        self,
        adj: dict[int, list[tuple[int, int]]],
        remove_idx: int,
    ) -> dict[int, list[tuple[int, int]]]:
        """Incremental adjacency update after `parts.pop(remove_idx)`."""
        rem = int(remove_idx)
        new_adj: dict[int, list[tuple[int, int]]] = {}
        for u, nbrs in adj.items():
            if u == rem:
                continue
            nu = u - 1 if u > rem else u
            new_nbrs: list[tuple[int, int]] = []
            for v, ctype in nbrs:
                if v == rem:
                    continue
                nv = v - 1 if v > rem else v
                new_nbrs.append((nv, ctype))
            new_adj[nu] = new_nbrs
        return new_adj

    def update_contact_graph_replace(
        self,
        adj: dict[int, list[tuple[int, int]]],
        parts: Sequence[AssemblyPartState],
        replace_idx: int,
        support_indices: Sequence[int],
    ) -> dict[int, list[tuple[int, int]]]:
        """Incremental adjacency update after `parts[replace_idx] = new_part`."""
        rep = int(replace_idx)
        for v, _ in adj.get(rep, ()):
            if v in adj:
                adj[v] = [(u, ct) for u, ct in adj[v] if u != rep]
        adj[rep] = []
        seen: set[int] = set()
        for s_idx in support_indices:
            si = int(s_idx)
            if 0 <= si < len(parts) and si != rep and si not in seen:
                seen.add(si)
                adj[rep].append((si, 1))
                adj.setdefault(si, []).append((rep, 1))
        return adj

    def invalidate_contact_graph(self) -> None:
        """Clear cached incremental contact graph state."""
        self._cg_adj = None
        self._cg_sigs = None

    def notify_contact_graph_append(
        self,
        parts: Sequence[AssemblyPartState],
        new_idx: int,
        support_indices: Sequence[int],
    ) -> None:
        """O(deg) update of cached incremental graph after appending `parts[new_idx]`."""
        if (
            self._cg_adj is None
            or self._cg_sigs is None
            or new_idx != len(parts) - 1
            or len(self._cg_sigs) != new_idx
        ):
            self._cg_adj = None
            self._cg_sigs = None
            return
        self.update_contact_graph_append(self._cg_adj, parts, new_idx, support_indices)
        self._cg_sigs.append(self._part_state_sig(parts[new_idx]))

    def notify_contact_graph_remove(
        self,
        parts: Sequence[AssemblyPartState],
        remove_idx: int,
    ) -> None:
        """Incremental update of cached contact graph after `parts.pop(remove_idx)`."""
        if (
            self._cg_adj is None
            or self._cg_sigs is None
            or len(self._cg_sigs) != len(parts) + 1
            or not (0 <= remove_idx < len(self._cg_sigs))
        ):
            self._cg_adj = None
            self._cg_sigs = None
            return
        self._cg_adj = self.update_contact_graph_remove(self._cg_adj, remove_idx)
        self._cg_sigs.pop(remove_idx)

    def notify_contact_graph_replace(
        self,
        parts: Sequence[AssemblyPartState],
        replace_idx: int,
        support_indices: Sequence[int],
    ) -> None:
        """Incremental update of cached contact graph after `parts[replace_idx] = new_part`."""
        if (
            self._cg_adj is None
            or self._cg_sigs is None
            or len(self._cg_sigs) != len(parts)
            or not (0 <= replace_idx < len(parts))
        ):
            self._cg_adj = None
            self._cg_sigs = None
            return
        self.update_contact_graph_replace(self._cg_adj, parts, replace_idx, support_indices)
        self._cg_sigs[replace_idx] = self._part_state_sig(parts[replace_idx])

    def sync_contact_graph(
        self,
        parts: Sequence[AssemblyPartState],
    ) -> dict[int, list[tuple[int, int]]]:
        """Return exact undirected contact graph, reusing / incrementally updating cached edges.

        Eliminates O(N^2) per-step full rebuilds in closed-loop rollouts while automatically
        falling back to `build_contact_graph` whenever `parts` changes unexpectedly or starts
        a new episode.
        """
        n = len(parts)
        sigs = [self._part_state_sig(p) for p in parts]
        if self._cg_adj is not None and self._cg_sigs is not None:
            if sigs == self._cg_sigs:
                return self._cg_adj
            if n == len(self._cg_sigs) + 1 and sigs[:-1] == self._cg_sigs:
                # Single newly appended part not yet notified: O(N) AABB + O(deg) narrow phase.
                new_idx = n - 1
                new_part = parts[new_idx]
                new_obbs, n_lo, n_hi = self._part_obbs_and_aabb(new_part)
                margin = self.cfg.contact_snap_tolerance_mm + self.cfg.penetration_tolerance_mm + 1e-3
                supports: list[int] = []
                for idx in range(new_idx):
                    other_obbs, o_lo, o_hi = self._part_obbs_and_aabb(parts[idx])
                    if (
                        n_lo[0] > o_hi[0] + margin
                        or o_lo[0] > n_hi[0] + margin
                        or n_lo[1] > o_hi[1] + margin
                        or o_lo[1] > n_hi[1] + margin
                        or n_lo[2] > o_hi[2] + margin
                        or o_lo[2] > n_hi[2] + margin
                    ):
                        continue
                    pen, gap, _ = self._pair_gap(parts[idx], new_part, other_obbs, new_obbs)
                    if pen <= self.cfg.penetration_tolerance_mm and gap <= self.cfg.contact_snap_tolerance_mm:
                        supports.append(idx)
                self.update_contact_graph_append(self._cg_adj, parts, new_idx, supports)
                self._cg_sigs = sigs
                return self._cg_adj

        adj = self.build_contact_graph(parts)
        self._cg_adj = adj
        self._cg_sigs = sigs
        return adj

    def verify_subassembly_rigid(self, parts: Sequence[AssemblyPartState]) -> bool:
        """Check that a candidate subassembly for FOLD is collision-free and single-connected."""
        if len(parts) < 2:
            return False
        metrics = self.evaluate_assembly(parts)
        return metrics.zero_penetration and metrics.single_connected

    def evaluate_assembly(
        self,
        parts: Sequence[AssemblyPartState],
        reference_part_count: int | None = None,
    ) -> AssemblyMetrics:
        """Compute full assembly physical integrity, connectivity, and parsimony metrics."""
        n = len(parts)
        if n == 0:
            return AssemblyMetrics(
                zero_penetration=True,
                max_penetration_mm=0.0,
                num_components=0,
                single_connected=True,
                stability_score=0.0,
                parsimony_score=0.0,
                num_parts=0,
            )

        cached = [self._part_obbs_and_aabb(p) for p in parts]
        all_obbs = [c[0] for c in cached]
        lo_arr = np.stack([c[1] for c in cached], axis=0)
        hi_arr = np.stack([c[2] for c in cached], axis=0)
        margin = self.cfg.contact_snap_tolerance_mm + self.cfg.penetration_tolerance_mm + 1e-3

        max_pen = 0.0
        adj: dict[int, list[int]] = {i: [] for i in range(n)}
        for i, j in self._broadphase_candidate_pairs(lo_arr, hi_arr, margin):
            pen, gap, _ = self._pair_gap(
                parts[i], parts[j], all_obbs[i], all_obbs[j], exact_depth=True
            )
            if pen > max_pen:
                max_pen = pen
            if pen <= self.cfg.penetration_tolerance_mm and gap <= self.cfg.contact_snap_tolerance_mm:
                adj[i].append(j)
                adj[j].append(i)

        # Count connected components via BFS
        visited = [False] * n
        num_components = 0
        grounded_components = 0
        for start in range(n):
            if visited[start]:
                continue
            num_components += 1
            comp_grounded = False
            q: deque[int] = deque([start])
            visited[start] = True
            while q:
                u = q.popleft()
                if parts[u].grounded:
                    comp_grounded = True
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        q.append(v)
            if comp_grounded:
                grounded_components += 1

        zero_pen = max_pen <= self.cfg.penetration_tolerance_mm
        single_conn = num_components == 1
        avg_degree = float(np.mean([len(adj[i]) for i in range(n)]))
        degree_factor = min(avg_degree / 2.5, 1.0)
        ground_factor = grounded_components / max(num_components, 1)
        stability = (0.5 * (1.0 if single_conn else 1.0 / num_components) + 0.3 * degree_factor + 0.2 * ground_factor)
        if not zero_pen:
            stability *= 0.2

        # Parsimony: rewards larger volume coverage with fewer redundant tiny fragments
        total_vol = float(sum(np.prod(np.maximum(p.bbox_size_mm, 1.0)) for p in parts))
        avg_vol_cm3 = (total_vol / max(n, 1)) / 1000.0
        if reference_part_count is not None and reference_part_count > 0:
            parsimony = float(np.clip(reference_part_count / max(n, 1), 0.0, 1.2) / 1.2)
        else:
            parsimony = float(np.clip(avg_vol_cm3 / 3.0, 0.0, 1.0))

        return AssemblyMetrics(
            zero_penetration=zero_pen,
            max_penetration_mm=float(max_pen),
            num_components=num_components,
            single_connected=single_conn,
            stability_score=float(np.clip(stability, 0.0, 1.0)),
            parsimony_score=float(np.clip(parsimony, 0.0, 1.0)),
            num_parts=n,
        )

    def compute_rlvr_reward(
        self,
        metrics: AssemblyMetrics,
        visual_aesthetic_score: float = 0.5,
    ) -> float:
        """Compute deterministic RLVR scalar reward for Stage 3 GRPO self-play."""
        c = self.cfg
        reward = 0.0
        if not metrics.zero_penetration:
            reward += c.reward_collision_penalty * (1.0 + metrics.max_penetration_mm)
        else:
            reward += 1.0
        reward += c.reward_connectivity_weight * metrics.stability_score
        reward += c.reward_parsimony_weight * metrics.parsimony_score
        reward += c.reward_aesthetic_weight * float(np.clip(visual_aesthetic_score, 0.0, 1.0))
        return float(reward)
