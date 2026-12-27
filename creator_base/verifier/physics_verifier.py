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

    def bind_connector_vocab(self, vocab) -> None:
        """Enable mesh checks only for a vocabulary with cached connectors."""
        if vocab.connector is None:
            raise ValueError("A connector detector is required")
        self._connector_vocab = vocab
        self._mesh_gaps.clear()

    def _pair_gap(self, a, b, boxes_a, boxes_b):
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

            def pose_key(part):
                entry = vocab.get_by_index(part.vocab_index)
                return (
                    part.vocab_index,
                    part.part_id,
                    id(entry),
                    id(entry.mesh),
                    tuple(part.pos_mm),
                    tuple(part.quat_xyzw),
                )

            key = (pose_key(a), pose_key(b), self.cfg.penetration_tolerance_mm)
            if key not in self._mesh_gaps:
                if len(self._mesh_gaps) >= 4096:
                    self._mesh_gaps.clear()
                self._mesh_gaps[key] = inspect_mating_gap(
                    vocab, a, b, self.cfg.penetration_tolerance_mm
                )
            info = self._mesh_gaps[key]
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
        cand_obbs = part_to_obbs(candidate)
        cand_lo, cand_hi = _part_world_aabb(cand_obbs)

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
            other_obbs = part_to_obbs(other)
            o_lo, o_hi = _part_world_aabb(other_obbs)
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

    def build_contact_graph(
        self,
        parts: Sequence[AssemblyPartState],
    ) -> dict[int, list[tuple[int, int]]]:
        """Build undirected contact adjacency graph using O(N log N) AABB broadphase + SAT."""
        n = len(parts)
        adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
        if n < 2:
            return adj

        all_obbs = [part_to_obbs(p) for p in parts]
        aabbs = [_part_world_aabb(o) for o in all_obbs]
        lo_arr = np.stack([a[0] for a in aabbs], axis=0)
        hi_arr = np.stack([a[1] for a in aabbs], axis=0)
        margin = self.cfg.contact_snap_tolerance_mm + self.cfg.penetration_tolerance_mm + 1e-3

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
        for s_idx in support_indices:
            if 0 <= s_idx < len(parts) and s_idx != new_idx:
                adj[new_idx].append((int(s_idx), 1))
                adj.setdefault(int(s_idx), []).append((new_idx, 1))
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

        all_obbs = [part_to_obbs(p) for p in parts]
        aabbs = [_part_world_aabb(o) for o in all_obbs]
        lo_arr = np.stack([a[0] for a in aabbs], axis=0)
        hi_arr = np.stack([a[1] for a in aabbs], axis=0)
        margin = self.cfg.contact_snap_tolerance_mm + self.cfg.penetration_tolerance_mm + 1e-3

        max_pen = 0.0
        adj: dict[int, list[int]] = {i: [] for i in range(n)}
        for i, j in self._broadphase_candidate_pairs(lo_arr, hi_arr, margin):
            pen, gap, _ = self._pair_gap(parts[i], parts[j], all_obbs[i], all_obbs[j])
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
