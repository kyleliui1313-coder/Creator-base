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


def part_to_obb(part: AssemblyPartState) -> OrientedBox:
    """Build world-space OBB for an AssemblyPartState."""
    R = quat_to_rotmat_np(part.quat_xyzw).astype(np.float64)
    return OrientedBox(
        center=np.asarray(part.pos_mm, dtype=np.float64),
        axes=R,
        half_extents=np.asarray(part.bbox_size_mm, dtype=np.float64) * 0.5,
    )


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
    """Deterministic 0.05 mm general 3D mesh safety net & RLVR reward engine.

    Enforces:
      - Zero penetration at 0.05 mm tolerance across arbitrary 360-deg orientations (SAT OBB).
      - Contact surface proximity / snapping and support tracking (n_support, depends_on).
      - Structural connectivity (single connected component + grounded support).
      - Subassembly rigidity check for 3D BPE FOLD operations.
      - Deterministic RLVR reward computation for Stage 3 GRPO self-play.
    """

    def __init__(self, cfg: VerifierConfig | None = None) -> None:
        self.cfg = cfg or VerifierConfig()

    def check_placement(
        self,
        candidate: AssemblyPartState,
        existing_parts: Sequence[AssemblyPartState],
        ignore_indices: set[int] | None = None,
    ) -> PlacementCheckResult:
        """Verify candidate placement against all existing parts at 0.05 mm tolerance."""
        ignore = ignore_indices or set()
        cand_obb = part_to_obb(candidate)

        # Ground contact check (bottom of OBB near y = 0)
        y_extent = (
            abs(cand_obb.axes[1, 0]) * cand_obb.half_extents[0]
            + abs(cand_obb.axes[1, 1]) * cand_obb.half_extents[1]
            + abs(cand_obb.axes[1, 2]) * cand_obb.half_extents[2]
        )
        bottom_y = cand_obb.center[1] - y_extent
        grounded = bool(abs(bottom_y) <= self.cfg.ground_z_tolerance_mm or bottom_y <= self.cfg.ground_z_tolerance_mm)
        if bottom_y < -self.cfg.penetration_tolerance_mm:
            return PlacementCheckResult(
                valid=False,
                max_penetration_mm=float(-bottom_y),
                min_gap_mm=0.0,
                grounded=False,
                reason=f"below_ground_plane ({bottom_y:.3f} mm)",
            )

        max_pen = 0.0
        min_gap = float("inf")
        supports: list[int] = []
        collisions: list[int] = []

        for idx, other in enumerate(existing_parts):
            if idx in ignore:
                continue
            other_obb = part_to_obb(other)
            pen, gap = obb_penetration_and_gap_mm(cand_obb, other_obb)
            if pen > max_pen:
                max_pen = pen
            if gap < min_gap:
                min_gap = gap
            if pen > self.cfg.penetration_tolerance_mm:
                collisions.append(idx)
            elif gap <= self.cfg.contact_snap_tolerance_mm:
                supports.append(idx)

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
        if not existing_parts:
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
        )

    def build_contact_graph(
        self,
        parts: Sequence[AssemblyPartState],
    ) -> dict[int, list[tuple[int, int]]]:
        """Build undirected contact adjacency graph (edge_type=1 for physical contact)."""
        n = len(parts)
        adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
        obbs = [part_to_obb(p) for p in parts]
        for i in range(n):
            for j in range(i + 1, n):
                pen, gap = obb_penetration_and_gap_mm(obbs[i], obbs[j])
                if pen <= self.cfg.penetration_tolerance_mm and gap <= self.cfg.contact_snap_tolerance_mm:
                    adj[i].append((j, 1))
                    adj[j].append((i, 1))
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

        obbs = [part_to_obb(p) for p in parts]
        max_pen = 0.0
        adj: dict[int, list[int]] = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(i + 1, n):
                pen, gap = obb_penetration_and_gap_mm(obbs[i], obbs[j])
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
