"""Stage 0B local contact anchor extraction for LDraw .dat parts and arbitrary 3D meshes.

Extracts up to 16 canonical local contact anchors `{pos_mm, normal, role_id, valid_mask}`
in the exact centroid-centered, right-handed Y-up millimeter frame used by
`sample_part_surface` and `contact_manifold_to_world_pose`:
  - 1 LDU = 0.4 mm
  - LDraw (+Y down) -> Creator 2 (+Y up) via diag(0.4, -0.4, -0.4, 1.0)
  - Centered by subtracting `mesh.centroid` (never unit-sphere normalized)

Anchor roles match `creator_base.config.ANCHOR_ROLES`:
  0: stud          (top/side interlocking studs)
  1: tube_hole     (underside anti-stud tubes, Technic pin holes, socket openings)
  2: flat_face     (planar mating surfaces: brick sides, top/bottom flats)
  3: axle_hinge    (Technic cross-axles, axle holes, hinge barrels, bars, clips)
  4: ball_joint    (towballs, ball sockets, spheres)
  5: smooth_outer  (angled slopes, curved panels, smooth tile exteriors)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from creator_base.config import ANCHOR_ROLES
from creator_base.geometry.mesh_io import (
    LDU_TO_MM,
    TriangleMesh,
    _resolve_ldraw_subfile,
    load_mesh,
)

ROLE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(ANCHOR_ROLES)}

# Canonical LDraw primitive classification rules (matched on lower-case basename without path).
_STUD_RE = re.compile(
    r"^(stud|stud2[a-z]?|stud6[a-z]?|stud10|stud15|stud17[a-z]?|studp\w*|stug\w*|studel\w*)\.dat$"
)
_UNDERSIDE_TUBE_RE = re.compile(r"^(stud3[a-z]?|stud4[a-z0-9]*)\.dat$")
_PIN_HOLE_RE = re.compile(r"^(peghol\w*|pinhol\w*|connhol\w*|connect\w*|bush\w*|4-4hole\w*)\.dat$")
_AXLE_HINGE_RE = re.compile(r"^(axle\w*|hinge\w*|clip\w*|bar\w*|4-4axl\w*)\.dat$")
_BALL_JOINT_RE = re.compile(r"^(ball\w*|towball\w*|sphere\w*)\.dat$")


@dataclass
class PartAnchors:
    """Canonical fixed-slot (16) contact anchors for a single 3D part in centroid-centered mm."""

    pos_mm: np.ndarray        # [num_anchors, 3] float32 in centroid-centered mm
    normal: np.ndarray        # [num_anchors, 3] float32 unit outward normal / axis
    role_ids: np.ndarray      # [num_anchors] int64 in 0..5 (ANCHOR_ROLES)
    valid_mask: np.ndarray    # [num_anchors] bool (True for real anchors, False for padding)
    centroid_mm: np.ndarray   # [3] float32 mesh centroid subtracted from world/part coords
    source: str = "geometry"  # "ldraw_hybrid" or "geometry"

    @property
    def num_valid(self) -> int:
        return int(self.valid_mask.sum())

    def role_histogram(self) -> np.ndarray:
        """Normalized 6-dim role distribution for global e_part geometric supervision."""
        hist = np.zeros(len(ANCHOR_ROLES), dtype=np.float32)
        if self.num_valid > 0:
            for r in self.role_ids[self.valid_mask]:
                if 0 <= int(r) < len(ANCHOR_ROLES):
                    hist[int(r)] += 1.0
            hist /= float(self.num_valid)
        return hist


@dataclass
class _RawAnchor:
    pos_mm: np.ndarray   # [3] float64 in mesh frame (before centroid subtraction)
    normal: np.ndarray   # [3] float64 unit vector in mesh frame
    role_id: int
    priority: float      # higher = stronger physical mating feature


def _unit_vec(v: np.ndarray, fallback: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-8:
        return np.asarray(fallback, dtype=np.float64)
    return arr / n


def _deduplicate_anchors(
    anchors: list[_RawAnchor],
    pos_tol_mm: float = 1.2,
    normal_cos_tol: float = 0.85,
) -> list[_RawAnchor]:
    """Merge near-duplicate anchors of the same role (same position & similar normal)."""
    ordered = sorted(anchors, key=lambda a: -a.priority)
    kept: list[_RawAnchor] = []
    for cand in ordered:
        duplicate = False
        for prev in kept:
            if prev.role_id != cand.role_id:
                continue
            if float(np.linalg.norm(prev.pos_mm - cand.pos_mm)) <= pos_tol_mm:
                if float(np.dot(prev.normal, cand.normal)) >= normal_cos_tol:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)
    return kept


_PRIMARY_ROLES: frozenset[int] = frozenset(
    {
        ROLE_TO_ID["stud"],
        ROLE_TO_ID["tube_hole"],
        ROLE_TO_ID["axle_hinge"],
        ROLE_TO_ID["ball_joint"],
    }
)


def _select_canonical_anchors(
    raw_anchors: list[_RawAnchor],
    centroid_mm: np.ndarray,
    num_anchors: int | None = 16,
    source: str = "geometry",
) -> PartAnchors:
    """Select up to `num_anchors` diverse anchors (or ALL deduplicated anchors if `num_anchors is None`)."""
    dedup = _deduplicate_anchors(raw_anchors)
    centroid64 = np.asarray(centroid_mm, dtype=np.float64)

    if num_anchors is not None and len(dedup) > num_anchors:
        pts = np.stack([a.pos_mm for a in dedup], axis=0)
        norms = np.stack([a.normal for a in dedup], axis=0)
        prios = np.array([a.priority for a in dedup], dtype=np.float64)
        min_dist = np.full(len(dedup), np.inf, dtype=np.float64)
        selected_idx: list[int] = []
        used: set[int] = set()

        def _add_idx(idx: int) -> None:
            selected_idx.append(idx)
            used.add(idx)
            p_diff = np.linalg.norm(pts - pts[idx], axis=1)
            n_diff = 1.0 - np.clip(norms @ norms[idx], -1.0, 1.0)
            d = p_diff + 10.0 * n_diff
            np.minimum(min_dist, d, out=min_dist)

        # 1) Seed 1 highest-priority anchor per present role
        for role_id in range(len(ANCHOR_ROLES)):
            role_cands = [i for i, a in enumerate(dedup) if a.role_id == role_id]
            if role_cands:
                _add_idx(max(role_cands, key=lambda i: dedup[i].priority))
                if len(selected_idx) == num_anchors:
                    break

        # 2) Fill primary mechanical connectors first (up to num_anchors - 2 when passive faces exist)
        primary_pool = [i for i, a in enumerate(dedup) if a.role_id in _PRIMARY_ROLES]
        has_passive = len(primary_pool) < len(dedup)
        primary_budget = max(num_anchors - (2 if has_passive else 0), 0)

        def _fps_fill(candidate_indices: list[int], target_total: int) -> None:
            while len(selected_idx) < target_total:
                best_score = -1.0
                best_i = -1
                for i in candidate_indices:
                    if i in used:
                        continue
                    score = float(min_dist[i]) * (0.25 + float(prios[i]) ** 2)
                    if score > best_score:
                        best_score = score
                        best_i = i
                if best_i < 0:
                    break
                _add_idx(best_i)

        _fps_fill(primary_pool, min(primary_budget, num_anchors))
        # 3) Fill any remaining slots across all candidates
        _fps_fill(list(range(len(dedup))), num_anchors)

        chosen = [dedup[i] for i in selected_idx]
    else:
        chosen = list(dedup)

    # Canonical deterministic ordering: (role_id, quantized pos_mm) for reproducibility
    chosen.sort(
        key=lambda a: (
            a.role_id,
            round(float(a.pos_mm[1] - centroid64[1]), 1),
            round(float(a.pos_mm[0] - centroid64[0]), 1),
            round(float(a.pos_mm[2] - centroid64[2]), 1),
        )
    )

    out_slots = int(num_anchors) if num_anchors is not None else max(len(chosen), 1)
    pos_out = np.zeros((out_slots, 3), dtype=np.float32)
    norm_out = np.zeros((out_slots, 3), dtype=np.float32)
    norm_out[:, 1] = 1.0  # safe unit default for padded slots
    role_out = np.zeros((out_slots,), dtype=np.int64)
    mask_out = np.zeros((out_slots,), dtype=bool)

    for i, a in enumerate(chosen[:out_slots]):
        pos_out[i] = (a.pos_mm - centroid64).astype(np.float32)
        norm_out[i] = _unit_vec(a.normal).astype(np.float32)
        role_out[i] = int(a.role_id)
        mask_out[i] = True

    return PartAnchors(
        pos_mm=pos_out,
        normal=norm_out,
        role_ids=role_out,
        valid_mask=mask_out,
        centroid_mm=centroid64.astype(np.float32),
        source=source,
    )


def _extract_planar_and_smooth_anchors_from_mesh(mesh: TriangleMesh) -> list[_RawAnchor]:
    """Extract flat_face, smooth_outer, and geometric stud/cavity anchors from any TriangleMesh."""
    if len(mesh.faces) == 0:
        return []

    normals, areas = mesh.face_normals_and_areas()
    tri_centers = mesh.vertices[mesh.faces].mean(axis=1).astype(np.float64)
    lo, hi = mesh.bounds
    extents = np.maximum(hi - lo, 1e-3).astype(np.float64)
    total_area = float(areas.sum())
    if total_area <= 1e-9:
        return []

    raw: list[_RawAnchor] = []

    # 1) Cluster coplanar face patches by quantized (normal, plane_offset)
    #    Plane bin width = 0.6 mm, normal quantization = 0.15
    clusters: dict[tuple[int, int, int, int], list[int]] = {}
    for f_idx in range(len(mesh.faces)):
        a = float(areas[f_idx])
        if a < 1e-4:
            continue
        n = normals[f_idx]
        d = float(np.dot(n, tri_centers[f_idx]))
        key = (
            int(round(float(n[0]) / 0.15)),
            int(round(float(n[1]) / 0.15)),
            int(round(float(n[2]) / 0.15)),
            int(round(d / 0.6)),
        )
        clusters.setdefault(key, []).append(f_idx)

    # Sort planar clusters by total area descending
    cluster_items = sorted(
        clusters.items(),
        key=lambda kv: float(areas[kv[1]].sum()),
        reverse=True,
    )

    axis_dirs = np.eye(3, dtype=np.float64)
    for _, f_ids in cluster_items[:32]:
        f_arr = np.asarray(f_ids, dtype=np.int64)
        c_areas = areas[f_arr].astype(np.float64)
        area_sum = float(c_areas.sum())
        if area_sum < max(10.0, 0.025 * total_area):
            continue
        mean_n = _unit_vec((normals[f_arr] * c_areas[:, None]).sum(axis=0))
        mean_p = (tri_centers[f_arr] * c_areas[:, None]).sum(axis=0) / area_sum

        # Distinguish axis-aligned flat mating faces vs sloped / angled smooth outer faces
        max_axis_align = float(np.max(np.abs(axis_dirs @ mean_n)))
        if max_axis_align >= 0.96:
            # Check if this face is a small circular stud top cap near hi[1] (procedural / STL brick)
            patch_pts = tri_centers[f_arr]
            patch_span = patch_pts.max(axis=0) - patch_pts.min(axis=0)
            is_top_stud_cap = (
                mean_n[1] > 0.95
                and mean_p[1] > hi[1] - 0.5
                and 3.0 <= area_sum <= 26.0
                and max(patch_span[0], patch_span[2]) <= 5.6
            )
            if is_top_stud_cap:
                # Snap stud anchor to the base mating plane (~1.7 mm below cap) so stacking is flush
                base_p = mean_p.copy()
                base_p[1] = max(lo[1], mean_p[1] - 1.7)
                raw.append(_RawAnchor(base_p, mean_n, ROLE_TO_ID["stud"], priority=2.5))
            else:
                # Check if bottom face is an underside mating plane -> tube_hole if hollow/brick-like
                # else flat_face
                prio = 1.2 + min(area_sum / max(total_area, 1.0), 1.0)
                raw.append(_RawAnchor(mean_p, mean_n, ROLE_TO_ID["flat_face"], priority=prio))
        else:
            # Sloped or curved exterior face -> smooth_outer
            prio = 1.0 + min(area_sum / max(total_area, 1.0), 1.0)
            raw.append(_RawAnchor(mean_p, mean_n, ROLE_TO_ID["smooth_outer"], priority=prio))

    # 2) Detect protruding cylindrical studs on arbitrary meshes (e.g. make_brick_mesh / STL bricks)
    #    Find small disjoint circular cap clusters at y ~= hi[1] with normal +Y
    top_faces = np.nonzero(
        (normals[:, 1] > 0.95) & (tri_centers[:, 1] > hi[1] - 0.35)
    )[0]
    if len(top_faces) > 0:
        # Connected spatial clustering of top cap triangles within 2.8 mm radius (stud radius = 2.4 mm)
        visited = np.zeros(len(top_faces), dtype=bool)
        top_pts = tri_centers[top_faces]
        top_areas = areas[top_faces].astype(np.float64)
        for i in range(len(top_faces)):
            if visited[i]:
                continue
            queue = [i]
            visited[i] = True
            comp: list[int] = []
            while queue:
                cur = queue.pop()
                comp.append(cur)
                dists = np.linalg.norm(top_pts - top_pts[cur], axis=1)
                nbrs = np.nonzero((dists < 3.0) & (~visited))[0]
                for nb in nbrs:
                    visited[int(nb)] = True
                    queue.append(int(nb))
            comp_arr = np.asarray(comp, dtype=np.int64)
            c_area = float(top_areas[comp_arr].sum())
            c_pts = top_pts[comp_arr]
            span = c_pts.max(axis=0) - c_pts.min(axis=0)
            # Standard LEGO stud top area = pi * 2.4^2 ~= 18.1 mm^2 (octagonal ~= 16.3 mm^2)
            if 8.0 <= c_area <= 26.0 and max(span[0], span[2]) <= 5.5:
                center = (c_pts * top_areas[comp_arr, None]).sum(axis=0) / max(c_area, 1e-8)
                stud_base = np.array([center[0], max(lo[1], center[1] - 1.7), center[2]], dtype=np.float64)
                raw.append(
                    _RawAnchor(
                        pos_mm=stud_base,
                        normal=np.array([0.0, 1.0, 0.0], dtype=np.float64),
                        role_id=ROLE_TO_ID["stud"],
                        priority=3.0,
                    )
                )
                # Synthesize matching underside anti-stud receiver at bottom plane lo[1]
                # (for LEGO-height bricks/plates with height >= 3.0 mm)
                if extents[1] >= 3.0:
                    anti_stud = np.array([center[0], lo[1], center[2]], dtype=np.float64)
                    raw.append(
                        _RawAnchor(
                            pos_mm=anti_stud,
                            normal=np.array([0.0, -1.0, 0.0], dtype=np.float64),
                            role_id=ROLE_TO_ID["tube_hole"],
                            priority=2.6,
                        )
                    )

    # 3) Always guarantee at least the 6 AABB boundary faces if mesh is tiny/degenerate
    if len(raw) == 0:
        mid = 0.5 * (lo + hi)
        for ax in range(3):
            for sgn in (-1.0, 1.0):
                p = mid.copy()
                p[ax] = hi[ax] if sgn > 0 else lo[ax]
                n = np.zeros(3, dtype=np.float64)
                n[ax] = sgn
                raw.append(_RawAnchor(p, n, ROLE_TO_ID["flat_face"], priority=0.5))

    return raw


def extract_mesh_geometric_anchors(
    mesh: TriangleMesh,
    num_anchors: int = 16,
) -> PartAnchors:
    """Format-agnostic geometric anchor extraction for arbitrary .glb / .stl / .obj / procedural meshes."""
    raw = _extract_planar_and_smooth_anchors_from_mesh(mesh)
    return _select_canonical_anchors(
        raw_anchors=raw,
        centroid_mm=mesh.centroid,
        num_anchors=num_anchors,
        source="geometry",
    )


def _walk_ldraw_primitives(
    path: Path,
    search_dirs: Sequence[Path],
    transform: np.ndarray,
    out_anchors: list[_RawAnchor],
    depth: int = 0,
    max_depth: int = 12,
) -> None:
    """Recursively traverse LDraw Type 1 subfiles to harvest semantic primitive anchors."""
    if depth > max_depth:
        return

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or not line.startswith("1 "):
                continue
            parts = line.split()
            if len(parts) < 15:
                continue
            vals = [float(x) for x in parts[2:14]]
            sub_name = " ".join(parts[14:]).replace("\\", "/")
            sub_mat = np.eye(4, dtype=np.float64)
            sub_mat[:3, 3] = vals[0:3]
            sub_mat[:3, :3] = np.array(vals[3:12], dtype=np.float64).reshape(3, 3)
            world_mat = transform @ sub_mat

            base = Path(sub_name).name.lower()
            origin_mm = world_mat[:3, 3].copy()
            # LDraw primitive -Y axis is the stud protrusion direction; +Y is underside opening direction.
            # Notice world_mat[:3, :3] already includes diag(0.4, -0.4, -0.4), so transforming
            # local (0, -1, 0) maps cleanly to +Y in our right-handed Y-up mm frame!
            n_neg_y = _unit_vec(world_mat[:3, :3] @ np.array([0.0, -1.0, 0.0], dtype=np.float64))
            n_pos_y = -n_neg_y

            if _STUD_RE.match(base):
                # Origin (0,0,0) in stud.dat is the exact flush mating plane on the brick top.
                out_anchors.append(
                    _RawAnchor(origin_mm, n_neg_y, ROLE_TO_ID["stud"], priority=3.5)
                )
                continue

            if _UNDERSIDE_TUBE_RE.match(base):
                # Underside tubes (stud3/stud4) extend along local +Y (downward in LDraw).
                # Opening sits at local (0, +1, 0) in primitive coordinates (scaled by sub_mat Y scale).
                opening_mm = (world_mat @ np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64))[:3]
                out_anchors.append(
                    _RawAnchor(opening_mm, n_pos_y, ROLE_TO_ID["tube_hole"], priority=3.2)
                )
                continue

            if _PIN_HOLE_RE.match(base):
                # Technic pin holes / sockets open along local Y axis (register both sides if through-hole)
                out_anchors.append(
                    _RawAnchor(origin_mm, n_neg_y, ROLE_TO_ID["tube_hole"], priority=3.3)
                )
                continue

            if _AXLE_HINGE_RE.match(base):
                out_anchors.append(
                    _RawAnchor(origin_mm, n_neg_y, ROLE_TO_ID["axle_hinge"], priority=3.3)
                )
                continue

            if _BALL_JOINT_RE.match(base):
                out_anchors.append(
                    _RawAnchor(origin_mm, n_neg_y, ROLE_TO_ID["ball_joint"], priority=3.3)
                )
                continue

            # Recurse into non-primitive subfiles (parts/s/*.dat, composite parts)
            sub_path = _resolve_ldraw_subfile(sub_name, path.parent, search_dirs)
            if sub_path is not None:
                _walk_ldraw_primitives(
                    sub_path,
                    search_dirs=search_dirs,
                    transform=world_mat,
                    out_anchors=out_anchors,
                    depth=depth + 1,
                    max_depth=max_depth,
                )


def extract_ldraw_part_anchors(
    dat_path: str | Path,
    ldraw_search_dirs: Sequence[str | Path] = (),
    mesh: TriangleMesh | None = None,
    num_anchors: int | None = 16,
) -> PartAnchors:
    """Extract hybrid LDraw-primitive + geometric contact anchors for an LDraw `.dat` part.

    Combines exact semantic connectors parsed from LDraw Type 1 primitives (`stud*.dat`,
    `stud4*.dat`, `peghol*.dat`, `axle*.dat`, `ball*.dat`) with planar/smooth face anchors
    extracted from the triangulated mesh, all in centroid-centered right-handed Y-up mm.
    """
    p = Path(dat_path)
    dirs = [Path(d) for d in ldraw_search_dirs]
    if mesh is None:
        mesh = load_mesh(p, ldraw_search_dirs=dirs)

    root_tf = np.diag([LDU_TO_MM, -LDU_TO_MM, -LDU_TO_MM, 1.0]).astype(np.float64)
    prim_anchors: list[_RawAnchor] = []
    _walk_ldraw_primitives(p, search_dirs=dirs, transform=root_tf, out_anchors=prim_anchors)

    # Supplement with planar flat_face & smooth_outer faces from mesh geometry
    geo_anchors = _extract_planar_and_smooth_anchors_from_mesh(mesh)
    # If LDraw already gave exact stud/tube primitives, avoid redundant geometric stud heuristics
    has_ldraw_studs = any(a.role_id == ROLE_TO_ID["stud"] for a in prim_anchors)
    has_ldraw_tubes = any(a.role_id == ROLE_TO_ID["tube_hole"] for a in prim_anchors)
    for ga in geo_anchors:
        if has_ldraw_studs and ga.role_id == ROLE_TO_ID["stud"]:
            continue
        if has_ldraw_tubes and ga.role_id == ROLE_TO_ID["tube_hole"]:
            continue
        prim_anchors.append(ga)

    # For bricks/plates with LDraw studs on top (+Y) and thickness >= 2.8 mm, synthesize
    # underside anti-stud receivers directly beneath each top stud on the bottom plane lo[1].
    # (On 2xN bricks, stud4 center tubes sit half a pitch away from studs; placing anti-stud
    # receivers at (sx, lo[1], sz) guarantees exact 0.0 mm stud <-> tube_hole correspondence
    # under standard grid-aligned stacking in OMR assemblies.)
    if has_ldraw_studs:
        lo, hi = mesh.bounds
        if float(hi[1] - lo[1]) >= 2.8:
            for a in list(prim_anchors):
                if a.role_id == ROLE_TO_ID["stud"] and a.normal[1] > 0.9:
                    prim_anchors.append(
                        _RawAnchor(
                            pos_mm=np.array([a.pos_mm[0], float(lo[1]), a.pos_mm[2]], dtype=np.float64),
                            normal=np.array([0.0, -1.0, 0.0], dtype=np.float64),
                            role_id=ROLE_TO_ID["tube_hole"],
                            priority=3.25,
                        )
                    )

    source = "ldraw_hybrid" if has_ldraw_studs or has_ldraw_tubes else "geometry"
    return _select_canonical_anchors(
        raw_anchors=prim_anchors,
        centroid_mm=mesh.centroid,
        num_anchors=num_anchors,
        source=source,
    )
