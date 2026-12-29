"""0-Parameter Multi-View Visual Hull & Live 3D Residual Blueprint (`Target_3D - Built_3D`).

Provides pure-NumPy, sub-5ms geometric 3D spatial grounding from calibrated multi-view images:
  1. `carve_visual_hull_from_views`: Vectorized multi-view silhouette space carving + RGB
     back-projection yielding a calibrated `VisualHullBlueprint` voxel grid (`0` model params).
  2. `voxelize_assembly_parts`: Exact oriented bounding-box (OBB / multi-OBB) rasterization of
     currently placed `AssemblyPartState`s onto the same world-frame voxel grid.
  3. `compute_residual_blueprint`: Subtracts `Built_3D` from `Target_3D` to measure 3D
     volumetric `hull_iou` / `hull_recall` / `hull_precision`, detect `outside_hull_voxels`
     (parts protruding outside the multi-view target silhouette), compute 6-direction frontier
     growth scores (`+X, -X, +Y, -Y, +Z, -Z`), and cluster unbuilt residual regions into compact
     3D residual descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Sequence

import numpy as np

from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.kinematics import quat_to_rotmat_np
from creator_base.vision.metrics import extract_foreground_mask
from creator_base.vision.renderer import CameraView


@dataclass
class VisualHullBlueprint:
    """Calibrated multi-view 3D Visual Hull carved from target silhouettes + RGB back-projection."""

    voxel_occ: np.ndarray      # [R, R, R] bool (True = inside carved multi-view target hull)
    voxel_rgb: np.ndarray      # [R, R, R, 3] uint8 (mean back-projected RGB on occupied voxels)
    bbox_min_mm: np.ndarray    # [3] float32 world AABB min corner in mm
    bbox_max_mm: np.ndarray    # [3] float32 world AABB max corner in mm
    voxel_size_mm: np.ndarray  # [3] float32 per-axis voxel pitch in mm
    grid_res: int
    num_views: int
    occupied_count: int
    volume_mm3: float

    def voxel_centers_mm(self) -> np.ndarray:
        """Return world 3D center coordinates of all `[R, R, R, 3]` voxels in mm."""
        R = int(self.grid_res)
        xs = self.bbox_min_mm[0] + (np.arange(R, dtype=np.float32) + 0.5) * self.voxel_size_mm[0]
        ys = self.bbox_min_mm[1] + (np.arange(R, dtype=np.float32) + 0.5) * self.voxel_size_mm[1]
        zs = self.bbox_min_mm[2] + (np.arange(R, dtype=np.float32) + 0.5) * self.voxel_size_mm[2]
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        return np.stack([gx, gy, gz], axis=-1).astype(np.float32)


@dataclass
class ResidualBlueprintReport:
    """Live 3D geometric comparison & subtraction (`Target_3D - Built_3D`) during assembly."""

    hull_iou: float
    hull_recall: float
    hull_precision: float
    target_voxels: int
    built_voxels: int
    remaining_voxels: int
    outside_hull_voxels: int
    frontier_dir_scores: np.ndarray   # [6] float32 normalized scores for [+X, -X, +Y, -Y, +Z, -Z]
    cluster_centers_mm: np.ndarray    # [K, 3] float32 centroids of remaining 3D clusters
    cluster_extents_mm: np.ndarray    # [K, 3] float32 AABB extents of remaining 3D clusters
    cluster_rgb: np.ndarray           # [K, 3] uint8 mean RGB of remaining 3D clusters
    cluster_counts: np.ndarray        # [K] int32 voxel counts per remaining 3D cluster


def estimate_visual_hull_bounds_mm(
    cameras: Sequence[CameraView],
    fg_masks: Sequence[np.ndarray],
    *,
    margin_scale: float = 1.15,
    min_half_extent_mm: float = 16.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a tight camera-only 3D world bounding cube enclosing the multi-view foreground."""
    if not cameras:
        raise ValueError("estimate_visual_hull_bounds_mm requires at least 1 CameraView")

    origins: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    for cam in cameras:
        R = np.asarray(cam.R_cam, dtype=np.float64)
        t = np.asarray(cam.t_cam_mm, dtype=np.float64)
        o_w = -(R.T @ t)
        z_w = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        z_norm = float(np.linalg.norm(z_w))
        if z_norm > 1e-8:
            z_w = z_w / z_norm
        origins.append(o_w)
        axes.append(z_w)

    # Intersect optical axes in least squares: sum_v (I - z z^T) c = sum_v (I - z z^T) o
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for o_w, z_w in zip(origins, axes):
        P = eye3 - np.outer(z_w, z_w)
        A += P
        b += P @ o_w

    if len(cameras) >= 2 and np.linalg.cond(A) < 1e6:
        center = np.linalg.solve(A, b)
    else:
        # Single-view or near-collinear fallback: project along mean optical axis to origin depth
        o0, z0 = origins[0], axes[0]
        depth0 = max(float(np.dot(-o0, z0)), 50.0)
        center = o0 + depth0 * z0

    # Back-project each view's 2D foreground bounding box onto the depth plane through `center`
    half_extents: list[float] = []
    for cam, o_w, z_w, mask in zip(cameras, origins, axes, fg_masks):
        depth = float(np.dot(center - o_w, z_w))
        if depth <= 1.0:
            depth = float(np.linalg.norm(center - o_w))
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            continue
        x_span = float(xs.max() - xs.min() + 1)
        y_span = float(ys.max() - ys.min() + 1)
        wx = depth * (x_span / max(float(cam.fx), 1.0)) * 0.5
        wy = depth * (y_span / max(float(cam.fy), 1.0)) * 0.5
        half_extents.append(max(wx, wy))

    if half_extents:
        half_r = max(float(np.max(half_extents)) * float(margin_scale), float(min_half_extent_mm))
    else:
        mean_dist = float(np.mean([np.linalg.norm(center - o_w) for o_w in origins]))
        half_r = max(mean_dist * 0.35, float(min_half_extent_mm))

    c_f32 = center.astype(np.float32)
    r_vec = np.array([half_r, half_r, half_r], dtype=np.float32)
    return c_f32 - r_vec, c_f32 + r_vec


def carve_visual_hull_from_views(
    target_rgbs: Sequence[np.ndarray],
    cameras: Sequence[CameraView],
    *,
    grid_res: int = 24,
    bbox_min_mm: np.ndarray | None = None,
    bbox_max_mm: np.ndarray | None = None,
    target_masks: Sequence[np.ndarray | None] | None = None,
    bg_tol: float = 12.0,
    min_view_ratio: float = 1.0,
) -> VisualHullBlueprint:
    """Carve a 3D multi-view Visual Hull + RGB texture volume directly from calibrated RGB views.

    Args:
        target_rgbs:    sequence of `V` RGB images `[H, W, 3]` uint8.
        cameras:        sequence of `V` calibrated `CameraView`s matching `target_rgbs`.
        grid_res:       voxel resolution per axis `R` (default `24` -> `13,824` voxels in `<5 ms`).
        bbox_min_mm:    optional explicit world AABB minimum `[3]` in mm.
        bbox_max_mm:    optional explicit world AABB maximum `[3]` in mm.
        target_masks:   optional per-view boolean foreground masks `[H, W]`.
        bg_tol:         background color tolerance when auto-extracting foreground silhouettes.
        min_view_ratio: fraction of views whose foreground silhouette a voxel must project into
                        (default `1.0` = exact visual hull intersection across all views).

    Returns:
        `VisualHullBlueprint` with exact world-frame occupancy and multi-view averaged RGB.
    """
    n_views = min(len(target_rgbs), len(cameras))
    if n_views <= 0:
        raise ValueError("carve_visual_hull_from_views requires at least 1 image and camera")
    R = max(int(grid_res), 2)

    fg_masks: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    for i in range(n_views):
        rgb_i = np.asarray(target_rgbs[i], dtype=np.uint8)
        rgb_list.append(rgb_i)
        if target_masks is not None and i < len(target_masks) and target_masks[i] is not None:
            fg_i = np.asarray(target_masks[i], dtype=bool)
        else:
            fg_i = extract_foreground_mask(rgb_i, tol=float(bg_tol))
        fg_masks.append(fg_i)

    if bbox_min_mm is not None and bbox_max_mm is not None:
        bmin = np.asarray(bbox_min_mm, dtype=np.float32).reshape(3)
        bmax = np.asarray(bbox_max_mm, dtype=np.float32).reshape(3)
    else:
        bmin, bmax = estimate_visual_hull_bounds_mm(cameras[:n_views], fg_masks)

    span = np.maximum(bmax - bmin, 1e-3)
    voxel_size = (span / float(R)).astype(np.float32)

    xs = bmin[0] + (np.arange(R, dtype=np.float32) + 0.5) * voxel_size[0]
    ys = bmin[1] + (np.arange(R, dtype=np.float32) + 0.5) * voxel_size[1]
    zs = bmin[2] + (np.arange(R, dtype=np.float32) + 0.5) * voxel_size[2]
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)  # [M, 3]
    M = pts.shape[0]

    votes = np.zeros(M, dtype=np.int32)
    rgb_sum = np.zeros((M, 3), dtype=np.float32)

    for i in range(n_views):
        cam = cameras[i]
        rgb_i = rgb_list[i]
        fg_i = fg_masks[i]
        H, W = fg_i.shape[:2]

        # Scale intrinsics gracefully if image resolution differs from CameraView metadata
        sx = float(W) / max(float(cam.width), 1.0)
        sy = float(H) / max(float(cam.height), 1.0)
        fx = float(cam.fx) * sx
        fy = float(cam.fy) * sy
        cx = float(cam.cx) * sx
        cy = float(cam.cy) * sy

        R_cam = np.asarray(cam.R_cam, dtype=np.float32)
        t_cam = np.asarray(cam.t_cam_mm, dtype=np.float32)
        p_cam = pts @ R_cam.T + t_cam[None, :]  # [M, 3]
        z = p_cam[:, 2]
        in_front = z > 1.0
        z_safe = np.where(in_front, z, 1.0)
        px = np.rint(fx * (p_cam[:, 0] / z_safe) + cx).astype(np.int64)
        py = np.rint(fy * (p_cam[:, 1] / z_safe) + cy).astype(np.int64)
        in_bounds = in_front & (px >= 0) & (px < W) & (py >= 0) & (py < H)

        px_c = np.clip(px, 0, W - 1)
        py_c = np.clip(py, 0, H - 1)
        hit = in_bounds & fg_i[py_c, px_c]
        votes += hit.astype(np.int32)
        if np.any(hit):
            rgb_sum[hit] += rgb_i[py_c[hit], px_c[hit]].astype(np.float32)

    min_votes = max(1, int(math.ceil(float(min_view_ratio) * float(n_views) - 1e-6)))
    occ_flat = votes >= min_votes
    rgb_flat = np.zeros((M, 3), dtype=np.uint8)
    if np.any(occ_flat):
        denom = np.maximum(votes[occ_flat].astype(np.float32), 1.0)[:, None]
        rgb_flat[occ_flat] = np.clip(np.rint(rgb_sum[occ_flat] / denom), 0.0, 255.0).astype(np.uint8)

    occ = occ_flat.reshape(R, R, R)
    rgb_vol = rgb_flat.reshape(R, R, R, 3)
    occ_count = int(occ.sum())
    voxel_vol = float(voxel_size[0] * voxel_size[1] * voxel_size[2])
    return VisualHullBlueprint(
        voxel_occ=occ,
        voxel_rgb=rgb_vol,
        bbox_min_mm=bmin,
        bbox_max_mm=bmax,
        voxel_size_mm=voxel_size,
        grid_res=R,
        num_views=n_views,
        occupied_count=occ_count,
        volume_mm3=float(occ_count) * voxel_vol,
    )


def _voxelize_assembly_parts_with_oob(
    parts: Sequence[AssemblyPartState],
    hull: VisualHullBlueprint,
    *,
    max_exact_oob_cells: int = 100_000,
) -> tuple[np.ndarray, int]:
    """Rasterize placed `AssemblyPartState` OBBs on `hull`'s infinite lattice.

    Returns:
        occ:        `[R, R, R]` bool occupancy inside `[hull.bbox_min_mm, hull.bbox_max_mm]`.
        oob_count:  deduplicated count of occupied lattice voxels falling strictly OUTSIDE
                    the `[0, R)^3` hull grid so far-away misplaced parts are penalized
                    identically to nearby misplaced parts (zero reward-hacking loophole).
    """
    R = int(hull.grid_res)
    occ = np.zeros((R, R, R), dtype=bool)
    if not parts:
        return occ, 0

    bmin = hull.bbox_min_mm
    vsz = hull.voxel_size_mm
    xs_grid = bmin[0] + (np.arange(R, dtype=np.float32) + 0.5) * vsz[0]
    ys_grid = bmin[1] + (np.arange(R, dtype=np.float32) + 0.5) * vsz[1]
    zs_grid = bmin[2] + (np.arange(R, dtype=np.float32) + 0.5) * vsz[2]
    min_half = 0.5 * vsz  # ensure thin plates/tiles occupy at least one voxel layer
    voxel_vol = float(vsz[0] * vsz[1] * vsz[2])

    oob_coords: set[tuple[int, int, int]] = set()
    oob_overflow_est = 0

    for p in parts:
        R_part = quat_to_rotmat_np(p.quat_xyzw).astype(np.float32)
        pos_w = np.asarray(p.pos_mm, dtype=np.float32).reshape(3)

        if p.collision_boxes_local:
            boxes = p.collision_boxes_local
        else:
            off = np.asarray(p.obb_center_offset_mm, dtype=np.float32).reshape(3)
            sz = np.asarray(p.bbox_size_mm, dtype=np.float32).reshape(3)
            boxes = [(off, sz, np.eye(3, dtype=np.float32))]

        for c_loc, sz_loc, rot_loc in boxes:
            c_loc_f = np.asarray(c_loc, dtype=np.float32).reshape(3)
            sz_f = np.asarray(sz_loc, dtype=np.float32).reshape(3)
            rot_f = np.asarray(rot_loc, dtype=np.float32).reshape(3, 3)

            c_w = R_part @ c_loc_f + pos_w
            R_w = R_part @ rot_f
            half = np.maximum(sz_f * 0.5, min_half)
            aabb_half = np.abs(R_w) @ half

            lo = np.floor((c_w - aabb_half - bmin) / vsz).astype(np.int64)
            hi = np.ceil((c_w + aabb_half - bmin) / vsz).astype(np.int64)
            hi = np.maximum(hi, lo + 1)

            fully_in_bounds = bool(np.all(lo >= 0) and np.all(hi <= R))
            if fully_in_bounds:
                ix0, iy0, iz0 = int(lo[0]), int(lo[1]), int(lo[2])
                ix1, iy1, iz1 = int(hi[0]), int(hi[1]), int(hi[2])
                gx, gy, gz = np.meshgrid(
                    xs_grid[ix0:ix1], ys_grid[iy0:iy1], zs_grid[iz0:iz1], indexing="ij"
                )
                cand = np.stack([gx, gy, gz], axis=-1) - c_w
                local = cand @ R_w
                inside = np.all(np.abs(local) <= half[None, None, None, :], axis=-1)
                occ[ix0:ix1, iy0:iy1, iz0:iz1] |= inside
                continue

            dims = hi - lo
            n_cand = int(dims[0]) * int(dims[1]) * int(dims[2])
            if n_cand <= int(max_exact_oob_cells):
                ix_arr = np.arange(int(lo[0]), int(hi[0]), dtype=np.int64)
                iy_arr = np.arange(int(lo[1]), int(hi[1]), dtype=np.int64)
                iz_arr = np.arange(int(lo[2]), int(hi[2]), dtype=np.int64)
                wx = bmin[0] + (ix_arr.astype(np.float32) + 0.5) * vsz[0]
                wy = bmin[1] + (iy_arr.astype(np.float32) + 0.5) * vsz[1]
                wz = bmin[2] + (iz_arr.astype(np.float32) + 0.5) * vsz[2]
                gx, gy, gz = np.meshgrid(wx, wy, wz, indexing="ij")
                cand = np.stack([gx, gy, gz], axis=-1) - c_w
                local = cand @ R_w
                inside = np.all(np.abs(local) <= half[None, None, None, :], axis=-1)
                li, lj, lk = np.nonzero(inside)
                if li.size > 0:
                    gx_i = ix_arr[li]
                    gy_i = iy_arr[lj]
                    gz_i = iz_arr[lk]
                    in_m = (
                        (gx_i >= 0) & (gx_i < R)
                        & (gy_i >= 0) & (gy_i < R)
                        & (gz_i >= 0) & (gz_i < R)
                    )
                    if np.any(in_m):
                        occ[gx_i[in_m], gy_i[in_m], gz_i[in_m]] = True
                    oob_m = ~in_m
                    if np.any(oob_m):
                        for x_idx, y_idx, z_idx in zip(
                            gx_i[oob_m].tolist(), gy_i[oob_m].tolist(), gz_i[oob_m].tolist()
                        ):
                            oob_coords.add((x_idx, y_idx, z_idx))
            else:
                # Guard against pathological oversized synthetic boxes while still penalizing volume
                in_slice_cnt = 0
                ix0, iy0, iz0 = np.maximum(lo, 0)
                ix1, iy1, iz1 = np.minimum(hi, R)
                if ix0 < ix1 and iy0 < iy1 and iz0 < iz1:
                    gx, gy, gz = np.meshgrid(
                        xs_grid[ix0:ix1], ys_grid[iy0:iy1], zs_grid[iz0:iz1], indexing="ij"
                    )
                    cand = np.stack([gx, gy, gz], axis=-1) - c_w
                    local = cand @ R_w
                    inside = np.all(np.abs(local) <= half[None, None, None, :], axis=-1)
                    occ[ix0:ix1, iy0:iy1, iz0:iz1] |= inside
                    in_slice_cnt = int(inside.sum())
                est_total = max(1, int(round(float(np.prod(2.0 * half)) / max(voxel_vol, 1e-6))))
                oob_overflow_est += max(1, est_total - in_slice_cnt)

    return occ, len(oob_coords) + oob_overflow_est


def voxelize_assembly_parts(
    parts: Sequence[AssemblyPartState],
    hull: VisualHullBlueprint,
) -> np.ndarray:
    """Rasterize placed `AssemblyPartState` OBBs (or multi-OBBs) onto `hull`'s 3D voxel grid."""
    occ, _ = _voxelize_assembly_parts_with_oob(parts, hull)
    return occ


def _cluster_residual_voxels(
    pts_mm: np.ndarray,
    rgb: np.ndarray,
    max_clusters: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic KD/octree spatial bisection of remaining 3D voxels into `<= max_clusters`."""
    M = int(pts_mm.shape[0])
    if M == 0 or max_clusters <= 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.int32),
        )

    def _entry(idxs: np.ndarray, seq: int) -> tuple[float, int, np.ndarray]:
        if idxs.size <= 1:
            return (0.0, seq, idxs)
        sub = pts_mm[idxs]
        ext = float(np.max(sub.max(axis=0) - sub.min(axis=0)))
        return (-(ext * float(idxs.size)), seq, idxs)

    seq = 0
    heap: list[tuple[float, int, np.ndarray]] = [_entry(np.arange(M, dtype=np.int64), seq)]
    seq += 1

    while len(heap) < int(max_clusters):
        score, _, idxs = heap[0]
        if idxs.size <= 1 or score >= 0.0:
            break
        heapq.heappop(heap)
        sub = pts_mm[idxs]
        axis = int(np.argmax(sub.max(axis=0) - sub.min(axis=0)))
        order = np.argsort(sub[:, axis], kind="mergesort")
        mid = len(order) // 2
        heapq.heappush(heap, _entry(idxs[order[:mid]], seq))
        seq += 1
        heapq.heappush(heap, _entry(idxs[order[mid:]], seq))
        seq += 1

    # Sort clusters largest-first for deterministic, priority-ordered residual readout
    clusters = sorted((item[2] for item in heap), key=lambda a: (-int(a.size), float(pts_mm[a, 0].mean())))
    centers = np.zeros((len(clusters), 3), dtype=np.float32)
    extents = np.zeros((len(clusters), 3), dtype=np.float32)
    colors = np.zeros((len(clusters), 3), dtype=np.uint8)
    counts = np.zeros((len(clusters),), dtype=np.int32)
    for k, idxs in enumerate(clusters):
        sub = pts_mm[idxs]
        centers[k] = sub.mean(axis=0)
        extents[k] = sub.max(axis=0) - sub.min(axis=0)
        colors[k] = np.clip(np.rint(rgb[idxs].astype(np.float32).mean(axis=0)), 0.0, 255.0).astype(np.uint8)
        counts[k] = int(idxs.size)
    return centers, extents, colors, counts


def compute_residual_blueprint(
    hull: VisualHullBlueprint,
    built_parts: Sequence[AssemblyPartState],
    *,
    frontier_pos_mm: np.ndarray | None = None,
    max_clusters: int = 16,
) -> ResidualBlueprintReport:
    """Compute live 3D `Target_3D - Built_3D` metrics, frontier growth directions, and clusters.

    Counts occupied lattice voxels of built parts even when they fall outside `hull`'s bounding
    cube so far-away misplaced parts always penalize `hull_iou`, `hull_precision`, and
    `outside_hull_voxels` consistently.
    """
    target_occ = hull.voxel_occ
    built_occ, oob_voxels = _voxelize_assembly_parts_with_oob(built_parts, hull)

    inter = target_occ & built_occ
    union = target_occ | built_occ
    rem = target_occ & (~built_occ)
    outside = built_occ & (~target_occ)

    t_cnt = int(target_occ.sum())
    b_cnt = int(built_occ.sum()) + int(oob_voxels)
    i_cnt = int(inter.sum())
    u_cnt = int(union.sum()) + int(oob_voxels)
    r_cnt = int(rem.sum())
    o_cnt = int(outside.sum()) + int(oob_voxels)

    hull_iou = float(i_cnt) / float(u_cnt) if u_cnt > 0 else 1.0
    hull_recall = float(i_cnt) / float(t_cnt) if t_cnt > 0 else 1.0
    hull_precision = float(i_cnt) / float(b_cnt) if b_cnt > 0 else (1.0 if t_cnt == 0 else 0.0)

    centers_grid = hull.voxel_centers_mm()
    rem_pts = centers_grid[rem]
    rem_rgb = hull.voxel_rgb[rem]

    if frontier_pos_mm is not None:
        origin = np.asarray(frontier_pos_mm, dtype=np.float32).reshape(3)
    elif built_parts:
        origin = np.asarray(built_parts[-1].pos_mm, dtype=np.float32).reshape(3)
    elif t_cnt > 0:
        origin = centers_grid[target_occ].mean(axis=0)
    else:
        origin = 0.5 * (hull.bbox_min_mm + hull.bbox_max_mm)

    dir_scores = np.zeros(6, dtype=np.float32)
    if rem_pts.shape[0] > 0:
        dv = rem_pts - origin[None, :]  # [M_rem, 3]
        dist = np.linalg.norm(dv, axis=-1)
        w = 1.0 / (dist + 20.0)
        inv_dist = 1.0 / np.maximum(dist, 1e-6)
        unit_dv = dv * inv_dist[:, None]
        dir_scores[0] = float((np.maximum(unit_dv[:, 0], 0.0) * w).sum())   # +X
        dir_scores[1] = float((np.maximum(-unit_dv[:, 0], 0.0) * w).sum())  # -X
        dir_scores[2] = float((np.maximum(unit_dv[:, 1], 0.0) * w).sum())   # +Y
        dir_scores[3] = float((np.maximum(-unit_dv[:, 1], 0.0) * w).sum())  # -Y
        dir_scores[4] = float((np.maximum(unit_dv[:, 2], 0.0) * w).sum())   # +Z
        dir_scores[5] = float((np.maximum(-unit_dv[:, 2], 0.0) * w).sum())  # -Z
        s_sum = float(dir_scores.sum())
        if s_sum > 1e-8:
            dir_scores = (dir_scores / s_sum).astype(np.float32)

    c_pos, c_ext, c_rgb, c_cnt = _cluster_residual_voxels(
        rem_pts, rem_rgb, max_clusters=int(max_clusters)
    )
    return ResidualBlueprintReport(
        hull_iou=hull_iou,
        hull_recall=hull_recall,
        hull_precision=hull_precision,
        target_voxels=t_cnt,
        built_voxels=b_cnt,
        remaining_voxels=r_cnt,
        outside_hull_voxels=o_cnt,
        frontier_dir_scores=dir_scores,
        cluster_centers_mm=c_pos,
        cluster_extents_mm=c_ext,
        cluster_rgb=c_rgb,
        cluster_counts=c_cnt,
    )
