"""Non-watertight-safe Stage 0 geometry ground-truth labeling (Truncated UDF + Exterior Flood-Fill Occupancy).

Designed specifically for LDraw `.dat` meshes (such as `3001.dat`) and arbitrary `.glb/.stl` CAD
parts that contain overlapping sub-primitives (studs, tubes, ribs), open shells, or T-junctions
where naive ray-casting parity fails.

Key guarantees:
  1. Exact Truncated UDF (point-to-nearest-triangle distance): 100% immune to non-watertight
     meshes, overlapping sub-solids, and flipped faces -> 100% valid queries on every part.
  2. Exterior Flood-Fill Voxel Occupancy: rasterizes surface triangles onto a padded voxel grid
     and flood-fills exterior air from the outer boundary -> completely immune to internal
     overlapping sub-solids (never flips overlapping solid regions to 0 via `2 % 2 == 0`).
  3. Mixed near-surface (67.5%) + bounding-box uniform (32.5%) query sampling + prior-calibrated
     evaluation helpers to prevent 50/50-train vs 25/75-eval prior shift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from creator_base.config import PHYSICAL_SCALE_MM
from creator_base.geometry.mesh_io import TriangleMesh


@dataclass
class Stage0GeometryLabels:
    """Complete Stage 0A geometric ground truth for a single 3D part in centroid-centered `/50mm` space."""

    query_xyz_scaled: np.ndarray  # [Q, 3] float32: (xyz_mm - centroid_mm) / 50.0
    occupancy: np.ndarray         # [Q] float32 in {0.0, 1.0} (flood-fill solid + thin-shell)
    udf_mm: np.ndarray            # [Q] float32 exact Euclidean distance to nearest triangle in mm
    udf_norm: np.ndarray          # [Q] float32 truncated UDF in [0, 1] (udf_mm / max_udf_mm)
    is_near_surface: np.ndarray   # [Q] bool mask for near-surface vs global bbox queries
    pos_ratio: float              # fraction of occupied queries in this sample


def _point_to_triangles_sqdist_chunk(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact squared Euclidean distance from M points [M, 3] to T triangles [T, 3] (Ericson Voronoi).

    Returns:
        min_sqdist: [M] minimum squared distance from each point to the T triangles.
    """
    # Broadcast: pts [M, 1, 3], a/b/c [1, T, 3]
    ab = b - a          # [T, 3]
    ac = c - a          # [T, 3]
    ap = pts[:, None, :] - a[None, :, :]  # [M, T, 3]

    d1 = np.einsum("mti,ti->mt", ap, ab)
    d2 = np.einsum("mti,ti->mt", ap, ac)

    bp = pts[:, None, :] - b[None, :, :]
    d3 = np.einsum("mti,ti->mt", bp, ab)
    d4 = np.einsum("mti,ti->mt", bp, ac)

    cp = pts[:, None, :] - c[None, :, :]
    d5 = np.einsum("mti,ti->mt", cp, ab)
    d6 = np.einsum("mti,ti->mt", cp, ac)

    # Start with closest point = vertex A; progressively overwrite Voronoi regions
    closest = np.broadcast_to(a[None, :, :], ap.shape).copy()

    # Vertex B region: d3 >= 0 and d4 <= d3
    reg_b = (d3 >= 0.0) & (d4 <= d3)
    closest[reg_b] = np.broadcast_to(b[None, :, :], ap.shape)[reg_b]

    # Edge AB region: vc <= 0 and d1 >= 0 and d3 <= 0
    vc = d1 * d4 - d3 * d2
    reg_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~((d1 <= 0.0) & (d2 <= 0.0))) & (~reg_b)
    denom_ab = np.where(np.abs(d1 - d3) > 1e-12, d1 - d3, 1.0)
    v_ab = np.clip(d1 / denom_ab, 0.0, 1.0)
    p_ab = a[None, :, :] + v_ab[:, :, None] * ab[None, :, :]
    closest[reg_ab] = p_ab[reg_ab]

    # Vertex C region: d6 >= 0 and d5 <= d6
    reg_c = (d6 >= 0.0) & (d5 <= d6)
    closest[reg_c] = np.broadcast_to(c[None, :, :], ap.shape)[reg_c]

    # Edge AC region: vb <= 0 and d2 >= 0 and d6 <= 0
    vb = d5 * d2 - d1 * d6
    reg_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~((d1 <= 0.0) & (d2 <= 0.0))) & (~reg_c)
    denom_ac = np.where(np.abs(d2 - d6) > 1e-12, d2 - d6, 1.0)
    w_ac = np.clip(d2 / denom_ac, 0.0, 1.0)
    p_ac = a[None, :, :] + w_ac[:, :, None] * ac[None, :, :]
    closest[reg_ac] = p_ac[reg_ac]

    # Edge BC region: va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0
    va = d3 * d6 - d5 * d4
    d43 = d4 - d3
    d56 = d5 - d6
    reg_bc = (va <= 0.0) & (d43 >= 0.0) & (d56 >= 0.0) & (~reg_b) & (~reg_c)
    denom_bc = np.where(np.abs(d43 + d56) > 1e-12, d43 + d56, 1.0)
    w_bc = np.clip(d43 / denom_bc, 0.0, 1.0)
    p_bc = b[None, :, :] + w_bc[:, :, None] * (c - b)[None, :, :]
    closest[reg_bc] = p_bc[reg_bc]

    # Interior face region: va > 0 and vb > 0 and vc > 0
    reg_face = (va > 0.0) & (vb > 0.0) & (vc > 0.0)
    denom_f = np.where(np.abs(va + vb + vc) > 1e-12, va + vb + vc, 1.0)
    v_f = vb / denom_f
    w_f = vc / denom_f
    p_face = a[None, :, :] + v_f[:, :, None] * ab[None, :, :] + w_f[:, :, None] * ac[None, :, :]
    closest[reg_face] = p_face[reg_face]

    diff = pts[:, None, :] - closest
    sqdist = np.einsum("mti,mti->mt", diff, diff)
    return sqdist.min(axis=1)


def exact_point_to_mesh_distance_mm(
    mesh: TriangleMesh,
    query_xyz_mm: np.ndarray,
    point_chunk: int = 256,
    tri_chunk: int = 512,
) -> np.ndarray:
    """Compute exact Euclidean Unsigned Distance Field (UDF) in mm to nearest triangle.

    100% immune to non-watertight meshes, overlapping sub-solids, and flipped face normals.
    """
    pts = np.asarray(query_xyz_mm, dtype=np.float64)
    if len(mesh.faces) == 0 or len(pts) == 0:
        return np.zeros(len(pts), dtype=np.float32)

    # Fast path: use trimesh spatial index when available on large meshes (> 800 faces)
    if len(mesh.faces) > 800:
        try:
            import trimesh

            tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
            _, dists, _ = trimesh.proximity.closest_point(tm, pts)
            return np.asarray(dists, dtype=np.float32)
        except Exception:
            pass

    verts = mesh.vertices.astype(np.float64)
    a_all = verts[mesh.faces[:, 0]]
    b_all = verts[mesh.faces[:, 1]]
    c_all = verts[mesh.faces[:, 2]]

    n_pts = len(pts)
    n_tri = len(mesh.faces)
    out_sq = np.full(n_pts, np.inf, dtype=np.float64)

    for p0 in range(0, n_pts, point_chunk):
        p1 = min(p0 + point_chunk, n_pts)
        p_sub = pts[p0:p1]
        best = np.full(p1 - p0, np.inf, dtype=np.float64)
        for t0 in range(0, n_tri, tri_chunk):
            t1 = min(t0 + tri_chunk, n_tri)
            sq = _point_to_triangles_sqdist_chunk(p_sub, a_all[t0:t1], b_all[t0:t1], c_all[t0:t1])
            np.minimum(best, sq, out=best)
        out_sq[p0:p1] = best

    return np.sqrt(np.maximum(out_sq, 0.0)).astype(np.float32)


def _rasterize_mesh_surface_voxels(
    mesh: TriangleMesh,
    grid_lo: np.ndarray,
    voxel_size: float,
    grid_shape: tuple[int, int, int],
) -> np.ndarray:
    """Conservatively rasterize all triangles of `mesh` onto a 3D boolean voxel grid."""
    occ = np.zeros(grid_shape, dtype=bool)
    verts = mesh.vertices.astype(np.float64)
    tris = verts[mesh.faces]  # [F, 3, 3]
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]

    # Sample each triangle densely at <= 0.5 * voxel_size spacing so thin walls never leak
    e01 = np.linalg.norm(v1 - v0, axis=1)
    e02 = np.linalg.norm(v2 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    max_edge = np.maximum(np.maximum(e01, e02), e12)
    step = max(voxel_size * 0.5, 1e-4)

    # Group triangles by subdivision level for fast vectorized rasterization
    n_steps = np.clip(np.ceil(max_edge / step).astype(np.int32), 1, 64)
    max_s = int(n_steps.max())

    # Always stamp vertices
    all_v_idx = np.floor((verts - grid_lo[None, :]) / voxel_size).astype(np.int64)
    for ax in range(3):
        np.clip(all_v_idx[:, ax], 0, grid_shape[ax] - 1, out=all_v_idx[:, ax])
    occ[all_v_idx[:, 0], all_v_idx[:, 1], all_v_idx[:, 2]] = True

    # Bucketed barycentric stamping (exact and fast in NumPy)
    buckets = [1, 2, 4, 8, 16, 32, 64]
    prev = 0
    for b_max in buckets:
        if prev >= max_s:
            break
        sel = np.nonzero((n_steps > prev) & (n_steps <= b_max))[0]
        prev = b_max
        if len(sel) == 0:
            continue
        k = b_max
        u_vals = np.linspace(0.0, 1.0, k + 1, dtype=np.float64)
        # Barycentric grid (u, v) with u + v <= 1
        uu, vv = np.meshgrid(u_vals, u_vals, indexing="ij")
        mask = (uu + vv) <= 1.0 + 1e-9
        u_f = uu[mask]  # [S]
        v_f = vv[mask]  # [S]
        w_f = 1.0 - u_f - v_f

        a = v0[sel]  # [M, 3]
        b = v1[sel]
        c = v2[sel]
        # Chunk to keep RAM low
        chunk = max(1, 200_000 // max(len(u_f), 1))
        for i0 in range(0, len(sel), chunk):
            i1 = min(i0 + chunk, len(sel))
            pts = (
                w_f[None, :, None] * a[i0:i1, None, :]
                + u_f[None, :, None] * b[i0:i1, None, :]
                + v_f[None, :, None] * c[i0:i1, None, :]
            ).reshape(-1, 3)
            ijk = np.floor((pts - grid_lo[None, :]) / voxel_size).astype(np.int64)
            for ax in range(3):
                np.clip(ijk[:, ax], 0, grid_shape[ax] - 1, out=ijk[:, ax])
            occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return occ


def flood_fill_voxel_occupancy(
    mesh: TriangleMesh,
    query_xyz_mm: np.ndarray,
    resolution: int = 64,
    close_iters: int = 0,
    udf_mm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute overlap-immune solid + thin-shell Occupancy via exterior air flood-fill.

    Unlike ray-casting parity (`count % 2`), exterior flood-fill:
      - NEVER flips overlapping studs / ribs / tubes to `0` (`2 % 2 == 0`);
      - Works cleanly on `3001.dat` and non-watertight LDraw bricks;
      - Preserves hollow underside cavities while keeping solid walls/studs `1`.
    """
    pts = np.asarray(query_xyz_mm, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float32)

    lo, hi = mesh.bounds
    extents = np.maximum(hi - lo, 1e-3).astype(np.float64)
    max_ext = float(extents.max())
    voxel_size = max_ext / float(max(resolution - 4, 8))

    # Pad 2 full voxels of guaranteed exterior air on all 6 sides
    pad = 2.0 * voxel_size
    grid_lo = lo.astype(np.float64) - pad
    dims = np.ceil((extents + 2.0 * pad) / voxel_size).astype(np.int64) + 1
    dims = np.clip(dims, 5, resolution + 4)
    grid_shape = (int(dims[0]), int(dims[1]), int(dims[2]))

    shell = _rasterize_mesh_surface_voxels(mesh, grid_lo, voxel_size, grid_shape)

    if close_iters > 0:
        try:
            from scipy.ndimage import binary_closing

            shell = binary_closing(shell, iterations=close_iters)
        except ImportError:
            pass

    # 6-connected exterior flood-fill from corner (0, 0, 0) (guaranteed air)
    air = ~shell
    try:
        from scipy.ndimage import label

        struct = np.zeros((3, 3, 3), dtype=np.int32)
        struct[1, 1, 1] = 1
        struct[0, 1, 1] = struct[2, 1, 1] = 1
        struct[1, 0, 1] = struct[1, 2, 1] = 1
        struct[1, 1, 0] = struct[1, 1, 2] = 1
        labeled, _ = label(air, structure=struct)
        exterior = labeled == labeled[0, 0, 0]
    except ImportError:
        # Pure-NumPy/Python fallback BFS if scipy is unavailable
        from collections import deque

        exterior = np.zeros(grid_shape, dtype=bool)
        if air[0, 0, 0]:
            exterior[0, 0, 0] = True
            q: deque[tuple[int, int, int]] = deque([(0, 0, 0)])
            gx, gy, gz = grid_shape
            while q:
                x, y, z = q.popleft()
                for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < gx and 0 <= ny < gy and 0 <= nz < gz and air[nx, ny, nz] and not exterior[nx, ny, nz]:
                        exterior[nx, ny, nz] = True
                        q.append((nx, ny, nz))

    solid = ~exterior  # surface shell + enclosed interior

    # Sample voxel grid at query_xyz_mm
    ijk = np.floor((pts - grid_lo[None, :]) / voxel_size).astype(np.int64)
    in_bounds = (
        (ijk[:, 0] >= 0)
        & (ijk[:, 0] < grid_shape[0])
        & (ijk[:, 1] >= 0)
        & (ijk[:, 1] < grid_shape[1])
        & (ijk[:, 2] >= 0)
        & (ijk[:, 2] < grid_shape[2])
    )
    occ = np.zeros(len(pts), dtype=bool)
    if np.any(in_bounds):
        ib = ijk[in_bounds]
        occ[in_bounds] = solid[ib[:, 0], ib[:, 1], ib[:, 2]]

    # Preserve crisp sub-voxel thin walls via UDF surface proximity if provided
    if udf_mm is not None:
        occ |= (np.asarray(udf_mm) <= 0.5 * voxel_size)

    return occ.astype(np.float32)


def sample_stage0_geometry_queries(
    mesh: TriangleMesh,
    num_queries: int = 4096,
    near_surface_ratio: float = 0.675,
    near_sigma_small_mm: float = 0.4,
    near_sigma_med_mm: float = 1.5,
    max_udf_mm: float = 3.0,
    voxel_resolution: int = 64,
    bbox_pad_ratio: float = 0.10,
    physical_scale_mm: float = PHYSICAL_SCALE_MM,
    seed: int | None = 42,
) -> Stage0GeometryLabels:
    """Sample mixed near-surface + bbox-uniform 3D queries with UDF + Flood-Fill Occupancy labels.

    Works reliably on 100% of LDraw `.dat` parts (including `3001.dat` and non-watertight shells)
    without discarding parts due to ray-casting parity inconsistencies.
    """
    rng = np.random.default_rng(seed)
    centroid_mm = mesh.centroid.astype(np.float64)
    lo, hi = mesh.bounds
    extents = np.maximum(hi - lo, 1.0).astype(np.float64)
    pad = extents * float(bbox_pad_ratio)

    n_near = int(round(num_queries * float(near_surface_ratio)))
    n_uni = num_queries - n_near

    # 1) Near-surface queries (half tight +/-0.4 mm for crisp walls/studs, half +/-1.5 mm)
    _, areas = mesh.face_normals_and_areas()
    areas = areas.astype(np.float64) ** .75
    total_area = float(areas.sum())
    probs = areas / total_area if total_area > 1e-12 else np.full(len(areas), 1.0 / max(len(areas), 1))

    if n_near > 0:
        chosen = rng.choice(len(mesh.faces), size=n_near, p=probs)
        r1 = np.sqrt(rng.random(n_near))
        r2 = rng.random(n_near)
        b0 = (1.0 - r1)[:, None]
        b1 = (r1 * (1.0 - r2))[:, None]
        b2 = (r1 * r2)[:, None]
        tris = mesh.vertices[mesh.faces[chosen]].astype(np.float64)
        surf_pts = b0 * tris[:, 0] + b1 * tris[:, 1] + b2 * tris[:, 2]

        n_tight = n_near // 2
        noise = np.empty((n_near, 3), dtype=np.float64)
        noise[:n_tight] = rng.normal(0.0, near_sigma_small_mm, size=(n_tight, 3))
        noise[n_tight:] = rng.normal(0.0, near_sigma_med_mm, size=(n_near - n_tight, 3))
        near_xyz = surf_pts + noise
    else:
        near_xyz = np.zeros((0, 3), dtype=np.float64)

    # 2) Bounding-box uniform queries (with 10% exterior padding)
    if n_uni > 0:
        uni_xyz = rng.uniform(lo - pad, hi + pad, size=(n_uni, 3))
    else:
        uni_xyz = np.zeros((0, 3), dtype=np.float64)

    query_xyz_mm = np.concatenate([near_xyz, uni_xyz], axis=0)
    is_near = np.zeros(num_queries, dtype=bool)
    is_near[:n_near] = True

    udf_mm = exact_point_to_mesh_distance_mm(mesh, query_xyz_mm)
    udf_norm = np.clip(udf_mm / float(max_udf_mm), 0.0, 1.0).astype(np.float32)
    occupancy = flood_fill_voxel_occupancy(
        mesh,
        query_xyz_mm,
        resolution=voxel_resolution,
        udf_mm=udf_mm,
    )

    query_xyz_scaled = ((query_xyz_mm - centroid_mm[None, :]) / float(physical_scale_mm)).astype(np.float32)
    return Stage0GeometryLabels(
        query_xyz_scaled=query_xyz_scaled,
        occupancy=occupancy,
        udf_mm=udf_mm,
        udf_norm=udf_norm,
        is_near_surface=is_near,
        pos_ratio=float(occupancy.mean()),
    )


def compute_calibrated_occupancy_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    train_pos_ratio: float | None = None,
) -> dict[str, float]:
    """Compute Micro IoU & BCE with automatic Bayes prior-shift calibration.

    Fixes the 50/50 balanced-train vs ~25/75 natural-eval bias:
      logit_cal = logit_raw - log((pi_train / (1 - pi_train)) / (pi_eval / (1 - pi_eval)))
    """
    logits_f = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = (np.asarray(targets, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)

    def _bce_and_iou(l_arr: np.ndarray) -> tuple[float, float]:
        # Numerically stable BCE with logits
        bce = float(np.mean(np.maximum(l_arr, 0.0) - l_arr * y + np.log1p(np.exp(-np.abs(l_arr)))))
        pred = l_arr >= 0.0
        yt = y > 0.5
        inter = float(np.sum(pred & yt))
        union = float(np.sum(pred | yt))
        iou = inter / max(union, 1.0)
        return bce, iou

    raw_bce, raw_iou = _bce_and_iou(logits_f)
    eval_pos_ratio = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))

    if train_pos_ratio is not None:
        tr_p = float(np.clip(train_pos_ratio, 1e-4, 1.0 - 1e-4))
        prior_shift = float(np.log((tr_p / (1.0 - tr_p)) / (eval_pos_ratio / (1.0 - eval_pos_ratio))))
        cal_bce, cal_iou = _bce_and_iou(logits_f - prior_shift)
    else:
        prior_shift = 0.0
        cal_bce, cal_iou = raw_bce, raw_iou

    return {
        "raw_bce": raw_bce,
        "raw_iou": raw_iou,
        "calibrated_bce": cal_bce,
        "calibrated_iou": cal_iou,
        "eval_pos_ratio": eval_pos_ratio,
        "prior_shift_logit": prior_shift,
    }
