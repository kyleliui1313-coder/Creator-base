"""Local solid overlap sampling in mm for non-watertight LDraw meshes."""

from __future__ import annotations

from collections import OrderedDict
from threading import local

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from trimesh.ray.ray_pyembree import RayMeshIntersector

from creator_base.rollout_trace import count, timed

_rays = OrderedDict()
_RAY_CACHE_MAX = 256
_grids = local()
_GRID_BYTES = 32 * 1024 * 1024
_COARSE_MIN_VOXELS = 200_000
_COARSE_PITCH_MM = 0.30
_COARSE_MIN_SPEEDUP_RATIO = 16
_PARITY_MIN_ODD = 12

# 7 deterministic antipodal ray pairs (6 slightly-jittered cardinal + 8 diagonal)
# used to certify true solid interior vs sealed hollow cavities.
_PARITY_DIRS = np.array(
    [
        [1.0, 0.013, -0.017],
        [-1.0, -0.013, 0.017],
        [0.019, 1.0, 0.011],
        [-0.019, -1.0, -0.011],
        [-0.011, 0.017, 1.0],
        [0.011, -0.017, -1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
    ],
    dtype=np.float64,
)
_PARITY_DIRS /= np.linalg.norm(_PARITY_DIRS, axis=1, keepdims=True)

_STENCIL_OFFSETS = np.arange(-2, 3, dtype=np.float64)
_STENCIL_UU, _STENCIL_VV = np.meshgrid(_STENCIL_OFFSETS, _STENCIL_OFFSETS, indexing="ij")
_STENCIL_UU = _STENCIL_UU.ravel()
_STENCIL_VV = _STENCIL_VV.ravel()


def _caster(entry):
    mesh = entry.mesh
    # Retain the owner with the index. Never pickle an Embree scene in a Part Bank.
    key = id(mesh)
    item = _rays.pop(key, None)
    if item is None:
        count("bvh_builds")
        item = (mesh, RayMeshIntersector(trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)))
    else:
        count("bvh_hits")
    _rays[key] = item
    if len(_rays) > _RAY_CACHE_MAX:
        _rays.popitem(last=False)
    return item[1]


def _grid(entry, rot, off, vertices, origin, dims, pitch):
    """Reuse only identical crops of an immutable mesh, never rounded poses.

    A neighbour often changes without changing the base crop. Keep both the
    flood-filled grid and the shell, packed to one bit per cell each.
    """
    if not hasattr(_grids, "items"):
        _grids.items = OrderedDict()
        _grids.size = 0
    items = _grids.items
    arrays = (np.asarray(x) for x in (entry.centroid_mm, rot, off, origin))
    frame = tuple((a.dtype.str, a.shape, a.tobytes()) for a in arrays)
    key = (id(entry.mesh), frame, tuple(dims), pitch)
    cached = items.get(key)
    if cached is not None:
        count("grid_hits")
        items.move_to_end(key)
        size = int(np.prod(dims))
        return tuple(np.unpackbits(bits, count=size).view(bool).reshape(dims) for bits in cached[1:])
    count("grid_misses")
    result = _occupancy(entry, rot, off, vertices, origin, dims, pitch)
    packed = tuple(np.packbits(grid) for grid in result)
    # Retaining the mesh prevents id reuse, as in _caster.
    items[key] = (entry.mesh, *packed)
    _grids.size += sum(bits.nbytes for bits in packed)
    while _grids.size > _GRID_BYTES or len(items) > 64:
        _, (_, filled, shell) = items.popitem(last=False)
        _grids.size -= filled.nbytes + shell.nbytes
    return result


@timed
def _occupancy(entry, rot, off, vertices, origin, dims, pitch):
    """Flood air from all directly visible cells, including across the cropped ROI.

    Rasterize every hit, not just the outer envelope. A clear line to infinity
    witnesses exterior air, even in an open window surrounded by solid walls.
    """
    dims_t = (int(dims[0]), int(dims[1]), int(dims[2]))
    shell = np.zeros(dims_t, bool)
    air = np.zeros(dims_t, bool)
    ray = _caster(entry)
    v_min = vertices.min(0)
    v_max = vertices.max(0)
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        du, dv, da = dims_t[u], dims_t[v], dims_t[axis]
        # Only rays whose (u, v) coordinates intersect the mesh's 2D AABB can hit.
        # Leave a 1-voxel safety margin on each side; rays outside remain lo=+inf, hi=-inf.
        iu_lo = max(0, int(np.floor((v_min[u] - origin[u]) / pitch)) - 1)
        iu_hi = min(du, int(np.ceil((v_max[u] - origin[u]) / pitch)) + 2)
        iv_lo = max(0, int(np.floor((v_min[v] - origin[v]) / pitch)) - 1)
        iv_hi = min(dv, int(np.ceil((v_max[v] - origin[v]) / pitch)) + 2)

        lo_2d = np.full((du, dv), np.inf)
        hi_2d = np.full((du, dv), -np.inf)
        if iu_lo < iu_hi and iv_lo < iv_hi:
            nu = iu_hi - iu_lo
            nv = iv_hi - iv_lo
            n_rays = nu * nv
            lo_sub = np.full(n_rays, np.inf)
            hi_sub = np.full(n_rays, -np.inf)
            shell_t = shell.transpose(u, v, axis)
            axis_start = v_min[axis] - 1.0
            for start in range(0, n_rays, 32768):
                ids = np.arange(start, min(n_rays, start + 32768))
                org = np.empty((len(ids), 3))
                org[:, u] = origin[u] + pitch * (iu_lo + (ids // nv))
                org[:, v] = origin[v] + pitch * (iv_lo + (ids % nv))
                org[:, axis] = axis_start
                local = (org - off) @ rot + entry.centroid_mm
                dirs = np.broadcast_to(rot[axis], local.shape)
                _, hit, xyz = ray.intersects_id(local, dirs, multiple_hits=True, return_locations=True)
                if not len(hit):
                    continue
                z = ((xyz - entry.centroid_mm) @ rot[axis] + off[axis] - origin[axis]) / pitch
                if not np.isfinite(z).all():
                    raise ValueError("Nonfinite intersection")
                j = hit + start
                np.minimum.at(lo_sub, j, z)
                np.maximum.at(hi_sub, j, z)
                k = np.rint(z).astype(np.intp)
                ok = (k >= 0) & (k < da)
                if np.any(ok):
                    j_ok = j[ok]
                    shell_t[iu_lo + (j_ok // nv), iv_lo + (j_ok % nv), k[ok]] = True
            lo_2d[iu_lo:iu_hi, iv_lo:iv_hi] = lo_sub.reshape(nu, nv)
            hi_2d[iu_lo:iu_hi, iv_lo:iv_hi] = hi_sub.reshape(nu, nv)

        # Exact integer thresholds equivalent to:
        #   (z < lo_2d - 0.5) | (z > hi_2d + 0.5) for z in 0..da-1.
        # Avoid float64 promotion and non-contiguous transposed boolean writes.
        k_lo = np.where(
            np.isfinite(lo_2d),
            np.clip(np.ceil(lo_2d - 0.5), 0, da),
            da,
        ).astype(np.int32)
        k_hi = np.where(
            np.isfinite(hi_2d),
            np.clip(np.floor(hi_2d + 0.5), -1, da),
            -1,
        ).astype(np.int32)
        z_idx = np.arange(da, dtype=np.int32)
        if axis == 0:
            # u=1, v=2 -> lo_2d has shape (dims[1], dims[2])
            z_b = z_idx[:, None, None]
            air |= (z_b < k_lo[None, :, :]) | (z_b > k_hi[None, :, :])
        elif axis == 1:
            # u=2, v=0 -> lo_2d has shape (dims[2], dims[0]); transpose to (dims[0], 1, dims[2])
            z_b = z_idx[None, :, None]
            air |= (z_b < k_lo.T[:, None, :]) | (z_b > k_hi.T[:, None, :])
        else:
            # u=0, v=1 -> lo_2d has shape (dims[0], dims[1])
            z_b = z_idx[None, None, :]
            air |= (z_b < k_lo[:, :, None]) | (z_b > k_hi[:, :, None])
    # Treat hit cells as walls even if another axis grazes a triangle.
    outside = ndimage.binary_propagation(air & ~shell, mask=~shell)
    return ~outside, shell


def _batch_parity_inside(entry, rot, off, points_world):
    """Test 14 antipodal rays per witness point in one Embree call.

    Returns a boolean array of length M: True iff EVERY ray hits the mesh (no
    open escape to infinity) and at least _PARITY_MIN_ODD rays cross an odd
    number of distinct surfaces (ruling out hollow cavities sealed by a coarse
    voxel grid, such as a box with a sub-pitch pinhole).
    """
    n_pts = len(points_world)
    n_dirs = len(_PARITY_DIRS)
    ray = _caster(entry)
    p_local = (points_world - off) @ rot + entry.centroid_mm  # [M, 3]
    local_d = _PARITY_DIRS @ rot  # [14, 3]
    origins = np.repeat(p_local, n_dirs, axis=0)
    dirs = np.tile(local_d, (n_pts, 1))
    _, hit, xyz = ray.intersects_id(origins, dirs, multiple_hits=True, return_locations=True)
    ok = np.zeros(n_pts, dtype=bool)
    if not len(hit):
        return ok
    # Compute signed distance along each ray
    t_vals = np.sum((xyz - origins[hit]) * dirs[hit], axis=1)
    pos = t_vals > 1e-5
    hit = hit[pos]
    t_vals = t_vals[pos]
    if not len(hit):
        return ok
    # Group by ray index via lexicographic sort on (ray_id, t)
    order = np.lexsort((t_vals, hit))
    hit_s = hit[order]
    t_s = t_vals[order]
    # Deduplicate coplanar/shared-edge hits within 1e-3 mm on the same ray
    is_new = np.empty(len(hit_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = (hit_s[1:] != hit_s[:-1]) | ((t_s[1:] - t_s[:-1]) > 1e-3)
    counts = np.bincount(hit_s[is_new], minlength=n_pts * n_dirs).reshape(n_pts, n_dirs)
    no_escape = np.all(counts >= 1, axis=1)
    odd_counts = np.sum((counts & 1) == 1, axis=1)
    ok = no_escape & (odd_counts >= _PARITY_MIN_ODD)
    return ok


def _fine_stencil_clear(entry, rot, off, v_min, w_fine, pitch):
    """Verify exact fine-grid 5x5x5 cube around w_fine has zero shell hits and is bracketed on all 6 sides."""
    ray = _caster(entry)
    margin = 2.5 * pitch
    u_off = _STENCIL_UU * pitch
    v_off = _STENCIL_VV * pitch
    n_rays = len(u_off)
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        org = np.empty((n_rays, 3), dtype=np.float64)
        org[:, u] = w_fine[u] + u_off
        org[:, v] = w_fine[v] + v_off
        org[:, axis] = v_min[axis] - 1.0
        local = (org - off) @ rot + entry.centroid_mm
        dirs = np.broadcast_to(rot[axis], local.shape)
        _, hit, xyz = ray.intersects_id(local, dirs, multiple_hits=True, return_locations=True)
        if not len(hit):
            return False
        z = (xyz - entry.centroid_mm) @ rot[axis] + off[axis] - w_fine[axis]
        if not np.isfinite(z).all() or np.any(np.abs(z) <= margin):
            return False
        lo = np.full(n_rays, np.inf)
        hi = np.full(n_rays, -np.inf)
        np.minimum.at(lo, hit, z)
        np.maximum.at(hi, hit, z)
        if np.any(lo >= -margin) or np.any(hi <= margin):
            return False
    return True


def _try_coarse_deep_exit(a, b, rotation, offset, va, vb, lo, hi, origin, dims, pitch, tolerance):
    """Mathematically safe coarse-to-fine deep-penetration early exit.

    Returns a certified negative penetration estimate (< -tolerance) ONLY when:
      1. A coarse grid (pitch ~0.30 mm) detects a deep overlap core (c_depth >= 2);
      2. A spatially stratified witness inside the coarse overlap core (away from
         coarse shells) passes 14-direction antipodal ray parity with 0 escapes on
         BOTH meshes (proving true solid interior, not a coarse-sealed hollow cavity);
      3. The exact fine-grid 5x5x5 neighborhood at `pitch` around the snapped witness
         has ZERO surface hits and is strictly bracketed along all 3 axes on BOTH
         meshes, guaranteeing depth >= 2 on the fine 0.05 mm grid.

    For any near-boundary, thin-wall, open-cavity, or uncertified case, returns None
    so `solid_gap` executes the exact 0.05 mm fine grid with zero precision loss.
    """
    coarse_pitch = max(pitch * 6.0, _COARSE_PITCH_MM)
    c_origin = lo - 0.6 + coarse_pitch * 0.317
    c_dims = np.ceil((hi - lo + 1.2) / coarse_pitch).astype(int) + 1
    if np.any(c_dims < 5):
        return None
    if int(np.prod(c_dims)) * _COARSE_MIN_SPEEDUP_RATIO > int(np.prod(dims)):
        return None

    c_aa, c_sa = _grid(a, np.eye(3), np.zeros(3), va, c_origin, c_dims, coarse_pitch)
    c_bb, c_sb = _grid(b, rotation, offset, vb, c_origin, c_dims, coarse_pitch)
    c_overlap = c_aa & c_bb
    if not c_overlap.any() or not (c_overlap & ~(c_sa & c_sb)).any():
        return None

    c_box = ndimage.find_objects(c_overlap, max_label=1)[0]
    c_core = np.pad(c_overlap[c_box], 1)
    c_dt = ndimage.distance_transform_cdt(c_core, metric="chessboard")[1:-1, 1:-1, 1:-1]
    c_depth = int(c_dt.max())
    if c_depth < 1:
        return None

    # Prefer deepest interior witnesses strictly clear of both coarse shells
    # (avoids LDraw internal seams); fall back to c_dt >= 1 interior witnesses
    # for thin-walled overlaps (0.6-1.6 mm), since safety is certified at fine pitch.
    no_shell = ~c_sa[c_box] & ~c_sb[c_box]
    cand_mask = (c_dt >= 2) & no_shell
    if not cand_mask.any():
        cand_mask = (c_dt >= 1) & no_shell
    if not cand_mask.any():
        return None

    pts_sub = np.argwhere(cand_mask)
    n_cands = len(pts_sub)
    # Spatially stratify up to 12 candidate witnesses across the overlap region.
    if n_cands > 12:
        pick = np.linspace(0, n_cands - 1, 12, dtype=int)
        pts_sub = pts_sub[pick]

    box_start = np.array([c_box[k].start for k in range(3)], dtype=np.int64)
    w_coarse = c_origin + (pts_sub + box_start) * coarse_pitch
    # Snap each witness to its nearest interior fine-grid voxel center.
    idx_fine = np.rint((w_coarse - origin) / pitch).astype(np.int64)
    valid_bounds = np.all((idx_fine >= 2) & (idx_fine <= (dims - 3)), axis=1)
    if not np.any(valid_bounds):
        return None
    idx_fine = idx_fine[valid_bounds]
    w_fine_all = origin + idx_fine * pitch

    eye3 = np.eye(3, dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)
    ok_a = _batch_parity_inside(a, eye3, zero3, w_fine_all)
    if not np.any(ok_a):
        return None
    cand_idx = np.flatnonzero(ok_a)
    ok_b = _batch_parity_inside(b, rotation, offset, w_fine_all[cand_idx])
    both_idx = cand_idx[ok_b]
    if not len(both_idx):
        return None

    va_min = va.min(0)
    vb_min = vb.min(0)
    for ci in both_idx:
        wf = w_fine_all[ci]
        if _fine_stencil_clear(a, eye3, zero3, va_min, wf, pitch) and _fine_stencil_clear(
            b, rotation, offset, vb_min, wf, pitch
        ):
            count("solid_coarse_early_exits")
            est = -float(2 * max(c_depth - 1, 1) * coarse_pitch)
            return min(est, -float(4 * pitch), -float(tolerance + pitch))
    return None


@timed
def solid_gap(a, b, rotation, offset, tolerance, pitch=0.05, *, rib_contacts=None):
    """Signed grid estimate. Refuse oversize queries rather than coarsen the grid."""
    pitch = min(pitch, tolerance)
    if pitch <= 0:
        return None
    va = a.mesh.vertices.astype(float) - a.centroid_mm
    vb = (b.mesh.vertices.astype(float) - b.centroid_mm) @ rotation.T + offset
    lo = np.maximum(va.min(0), vb.min(0))
    hi = np.minimum(va.max(0), vb.max(0))
    if np.any(hi < lo - 0.5):
        return float(np.max(lo - hi))
    # Include neighbouring surfaces for gap measurements.
    origin = lo - 0.6 + pitch * 0.317
    dims = np.ceil((hi - lo + 1.2) / pitch).astype(int) + 1
    if np.any(dims <= 0) or np.prod(dims) > 24_000_000:
        return None
    if rib_contacts is None and int(np.prod(dims)) > _COARSE_MIN_VOXELS:
        early = _try_coarse_deep_exit(
            a, b, rotation, offset, va, vb, lo, hi, origin, dims, pitch, tolerance
        )
        if early is not None:
            return early
    aa, sa = _grid(a, np.eye(3), np.zeros(3), va, origin, dims, pitch)
    bb, sb = _grid(b, rotation, offset, vb, origin, dims, pitch)
    overlap = aa & bb
    if not overlap.any():
        if not sa.any() or not sb.any():
            return 1.0
        # A bounded search suffices: distances above snap are not supports.
        dist = cKDTree(np.argwhere(sa)).query(np.argwhere(sb), distance_upper_bound=0.55 / pitch)[0]
        return min(0.6, float(dist.min()) * pitch)
    if rib_contacts is not None:
        # Remove only voxel witnesses within a sampled radial interference
        # interval. Keep the original flood fill, including exterior flanges.
        idx = np.argwhere(overlap & ~(sa & sb))
        if len(idx):
            overlap[tuple(idx.T)] &= ~rib_contacts(origin + idx * pitch, pitch)
    if not (overlap & ~(sa & sb)).any():
        return 0.0
    # The deepest sampled interior point supplies an overlap witness.
    box = ndimage.find_objects(overlap, max_label=1)[0]
    core = np.pad(overlap[box], 1)
    depth = ndimage.distance_transform_cdt(core, metric="chessboard").max()
    # A one-cell witness is ambiguous. Defer to the broad phase instead
    # of inventing a signed penetration or granting a clearance.
    if depth < 2:
        return None
    return -float(2 * (depth - 1) * pitch)
