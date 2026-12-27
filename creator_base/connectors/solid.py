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
_grids = local()
_GRID_BYTES = 32 * 1024 * 1024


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
    if len(_rays) > 32:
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
    shell = np.zeros(dims, bool)
    air = np.zeros(dims, bool)
    ray = _caster(entry)
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        count = dims[u] * dims[v]
        lo = np.full(count, np.inf)
        hi = np.full(count, -np.inf)
        for start in range(0, count, 32768):
            ids = np.arange(start, min(count, start + 32768))
            org = np.empty((len(ids), 3))
            org[:, u] = origin[u] + pitch * (ids // dims[v])
            org[:, v] = origin[v] + pitch * (ids % dims[v])
            org[:, axis] = vertices[:, axis].min() - 1
            local = (org - off) @ rot + entry.centroid_mm
            dirs = np.broadcast_to(rot[axis], local.shape)
            _, hit, xyz = ray.intersects_id(local, dirs, multiple_hits=True, return_locations=True)
            if not len(hit):
                continue
            z = ((xyz - entry.centroid_mm) @ rot[axis] + off[axis] - origin[axis]) / pitch
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite intersection")
            j = hit + start
            np.minimum.at(lo, j, z)
            np.maximum.at(hi, j, z)
            k = np.rint(z).astype(int)
            ok = (k >= 0) & (k < dims[axis])
            shell.transpose(u, v, axis)[j[ok] // dims[v], j[ok] % dims[v], k[ok]] = True
        z = np.arange(dims[axis])
        visible = air.transpose(u, v, axis)
        shape = (dims[u], dims[v], 1)
        visible |= z < lo.reshape(shape) - 0.5
        visible |= z > hi.reshape(shape) + 0.5
    # Treat hit cells as walls even if another axis grazes a triangle.
    outside = ndimage.binary_propagation(air & ~shell, mask=~shell)
    return ~outside, shell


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
