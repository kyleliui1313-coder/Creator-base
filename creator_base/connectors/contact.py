"""Narrow phase for opposed stud and receiving surfaces, in millimetres."""
from __future__ import annotations

import numpy as np
import torch
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from creator_base.geometry.kinematics import quat_to_rotmat_np


def _surface(vertices, faces, xy, side):
    # Look toward the mating plane. Use the outer envelope of each part.
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    ray = RayMeshIntersector(mesh)
    z = vertices[:, 2].max() + 1 if side == 1 else vertices[:, 2].min() - 1
    starts = np.column_stack((xy, np.full(len(xy), z)))
    dirs = np.zeros_like(starts)
    dirs[:, 2] = -side
    height = np.full(len(xy), np.nan)
    for i in range(0, len(xy), 32768):
        _, idx, hits = ray.intersects_id(starts[i:i+32768], dirs[i:i+32768],
                                         multiple_hits=False, return_locations=True)
        height[i + idx] = hits[:, 2]
    return height


def _mesh_gap(base, child, rotation, offset, site, tolerance):
    """Signed insertion-axis clearance over the shared footprint.

    Return None if a valid contact cannot be established. No exception is made
    for the volume of studs. Real clearance must exist in the opposite part.
    """
    n, t = site["normal"], site["tangent"]
    basis = np.column_stack((t, np.cross(n, t), n))
    a = (base.mesh.vertices - base.centroid_mm - site["point"]) @ basis
    b = ((child.mesh.vertices - child.centroid_mm) @ rotation.T + offset - site["point"]) @ basis
    lo = np.maximum(a.min(0), b.min(0))[:2]
    hi = np.minimum(a.max(0), b.max(0))[:2]
    # A single straight insertion is only supported for facing surfaces.
    if (hi <= lo).any() or not np.isfinite([*lo, *hi]).all():
        return None
    step = 0.10
    dims = np.ceil((hi - lo) / step)
    if np.prod(dims) > 500000:
        return None
    x, y = [l + (np.arange(int(k)) + .5) * (h - l) / k for l, h, k in zip(lo, hi, dims)]
    xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    top = _surface(a, base.mesh.faces, xy, 1)
    bottom = _surface(b, child.mesh.faces, xy, -1)
    gaps = bottom - top
    finite = np.isfinite(gaps)
    if not finite.any() or not (finite & (np.abs(gaps) <= tolerance)).any():
        return None
    return float(gaps[finite].min())


@torch.no_grad()
def mating_gap(vocab, first, second, tolerance):
    """Return signed gap for a compatible paired mesh, or defer to the OBB test."""
    for origin, moving in ((first, second), (second, first)):
        if not (0 <= origin.vocab_index < len(vocab) and 0 <= moving.vocab_index < len(vocab)):
            return None
        base = vocab.get_by_index(origin.vocab_index)
        child = vocab.get_by_index(moving.vocab_index)
        if (base.part_id != origin.part_id or child.part_id != moving.part_id
                or base.mesh is None or child.mesh is None or base.is_folded or child.is_folded):
            return None
        a = quat_to_rotmat_np(origin.quat_xyzw).astype(float)
        rotation = a.T @ quat_to_rotmat_np(moving.quat_xyzw)
        offset = a.T @ (moving.pos_mm - origin.pos_mm)
        sockets = [r for r in child.ports if r["role"] == 2]
        for site in base.ports:
            if site["role"] != 1:
                continue
            for socket in sockets:
                delta = site["point"] - rotation @ socket["point"] - offset
                if (np.linalg.norm(delta) > .1 or
                        site["normal"] @ rotation @ socket["normal"] > -.999):
                    continue
                widths = torch.tensor([site["width"], socket["width"]], dtype=torch.float32)
                if not torch.isfinite(widths).all() or vocab.connector.metric(*widths).item() < 0:
                    continue
                score = vocab.connector.model.affinity(site["feature"], socket["feature"])
                if score.item() > 0:
                    return _mesh_gap(base, child, rotation, offset, site, tolerance)
    return None
