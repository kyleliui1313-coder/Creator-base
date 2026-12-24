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


@torch.no_grad()
def inspect_mating_gap(vocab, first, second, tolerance) -> dict:
    """Read-only forensic breakdown explaining whether/why `mating_gap` triggered for `(first, second)`."""
    info = {
        "has_stud_socket_fine_check": True,
        "has_axial_fine_check": False,
        "mating_gap_triggered": False,
        "mesh_clearance_mm": None,
        "skip_reason": "unknown",
        "closest_stud_socket_dist_mm": None,
        "closest_stud_socket_angle_deg": None,
        "closest_stud_socket_width_metric": None,
        "closest_stud_socket_affinity": None,
        "closest_axial_dist_mm": None,
        "closest_axial_angle_deg": None,
        "closest_axial_roles": None,
    }
    if vocab is None or vocab.connector is None:
        info["skip_reason"] = "missing_mesh_or_connector"
        return info

    best_ss = None  # (dist, angle_deg, width_metric, affinity, site, base, child, R, t)
    best_ax = None  # (dist, angle_deg, [r_a, r_b])
    any_missing_mesh = False

    for origin, moving in ((first, second), (second, first)):
        if not (0 <= origin.vocab_index < len(vocab) and 0 <= moving.vocab_index < len(vocab)):
            any_missing_mesh = True
            continue
        base = vocab.get_by_index(origin.vocab_index)
        child = vocab.get_by_index(moving.vocab_index)
        if (base.part_id != origin.part_id or child.part_id != moving.part_id
                or base.mesh is None or child.mesh is None or base.is_folded or child.is_folded):
            any_missing_mesh = True
            continue
        a = quat_to_rotmat_np(origin.quat_xyzw).astype(float)
        rotation = a.T @ quat_to_rotmat_np(moving.quat_xyzw)
        offset = a.T @ (moving.pos_mm - origin.pos_mm)

        # 1) Track closest stud (1) <-> socket (2) pair and test exact mating_gap gates
        sockets = [r for r in child.ports if r["role"] == 2]
        for site in base.ports:
            if site["role"] != 1:
                continue
            for socket in sockets:
                delta = site["point"] - rotation @ socket["point"] - offset
                dist = float(np.linalg.norm(delta))
                ndot = float(np.clip(site["normal"] @ rotation @ socket["normal"], -1.0, 1.0))
                ang_deg = float(np.degrees(np.arccos(np.clip(-ndot, -1.0, 1.0))))
                widths = torch.tensor([site["width"], socket["width"]], dtype=torch.float32)
                w_metric = (
                    float(vocab.connector.metric(*widths).item())
                    if torch.isfinite(widths).all()
                    else float("-inf")
                )
                aff = float(vocab.connector.model.affinity(site["feature"], socket["feature"]).item())
                if best_ss is None or dist < best_ss[0]:
                    best_ss = (dist, ang_deg, w_metric, aff, site, base, child, rotation, offset)
                if dist <= 0.1 and ndot <= -0.999 and w_metric >= 0.0 and aff > 0.0:
                    info["mating_gap_triggered"] = True
                    clearance = _mesh_gap(base, child, rotation, offset, site, tolerance)
                    info["mesh_clearance_mm"] = clearance
                    info["closest_stud_socket_dist_mm"] = round(dist, 4)
                    info["closest_stud_socket_angle_deg"] = round(ang_deg, 3)
                    info["closest_stud_socket_width_metric"] = round(w_metric, 4)
                    info["closest_stud_socket_affinity"] = round(aff, 4)
                    if clearance is None:
                        info["skip_reason"] = "mesh_gap_returned_none"
                    elif clearance < -float(tolerance):
                        info["skip_reason"] = "mesh_gap_negative_penetration"
                    else:
                        info["skip_reason"] = "mesh_gap_passed"
                    return info

        # 2) Track closest axial pin/axle (4/5) <-> hole (3) pair
        holes = [r for r in child.ports if r["role"] == 3]
        for site in base.ports:
            if site["role"] not in (4, 5):
                continue
            for hole in holes:
                delta = site["point"] - rotation @ hole["point"] - offset
                dist = float(np.linalg.norm(delta))
                ndot = float(np.clip(abs(float(site["normal"] @ rotation @ hole["normal"])), 0.0, 1.0))
                ang_deg = float(np.degrees(np.arccos(ndot)))
                if best_ax is None or dist < best_ax[0]:
                    best_ax = (dist, ang_deg, [int(site["role"]), int(hole["role"])])

    if best_ax is not None:
        info["closest_axial_dist_mm"] = round(best_ax[0], 4)
        info["closest_axial_angle_deg"] = round(best_ax[1], 3)
        info["closest_axial_roles"] = best_ax[2]

    if best_ss is not None:
        dist, ang_deg, w_metric, aff, *_ = best_ss
        info["closest_stud_socket_dist_mm"] = round(dist, 4)
        info["closest_stud_socket_angle_deg"] = round(ang_deg, 3)
        info["closest_stud_socket_width_metric"] = round(w_metric, 4) if np.isfinite(w_metric) else None
        info["closest_stud_socket_affinity"] = round(aff, 4)
        if dist > 0.1:
            info["skip_reason"] = (
                "no_stud_socket_pair_axial_only"
                if best_ax is not None and best_ax[0] <= 2.5 and dist > 2.5
                else "dist_gt_0p1mm"
            )
        elif np.cos(np.radians(ang_deg)) < 0.999:
            info["skip_reason"] = "normal_dot_gt_neg0p999"
        elif not np.isfinite(w_metric) or w_metric < 0.0:
            info["skip_reason"] = "width_metric_neg"
        elif aff <= 0.0:
            info["skip_reason"] = "affinity_non_positive"
        else:
            info["skip_reason"] = "mesh_gap_returned_none"
    elif best_ax is not None and best_ax[0] <= 2.5:
        info["skip_reason"] = "no_stud_socket_pair_axial_only"
    elif any_missing_mesh:
        info["skip_reason"] = "missing_mesh_or_connector"
    else:
        info["skip_reason"] = "no_stud_socket_pair"
    return info
