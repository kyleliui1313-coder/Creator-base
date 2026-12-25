"""Profile-based connector subtypes for isolated straight pins, axles and bores.

The network still predicts its original three foreground classes. These rules
only refine geometry and gate candidate pairs. No part IDs or external tables.
"""
from __future__ import annotations

import numpy as np
import torch
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from .geometry import axes

ANGLE = np.arange(128) * np.pi / 64


def section(ray, center, normal, tangent, external=False):
    dirs = (np.cos(ANGLE[:, None]) * tangent
            + np.sin(ANGLE[:, None]) * np.cross(normal, tangent))
    origins = np.broadcast_to(center, dirs.shape).copy()
    if external:
        origins += 5 * dirs
        dirs = -dirs
    _, indices, xyz = ray.intersects_id(origins, dirs, multiple_hits=False, return_locations=True)
    radii = np.full(len(dirs), np.nan)
    radii[indices] = np.linalg.norm(xyz - center, axis=1)
    return radii


def _profile(radii):
    valid = np.isfinite(radii)
    if valid.sum() < 96:
        return None
    lo, mid, hi = np.percentile(radii[valid], [10, 50, 90])
    # Fourth angular harmonic is invariant to rotation about the shaft axis.
    coeff = np.mean((radii[valid] - mid) * np.exp(4j * ANGLE[valid]))
    if valid.all() and hi - lo > .55 and abs(coeff) > .105:
        return "cross", 2 * hi, np.angle(coeff) / 4
    if hi - lo < .45:
        return "round", 2 * mid, 0.
    return None


def _shaft_ends(mesh, ray):
    frame = axes(mesh)
    vertices = mesh.vertices @ frame.T
    extent = np.ptp(vertices, axis=0)
    k = int(np.argmax(extent))
    # The two-end test is intentionally limited to slender, isolated shafts.
    if extent[k] < 10 or not (4 <= np.sort(extent)[1] <= 6.6):
        return []
    t, axis = frame[(k+1) % 3], frame[k]
    center = (vertices.min(0) + vertices.max(0)) / 2 @ frame
    ends = []
    for n in (axis, -axis):
        tip = center + n * extent[k] / 2
        rings = [section(ray, tip - n * depth, n, t, True) for depth in (1.2, 2.)]
        fits = [_profile(r) for r in rings]
        if not all(fits) or fits[0][0] != fits[1][0]:
            return []
        shape, width, angle = fits[0]
        if abs(width - 4.8) > .2:
            return []
        if shape == "round" and all(np.isfinite(r).all() for r in rings):
            return []  # Unslotted smooth rod is ambiguous.
        role, kind = (5, "axle") if shape == "cross" else (4, "pin")
        ends.append(dict(role=role, kind=kind, point=tip, normal=n, width=width,
                         tangent=t*np.cos(angle) + np.cross(n, t)*np.sin(angle),
                         feature=torch.zeros(24), score=None, source="section"))
    return ends


def fit_oblique_bore(mesh, ray, port):
    """Recover an inclined cylindrical wall near an unresolved projected aperture.

    A regular tessellated cylinder has parallel edges connecting its two rings.
    Require a full ring, air along the axis, and two independent inner-wall sections.
    Return None on ambiguous or incomplete geometry.
    """
    center = np.asarray(port["point"], dtype=float)
    sign = -1 if port.get("axial_flipped") else 1
    normal = sign * np.asarray(port["normal"], dtype=float)
    edges = mesh.vertices[mesh.edges_unique]
    vectors = edges[:, 1] - edges[:, 0]
    axial = vectors @ normal
    outer = edges[np.arange(len(edges)), (axial > 0).astype(int)]
    delta = outer - center
    depth = delta @ normal
    lateral = np.linalg.norm(delta - depth[:, None] * normal, axis=1)
    keep = (
        (np.abs(axial) >= 0.3)
        & (np.abs(axial) >= 0.94 * np.linalg.norm(vectors, axis=1))
        & (np.abs(depth) < 3)
        & (lateral < 4)
    )
    vectors = vectors[keep] * np.sign(axial[keep, None])
    outer = outer[keep]
    keys, counts = np.unique(np.round(vectors, 3), axis=0, return_counts=True)
    candidates = []
    for key in keys[counts >= 12]:
        same = np.linalg.norm(vectors - key, axis=1) < 0.001
        points = np.unique(np.round(outer[same], 5), axis=0)
        if len(points) < 12:
            continue
        shaft = vectors[same].mean(axis=0)
        length = np.linalg.norm(shaft)
        n = shaft / length
        if n @ normal > 0.99999 or np.ptp(points @ n) > 0.01:
            continue
        t = np.asarray(port["tangent"], dtype=float)
        t = t - n * (t @ n)
        if np.linalg.norm(t) < 1e-8:
            continue
        t /= np.linalg.norm(t)
        basis = np.column_stack((t, np.cross(n, t)))
        mid = points.mean(axis=0)
        xy = (points - mid) @ basis
        design = np.column_stack((2 * xy, np.ones(len(points))))
        shift = np.linalg.lstsq(design, (xy**2).sum(axis=1), rcond=None)[0][:2]
        xy -= shift
        radii = np.linalg.norm(xy, axis=1)
        angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
        if np.ptp(radii) > 0.015 or np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() > 0.6:
            continue
        mouth = mid + basis @ shift
        if np.linalg.norm(mouth - center) > 2 or np.linalg.norm(np.cross(mouth - center, normal)) > 0.5:
            continue
        start = mouth + 0.2 * n
        _, _, hits = ray.intersects_id(start[None], -n[None], multiple_hits=False, return_locations=True)
        if len(hits) and np.linalg.norm(hits[0] - start) <= length + 0.201:
            continue
        sections = np.stack([section(ray, mouth - fraction * shaft, n, t) for fraction in (0.25, 0.75)])
        if not np.isfinite(sections).all() or np.max(np.abs(sections - radii.mean())) > 0.08:
            continue
        candidates.append(
            {
                "point": mouth.astype(np.float32),
                "normal": (sign * n).astype(np.float32),
                "tangent": t.astype(np.float32),
                "kind": "round_bore",
                "section_width": float(2 * np.median(sections)),
                "source": "cylinder",
            }
        )
    return candidates[0] if len(candidates) == 1 else None


def refine(vertices, faces, rows):
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    ray = RayMeshIntersector(mesh)
    ends = _shaft_ends(mesh, ray)
    if ends:
        return ends
    result = []
    for r in rows:
        n, t, center = r["normal"], r["tangent"], r["point"]
        r["source"] = "field"
        if r["role"] == 1:
            if not np.isfinite(r["width"]):
                continue
            r["kind"] = "stud"
        elif r["role"] == 2:
            if not np.isfinite(r["width"]):
                continue
            # Reject a closed circular wall misclassified as a receiving grid.
            radii = section(ray, center - .8 * n, n, t)
            if np.isfinite(radii).all():
                xy = np.stack([np.cos(ANGLE), np.sin(ANGLE)], 1) * radii[:, None]
                design = np.column_stack([2 * xy, np.ones(len(xy))])
                fit = np.linalg.lstsq(design, radii**2, rcond=None)[0]
                if np.std(np.linalg.norm(xy - fit[:2], axis=1)) < .035:
                    continue
            r["kind"] = "receiver"
        else:
            # A visible aperture alone is insufficient evidence for a through bore.
            if ray.intersects_any((center + .35*n)[None], -n[None])[0]:
                continue
            fit = _profile(section(ray, center - 1.25*n, n, t))
            if fit is None:
                r["kind"] = "unknown_bore"
                if r["role"] == 3:
                    r.update(fit_oblique_bore(mesh, ray, r) or {})
            else:
                shape, width, angle = fit
                r["kind"] = shape + "_bore"
                r["section_width"] = width
                r["tangent"] = t*np.cos(angle) + np.cross(n,t)*np.sin(angle)
        result.append(r)
    return result


def shaft_compatible(shaft, bore):
    """Nominal candidate filter only. Rotation, depth and collision still need checks."""
    kind = {"pin": "round_bore", "axle": "cross_bore"}.get(shaft["kind"])
    if not kind or bore["kind"] != kind:
        return False
    return bool(abs(shaft["width"] - bore.get("section_width", np.nan)) <= .4)
