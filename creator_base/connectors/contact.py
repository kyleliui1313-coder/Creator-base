"""Mesh narrow phase for rigid LDraw parts. Distances are in millimetres."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from creator_base.geometry.kinematics import quat_to_rotmat_np
from creator_base.rollout_trace import count

from .solid import _caster, solid_gap


@lru_cache(maxsize=16)
def _framed_caster(vertices, faces):
    # Input is already in the contact frame. Avoid another transform or
    # quantization even on a cache hit. Both arrays have three columns.
    count("bvh_builds")
    mesh = trimesh.Trimesh(np.frombuffer(vertices, dtype=np.float64).reshape(-1, 3),
                          np.frombuffer(faces, dtype=np.int64).reshape(-1, 3), process=False)
    return RayMeshIntersector(mesh)


def _ray_index(vertices, faces):
    count("framed_bvh_queries")
    return _framed_caster(np.asarray(vertices, dtype=np.float64).tobytes(),
                          np.asarray(faces, dtype=np.int64).tobytes())


def _surface(vertices, faces, xy, side):
    # Look toward the mating plane. Use the outer envelope of each part.
    ray = _ray_index(vertices, faces)
    z = vertices[:, 2].max() + 1 if side == 1 else vertices[:, 2].min() - 1
    starts = np.column_stack((xy, np.full(len(xy), z)))
    dirs = np.zeros_like(starts)
    dirs[:, 2] = -side
    height = np.full(len(xy), np.nan)
    for i in range(0, len(xy), 32768):
        _, idx, hits = ray.intersects_id(
            starts[i : i + 32768], dirs[i : i + 32768], multiple_hits=False, return_locations=True
        )
        height[i + idx] = hits[:, 2]
    return height


def _surface_entry(entry, rotation, offset, site_point, basis, z_start, xy, side):
    """Cast rays in the cached local-mesh BVH frame to avoid per-pose BVH rebuilds."""
    ray = _caster(entry)
    n = basis[:, 2]
    if rotation is None:
        local_dir = (-side) * n
        shift = site_point + entry.centroid_mm
        height = np.full(len(xy), np.nan)
        for i in range(0, len(xy), 32768):
            chunk = xy[i : i + 32768]
            starts = np.column_stack((chunk, np.full(len(chunk), z_start)))
            local_starts = starts @ basis.T + shift
            local_dirs = np.broadcast_to(local_dir, local_starts.shape)
            _, idx, hits = ray.intersects_id(
                local_starts, local_dirs, multiple_hits=False, return_locations=True
            )
            if len(idx):
                height[i + idx] = (hits - shift) @ n
        return height

    local_dir = ((-side) * n) @ rotation
    n_rot = n @ rotation
    height = np.full(len(xy), np.nan)
    delta_off = site_point - offset
    z_off = float((offset - site_point) @ n)
    for i in range(0, len(xy), 32768):
        chunk = xy[i : i + 32768]
        starts = np.column_stack((chunk, np.full(len(chunk), z_start)))
        local_starts = (starts @ basis.T + delta_off) @ rotation + entry.centroid_mm
        local_dirs = np.broadcast_to(local_dir, local_starts.shape)
        _, idx, hits = ray.intersects_id(
            local_starts, local_dirs, multiple_hits=False, return_locations=True
        )
        if len(idx):
            height[i + idx] = (hits - entry.centroid_mm) @ n_rot + z_off
    return height


def _mesh_gap(base, child, rotation, offset, site, tolerance):
    """Signed insertion-axis clearance over the shared footprint.

    Return None if a valid contact cannot be established. No exception is made
    for the volume of studs. Real clearance must exist in the opposite part.
    """
    n, t = site["normal"], site["tangent"]
    basis = np.column_stack((t, np.cross(n, t), n))
    site_point = np.asarray(site["point"], dtype=np.float64)
    a = (base.mesh.vertices - base.centroid_mm - site_point) @ basis
    b = ((child.mesh.vertices - child.centroid_mm) @ rotation.T + offset - site_point) @ basis
    lo = np.maximum(a.min(0), b.min(0))[:2]
    hi = np.minimum(a.max(0), b.max(0))[:2]
    # A single straight insertion is only supported for facing surfaces.
    if (hi <= lo).any() or not np.isfinite([*lo, *hi]).all():
        return None
    step = 0.10
    dims = np.ceil((hi - lo) / step)
    if np.prod(dims) > 500000:
        return None
    x, y = [l + (np.arange(int(k)) + 0.5) * (h - l) / k for l, h, k in zip(lo, hi, dims)]
    xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    top = _surface_entry(base, None, None, site_point, basis, float(a[:, 2].max() + 1.0), xy, 1)
    bottom = _surface_entry(child, rotation, offset, site_point, basis, float(b[:, 2].min() - 1.0), xy, -1)
    gaps = bottom - top
    finite = np.isfinite(gaps)
    if not finite.any() or not (finite & (np.abs(gaps) <= tolerance)).any():
        return None
    return float(gaps[finite].min())


_DEFAULT_MESH_GAP = _mesh_gap


def _press_fit_band(depths, start, end, exterior, interior, inner, center, axis, dirs, tolerance, report):
    """Certify a slotted shell and return a mask for only the loaded ribs."""
    gaps = interior - exterior
    valid = np.isfinite(gaps)
    loaded = gaps < -tolerance
    rows = loaded.any(axis=1)
    counts = valid.sum(axis=1)
    # Weight the two ends of a split sleeve by physical length, not by the
    # number of extra samples at mesh transitions. A slot can end mid-sleeve.
    weights = np.diff(np.r_[start, (depths[1:] + depths[:-1]) / 2, end])
    outer_hits = np.isfinite(exterior)
    coverage = np.average(outer_hits[rows].mean(axis=1), weights=weights[rows])
    fraction = (loaded[rows].sum(axis=1) / counts[rows]).max()
    median = np.nanmedian(gaps[counts > 0], axis=1).min()
    # A solid rod's first outward hit is the exterior itself. Require two
    # distinct surfaces on every loaded ray and around most of each section.
    wall = (inner > tolerance) & (inner < exterior - tolerance)
    hollow = (wall[rows].sum(axis=1) / outer_hits[rows].sum(axis=1)).min()
    report.update(
        press_fit_coverage=float(coverage),
        press_fit_max_fraction=float(fraction),
        press_fit_min_median_mm=float(median),
        press_fit_min_hollow_fraction=float(hollow),
    )
    if hollow < 0.9 or not wall[loaded].all():
        report["press_fit_gate"] = "no_hollow_wall"
        return None
    if coverage >= 0.95 or not (~outer_hits[rows] & ~np.isfinite(inner[rows])).any():
        report["press_fit_gate"] = "no_relief_slot"
        return None
    if fraction > 0.25 or median < -tolerance:
        report["press_fit_gate"] = "broad_interference"
        return None

    def rib_contacts(points, pitch):
        rel = points - center
        z = rel @ axis
        plane = rel - z[:, None] * axis
        r = np.linalg.norm(plane, axis=1)
        # Neighbouring angular samples bracket the voxel centre. Bound the
        # mask in all three coordinates, including the rib's taper and ends.
        theta = np.arctan2(plane @ np.cross(axis, dirs[0]), plane @ dirs[0])
        direction = np.sign(np.cross(dirs[0], dirs[1]) @ axis)
        k = np.floor(direction * theta * len(dirs) / (2 * np.pi)).astype(int)
        half_diag = np.sqrt(3) * pitch / 2
        mask = np.zeros(len(r), dtype=bool)
        lower = np.searchsorted(depths, z - half_diag - 0.025)
        upper = np.searchsorted(depths, z + half_diag + 0.025, side="right")
        for step in range(int((upper - lower).max())):
            h = np.minimum(lower + step, len(depths) - 1)
            for col in (k % len(dirs), (k + 1) % len(dirs)):
                mask |= (
                    (np.abs(z - depths[h]) <= half_diag + 0.025)
                    & rows[h]
                    & wall[h, col]
                    & (gaps[h, col] < -1e-4)
                    & (r >= interior[h, col] - half_diag)
                    & (r <= exterior[h, col] + half_diag)
                )
        return mask

    return rib_contacts


def _axial_mesh_gap(shaft, bore, rotation, offset, site, tolerance, report, *, exact_depth=False):
    """Sample actual sections in the shaft frame. Check the entire solid separately."""
    from .sections import ANGLE

    center = np.asarray(site["point"], float)
    axis = np.asarray(site["normal"], float)
    axis = axis / np.linalg.norm(axis)
    tangent = np.eye(3)[np.argmin(np.abs(axis))]
    tangent -= axis * (axis @ tangent)
    tangent /= np.linalg.norm(tangent)
    dirs = np.cos(ANGLE[:, None]) * tangent + np.sin(ANGLE[:, None]) * np.cross(axis, tangent)
    va = shaft.mesh.vertices - shaft.centroid_mm - center
    vb = (bore.mesh.vertices - bore.centroid_mm) @ rotation.T + offset - center
    if (va.mean(0) @ axis) < 0:
        axis = -axis
    za, zb = va @ axis, vb @ axis
    start, end = max(za.min(), zb.min()), min(za.max(), zb.max())
    if end <= start or end - start > 256:
        return None
    # Include midpoints of short features, without sampling exactly on cap triangles.
    levels = np.unique(np.round(np.concatenate((za, zb, [start, end])), 4))
    levels = levels[(levels >= start - 0.0001) & (levels <= end + 0.0001)]
    extra = (levels[:-1] + levels[1:]) * 0.5
    depths = np.unique(np.r_[np.arange(start + 0.025, end, 0.05), extra])
    if len(depths) > 8192:
        return None

    def radii(entry, rot, off, inward):
        ray = _caster(entry)
        out = np.full((len(depths), len(dirs)), np.nan)
        for i in range(0, len(depths), 128):
            origins = np.repeat(depths[i : i + 128, None] * axis, len(dirs), axis=0)
            directions = np.tile(dirs, (len(origins) // len(dirs), 1))
            starts = origins + 5.0 * directions if inward else origins
            ray_dirs = -directions if inward else directions
            if rot is None:
                local_starts = starts + center + entry.centroid_mm
                local_dirs = ray_dirs
                _, hit, xyz = ray.intersects_id(
                    local_starts, local_dirs, multiple_hits=False, return_locations=True
                )
                if len(hit):
                    xyz_rel = xyz - entry.centroid_mm - center
                    radius = np.sum((xyz_rel - origins[hit]) * directions[hit], axis=1)
                    out[i : i + 128].flat[hit] = np.where(radius > 0, radius, np.nan)
            else:
                local_starts = (starts + center - off) @ rot + entry.centroid_mm
                local_dirs = ray_dirs @ rot
                _, hit, xyz = ray.intersects_id(
                    local_starts, local_dirs, multiple_hits=False, return_locations=True
                )
                if len(hit):
                    xyz_rel = (xyz - entry.centroid_mm) @ rot.T + off - center
                    radius = np.sum((xyz_rel - origins[hit]) * directions[hit], axis=1)
                    out[i : i + 128].flat[hit] = np.where(radius > 0, radius, np.nan)
        return out

    exterior = radii(shaft, None, None, True)
    interior = radii(bore, rotation, offset, False)
    gaps = interior - exterior
    if not np.isfinite(gaps).any():
        return None
    radial = float(np.nanmin(gaps))
    report["axial_radial_gap_mm"] = radial
    # Near a counterbore shoulder report the axial separation between facing
    # radial steps. A missing step is not evidence of end-face clearance.
    step_a = np.diff(exterior, axis=0)
    step_b = np.diff(interior, axis=0)
    shoulders = (np.abs(step_a) > tolerance) & (np.abs(step_b) > tolerance) & (step_a * step_b > 0)
    if shoulders.any():
        idx = np.nonzero(shoulders.any(axis=1))[0]
        report["axial_shoulder_bracket_mm"] = float(np.min(np.diff(depths)[idx]))
        # Locate both sharp shoulders on the actual triangle planes, not
        # the sampled depths. Only report uniquely resolved transitions.
        offsets = []
        for j in idx:
            lower, upper = depths[j : j + 2]
            planes = [np.unique(np.round(z[(z >= lower) & (z <= upper)], 4)) for z in (za, zb)]
            if len(planes[0]) == len(planes[1]) == 1:
                direction = np.sign(step_a[j, shoulders[j]][0])
                offsets.append(float(direction * (planes[0][0] - planes[1][0])))
        if offsets:
            report["axial_end_gap_mm"] = min(offsets)
    end_gap = report.get("axial_end_gap_mm")
    if radial < -tolerance:
        report["press_fit_gate"] = "outside_radial_range"
        if site.get("kind") == "pin" and -0.12 <= radial < -0.05:
            if end_gap is not None and end_gap < -tolerance:
                report["press_fit_gate"] = "end_pressure"
            else:
                band = _press_fit_band(
                    depths,
                    start,
                    end,
                    exterior,
                    interior,
                    radii(shaft, None, None, False),
                    center,
                    axis,
                    dirs,
                    tolerance,
                    report,
                )
                if band is not None:
                    outside = solid_gap(
                        shaft, bore, rotation, offset, tolerance, rib_contacts=band, exact_depth=exact_depth
                    )
                    report["axial_outside_gap_mm"] = outside
                    if outside is not None and outside >= -tolerance:
                        report.update(regime="compliant_press_fit", press_fit_gate="passed")
                        return 0.0
                    report["press_fit_gate"] = (
                        "outside_unresolved" if outside is None else "outside_penetration"
                    )
    # The full test also covers material outside the radial probes, including flanges.
    whole = solid_gap(shaft, bore, rotation, offset, tolerance, exact_depth=exact_depth)
    report["axial_whole_gap_mm"] = whole
    if whole is None:
        return radial if radial < -tolerance else None
    end_gap = report.get("axial_end_gap_mm")
    return min(radial, whole, end_gap if end_gap is not None else np.inf)


def _evaluate(vocab, first, second, tolerance, info, *, exact_depth=False, fast_verdict_only=False):
    from .sections import shaft_compatible

    if vocab is None or vocab.connector is None:
        return None
    studs, shafts = [], []
    for origin, moving in ((first, second), (second, first)):
        if not (0 <= origin.vocab_index < len(vocab) and 0 <= moving.vocab_index < len(vocab)):
            return None
        base, child = (vocab.get_by_index(x.vocab_index) for x in (origin, moving))
        if (
            base.part_id != origin.part_id
            or child.part_id != moving.part_id
            or base.mesh is None
            or child.mesh is None
            or base.is_folded
            or child.is_folded
        ):
            return None
        a = quat_to_rotmat_np(origin.quat_xyzw).astype(float)
        rotation = a.T @ quat_to_rotmat_np(moving.quat_xyzw)
        offset = a.T @ (moving.pos_mm - origin.pos_mm)
        for male, female, candidates in [((1,), 2, studs), ((4, 5), 3, shafts)]:
            targets = [p for p in child.ports if p["role"] == female]
            sources = [p for p in base.ports if p["role"] in male]
            if not targets or not sources:
                continue
            t_pos = np.stack([p["point"] for p in targets]) @ rotation.T + offset  # [Nt, 3]
            s_pos = np.stack([p["point"] for p in sources])  # [Ns, 3]
            # Vectorized pairwise squared distance matrix [Ns, Nt]
            diff = s_pos[:, None, :] - t_pos[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            rad = 0.35 if female == 2 else 0.5
            rad2 = rad * rad
            hit_s, hit_t = np.nonzero(d2 <= rad2)
            if len(hit_s):
                s_nrm = np.stack([p["normal"] for p in sources])
                t_nrm_rot = np.stack([p["normal"] for p in targets]) @ rotation.T
                dots = np.einsum("ij,ij->i", s_nrm[hit_s], t_nrm_rot[hit_t])
                dists = np.sqrt(d2[hit_s, hit_t])
                for si, ti, d_val, dot_val in zip(hit_s.tolist(), hit_t.tolist(), dists.tolist(), dots.tolist()):
                    candidates.append(
                        (d_val, dot_val, base, child, rotation, offset, sources[si], targets[ti])
                    )
            elif not fast_verdict_only:
                # Only populate closest non-matching diagnostic port when caller wants full diagnostics
                flat_min = int(np.argmin(d2))
                si, ti = divmod(flat_min, len(targets))
                dot_val = float(sources[si]["normal"] @ rotation @ targets[ti]["normal"])
                candidates.append(
                    (float(np.sqrt(d2[si, ti])), dot_val, base, child, rotation, offset, sources[si], targets[ti])
                )
    studs.sort(key=lambda c: c[0])
    shafts.sort(key=lambda c: c[0])
    if not fast_verdict_only:
        if shafts:
            dist, dot, *_, site, hole = shafts[0]
            info.update(
                closest_axial_dist_mm=dist,
                closest_axial_angle_deg=float(np.degrees(np.arccos(min(abs(dot), 1.0)))),
                closest_axial_roles=[int(site["role"]), int(hole["role"])],
            )
        if studs:
            dist, dot, *_, site, socket = studs[0]
            widths = torch.tensor([site["width"], socket["width"]], dtype=torch.float32)
            info.update(
                closest_stud_socket_dist_mm=dist,
                closest_stud_socket_angle_deg=float(np.degrees(np.arccos(np.clip(-dot, -1.0, 1.0)))),
                closest_stud_socket_width_metric=(
                    float(vocab.connector.metric(*widths).item()) if torch.isfinite(widths).all() else None
                ),
                closest_stud_socket_affinity=float(
                    vocab.connector.model.affinity(site["feature"], socket["feature"]).item()
                ),
            )
    if not all(hasattr(x.mesh, "vertices") and hasattr(x.mesh, "faces") for x in (base, child)):
        return None
    info["has_axial_fine_check"] = True
    info["stud_gate"] = "distance" if studs else "missing"
    info["axial_gate"] = "distance" if shafts else "missing"
    for dist, dot, shaft, bore, rot, off, site, hole in shafts:
        if dist > 0.5:
            break
        if abs(dot) < 0.996:
            info["axial_gate"] = "axis_angle"
            continue
        if not site.get("kind") or not hole.get("kind") or not shaft_compatible(site, hole):
            info["axial_gate"] = "incompatible_profile"
            continue
        info.update(axial_gate="matched", mating_gap_triggered=True, method="axial")
        return _axial_mesh_gap(shaft, bore, rot, off, site, tolerance, info, exact_depth=exact_depth)
    if info["axial_gate"] == "incompatible_profile":
        info["method"] = "incompatible_profile"
        return None
    sampled = set()
    for dist, dot, stud, receiver, rot, off, site, socket in studs:
        if dist > 0.35:
            break
        if dot > -0.996:
            info["stud_gate"] = "normal_angle"
            continue
        info["stud_gate"] = "matched"
        # _mesh_gap casts over the full shared footprint in the (t, n x t, n) basis;
        # site["point"] only adds an identical constant shift to both meshes and cancels out.
        # Deduplicate studs sharing the same normal plane and 90-deg equivalent grid axes
        # when using the real _mesh_gap implementation and full (normal, tangent) frames.
        if _mesh_gap is _DEFAULT_MESH_GAP and "tangent" in site:
            n_arr = np.asarray(site["normal"], dtype=np.float64)
            t_arr = np.asarray(site["tangent"], dtype=np.float64)
            b_arr = np.cross(n_arr, t_arr)
            n_key = tuple(np.round(n_arr, 6))
            t_key = min(
                tuple(np.round(t_arr, 6)),
                tuple(np.round(-t_arr, 6)),
                tuple(np.round(b_arr, 6)),
                tuple(np.round(-b_arr, 6)),
            )
            frame = (id(stud), id(receiver), id(rot), n_key, t_key)
        else:
            frame = (id(stud), id(receiver), id(rot), id(site))
        if frame in sampled:
            count("mesh_gap_plane_dedup_hits")
            continue
        sampled.add(frame)
        gap = _mesh_gap(stud, receiver, rot, off, site, tolerance)
        if gap is not None:
            info.update(mating_gap_triggered=True, method="stud", selected_dist_mm=dist)
            return gap
    info.update(mating_gap_triggered=True, method="solid")
    return solid_gap(base, child, rotation, offset, tolerance, exact_depth=exact_depth)


@torch.no_grad()
def inspect_mating_gap(vocab, first, second, tolerance, *, exact_depth=False, fast_verdict_only=False):
    """Run the same geometric decision as mating_gap, preserving its diagnostic evidence."""
    info = {
        "has_stud_socket_fine_check": True,
        "has_axial_fine_check": False,
        "mating_gap_triggered": False,
        "method": "missing_mesh_or_connector",
        "closest_stud_socket_dist_mm": None,
        "closest_stud_socket_angle_deg": None,
        "closest_stud_socket_width_metric": None,
        "closest_stud_socket_affinity": None,
        "closest_axial_dist_mm": None,
        "closest_axial_angle_deg": None,
        "closest_axial_roles": None,
        "axial_end_gap_mm": None,
        "axial_radial_gap_mm": None,
        "axial_whole_gap_mm": None,
        "axial_shoulder_bracket_mm": None,
    }
    gap = _evaluate(
        vocab, first, second, tolerance, info, exact_depth=exact_depth, fast_verdict_only=fast_verdict_only
    )
    if gap is not None and not np.isfinite(gap):
        gap = None
    info["mesh_clearance_mm"] = gap
    info.setdefault("regime", "rigid" if gap is not None and gap >= -tolerance else "illegal_penetration")
    reason = info["method"]
    if gap is not None:
        reason += "_penetration" if gap < -tolerance else "_passed"
    elif info["mating_gap_triggered"]:
        reason += "_unresolved"
    info["skip_reason"] = reason
    return info


def mating_gap(vocab, first, second, tolerance, *, exact_depth=False):
    """Return a signed clearance or None to retain the conservative OBB decision."""
    return inspect_mating_gap(vocab, first, second, tolerance, exact_depth=exact_depth)["mesh_clearance_mm"]
