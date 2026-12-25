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


def _ortho_basis(normal, tangent):
    """Return right-handed orthonormal `(u, v, n)` frame in float64."""
    n = np.asarray(normal, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-12:
        return None
    n = n / n_norm
    u = np.asarray(tangent, dtype=np.float64)
    u = u - n * float(u @ n)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-8:
        u = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(n)))]
        u = u - n * float(u @ n)
        u_norm = float(np.linalg.norm(u))
    u = u / u_norm
    v = np.cross(n, u)
    return u, v, n


def _snap_plane_along_normal(ray, center, n, u, v, radii_list, *, max_shift: float = 0.15) -> float:
    """Snap axial coordinate along `n` onto an unambiguous flat mating plane within `max_shift`."""
    ring_angles = np.arange(24, dtype=np.float64) * (2.0 * np.pi / 24.0)
    ca, sa = np.cos(ring_angles)[:, None], np.sin(ring_angles)[:, None]
    unit_dirs = ca * u[None, :] + sa * v[None, :]
    starts_all = [
        center[None, :] + float(rad) * unit_dirs + 0.5 * n[None, :]
        for rad in radii_list
        if np.isfinite(rad) and float(rad) > 0.2
    ]
    if not starts_all:
        return 0.0
    starts = np.concatenate(starts_all, axis=0)
    dirs = np.broadcast_to(-n[None, :], starts.shape).copy()
    _, idx, xyz = ray.intersects_id(starts, dirs, multiple_hits=False, return_locations=True)
    if len(idx) < 8:
        return 0.0
    z = (xyz - center[None, :]) @ n
    near = z[np.abs(z) <= float(max_shift)]
    if len(near) < 8:
        return 0.0
    z0 = float(np.median(near))
    inliers = near[np.abs(near - z0) <= 0.005]
    if len(inliers) < 8:
        return 0.0
    return float(np.median(inliers))


def _fit_circle_shift(xy: np.ndarray, *, max_shift: float = 0.25, max_std: float = 0.035):
    """Least-squares 2D circle center shift `(dx, dy)` and mean radius, or `(None, None)` if noisy."""
    if len(xy) < 64:
        return None, None
    design = np.column_stack((2.0 * xy, np.ones(len(xy), dtype=np.float64)))
    sol = np.linalg.lstsq(design, (xy**2).sum(axis=1), rcond=None)[0]
    shift = sol[:2]
    if not np.isfinite(shift).all() or float(np.linalg.norm(shift)) > float(max_shift):
        return None, None
    radii = np.linalg.norm(xy - shift[None, :], axis=1)
    if float(np.std(radii)) >= float(max_std):
        return None, None
    return shift, float(np.mean(radii))


def _refine_stud_point(ray, center, normal, tangent, width: float) -> np.ndarray:
    """Refine a stud (`role=1`) port point onto the exact cylinder axis and base deck plane."""
    frame = _ortho_basis(normal, tangent)
    if frame is None:
        return np.asarray(center, dtype=np.float32)
    u, v, n = frame
    c0 = np.asarray(center, dtype=np.float64)
    r_nom = 0.5 * float(width) if np.isfinite(width) and 1.5 <= float(width) <= 6.5 else 2.4
    r_start = min(max(r_nom + 1.0, 3.0), 4.0)

    probe = c0 + 0.8 * n
    dirs = np.cos(ANGLE)[:, None] * u[None, :] + np.sin(ANGLE)[:, None] * v[None, :]
    starts = probe[None, :] + r_start * dirs
    _, idx, xyz = ray.intersects_id(starts, -dirs, multiple_hits=False, return_locations=True)
    c_lat = c0
    r_fit_mean = r_nom
    if len(idx) >= 72:
        r_signed = np.sum((xyz - probe[None, :]) * dirs[idx], axis=1)
        ok = (r_signed > 0.5) & (r_signed < r_start - 0.1)
        if int(ok.sum()) >= 72:
            r_ok = r_signed[ok]
            ang_ok = ANGLE[idx[ok]]
            med = float(np.median(r_ok))
            inlier = np.abs(r_ok - med) <= 0.35
            if int(inlier.sum()) >= 72:
                xy = np.stack([np.cos(ang_ok[inlier]), np.sin(ang_ok[inlier])], axis=1) * r_ok[inlier, None]
                shift, r_mean = _fit_circle_shift(xy, max_shift=0.25, max_std=0.035)
                if shift is not None and r_mean is not None and 1.2 <= r_mean <= 3.4:
                    c_lat = c0 + shift[0] * u + shift[1] * v
                    r_fit_mean = r_mean

    dz = _snap_plane_along_normal(ray, c_lat, n, u, v, [r_fit_mean + 0.45], max_shift=0.15)
    return (c_lat + dz * n).astype(np.float32)


def _extract_radial_minima(radii: np.ndarray, r_nom: float, *, tol: float = 0.35, min_sep_bins: int = 11):
    """Extract circular local minima `(theta, r_min)` near `r_nom` with 3-point quadratic refinement."""
    n = len(radii)
    d_theta = 2.0 * np.pi / float(n)
    raw: list[tuple[float, float]] = []
    for i in range(n):
        r0 = float(radii[(i - 1) % n])
        r1 = float(radii[i])
        r2 = float(radii[(i + 1) % n])
        if not (np.isfinite(r0) and np.isfinite(r1) and np.isfinite(r2)):
            continue
        if abs(r1 - r_nom) > tol:
            continue
        if r1 <= r0 and r1 <= r2 and (r1 < r0 or r1 < r2):
            denom = r0 - 2.0 * r1 + r2
            if denom > 1e-9:
                delta_bin = float(np.clip(0.5 * (r0 - r2) / denom, -0.5, 0.5))
                r_min = r1 - 0.25 * (r0 - r2) * delta_bin
            else:
                delta_bin = 0.0
                r_min = r1
            theta = (float(ANGLE[i]) + delta_bin * d_theta) % (2.0 * np.pi)
            raw.append((theta, float(r_min)))
    if not raw:
        return []
    # Angular non-minimum suppression so one curved tube contributes a single contact tangent.
    min_sep_rad = float(min_sep_bins) * d_theta
    kept: list[tuple[float, float]] = []
    for theta, r_min in sorted(raw, key=lambda x: x[1]):
        too_close = False
        for kt, _ in kept:
            diff = abs(theta - kt)
            diff = min(diff, 2.0 * np.pi - diff)
            if diff < min_sep_rad:
                too_close = True
                break
        if not too_close:
            kept.append((theta, r_min))
    return kept


def _fit_receiver_inscribed_circle(
    ray, c0: np.ndarray, n: np.ndarray, u: np.ndarray, v: np.ndarray, r_nom: float, radii: np.ndarray
) -> np.ndarray | None:
    """Solve inscribed circle tangent to >=3 one-sided walls/tubes (e.g. 2x2 / 2x4 brick underside)."""
    minima = _extract_radial_minima(radii, r_nom, tol=0.35, min_sep_bins=11)
    if len(minima) < 3:
        return None
    thetas = np.array([m[0] for m in minima], dtype=np.float64)
    r_vec = np.array([m[1] for m in minima], dtype=np.float64)
    A = np.stack([np.cos(thetas), np.sin(thetas), np.ones_like(thetas)], axis=1)
    svals = np.linalg.svd(A, compute_uv=False)
    if svals[-1] <= 1e-6 or float(svals[0] / svals[-1]) >= 12.0:
        return None
    sol = np.linalg.lstsq(A, r_vec, rcond=None)[0]
    shift = sol[:2]
    r_fit = float(sol[2])
    if (
        not np.isfinite(sol).all()
        or float(np.linalg.norm(shift)) > 0.25
        or abs(r_fit - r_nom) > 0.15
    ):
        return None
    if len(minima) >= 4 and float(np.max(np.abs(A @ sol - r_vec))) >= 0.035:
        return None

    # 2nd-pass ray verification at the shifted center ensures no spurious 3-point fit.
    c_cand = c0 + shift[0] * u + shift[1] * v
    radii_new = section(ray, c_cand - 0.8 * n, n, u)
    finite_new = radii_new[np.isfinite(radii_new)]
    if len(finite_new) < 3 or float(np.min(finite_new)) < r_fit - 0.04:
        return None
    minima_new = _extract_radial_minima(radii_new, r_fit, tol=0.20, min_sep_bins=11)
    if len(minima_new) < 3:
        return None
    matched_errs = []
    for th in thetas:
        best_err = None
        for th_n, r_n in minima_new:
            ang_d = abs(th - th_n)
            ang_d = min(ang_d, 2.0 * np.pi - ang_d)
            if ang_d < 0.20:
                err = abs(r_n - r_fit)
                if best_err is None or err < best_err:
                    best_err = err
        if best_err is None:
            return None
        matched_errs.append(best_err)
    if max(matched_errs) > 0.025:
        return None
    return c_cand


def _extract_opposing_span_minima(
    ra: np.ndarray,
    rb: np.ndarray,
    width: float,
    *,
    span_tol: float = 0.30,
    diff_tol: float = 0.50,
    min_sep_bins: int = 11,
):
    """Extract circular local minima of opposing-wall span `ra + rb` in `[0, pi)`.

    On asymmetric 1xN brick/plate receivers (flat outer wall vs curved R=1.6 mm center pin),
    averaging off-axis rays biases the center by ~0.030 mm because the convex pin recedes
    3.3x faster than the flat wall. Evaluating `diff = ra - rb` at the quadratic vertex of
    each `span = ra + rb` local minimum cancels this off-axis curvature bias analytically.
    """
    half = len(ra)
    d_theta = np.pi / float(half)
    span = ra + rb
    diff = ra - rb
    raw: list[tuple[float, float, float]] = []

    for i in range(half):
        s1 = float(span[i])
        d1 = float(diff[i])
        if not (np.isfinite(s1) and np.isfinite(d1)):
            continue
        if abs(s1 - width) > span_tol or abs(d1) > diff_tol:
            continue
        # Across the 0 / pi seam, opposing rays swap (ra <-> rb), so span wraps evenly while diff flips sign.
        if i == 0:
            s0, d0 = float(span[half - 1]), -float(diff[half - 1])
        else:
            s0, d0 = float(span[i - 1]), float(diff[i - 1])
        if i == half - 1:
            s2, d2 = float(span[0]), -float(diff[0])
        else:
            s2, d2 = float(span[i + 1]), float(diff[i + 1])
        if not (np.isfinite(s0) and np.isfinite(s2) and np.isfinite(d0) and np.isfinite(d2)):
            continue
        if s1 <= s0 and s1 <= s2 and (s1 < s0 or s1 < s2):
            denom = s0 - 2.0 * s1 + s2
            if denom > 1e-9:
                delta_bin = float(np.clip(0.5 * (s0 - s2) / denom, -0.5, 0.5))
                s_min = s1 - 0.25 * (s0 - s2) * delta_bin
                d_min = d1 + 0.5 * delta_bin * (d2 - d0) + 0.5 * (delta_bin**2) * (d0 - 2.0 * d1 + d2)
            else:
                delta_bin = 0.0
                s_min, d_min = s1, d1
            if abs(s_min - width) <= span_tol and abs(d_min) <= diff_tol:
                theta = float(ANGLE[i]) + delta_bin * d_theta
                raw.append((theta, float(s_min), float(d_min)))

    if not raw:
        return []
    min_sep_rad = float(min_sep_bins) * d_theta
    kept: list[tuple[float, float, float]] = []
    for theta, s_min, d_min in sorted(raw, key=lambda x: x[1]):
        too_close = False
        for kt, _, _ in kept:
            ang_d = abs((theta - kt) % np.pi)
            ang_d = min(ang_d, np.pi - ang_d)
            if ang_d < min_sep_rad:
                too_close = True
                break
        if not too_close:
            kept.append((theta, s_min, d_min))
    return kept


def _refine_receiver_point(ray, center, normal, tangent, width: float, radii: np.ndarray) -> np.ndarray:
    """Refine a receiver (`role=2`) port point via opposing-span minima, 3-tangent circle, and bottom-rim snap."""
    frame = _ortho_basis(normal, tangent)
    if frame is None:
        return np.asarray(center, dtype=np.float32)
    u, v, n = frame
    c0 = np.asarray(center, dtype=np.float64)
    c_lat = c0
    solved_rank = 0

    if np.isfinite(width) and 2.0 <= float(width) <= 7.0:
        half = len(ANGLE) // 2
        ra, rb = radii[:half], radii[half:]
        minima = _extract_opposing_span_minima(ra, rb, float(width), span_tol=0.30, diff_tol=0.50)
        if minima:
            ang = np.array([m[0] for m in minima], dtype=np.float64)
            b = 0.5 * np.array([m[2] for m in minima], dtype=np.float64)
            D = np.stack([np.cos(ang), np.sin(ang)], axis=1)
            # SVD projection centers both constrained axes (2D socket / 1xN ribbed end) or the single
            # constrained axis only (1xN open-slot receiver) without drifting along open axes.
            U, S, Vt = np.linalg.svd(D, full_matrices=False)
            keep_s = S >= 0.5
            if keep_s.any():
                shift = (Vt[keep_s].T * (1.0 / S[keep_s])) @ (U[:, keep_s].T @ b)
                resid = float(np.median(np.abs(D @ shift - b)))
                if np.isfinite(shift).all() and float(np.linalg.norm(shift)) <= 0.25 and resid < 0.035:
                    c_lat = c0 + shift[0] * u + shift[1] * v
                    solved_rank = int(keep_s.sum())

        # 2x2 / 2x4 brick & plate receivers sit between outer wall(s) and bottom tube(s)
        # with no 180-deg opposing walls; solve the inscribed circle tangent to >=3 walls/tubes.
        if solved_rank == 0:
            c_circ = _fit_receiver_inscribed_circle(ray, c0, n, u, v, 0.5 * float(width), radii)
            if c_circ is not None:
                c_lat = c_circ

    r_nom = 0.5 * float(width) if np.isfinite(width) and 2.0 <= float(width) <= 7.0 else 2.4
    dz = _snap_plane_along_normal(ray, c_lat, n, u, v, [r_nom + 0.40, r_nom + 0.80], max_shift=0.15)
    return (c_lat + dz * n).astype(np.float32)


def _refine_bore_point(
    ray, center, normal, tangent, shape: str, width: float, radii: np.ndarray
) -> tuple[np.ndarray, tuple[str, float, float] | None]:
    """Refine a straight through-bore (`role=3`) port point onto the exact bore centerline & mouth plane."""
    frame = _ortho_basis(normal, tangent)
    if frame is None:
        return np.asarray(center, dtype=np.float32), None
    u, v, n = frame
    c0 = np.asarray(center, dtype=np.float64)
    c_lat = c0

    if shape == "round":
        valid = np.isfinite(radii)
        if int(valid.sum()) >= 96:
            r_ok = radii[valid]
            ang_ok = ANGLE[valid]
            med = float(np.median(r_ok))
            inlier = np.abs(r_ok - med) <= 0.35
            if int(inlier.sum()) >= 96:
                xy = np.stack([np.cos(ang_ok[inlier]), np.sin(ang_ok[inlier])], axis=1) * r_ok[inlier, None]
                shift, _ = _fit_circle_shift(xy, max_shift=0.25, max_std=0.04)
                if shift is not None:
                    c_lat = c0 + shift[0] * u + shift[1] * v
    elif shape == "cross":
        cur = c0.copy()
        cur_r = radii
        half = len(ANGLE) // 2
        for _ in range(2):
            ra, rb = cur_r[:half], cur_r[half:]
            valid = np.isfinite(ra) & np.isfinite(rb) & (np.abs(ra - rb) <= 0.60)
            if int(valid.sum()) < 32:
                break
            ang = ANGLE[:half][valid]
            D = np.stack([np.cos(ang), np.sin(ang)], axis=1)
            b = 0.5 * (ra[valid] - rb[valid])
            step = np.linalg.lstsq(D, b, rcond=None)[0]
            cand = cur + step[0] * u + step[1] * v
            if not np.isfinite(cand).all() or float(np.linalg.norm(cand - c0)) > 0.25:
                break
            cur = cand
            cur_r = section(ray, cur - 1.25 * n, n, u)
        if float(np.linalg.norm(cur - c0)) <= 0.25:
            ra2, rb2 = cur_r[:half], cur_r[half:]
            v2 = np.isfinite(ra2) & np.isfinite(rb2)
            if int(v2.sum()) >= 48 and float(np.median(np.abs(ra2[v2] - rb2[v2]))) < 0.04:
                c_lat = cur

    r_nom = 0.5 * float(width) if np.isfinite(width) and 1.5 <= float(width) <= 7.0 else 2.4
    dz = _snap_plane_along_normal(
        ray, c_lat, n, u, v, [r_nom + 0.50, r_nom + 0.90, r_nom + 1.15], max_shift=0.15
    )
    refined = (c_lat + dz * n).astype(np.float32)

    refit = None
    if float(np.linalg.norm(refined.astype(np.float64) - c0)) > 1e-4:
        cand_fit = _profile(section(ray, refined.astype(np.float64) - 1.25 * n, n, u))
        if cand_fit is not None and cand_fit[0] == shape:
            refit = cand_fit
    return refined, refit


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
            r["point"] = _refine_stud_point(ray, center, n, t, float(r["width"]))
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
            r["point"] = _refine_receiver_point(ray, center, n, t, float(r["width"]), radii)
            r["kind"] = "receiver"
        else:
            # A visible aperture alone is insufficient evidence for a through bore.
            if ray.intersects_any((center + .35*n)[None], -n[None])[0]:
                continue
            bore_radii = section(ray, center - 1.25*n, n, t)
            fit = _profile(bore_radii)
            if fit is None:
                r["kind"] = "unknown_bore"
                if r["role"] == 3:
                    r.update(fit_oblique_bore(mesh, ray, r) or {})
            else:
                shape, width, angle = fit
                if r["role"] == 3:
                    new_pt, refit = _refine_bore_point(ray, center, n, t, shape, width, bore_radii)
                    r["point"] = new_pt
                    if refit is not None:
                        shape, width, angle = refit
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
