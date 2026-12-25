"""Offline, frictionless plane-stress section study. Never authorizes placement.

Input arrays are radii in mm at equally spaced angles. Missing shaft rays
mark slots. The bore is rigid and must be convex. Modulus is normalized to
one. A distributed spring represents coupling to adjacent sections.
Run with NumPy, SciPy and osqp>=1. No model or training inputs are mutated.
"""

import numpy as np
from scipy import sparse
from scipy.spatial import ConvexHull


def solve(inner, outer, bore, *, layers=4, nu=0.35, support_mm=2.4, offset=(0.0, 0.0)):
    """Minimum-energy deformation of a triangular annular mesh with unilateral contact."""
    import osqp

    inner, outer, bore = (np.asarray(v, dtype=float) for v in (inner, outer, bore))
    n = len(inner)
    if n < 16 or any(v.shape != (n,) for v in (inner, outer, bore)):
        raise ValueError("Expected at least 16 equally spaced radial samples")
    if not (
        np.isfinite(bore).all() and (bore > 0).all() and layers >= 1 and support_mm > 0 and 0 <= nu < 0.5
    ):
        raise ValueError("Invalid wall geometry or elastic parameters")
    a = np.arange(n) * (2 * np.pi / n)
    dirs = np.column_stack((np.cos(a), np.sin(a)))
    wall = dirs * bore[:, None]
    hull = ConvexHull(wall)
    normal = hull.equations[:, :2]
    bound = -hull.equations[:, 2]
    if np.max(np.min(bound - wall @ normal.T, axis=1)) > 0.001:
        raise ValueError("Concave bore is unsupported")
    valid = np.isfinite(inner) & np.isfinite(outer) & (outer > inner + 1e-4) & (inner > 0)
    if valid.sum() < n * 0.6 or (valid & ~np.roll(valid, 1) & ~np.roll(valid, -1)).any():
        raise ValueError("Insufficient section coverage")
    radii = np.linspace(inner[valid], outer[valid], layers + 1, axis=1)
    nodes = (dirs[valid, None, :] * radii[:, :, None]).reshape(-1, 2) + offset
    count = len(nodes)
    idx = np.full((n, layers + 1), -1)
    idx[valid] = np.arange(count).reshape(-1, layers + 1)
    triangles = []
    for i in np.flatnonzero(valid & np.roll(valid, -1)):
        j = (i + 1) % n
        for k in range(layers):
            l, r = idx[i, k : k + 2]
            u, v = idx[j, k : k + 2]
            triangles.extend(((l, r, v), (l, v, u)))
    tri = np.asarray(triangles)
    xy = nodes[tri]
    basis = np.concatenate((np.ones((*tri.shape, 1)), xy), axis=2)
    area = np.linalg.det(basis) * 0.5
    if np.any(area <= 1e-12):
        raise ValueError("Degenerate section mesh")
    grad = np.linalg.inv(basis)[:, 1:, :]
    B = np.zeros((len(tri), 3, 6))
    B[:, 0, ::2] = B[:, 2, 1::2] = grad[:, 0]
    B[:, 1, 1::2] = B[:, 2, ::2] = grad[:, 1]
    D = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
    ke = (B.transpose(0, 2, 1) @ D @ B) * area[:, None, None]
    dof = (2 * tri[:, :, None] + [0, 1]).reshape(-1, 6)
    K = sparse.coo_matrix(
        (ke.ravel(), (np.repeat(dof, 6, axis=1).ravel(), np.tile(dof, (1, 6)).ravel())),
        shape=(2 * count, 2 * count),
    ).tocsc()
    mass = np.bincount(tri.ravel(), np.repeat(area / 3, 3), minlength=count)
    K += sparse.diags(np.repeat(mass, 2) / support_mm**2)
    # Do not let a misplaced pin translate or rotate back into its seat.
    weights = mass / mass.sum()
    rigid = np.zeros((3, count, 2))
    rigid[0, :, 0] = weights
    rigid[1, :, 1] = weights
    rigid[2] = (nodes - offset)[:, ::-1] * [-1.0, 1.0] * weights[:, None]
    fixed = sparse.csc_matrix(rigid.reshape(3, -1))
    # Start with near facets. Add any remaining violated constraints and re-solve.
    gap = bound - nodes @ normal.T
    active = gap < 0.25
    disp = np.zeros_like(nodes)
    if gap.min() < 0:
        for _ in range(8):
            rows, faces = np.nonzero(active)
            A = sparse.csc_matrix(
                (
                    normal[faces].ravel(),
                    (np.repeat(np.arange(len(rows)), 2), (2 * rows[:, None] + [0, 1]).ravel()),
                ),
                shape=(len(rows), 2 * count),
            )
            A = sparse.vstack([A, fixed], format="csc")
            lower = np.r_[np.full(len(rows), -np.inf), np.zeros(3)]
            upper = np.r_[gap[active], np.zeros(3)]
            qp = osqp.OSQP()
            qp.setup(
                P=sparse.triu(K, format="csc"),
                q=np.zeros(count * 2),
                A=A,
                l=lower,
                u=upper,
                verbose=False,
                eps_abs=1e-7,
                eps_rel=1e-7,
                max_iter=150000,
            )
            result = qp.solve(raise_error=False)
            if result.info.status != "solved":
                raise RuntimeError(result.info.status)
            disp = result.x.reshape(-1, 2)
            violated = (gap - disp @ normal.T) < -1e-6
            if not violated.any():
                break
            active |= violated
        else:
            raise RuntimeError("Unresolved contact")
    F = np.eye(2) + disp[tri].transpose(0, 2, 1) @ grad.transpose(0, 2, 1)
    strain = np.max(np.abs(np.linalg.svd(F, compute_uv=False) - 1), axis=1)
    order = np.argsort(strain)
    p95 = np.interp(0.95, np.cumsum(area[order]) / area.sum(), strain[order])
    return {
        "initial_mm": float(max(0, -gap.min())),
        "residual_mm": float(max(0, -(gap - disp @ normal.T).min())),
        "max_displacement_mm": float(np.linalg.norm(disp, axis=1).max()),
        "peak_strain": float(strain.max()),
        "area_p95_strain": float(p95),
        "rigid_drift": float(np.max(np.abs(fixed @ disp.ravel()))),
        "min_det": float(np.linalg.det(F).min()),
        "coverage": float(valid.mean()),
    }
