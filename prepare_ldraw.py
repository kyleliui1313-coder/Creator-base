"""Build Stage 0A cache from an LDraw installation."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from creator_base.config import PHYSICAL_SCALE_MM
from creator_base.geometry.mesh_io import load_mesh, sample_part_surface


def occupancy(mesh, xyz):
    ray = RayMeshIntersector(mesh)
    votes = []
    for d in ([1, .23, .17], [-.31, 1, -.24], [.13, -.34, -1]):
        _, idx = ray.intersects_id(xyz, np.tile(d, (len(xyz), 1)))
        votes.append(np.bincount(idx, minlength=len(xyz)) % 2)
    votes = np.sum(votes, axis=0)
    return votes == 3, (votes == 0) | (votes == 3)


def build(path, root, dest, seed, row=None):
    m = load_mesh(path, [root], strict=True)
    mesh = trimesh.Trimesh(m.vertices, m.faces)
    if not np.isfinite(mesh.vertices).all() or min(mesh.extents) <= 0:
        raise ValueError("invalid bounds")
    if row is not None:
        import hashlib
        # Canonical triangle soup independent of vertex and face order.
        vertices, indices = np.unique(np.round(m.vertices, 4), axis=0, return_inverse=True)
        faces = np.unique(np.sort(indices.reshape(-1)[m.faces], axis=1), axis=0)
        row['geometry'] = hashlib.sha256(
            np.rint(vertices * 10000).astype('i8').tobytes() + faces.tobytes()).hexdigest()
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(*mesh.bounds, size=(4096, 3))
    labels, valid = occupancy(mesh, xyz)
    if valid.mean() < .95 or min(labels.sum(), (valid & ~labels).sum()) < 64:
        raise ValueError(f"unreliable occupancy: agreement={valid.mean():.3f}, inside={labels.sum()}")
    s = sample_part_surface(m, num_points=2048, seed=seed)
    queries = (xyz[valid] - s.centroid_mm) / PHYSICAL_SCALE_MM
    np.savez(dest / path.stem, points=s.points, features=s.global_feat,
             xyz=queries.astype('f'), labels=labels[valid].astype('f'))
    return float(valid.mean())


def main(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(sorted((root / 'parts').glob('*.dat'))):
        row = dict(part=path.stem, family=re.split(r'[^0-9]', path.stem)[0] or path.stem)
        try:
            row['agreement'] = build(path, root, dest, i)
        except (ValueError, OSError) as exc:
            row['error'] = str(exc)
        rows.append(row)
        if i % 20 == 0:
            print(i, row, flush=True)
    (dest / 'manifest.json').write_text(json.dumps(rows, indent=2))
    print('accepted', sum('agreement' in r for r in rows), '/', len(rows))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
