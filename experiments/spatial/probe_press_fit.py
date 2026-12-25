"""Offline section study for PR 14. Run from the repository root as a module."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from creator_base.geometry.mesh_io import load_mesh

from .elastic_section import solve

# Bore local frame in pin coordinates, mm, Y up. Transcribed from four
# original OMR colliders. These are test fixtures only, never verifier rules.
BEAM = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
CASES = [
    ("42078-1", "43093", "64179", -8, np.eye(3), [12, 0, 0]),
    ("8868-1/A", "2780", "3702", -8, BEAM, [-4, 4, 24]),
    ("8868-1/B", "2780", "3702", -8, BEAM, [-4, 4, 0]),
    ("42026-1", "2780", "32525", 8, [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [4, 0, -16]),
    ("smooth", "3673", "3702", -8, BEAM, [-4, 4, 0]),
]


def profile(ray, origin, dirs):
    starts = np.broadcast_to(origin, dirs.shape).copy()
    _, ids, xyz = ray.intersects_id(starts, dirs, multiple_hits=True, return_locations=True)
    distances = np.linalg.norm(xyz - origin, axis=1)
    lo = np.full(len(dirs), np.inf)
    hi = np.full(len(dirs), -np.inf)
    np.minimum.at(lo, ids, distances)
    np.maximum.at(hi, ids, distances)
    return lo, hi


def study(root):
    def caster(name, rotation, offset):
        mesh = load_mesh(root / "parts" / (name + ".dat"), ldraw_search_dirs=[root], strict=True)
        vertices = mesh.vertices @ np.asarray(rotation, dtype=float).T + offset
        return RayMeshIntersector(trimesh.Trimesh(vertices, mesh.faces, process=False))

    for label, pin, hole, tip, rotation, offset in CASES:
        shaft = caster(pin, np.eye(3), np.zeros(3))
        bore = caster(hole, rotation, offset)
        for n, layers in [(128, 4), (256, 8)]:
            a = np.arange(n) * 2 * np.pi / n
            dirs = np.column_stack([np.zeros(n), np.cos(a), np.sin(a)])
            for z in [0.45, 0.85, 1.85, 2.65, 3.5, 4.5, 5.95, 6.75]:
                origin = np.array([tip - np.sign(tip) * z, 0.0, 0.0])
                x, y = profile(shaft, origin, dirs)
                h, _ = profile(bore, origin, dirs)
                trials = [(2.4, 0.0)]
                if n == 128 and z in (1.85, 5.95):
                    trials.extend([(1.2, 0.0), (4.8, 0.0)])
                    if z == 1.85:
                        trials.append((2.4, 1.5))
                for support, shift in trials:
                    row = {
                        "case": label,
                        "pin": pin,
                        "bore": hole,
                        "samples": n,
                        "layers": layers,
                        "depth_mm": z,
                        "support_mm": support,
                        "offset_mm": shift,
                    }
                    try:
                        row.update(solve(x, y, h, layers=layers, support_mm=support, offset=(shift, 0)))
                    except (ValueError, RuntimeError) as exc:
                        row["error"] = str(exc)
                    yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ldraw", type=Path, default=Path("data/raw/ldraw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = list(study(args.ldraw))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print(len(results), "section trials", sum("error" in r for r in results), "unresolved")
