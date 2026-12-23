"""Format-agnostic 3D geometry I/O and sharp-edge-weighted surface sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from creator_base.config import PHYSICAL_SCALE_MM

# Standard LDraw Unit (LDU) to millimeters conversion: 1 LDU = 0.4 mm.
LDU_TO_MM: float = 0.4


@dataclass
class TriangleMesh:
    """Minimal, self-contained triangle mesh in millimeter coordinates."""

    vertices: np.ndarray  # [N, 3] float32 in mm
    faces: np.ndarray     # [F, 3] int64 triangle vertex indices
    name: str = ""

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float32)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"Expected vertices [N, 3], got {self.vertices.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"Expected faces [F, 3], got {self.faces.shape}")

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def extents(self) -> np.ndarray:
        lo, hi = self.bounds
        return hi - lo

    @property
    def centroid(self) -> np.ndarray:
        areas = self.face_areas()
        total = float(areas.sum())
        if total <= 1e-12:
            return self.vertices.mean(axis=0).astype(np.float32)
        tri_centers = self.vertices[self.faces].mean(axis=1)
        return ((tri_centers * areas[:, None]).sum(axis=0) / total).astype(np.float32)

    def face_normals_and_areas(self) -> tuple[np.ndarray, np.ndarray]:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(cross, axis=1)
        areas = 0.5 * norms
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        normals = cross / safe_norms[:, None]
        return normals.astype(np.float32), areas.astype(np.float32)

    def face_areas(self) -> np.ndarray:
        _, areas = self.face_normals_and_areas()
        return areas

    def signed_volume_mm3(self) -> float:
        """Signed volume via divergence theorem (exact for watertight meshes)."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        vol = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0
        return float(abs(vol))

    def transformed(self, rotation: np.ndarray, translation_mm: np.ndarray) -> TriangleMesh:
        rot = np.asarray(rotation, dtype=np.float32)
        trans = np.asarray(translation_mm, dtype=np.float32)
        verts = self.vertices @ rot.T + trans[None, :]
        return TriangleMesh(vertices=verts, faces=self.faces.copy(), name=self.name)


def make_box_mesh(
    size_mm: Sequence[float] = (16.0, 9.6, 16.0),
    center_mm: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "box",
) -> TriangleMesh:
    """Create a watertight axis-aligned box triangle mesh in mm."""
    sx, sy, sz = (float(s) * 0.5 for s in size_mm)
    cx, cy, cz = (float(c) for c in center_mm)
    vertices = np.array(
        [
            [cx - sx, cy - sy, cz - sz],
            [cx + sx, cy - sy, cz - sz],
            [cx + sx, cy + sy, cz - sz],
            [cx - sx, cy + sy, cz - sz],
            [cx - sx, cy - sy, cz + sz],
            [cx + sx, cy - sy, cz + sz],
            [cx + sx, cy + sy, cz + sz],
            [cx - sx, cy + sy, cz + sz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    return TriangleMesh(vertices=vertices, faces=faces, name=name)


def make_brick_mesh(
    studs_x: int = 2,
    studs_z: int = 4,
    plates_y: int = 3,
    name: str | None = None,
) -> TriangleMesh:
    """Create a procedural LEGO-scale brick mesh in mm (8 mm pitch, 3.2 mm plate height)."""
    pitch = 8.0
    plate_h = 3.2
    body_w = studs_x * pitch - 0.2
    body_d = studs_z * pitch - 0.2
    body_h = plates_y * plate_h
    meshes = [make_box_mesh((body_w, body_h, body_d), (0.0, body_h * 0.5, 0.0), name="body")]

    # Add simplified octagonal studs on top (+Y) so sharp-edge sampling sees stud features.
    stud_r = 2.4
    stud_h = 1.7
    for ix in range(studs_x):
        for iz in range(studs_z):
            sx = (ix - (studs_x - 1) * 0.5) * pitch
            sz = (iz - (studs_z - 1) * 0.5) * pitch
            meshes.append(
                make_cylinder_mesh(
                    radius_mm=stud_r,
                    height_mm=stud_h,
                    segments=8,
                    center_mm=(sx, body_h + stud_h * 0.5, sz),
                    name=f"stud_{ix}_{iz}",
                )
            )
    merged = merge_meshes(meshes, name=name or f"brick_{studs_x}x{studs_z}x{plates_y}p")
    return merged


def make_cylinder_mesh(
    radius_mm: float = 2.4,
    height_mm: float = 1.7,
    segments: int = 12,
    center_mm: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "cylinder",
) -> TriangleMesh:
    """Create a watertight Y-axis cylinder triangle mesh in mm."""
    cx, cy, cz = (float(c) for c in center_mm)
    half_h = height_mm * 0.5
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False, dtype=np.float32)
    xs = radius_mm * np.cos(angles) + cx
    zs = radius_mm * np.sin(angles) + cz

    bottom_ring = np.stack([xs, np.full_like(xs, cy - half_h), zs], axis=1)
    top_ring = np.stack([xs, np.full_like(xs, cy + half_h), zs], axis=1)
    bottom_center = np.array([[cx, cy - half_h, cz]], dtype=np.float32)
    top_center = np.array([[cx, cy + half_h, cz]], dtype=np.float32)

    vertices = np.concatenate([bottom_ring, top_ring, bottom_center, top_center], axis=0)
    b_idx = 2 * segments
    t_idx = 2 * segments + 1

    faces: list[list[int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        # Side quad
        faces.append([i, nxt, segments + nxt])
        faces.append([i, segments + nxt, segments + i])
        # Bottom cap (-Y)
        faces.append([b_idx, nxt, i])
        # Top cap (+Y)
        faces.append([t_idx, segments + i, segments + nxt])

    return TriangleMesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), name=name)


def merge_meshes(meshes: Iterable[TriangleMesh], name: str = "merged") -> TriangleMesh:
    """Merge multiple TriangleMesh instances into a single unified TriangleMesh."""
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0
    for mesh in meshes:
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        verts_list.append(mesh.vertices)
        faces_list.append(mesh.faces + offset)
        offset += len(mesh.vertices)
    if not verts_list:
        raise ValueError("Cannot merge an empty list of meshes.")
    return TriangleMesh(
        vertices=np.concatenate(verts_list, axis=0),
        faces=np.concatenate(faces_list, axis=0),
        name=name,
    )


def _parse_ldraw_dat(
    path: Path,
    search_dirs: Sequence[Path] = (),
    transform: np.ndarray | None = None,
    depth: int = 0,
    max_depth: int = 16,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Parse LDraw .dat/.ldr/.mpd geometry (line types 1, 3, 4) into mm triangles."""
    if depth > max_depth:
        return [], []
    if transform is None:
        # LDraw uses +Y down; flip Y to right-handed +Y up and convert LDU -> mm.
        transform = np.diag([LDU_TO_MM, -LDU_TO_MM, LDU_TO_MM, 1.0]).astype(np.float64)

    verts: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_offset = 0

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            code = parts[0]
            if code == "3" and len(parts) >= 11:
                pts = np.array([float(x) for x in parts[2:11]], dtype=np.float64).reshape(3, 3)
                pts_h = np.concatenate([pts, np.ones((3, 1))], axis=1)
                pts_mm = (pts_h @ transform.T)[:, :3].astype(np.float32)
                verts.append(pts_mm)
                faces.append(np.array([[vertex_offset, vertex_offset + 1, vertex_offset + 2]], dtype=np.int64))
                vertex_offset += 3
            elif code == "4" and len(parts) >= 14:
                pts = np.array([float(x) for x in parts[2:14]], dtype=np.float64).reshape(4, 3)
                pts_h = np.concatenate([pts, np.ones((4, 1))], axis=1)
                pts_mm = (pts_h @ transform.T)[:, :3].astype(np.float32)
                verts.append(pts_mm)
                faces.append(
                    np.array(
                        [
                            [vertex_offset, vertex_offset + 1, vertex_offset + 2],
                            [vertex_offset, vertex_offset + 2, vertex_offset + 3],
                        ],
                        dtype=np.int64,
                    )
                )
                vertex_offset += 4
            elif code == "1" and len(parts) >= 15:
                vals = [float(x) for x in parts[2:14]]
                sub_name = " ".join(parts[14:]).replace("\\", "/")
                sub_mat = np.eye(4, dtype=np.float64)
                sub_mat[:3, 3] = vals[0:3]
                sub_mat[:3, :3] = np.array(vals[3:12], dtype=np.float64).reshape(3, 3)
                sub_path = _resolve_ldraw_subfile(sub_name, path.parent, search_dirs)
                if sub_path is not None:
                    sub_v, sub_f = _parse_ldraw_dat(
                        sub_path,
                        search_dirs=search_dirs,
                        transform=transform @ sub_mat,
                        depth=depth + 1,
                        max_depth=max_depth,
                    )
                    if sub_v:
                        v_cat = np.concatenate(sub_v, axis=0)
                        f_cat = np.concatenate(sub_f, axis=0) + vertex_offset
                        verts.append(v_cat)
                        faces.append(f_cat)
                        vertex_offset += len(v_cat)

    return verts, faces


def _resolve_ldraw_subfile(sub_name: str, current_dir: Path, search_dirs: Sequence[Path]) -> Path | None:
    candidates = [current_dir / sub_name, current_dir / sub_name.lower()]
    for base in search_dirs:
        candidates.extend(
            [
                base / sub_name,
                base / "parts" / sub_name,
                base / "p" / sub_name,
                base / "parts" / "s" / sub_name,
                base / sub_name.lower(),
                base / "parts" / sub_name.lower(),
                base / "p" / sub_name.lower(),
            ]
        )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_mesh(
    path: str | Path,
    ldraw_search_dirs: Sequence[str | Path] = (),
    scale_to_mm: float = 1.0,
) -> TriangleMesh:
    """Load arbitrary .glb / .fbx / .stl / .obj / .ply / .dat mesh into mm TriangleMesh."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".dat", ".ldr", ".mpd"}:
        dirs = [Path(d) for d in ldraw_search_dirs]
        verts, faces = _parse_ldraw_dat(p, search_dirs=dirs)
        if not verts:
            raise ValueError(f"No triangle/quad geometry parsed from LDraw file: {p}")
        return TriangleMesh(
            vertices=np.concatenate(verts, axis=0),
            faces=np.concatenate(faces, axis=0),
            name=p.stem,
        )

    try:
        import trimesh
    except ImportError as exc:
        raise ImportError(
            f"Loading {ext} requires trimesh (`pip install trimesh`)."
        ) from exc

    loaded = trimesh.load(str(p), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"Scene contains no triangle meshes: {p}")
        loaded = trimesh.util.concatenate(geoms)

    vertices = np.asarray(loaded.vertices, dtype=np.float32) * float(scale_to_mm)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    return TriangleMesh(vertices=vertices, faces=faces, name=p.stem)


@dataclass
class SampledPartSurface:
    """Format-agnostic surface point cloud + true-mm global descriptors for Mesh2Token."""

    points: np.ndarray        # [N, 7]: [x/50, y/50, z/50, nx, ny, nz, edge_sharpness]
    global_feat: np.ndarray   # [4]: [dx/50, dy/50, dz/50, vol_ratio]
    centroid_mm: np.ndarray   # [3]: original mesh centroid in mm
    bbox_size_mm: np.ndarray  # [3]: [dx, dy, dz] in mm


def _extract_sharp_edges(
    mesh: TriangleMesh,
    face_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify mesh edges and compute dihedral sharpness in [0, 1].

    Returns:
        edge_v0: [E, 3] start vertex positions
        edge_v1: [E, 3] end vertex positions
        edge_normal: [E, 3] averaged adjacent face normal
        edge_sharpness: [E] sharpness scalar in [0, 1] (1.0 for >= 90 deg or boundary)
    """
    edge_map: dict[tuple[int, int], list[int]] = {}
    faces = mesh.faces
    for f_idx in range(len(faces)):
        a, b, c = int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append(f_idx)

    e_v0: list[np.ndarray] = []
    e_v1: list[np.ndarray] = []
    e_norm: list[np.ndarray] = []
    e_sharp: list[float] = []

    verts = mesh.vertices
    for (u, v), adj_faces in edge_map.items():
        if len(adj_faces) == 1:
            sharpness = 1.0
            n = face_normals[adj_faces[0]]
        else:
            n0 = face_normals[adj_faces[0]]
            n1 = face_normals[adj_faces[1]]
            dot = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
            angle = float(np.arccos(dot))
            # Dihedral >= 90 deg -> sharpness 1.0; smooth (< 10 deg) -> ~0
            sharpness = float(np.clip(angle / (0.5 * np.pi), 0.0, 1.0))
            n_sum = n0 + n1
            n_len = float(np.linalg.norm(n_sum))
            n = (n_sum / n_len) if n_len > 1e-8 else n0
        e_v0.append(verts[u])
        e_v1.append(verts[v])
        e_norm.append(n)
        e_sharp.append(sharpness)

    return (
        np.asarray(e_v0, dtype=np.float32),
        np.asarray(e_v1, dtype=np.float32),
        np.asarray(e_norm, dtype=np.float32),
        np.asarray(e_sharp, dtype=np.float32),
    )


def sample_part_surface(
    mesh: TriangleMesh,
    num_points: int = 512,
    uniform_ratio: float = 0.70,
    physical_scale_mm: float = PHYSICAL_SCALE_MM,
    seed: int | None = 42,
) -> SampledPartSurface:
    """Sample 512 surface points (70% area-uniform + 30% sharp-edge weighted) in true mm.

    Per-point 7D descriptor: [x/50, y/50, z/50, nx, ny, nz, edge_sharpness]
    Global 4D descriptor:    [dx/50, dy/50, dz/50, vol_ratio]

    The mesh is centroid-translated and divided ONLY by the fixed physical constant
    50 mm (no unit-sphere scaling), preserving exact millimeter geometry.
    """
    rng = np.random.default_rng(seed)
    centroid_mm = mesh.centroid
    centered_verts = mesh.vertices - centroid_mm[None, :]
    centered_mesh = TriangleMesh(vertices=centered_verts, faces=mesh.faces, name=mesh.name)

    face_normals, face_areas = centered_mesh.face_normals_and_areas()
    n_uniform = int(round(num_points * uniform_ratio))
    n_sharp = num_points - n_uniform

    # 1) 70% area-uniform surface sampling
    total_area = float(face_areas.sum())
    if total_area > 1e-12:
        face_probs = face_areas / total_area
    else:
        face_probs = np.full(len(face_areas), 1.0 / max(len(face_areas), 1), dtype=np.float64)

    chosen_faces = rng.choice(len(centered_mesh.faces), size=n_uniform, p=face_probs)
    r1 = np.sqrt(rng.random(n_uniform, dtype=np.float32))
    r2 = rng.random(n_uniform, dtype=np.float32)
    b0 = (1.0 - r1)[:, None]
    b1 = (r1 * (1.0 - r2))[:, None]
    b2 = (r1 * r2)[:, None]

    tris = centered_verts[centered_mesh.faces[chosen_faces]]
    uni_xyz = b0 * tris[:, 0] + b1 * tris[:, 1] + b2 * tris[:, 2]
    uni_norm = face_normals[chosen_faces]
    uni_sharp = np.zeros((n_uniform, 1), dtype=np.float32)

    # 2) 30% sharp-edge weighted sampling
    edge_v0, edge_v1, edge_norm, edge_sharp = _extract_sharp_edges(centered_mesh, face_normals)
    edge_lens = np.linalg.norm(edge_v1 - edge_v0, axis=1)
    edge_weights = edge_lens * np.power(np.clip(edge_sharp, 0.05, 1.0), 2.0)
    w_sum = float(edge_weights.sum())
    if w_sum > 1e-12 and n_sharp > 0:
        edge_probs = edge_weights / w_sum
        chosen_edges = rng.choice(len(edge_v0), size=n_sharp, p=edge_probs)
        t = rng.random(n_sharp, dtype=np.float32)[:, None]
        sharp_xyz = (1.0 - t) * edge_v0[chosen_edges] + t * edge_v1[chosen_edges]
        sharp_norm = edge_norm[chosen_edges]
        sharp_val = edge_sharp[chosen_edges][:, None]
    else:
        sharp_xyz = np.zeros((0, 3), dtype=np.float32)
        sharp_norm = np.zeros((0, 3), dtype=np.float32)
        sharp_val = np.zeros((0, 1), dtype=np.float32)

    xyz_mm = np.concatenate([uni_xyz, sharp_xyz], axis=0)
    normals = np.concatenate([uni_norm, sharp_norm], axis=0)
    sharpness = np.concatenate([uni_sharp, sharp_val], axis=0)

    points = np.concatenate(
        [xyz_mm / float(physical_scale_mm), normals, sharpness],
        axis=1,
    ).astype(np.float32)

    bbox_size_mm = centered_mesh.extents.astype(np.float32)
    bbox_vol = float(np.prod(np.maximum(bbox_size_mm, 1e-3)))
    mesh_vol = centered_mesh.signed_volume_mm3()
    vol_ratio = float(np.clip(mesh_vol / max(bbox_vol, 1e-6), 0.0, 1.0))

    global_feat = np.array(
        [
            bbox_size_mm[0] / float(physical_scale_mm),
            bbox_size_mm[1] / float(physical_scale_mm),
            bbox_size_mm[2] / float(physical_scale_mm),
            vol_ratio,
        ],
        dtype=np.float32,
    )

    return SampledPartSurface(
        points=points,
        global_feat=global_feat,
        centroid_mm=centroid_mm.astype(np.float32),
        bbox_size_mm=bbox_size_mm,
    )
