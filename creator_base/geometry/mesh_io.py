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
    # Optional local collision sub-boxes: list of (center_mm[3], size_mm[3], rot3x3[3,3])
    # in the same coordinate frame as `vertices`.
    collision_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None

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
    def bbox_center(self) -> np.ndarray:
        lo, hi = self.bounds
        return (0.5 * (lo + hi)).astype(np.float32)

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
        t_boxes = None
        if self.collision_boxes is not None:
            t_boxes = [
                (
                    (rot @ np.asarray(c, dtype=np.float32) + trans).astype(np.float32),
                    np.asarray(sz, dtype=np.float32).copy(),
                    (rot @ np.asarray(b_rot, dtype=np.float32)).astype(np.float32),
                )
                for c, sz, b_rot in self.collision_boxes
            ]
        return TriangleMesh(
            vertices=verts,
            faces=self.faces.copy(),
            name=self.name,
            collision_boxes=t_boxes,
        )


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
    """Create a procedural LEGO-scale brick mesh in mm (8 mm pitch, 3.2 mm plate height).

    Visual/sampling mesh includes top studs for sharp-edge Mesh2Token features, while
    `collision_boxes` records the exact solid brick body (excluding interlocking studs
    that mate into underside tubes) so PhysicsVerifier permits flush 9.6 mm stacking.
    """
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
    merged.collision_boxes = [
        (
            np.array([0.0, body_h * 0.5, 0.0], dtype=np.float32),
            np.array([body_w, body_h, body_d], dtype=np.float32),
            np.eye(3, dtype=np.float32),
        )
    ]
    return merged


def make_cylinder_mesh(
    radius_mm: float = 2.4,
    height_mm: float = 1.7,
    segments: int = 12,
    center_mm: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "cylinder",
) -> TriangleMesh:
    """Create a watertight Y-axis cylinder triangle mesh in mm with strictly outward CCW normals."""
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
        # Side quad (outward radial normal in right-handed X/Y/Z with x=cos(a), z=sin(a))
        faces.append([i, segments + nxt, nxt])
        faces.append([i, segments + i, segments + nxt])
        # Bottom cap (-Y outward normal)
        faces.append([b_idx, i, nxt])
        # Top cap (+Y outward normal)
        faces.append([t_idx, segments + nxt, segments + i])

    return TriangleMesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), name=name)


def merge_meshes(meshes: Iterable[TriangleMesh], name: str = "merged") -> TriangleMesh:
    """Merge multiple TriangleMesh instances into a single unified TriangleMesh."""
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    boxes_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    has_boxes = False
    offset = 0
    for mesh in meshes:
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        verts_list.append(mesh.vertices)
        faces_list.append(mesh.faces + offset)
        offset += len(mesh.vertices)
        if mesh.collision_boxes is not None:
            has_boxes = True
            boxes_list.extend(mesh.collision_boxes)
    if not verts_list:
        raise ValueError("Cannot merge an empty list of meshes.")
    return TriangleMesh(
        vertices=np.concatenate(verts_list, axis=0),
        faces=np.concatenate(faces_list, axis=0),
        name=name,
        collision_boxes=boxes_list if has_boxes else None,
    )


def _parse_ldraw_dat(
    path: Path,
    search_dirs: Sequence[Path] = (),
    transform: np.ndarray | None = None,
    depth: int = 0,
    max_depth: int = 16,
    strict: bool = False,
    invert_winding: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Parse LDraw .dat/.ldr/.mpd geometry (line types 1, 3, 4) into right-handed Y-up mm triangles.

    Coordinate convention matches Creator-Benchmark & ToyCreator:
      - 1 LDU = 0.4 mm
      - LDraw right-handed (+Y down, +Z forward) -> right-handed (+Y up, +Z back)
        via 180 deg X-axis rotation: diag(0.4, -0.4, -0.4, 1.0) (det > 0, no mirroring).
      - Automatically flips triangle winding whenever a nested Type 1 subfile matrix has
        negative determinant or is preceded by `0 BFC INVERTNEXT`.
    """
    if depth > max_depth:
        if strict:
            raise ValueError(f'Too deep: {path}')
        return [], []
    if transform is None:
        transform = np.diag([LDU_TO_MM, -LDU_TO_MM, -LDU_TO_MM, 1.0]).astype(np.float64)

    det_neg = bool(np.linalg.det(transform[:3, :3]) < 0.0)
    flip = det_neg ^ invert_winding

    verts: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_offset = 0
    bfc_invert_next = False

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            code = parts[0]
            if code == "0":
                if len(parts) >= 3 and parts[1].upper() == "BFC" and parts[2].upper() == "INVERTNEXT":
                    bfc_invert_next = True
                continue
            if code == "3" and len(parts) >= 11:
                pts = np.array([float(x) for x in parts[2:11]], dtype=np.float64).reshape(3, 3)
                pts_h = np.concatenate([pts, np.ones((3, 1))], axis=1)
                pts_mm = (pts_h @ transform.T)[:, :3].astype(np.float32)
                verts.append(pts_mm)
                tri = (
                    [vertex_offset, vertex_offset + 2, vertex_offset + 1]
                    if flip
                    else [vertex_offset, vertex_offset + 1, vertex_offset + 2]
                )
                faces.append(np.array([tri], dtype=np.int64))
                vertex_offset += 3
                bfc_invert_next = False
            elif code == "4" and len(parts) >= 14:
                pts = np.array([float(x) for x in parts[2:14]], dtype=np.float64).reshape(4, 3)
                pts_h = np.concatenate([pts, np.ones((4, 1))], axis=1)
                pts_mm = (pts_h @ transform.T)[:, :3].astype(np.float32)
                verts.append(pts_mm)
                if flip:
                    quad_tris = [
                        [vertex_offset, vertex_offset + 2, vertex_offset + 1],
                        [vertex_offset, vertex_offset + 3, vertex_offset + 2],
                    ]
                else:
                    quad_tris = [
                        [vertex_offset, vertex_offset + 1, vertex_offset + 2],
                        [vertex_offset, vertex_offset + 2, vertex_offset + 3],
                    ]
                faces.append(np.array(quad_tris, dtype=np.int64))
                vertex_offset += 4
                bfc_invert_next = False
            elif code == "1" and len(parts) >= 15:
                vals = [float(x) for x in parts[2:14]]
                sub_name = " ".join(parts[14:]).replace("\\", "/")
                sub_mat = np.eye(4, dtype=np.float64)
                sub_mat[:3, 3] = vals[0:3]
                sub_mat[:3, :3] = np.array(vals[3:12], dtype=np.float64).reshape(3, 3)
                sub_path = _resolve_ldraw_subfile(sub_name, path.parent, search_dirs)
                sub_invert = invert_winding ^ bfc_invert_next
                bfc_invert_next = False
                if strict and sub_path is None:
                    raise ValueError(f'Missing {sub_name} in {path.name}')
                if sub_path is not None:
                    sub_v, sub_f = _parse_ldraw_dat(
                        sub_path,
                        search_dirs=search_dirs,
                        transform=transform @ sub_mat,
                        depth=depth + 1,
                        max_depth=max_depth,
                        strict=strict,
                        invert_winding=sub_invert,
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
    strict: bool = False,
) -> TriangleMesh:
    """Load arbitrary .glb / .fbx / .stl / .obj / .ply / .dat mesh into mm TriangleMesh."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".dat", ".ldr", ".mpd"}:
        dirs = [Path(d) for d in ldraw_search_dirs]
        verts, faces = _parse_ldraw_dat(p, search_dirs=dirs, strict=strict)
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
    bbox_center_mm: np.ndarray  # [3]: original mesh AABB midpoint in mm


def _weld_vertices_spatial(vertices: np.ndarray, tol_mm: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Spatially weld duplicate vertices (critical for unindexed .dat and .stl triangle soups)."""
    quant = np.round(vertices.astype(np.float64) / float(tol_mm)).astype(np.int64)
    _, first_idx, inverse = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    welded_verts = vertices[first_idx].astype(np.float32)
    return welded_verts, inverse.astype(np.int64)


def _extract_sharp_edges(
    mesh: TriangleMesh,
    face_normals: np.ndarray,
    weld_tol_mm: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify mesh edges after spatial vertex welding and compute dihedral sharpness in [0, 1].

    Welding duplicate vertices ensures unindexed `.dat` and `.stl` triangle soups properly
    classify shared coplanar edges (~0 sharpness) vs real sharp dihedral corners (~1.0).

    Returns:
        edge_v0: [E, 3] start vertex positions
        edge_v1: [E, 3] end vertex positions
        edge_normal: [E, 3] averaged adjacent face normal
        edge_sharpness: [E] sharpness scalar in [0, 1] (1.0 for >= 90 deg or boundary)
    """
    welded_verts, v_map = _weld_vertices_spatial(mesh.vertices, tol_mm=weld_tol_mm)
    edge_map: dict[tuple[int, int], list[int]] = {}
    faces = mesh.faces
    for f_idx in range(len(faces)):
        a = int(v_map[faces[f_idx, 0]])
        b = int(v_map[faces[f_idx, 1]])
        c = int(v_map[faces[f_idx, 2]])
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append(f_idx)

    e_v0: list[np.ndarray] = []
    e_v1: list[np.ndarray] = []
    e_norm: list[np.ndarray] = []
    e_sharp: list[float] = []

    for (u, v), adj_faces in edge_map.items():
        if len(adj_faces) == 1:
            sharpness = 1.0
            n = face_normals[adj_faces[0]]
        else:
            # Take max dihedral angle among incident face pairs (robust on non-manifold meshes)
            max_angle = 0.0
            for idx_a in range(len(adj_faces)):
                n_a = face_normals[adj_faces[idx_a]]
                for idx_b in range(idx_a + 1, len(adj_faces)):
                    n_b = face_normals[adj_faces[idx_b]]
                    dot = float(np.clip(np.dot(n_a, n_b), -1.0, 1.0))
                    ang = float(np.arccos(dot))
                    if ang > max_angle:
                        max_angle = ang
            # Dihedral >= 90 deg -> sharpness 1.0; smooth coplanar -> 0.0
            sharpness = float(np.clip(max_angle / (0.5 * np.pi), 0.0, 1.0))
            n_sum = np.sum(face_normals[adj_faces], axis=0)
            n_len = float(np.linalg.norm(n_sum))
            n = (n_sum / n_len) if n_len > 1e-8 else face_normals[adj_faces[0]]
        e_v0.append(welded_verts[u])
        e_v1.append(welded_verts[v])
        e_norm.append(n)
        e_sharp.append(sharpness)

    if not e_v0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.asarray(e_v0, dtype=np.float32),
        np.asarray(e_v1, dtype=np.float32),
        np.asarray(e_norm, dtype=np.float32),
        np.asarray(e_sharp, dtype=np.float32),
    )


def sample_part_surface(
    mesh: TriangleMesh,
    num_points: int = 1024,
    uniform_ratio: float = 0.60,
    physical_scale_mm: float = PHYSICAL_SCALE_MM,
    seed: int | None = 42,
) -> SampledPartSurface:
    """Sample 1024 surface points (60% area-uniform + 40% sharp-edge weighted) in true mm.

    Per-point 7D descriptor: [x/50, y/50, z/50, nx, ny, nz, edge_sharpness]
    Global 4D descriptor:    [dx/50, dy/50, dz/50, vol_ratio]

    The mesh is centroid-translated and divided ONLY by the fixed physical constant
    50 mm (no unit-sphere scaling), preserving exact millimeter geometry.
    """
    rng = np.random.default_rng(seed)
    centroid_mm = mesh.centroid
    bbox_center_mm = mesh.bbox_center
    centered_verts = mesh.vertices - centroid_mm[None, :]
    centered_mesh = TriangleMesh(vertices=centered_verts, faces=mesh.faces, name=mesh.name)

    face_normals, face_areas = centered_mesh.face_normals_and_areas()
    n_uniform = int(round(num_points * uniform_ratio))
    n_sharp = num_points - n_uniform

    total_area = float(face_areas.sum())
    if total_area > 1e-12:
        face_probs = face_areas / total_area
    else:
        face_probs = np.full(len(face_areas), 1.0 / max(len(face_areas), 1), dtype=np.float64)

    def _sample_uniform(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        chosen = rng.choice(len(centered_mesh.faces), size=count, p=face_probs)
        r1 = np.sqrt(rng.random(count, dtype=np.float32))
        r2 = rng.random(count, dtype=np.float32)
        b0 = (1.0 - r1)[:, None]
        b1 = (r1 * (1.0 - r2))[:, None]
        b2 = (r1 * r2)[:, None]
        tris = centered_verts[centered_mesh.faces[chosen]]
        xyz = b0 * tris[:, 0] + b1 * tris[:, 1] + b2 * tris[:, 2]
        norms = face_normals[chosen]
        sharp = np.zeros((count, 1), dtype=np.float32)
        return xyz, norms, sharp

    # 1) Area-uniform surface sampling (60% by default)
    uni_xyz, uni_norm, uni_sharp = _sample_uniform(n_uniform)

    # 2) Sharp-edge weighted sampling (40% by default)
    if n_sharp > 0:
        edge_v0, edge_v1, edge_norm, edge_sharp = _extract_sharp_edges(centered_mesh, face_normals)
        edge_lens = np.linalg.norm(edge_v1 - edge_v0, axis=1) if len(edge_v0) > 0 else np.zeros((0,), dtype=np.float32)
        edge_weights = edge_lens * np.power(np.clip(edge_sharp, 0.05, 1.0), 2.0)
        w_sum = float(edge_weights.sum())
        if w_sum > 1e-12 and len(edge_v0) > 0:
            edge_probs = edge_weights / w_sum
            chosen_edges = rng.choice(len(edge_v0), size=n_sharp, p=edge_probs)
            t = rng.random(n_sharp, dtype=np.float32)[:, None]
            sharp_xyz = (1.0 - t) * edge_v0[chosen_edges] + t * edge_v1[chosen_edges]
            sharp_norm = edge_norm[chosen_edges]
            sharp_val = edge_sharp[chosen_edges][:, None]
        else:
            # Degenerate mesh fallback: guarantee exact [num_points, 7] output shape
            sharp_xyz, sharp_norm, sharp_val = _sample_uniform(n_sharp)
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

    # Edge-biased FPS prefix, preserving all original samples.
    chosen = []
    d = np.full(len(points), np.inf)
    idx = int(points[:,6].argmax())
    for _ in range(min(32, len(points))):
        chosen.append(idx)
        d = np.minimum(d, ((points[:,:3]-points[idx,:3])**2).sum(1))
        d[chosen] = -1
        idx = int((d * (1 + .25 * points[:,6])).argmax())
    points = np.concatenate([points[chosen], np.delete(points, chosen, axis=0)])
    return SampledPartSurface(
        points=points,
        global_feat=global_feat,
        centroid_mm=centroid_mm.astype(np.float32),
        bbox_size_mm=bbox_size_mm,
        bbox_center_mm=bbox_center_mm.astype(np.float32),
    )
