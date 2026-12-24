"""Stage 0B OMR assembly parser & pairwise 16x16 contact affinity matrix extraction.

Parses real LDraw `.ldr` and multi-part `.mpd` assemblies into world-space leaf part
instances in Creator 2's canonical right-handed Y-up mm frame, applies ZeroLeakageFilter
strictly against `Creator-Benchmark/splits/splits_lock.json`, and extracts ground-truth
positive contacting pairs (`16x16` anchor-to-anchor contact heatmaps) + hard negative pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from creator_base.geometry.mesh_io import LDU_TO_MM, TriangleMesh, make_brick_mesh
from creator_base.geometry.stage0b_anchors import (
    ROLE_TO_ID,
    PartAnchors,
    extract_mesh_geometric_anchors,
)

# Similarity transform basis C = diag(1, -1, -1) mapping LDraw (+Y down, +Z forward)
# to Creator 2 right-handed Y-up (+Y up, +Z back) with det(C) = +1.
_LDRAW_C = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

# Physically valid mating role pairs (symmetric set of (role_a, role_b)).
COMPATIBLE_ROLE_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {
        (ROLE_TO_ID["stud"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["stud"]),
        (ROLE_TO_ID["stud"], ROLE_TO_ID["flat_face"]),
        (ROLE_TO_ID["flat_face"], ROLE_TO_ID["stud"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["flat_face"]),
        (ROLE_TO_ID["flat_face"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["flat_face"], ROLE_TO_ID["flat_face"]),
        (ROLE_TO_ID["axle_hinge"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["axle_hinge"]),
        (ROLE_TO_ID["axle_hinge"], ROLE_TO_ID["axle_hinge"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["ball_joint"], ROLE_TO_ID["ball_joint"]),
        (ROLE_TO_ID["ball_joint"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["ball_joint"]),
    }
)

_COAXIAL_ROLES: frozenset[int] = frozenset(
    {ROLE_TO_ID["axle_hinge"], ROLE_TO_ID["tube_hole"]}
)

# Explicitly incompatible connector role pairs (negative supervision for pose-free compatibility).
# Pairs in neither POSE_FREE_COMPATIBLE_ROLE_PAIRS nor INCOMPATIBLE_ROLE_PAIRS — including
# `(tube_hole, tube_hole)` (ambiguous between brick tubes, hollow studs & pin holes) and
# `flat_face` rests — are masked out (`mask=0`) so pose-free supervision stays strictly
# pose-invariant and contradiction-free across all placements.
INCOMPATIBLE_ROLE_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {
        (ROLE_TO_ID["stud"], ROLE_TO_ID["stud"]),
        (ROLE_TO_ID["stud"], ROLE_TO_ID["axle_hinge"]),
        (ROLE_TO_ID["axle_hinge"], ROLE_TO_ID["stud"]),
        (ROLE_TO_ID["stud"], ROLE_TO_ID["ball_joint"]),
        (ROLE_TO_ID["ball_joint"], ROLE_TO_ID["stud"]),
        (ROLE_TO_ID["axle_hinge"], ROLE_TO_ID["ball_joint"]),
        (ROLE_TO_ID["ball_joint"], ROLE_TO_ID["axle_hinge"]),
        (ROLE_TO_ID["flat_face"], ROLE_TO_ID["ball_joint"]),
        (ROLE_TO_ID["ball_joint"], ROLE_TO_ID["flat_face"]),
        *[
            (ROLE_TO_ID["smooth_outer"], r)
            for r in range(len(ROLE_TO_ID))
        ],
        *[
            (r, ROLE_TO_ID["smooth_outer"])
            for r in range(len(ROLE_TO_ID))
        ],
    }
)

# Strict interlocking role pairs for pose-free compatibility supervision (excludes non-interlocking
# `flat_face` rests and ambiguous `tube_hole <-> tube_hole` so pose-free labels stay physically
# grounded, pose-invariant, and well balanced).
POSE_FREE_COMPATIBLE_ROLE_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {
        (ROLE_TO_ID["stud"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["stud"]),
        (ROLE_TO_ID["axle_hinge"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["axle_hinge"]),
        (ROLE_TO_ID["axle_hinge"], ROLE_TO_ID["axle_hinge"]),
        (ROLE_TO_ID["ball_joint"], ROLE_TO_ID["ball_joint"]),
        (ROLE_TO_ID["ball_joint"], ROLE_TO_ID["tube_hole"]),
        (ROLE_TO_ID["tube_hole"], ROLE_TO_ID["ball_joint"]),
    }
)


def _build_role_compat_lut() -> tuple[np.ndarray, np.ndarray]:
    """Build [6, 6] (target, valid_mask) lookup tables for pose-free role compatibility."""
    n = len(ROLE_TO_ID)
    tgt = np.zeros((n, n), dtype=np.float32)
    mask = np.zeros((n, n), dtype=np.float32)
    for ra, rb in POSE_FREE_COMPATIBLE_ROLE_PAIRS:
        tgt[ra, rb] = 1.0
        mask[ra, rb] = 1.0
    for ra, rb in INCOMPATIBLE_ROLE_PAIRS:
        if (ra, rb) not in POSE_FREE_COMPATIBLE_ROLE_PAIRS:
            tgt[ra, rb] = 0.0
            mask[ra, rb] = 1.0
    return tgt, mask


_ROLE_COMPAT_TGT_NP, _ROLE_COMPAT_MASK_NP = _build_role_compat_lut()


def build_pose_free_compatibility_targets(
    role_a: np.ndarray,
    valid_a: np.ndarray,
    role_b: np.ndarray,
    valid_b: np.ndarray,
    observed_contact: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly pose-invariant three-state (target, mask) [..., Ka, Kb] for compatibility.

    - Known physically compatible interlocking role pairs -> target=1, mask=1
    - Known physically incompatible role pairs -> target=0, mask=1
    - Ambiguous role pairs (e.g. `tube_hole <-> tube_hole`, `flat_face`) or padded slots -> mask=0

    Note: `observed_contact` is accepted for backward signature compatibility but is intentionally
    NOT used to override per-placement labels, because the pose-free head cannot see relative pose:
    overriding labels from a single placement's contact matrix creates contradictory (0 vs 1)
    supervision for identical `(part_a, port_i, part_b, port_j)` inputs across different placements.
    Per-placement contact supervision belongs exclusively to the pose-conditioned contact head.
    """
    _ = observed_contact
    ra = np.asarray(role_a, dtype=np.int64)
    rb = np.asarray(role_b, dtype=np.int64)
    va = np.asarray(valid_a, dtype=bool)
    vb = np.asarray(valid_b, dtype=bool)
    pair_valid = va[..., :, None] & vb[..., None, :]

    tgt = _ROLE_COMPAT_TGT_NP[ra[..., :, None], rb[..., None, :]].copy()
    mask = (_ROLE_COMPAT_MASK_NP[ra[..., :, None], rb[..., None, :]] * pair_valid.astype(np.float32)).copy()
    return tgt.astype(np.float32), mask.astype(np.float32)


@dataclass
class PlacedPartInstance:
    """Single leaf part placed in an LDraw/OMR assembly in right-handed Y-up mm coordinates."""

    part_id: str                # normalized lowercase filename, e.g. "3001.dat"
    color_id: int               # LDraw color code
    rotation: np.ndarray        # [3, 3] float32 rotation matrix in Creator 2 Y-up frame
    translation_mm: np.ndarray  # [3] float32 translation in mm in Creator 2 Y-up frame
    step_index: int = 0         # explicit STEP/ROTSTEP within this submodel instance
    scope: tuple[int, ...] = () # reference path, distinguishes repeated submodels


@dataclass
class ContactPairRecord:
    """Pairwise Stage 0B supervision sample between two parts (positive or hard negative)."""

    set_id: str
    part_a_id: str
    part_b_id: str
    contact_matrix: np.ndarray  # [16, 16] float32 binary contact affinity map
    is_positive: bool
    num_contacts: int
    rel_pos_mm: np.ndarray      # [3] float32 part B centroid in part A's local frame
    rel_rot: np.ndarray         # [3, 3] float32 R_a^T @ R_b


def ldraw_matrix_to_creator_pose(ldraw_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 4x4 LDraw placement matrix (LDU, +Y down) to Creator 2 (R_world, t_world_mm).

    Given vertex conversion `v_mm = S @ v_ldraw` with `S = diag(0.4, -0.4, -0.4, 1.0)`,
    a placed mesh vertex satisfies:
        v_world_mm = (S @ M_ldraw @ S^{-1}) @ v_part_mm
    so:
        R_world = C @ R_ldraw @ C
        t_world_mm = 0.4 * (C @ t_ldraw)
    where C = diag(1, -1, -1) has det(C) = +1.
    """
    m = np.asarray(ldraw_mat, dtype=np.float64)
    R_world = _LDRAW_C @ m[:3, :3] @ _LDRAW_C
    t_world_mm = LDU_TO_MM * (_LDRAW_C @ m[:3, 3])
    return R_world.astype(np.float32), t_world_mm.astype(np.float32)


def _split_mpd_submodels(path: Path) -> tuple[str, dict[str, list[str]]]:
    """Split an `.ldr` or `.mpd` file into named submodel line lists."""
    submodels: dict[str, list[str]] = {}
    first_name: str | None = None
    cur_name: str = path.name.lower()

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper.startswith("0 FILE "):
                name = line[7:].strip().replace("\\", "/").lower()
                cur_name = name
                if first_name is None:
                    first_name = name
                submodels.setdefault(cur_name, [])
                continue
            if upper.startswith("0 NOFILE"):
                continue
            if first_name is None:
                first_name = cur_name
            submodels.setdefault(cur_name, []).append(line)

    if first_name is None:
        return cur_name, {}
    return first_name, submodels


def parse_ldraw_assembly(
    path: str | Path,
    max_depth: int = 16,
    skip_mirrored: bool = True,
) -> list[PlacedPartInstance]:
    """Parse an LDraw `.ldr` or `.mpd` assembly into flattened leaf `PlacedPartInstance` list.

    Submodels defined via `0 FILE <name>` inside an `.mpd` are recursively flattened so
    every returned instance refers to a concrete leaf `.dat` part with its exact world pose
    in Creator 2 right-handed Y-up mm coordinates.
    """
    p = Path(path)
    root_name, submodels = _split_mpd_submodels(p)
    if not submodels:
        return []

    instances: list[PlacedPartInstance] = []

    def _walk(model_name: str, parent_mat: np.ndarray, parent_color: int,
              depth: int, scope: tuple[int, ...] = ()) -> None:
        if depth > max_depth:
            return
        step = 0
        for line_no, line in enumerate(submodels.get(model_name, ())):
            if line.upper().split()[:2] in (["0", "STEP"], ["0", "ROTSTEP"]):
                step += 1
                continue
            if not line.startswith("1 "):
                continue
            parts = line.split()
            if len(parts) < 15:
                continue
            try:
                color = int(parts[1])
                vals = [float(x) for x in parts[2:14]]
            except ValueError:
                continue
            if color == 16:
                color = parent_color
            ref_name = " ".join(parts[14:]).replace("\\", "/").strip().lower()
            sub_mat = np.eye(4, dtype=np.float64)
            sub_mat[:3, 3] = vals[0:3]
            sub_mat[:3, :3] = np.array(vals[3:12], dtype=np.float64).reshape(3, 3)
            world_mat = parent_mat @ sub_mat

            if ref_name in submodels:
                _walk(ref_name, world_mat, color, depth + 1, scope + (line_no,))
            else:
                # Skip strongly scaled / mirrored non-rigid transforms if requested
                det = float(np.linalg.det(world_mat[:3, :3]))
                if skip_mirrored and det < 0.0:
                    continue
                if not (0.95 <= abs(det) <= 1.05):
                    continue
                R_w, t_w = ldraw_matrix_to_creator_pose(world_mat)
                instances.append(
                    PlacedPartInstance(
                        part_id=Path(ref_name).name,
                        color_id=color,
                        rotation=R_w,
                        translation_mm=t_w,
                        step_index=step,
                        scope=scope,
                    )
                )

    _walk(root_name, np.eye(4, dtype=np.float64), parent_color=16, depth=0)
    return instances


def anchors_to_world(
    anchors: PartAnchors,
    rotation: np.ndarray,
    translation_mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a part's centroid-centered local anchors to world mm coordinates & unit normals."""
    R = np.asarray(rotation, dtype=np.float64)
    t = np.asarray(translation_mm, dtype=np.float64)
    # Restore mesh-local coordinates by adding centroid_mm, then apply rigid (R, t)
    p_mesh = anchors.pos_mm.astype(np.float64) + anchors.centroid_mm.astype(np.float64)[None, :]
    p_world = (p_mesh @ R.T) + t[None, :]
    n_world = anchors.normal.astype(np.float64) @ R.T
    norms = np.linalg.norm(n_world, axis=1, keepdims=True)
    n_world = n_world / np.where(norms > 1e-8, norms, 1.0)
    return p_world.astype(np.float32), n_world.astype(np.float32)


def compute_pairwise_contact_matrix(
    anchors_a: PartAnchors,
    rot_a: np.ndarray,
    trans_a_mm: np.ndarray,
    anchors_b: PartAnchors,
    rot_b: np.ndarray,
    trans_b_mm: np.ndarray,
    dist_tol_mm: float = 1.5,
    normal_dot_max: float = -0.85,
    coaxial_radial_tol_mm: float = 1.0,
    coaxial_axial_tol_mm: float = 4.5,
) -> tuple[np.ndarray, int]:
    """Compute ground-truth 16x16 binary contact affinity matrix between two placed parts."""
    ka = len(anchors_a.pos_mm)
    kb = len(anchors_b.pos_mm)
    mat = np.zeros((ka, kb), dtype=np.float32)

    pa_w, na_w = anchors_to_world(anchors_a, rot_a, trans_a_mm)
    pb_w, nb_w = anchors_to_world(anchors_b, rot_b, trans_b_mm)

    valid_a = np.nonzero(anchors_a.valid_mask)[0]
    valid_b = np.nonzero(anchors_b.valid_mask)[0]
    if len(valid_a) == 0 or len(valid_b) == 0:
        return mat, 0

    for ia in valid_a:
        ra = int(anchors_a.role_ids[ia])
        p_a = pa_w[ia].astype(np.float64)
        n_a = na_w[ia].astype(np.float64)
        for ib in valid_b:
            rb = int(anchors_b.role_ids[ib])
            if (ra, rb) not in COMPATIBLE_ROLE_PAIRS:
                continue
            diff = pb_w[ib].astype(np.float64) - p_a
            dist = float(np.linalg.norm(diff))
            dot = float(np.dot(n_a, nb_w[ib].astype(np.float64)))

            # 1) Direct flush / opposing mating (stud<->tube_hole, flat<->flat, ball<->ball)
            if dist <= dist_tol_mm and dot <= normal_dot_max:
                mat[ia, ib] = 1.0
                continue

            # 2) Coaxial insertion (axle<->hole, pin<->hole, bidirectional axis alignment)
            if ra in _COAXIAL_ROLES and rb in _COAXIAL_ROLES and abs(dot) >= 0.90:
                axial = abs(float(np.dot(diff, n_a)))
                radial_sq = max(dist * dist - axial * axial, 0.0)
                if radial_sq <= coaxial_radial_tol_mm ** 2 and axial <= coaxial_axial_tol_mm:
                    mat[ia, ib] = 1.0

    return mat, int((mat > 0.5).sum())


def extract_omr_contact_pairs(
    assembly_path: str | Path,
    part_anchors_map: Mapping[str, PartAnchors],
    part_extents_map: Mapping[str, np.ndarray] | None = None,
    set_id: str | None = None,
    is_omr_set_allowed: Callable[[str], bool] | None = None,
    is_part_allowed: Callable[[str], bool] | None = None,
    neg_ratio: float = 0.5,
    max_pos_pairs: int = 512,
    dist_tol_mm: float = 1.5,
    seed: int = 42,
) -> list[ContactPairRecord]:
    """Extract contacting positive pairs and hard negative pairs from one OMR `.ldr`/`.mpd` file.

    Strictly enforces ZeroLeakageFilter hooks (`is_omr_set_allowed`, `is_part_allowed`) when provided.
    """
    p = Path(assembly_path)
    sid = set_id or p.stem.lower()
    if is_omr_set_allowed is not None and not is_omr_set_allowed(sid):
        return []

    instances = parse_ldraw_assembly(p)
    # Keep only instances that exist in part_anchors_map and pass ZeroLeakageFilter
    valid_insts: list[PlacedPartInstance] = []
    for inst in instances:
        pid = inst.part_id.lower()
        if pid not in part_anchors_map:
            continue
        if is_part_allowed is not None and not is_part_allowed(pid):
            continue
        valid_insts.append(inst)

    n = len(valid_insts)
    if n < 2:
        return []

    # Precompute world-space bounding spheres / AABBs for fast O(N) broadphase
    centers = np.zeros((n, 3), dtype=np.float64)
    radii = np.zeros((n,), dtype=np.float64)
    for idx, inst in enumerate(valid_insts):
        anc = part_anchors_map[inst.part_id.lower()]
        R = inst.rotation.astype(np.float64)
        t = inst.translation_mm.astype(np.float64)
        c_w = R @ anc.centroid_mm.astype(np.float64) + t
        centers[idx] = c_w
        if part_extents_map is not None and inst.part_id.lower() in part_extents_map:
            ext = np.asarray(part_extents_map[inst.part_id.lower()], dtype=np.float64)
            radii[idx] = 0.5 * float(np.linalg.norm(ext)) + 2.5
        else:
            v_pos = anc.pos_mm[anc.valid_mask]
            r_loc = float(np.linalg.norm(v_pos, axis=1).max()) if len(v_pos) > 0 else 12.0
            radii[idx] = r_loc + 5.0

    positives: list[ContactPairRecord] = []
    near_neg_candidates: list[tuple[int, int]] = []
    pos_index_pairs: set[tuple[int, int]] = set()

    for i in range(n):
        inst_a = valid_insts[i]
        anc_a = part_anchors_map[inst_a.part_id.lower()]
        Ra = inst_a.rotation.astype(np.float64)
        for j in range(i + 1, n):
            d_center = float(np.linalg.norm(centers[j] - centers[i]))
            if d_center > radii[i] + radii[j]:
                if d_center <= radii[i] + radii[j] + 40.0:
                    near_neg_candidates.append((i, j))
                continue

            inst_b = valid_insts[j]
            anc_b = part_anchors_map[inst_b.part_id.lower()]
            hm, n_cnt = compute_pairwise_contact_matrix(
                anc_a,
                inst_a.rotation,
                inst_a.translation_mm,
                anc_b,
                inst_b.rotation,
                inst_b.translation_mm,
                dist_tol_mm=dist_tol_mm,
            )
            if n_cnt > 0:
                rel_p = (Ra.T @ (centers[j] - centers[i])).astype(np.float32)
                rel_r = (Ra.T @ inst_b.rotation.astype(np.float64)).astype(np.float32)
                positives.append(
                    ContactPairRecord(
                        set_id=sid,
                        part_a_id=inst_a.part_id.lower(),
                        part_b_id=inst_b.part_id.lower(),
                        contact_matrix=hm,
                        is_positive=True,
                        num_contacts=n_cnt,
                        rel_pos_mm=rel_p,
                        rel_rot=rel_r,
                    )
                )
                pos_index_pairs.add((i, j))
            else:
                near_neg_candidates.append((i, j))

    rng = np.random.default_rng(seed)
    if len(positives) > max_pos_pairs:
        keep_idx = rng.choice(len(positives), size=max_pos_pairs, replace=False)
        positives = [positives[int(k)] for k in sorted(keep_idx)]

    # Sample hard negative non-contacting pairs (same assembly, zero active contact cells)
    n_neg = int(round(len(positives) * float(neg_ratio)))
    negatives: list[ContactPairRecord] = []
    if n_neg > 0 and near_neg_candidates:
        order = rng.permutation(len(near_neg_candidates))
        for k in order[:n_neg]:
            i, j = near_neg_candidates[int(k)]
            if (i, j) in pos_index_pairs:
                continue
            inst_a = valid_insts[i]
            inst_b = valid_insts[j]
            Ra = inst_a.rotation.astype(np.float64)
            rel_p = (Ra.T @ (centers[j] - centers[i])).astype(np.float32)
            rel_r = (Ra.T @ inst_b.rotation.astype(np.float64)).astype(np.float32)
            negatives.append(
                ContactPairRecord(
                    set_id=sid,
                    part_a_id=inst_a.part_id.lower(),
                    part_b_id=inst_b.part_id.lower(),
                    contact_matrix=np.zeros((16, 16), dtype=np.float32),
                    is_positive=False,
                    num_contacts=0,
                    rel_pos_mm=rel_p,
                    rel_rot=rel_r,
                )
            )

    return positives + negatives


def generate_synthetic_contact_pair(
    seed: int = 0,
    positive: bool = True,
) -> tuple[TriangleMesh, PartAnchors, TriangleMesh, PartAnchors, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a procedural LEGO-scale brick pair with exact anchors, 16x16 contact map & rel pose."""
    rng = np.random.default_rng(seed)
    sx_a = int(rng.choice([1, 2]))
    sz_a = int(rng.choice([2, 3, 4]))
    py_a = int(rng.choice([1, 3]))
    sx_b = int(rng.choice([1, 2]))
    sz_b = int(rng.choice([2, 3]))
    py_b = int(rng.choice([1, 3]))

    mesh_a = make_brick_mesh(sx_a, sz_a, py_a, name=f"syn_a_{sx_a}x{sz_a}x{py_a}p")
    mesh_b = make_brick_mesh(sx_b, sz_b, py_b, name=f"syn_b_{sx_b}x{sz_b}x{py_b}p")
    anc_a = extract_mesh_geometric_anchors(mesh_a, num_anchors=16)
    anc_b = extract_mesh_geometric_anchors(mesh_b, num_anchors=16)

    R_a = np.eye(3, dtype=np.float32)
    t_a = np.zeros(3, dtype=np.float32)

    # Align a valid stud on A with a valid underside tube_hole on B so stacking is exact
    studs_a = np.nonzero(anc_a.valid_mask & (anc_a.role_ids == ROLE_TO_ID["stud"]))[0]
    holes_b = np.nonzero(anc_b.valid_mask & (anc_b.role_ids == ROLE_TO_ID["tube_hole"]))[0]

    # Pick random 90-deg yaw around Y for part B
    yaw_steps = int(rng.integers(0, 4))
    ang = yaw_steps * (0.5 * np.pi)
    c, s = float(np.cos(ang)), float(np.sin(ang))
    R_b = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)

    if positive and len(studs_a) > 0 and len(holes_b) > 0:
        ia = int(studs_a[int(rng.integers(0, len(studs_a)))])
        ib = int(holes_b[int(rng.integers(0, len(holes_b)))])
        p_a_mesh = anc_a.pos_mm[ia] + anc_a.centroid_mm
        p_b_mesh = anc_b.pos_mm[ib] + anc_b.centroid_mm
        # Solve R_b @ p_b_mesh + t_b = p_a_mesh
        t_b = (p_a_mesh - R_b @ p_b_mesh).astype(np.float32)
    else:
        # Non-contacting offset (separated by 40 mm in X and 20 mm in Y)
        t_b = np.array([40.0, 20.0, 0.0], dtype=np.float32)

    hm, _ = compute_pairwise_contact_matrix(anc_a, R_a, t_a, anc_b, R_b, t_b)
    center_a = R_a @ anc_a.centroid_mm + t_a
    center_b = R_b @ anc_b.centroid_mm + t_b
    rel_pos_mm = (R_a.T @ (center_b - center_a)).astype(np.float32)
    rel_rot = (R_a.T @ R_b).astype(np.float32)
    return mesh_a, anc_a, mesh_b, anc_b, hm, rel_pos_mm, rel_rot
