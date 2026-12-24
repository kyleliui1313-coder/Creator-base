"""3D rigid-body kinematics and contact-manifold pose synthesis (arbitrary 360-deg angles)."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def normalize_quat_np(q: np.ndarray) -> np.ndarray:
    """Normalize xyzw quaternion(s) with canonical positive w sign."""
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.where(norm > 1e-8, norm, 1.0)
    sign = np.where(q[..., 3:4] < 0.0, -1.0, 1.0)
    return (q * sign).astype(np.float32)


def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion [..., 4] to 3x3 rotation matrix [..., 3, 3]."""
    q = normalize_quat_np(q)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2).astype(np.float32)


def rotmat_to_quat_np(R: np.ndarray) -> np.ndarray:
    """Convert single 3x3 rotation matrix to unit xyzw quaternion."""
    R = np.asarray(R, dtype=np.float64)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return normalize_quat_np(np.array([x, y, z, w], dtype=np.float32))


def quat_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    """Convert xyzw quaternion tensor [..., 4] to rotation matrix [..., 3, 3]."""
    q = F.normalize(q, p=2, dim=-1)
    x, y, z, w = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotmat_to_6d_torch(R: torch.Tensor) -> torch.Tensor:
    """Extract continuous 6D rotation representation (first two columns) from [..., 3, 3]."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def _orthonormal_frame_from_normal(normal: np.ndarray) -> np.ndarray:
    """Build deterministic right-handed 3x3 basis [t1, t2, n] given unit normal n."""
    n = np.asarray(normal, dtype=np.float64)
    n_len = np.linalg.norm(n)
    n = n / n_len if n_len > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    t1 = np.cross(ref, n)
    t1 /= max(np.linalg.norm(t1), 1e-8)
    t2 = np.cross(n, t1)
    return np.stack([t1, t2, n], axis=1)  # columns are basis vectors


def mirror_rotation_matrix_np(R: np.ndarray, axis: int) -> np.ndarray:
    """Mirror a 3x3 rotation matrix across coordinate plane `axis` (M R M, det=+1)."""
    M = np.eye(3, dtype=np.float64)
    M[axis, axis] = -1.0
    return (M @ np.asarray(R, dtype=np.float64) @ M).astype(np.float32)


def mirror_quat_np(q: np.ndarray, axis: int) -> np.ndarray:
    """Mirror an xyzw quaternion across coordinate plane `axis` (preserves proper SO(3))."""
    R = quat_to_rotmat_np(q)
    return rotmat_to_quat_np(mirror_rotation_matrix_np(R, axis))


def contact_manifold_to_world_pose(
    parent_pos_mm: np.ndarray,
    parent_quat_xyzw: np.ndarray,
    parent_anchor_pos_mm: np.ndarray,
    parent_anchor_normal: np.ndarray,
    child_anchor_pos_mm: np.ndarray,
    child_anchor_normal: np.ndarray,
    cos_theta: float,
    sin_theta: float,
    delta_mm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a contact-manifold action into an exact 6-DoF world pose.

    SE(3) rigid-motion invariant formulation:
      - Parent anchor frame F_p_local is built in parent local coordinates and
        rotated to world via F_p_world = R_parent @ F_p_local (no world-axis
        discontinuity when the parent rotates).
      - Child anchor frame F_c_local opposes the parent normal (-n_child -> +n_parent).
      - Continuous in-plane spin (cos_theta, sin_theta) and micro-displacement
        delta_mm are applied in F_p_world (parent anchor's local frame).

    Returns:
        child_pos_mm: [3] world position in mm
        child_quat_xyzw: [4] world unit quaternion (xyzw)
        approach_vec: [3] world approach unit vector (along -world_parent_normal)
    """
    R_parent = quat_to_rotmat_np(parent_quat_xyzw).astype(np.float64)
    p_parent = np.asarray(parent_pos_mm, dtype=np.float64)

    # Parent anchor frame built in parent LOCAL coordinates, then rotated to world (SE(3) invariant)
    F_p_local = _orthonormal_frame_from_normal(np.asarray(parent_anchor_normal, dtype=np.float64))
    F_p_world = R_parent @ F_p_local

    # Child anchor frame in child local coordinates (column 2 is -n_child_local so normals oppose)
    F_c_local = _orthonormal_frame_from_normal(-np.asarray(child_anchor_normal, dtype=np.float64))

    # Normalize (cos_theta, sin_theta) to unit circle S^1
    norm_cs = math.hypot(float(cos_theta), float(sin_theta))
    c = float(cos_theta) / norm_cs if norm_cs > 1e-8 else 1.0
    s = float(sin_theta) / norm_cs if norm_cs > 1e-8 else 0.0
    R_spin = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # World rotation of child: maps child anchor frame onto spun parent anchor frame
    R_child = F_p_world @ R_spin @ F_c_local.T

    # Anchor contact coincidence + micro-displacement delta in parent anchor frame
    anchor_p_world = p_parent + R_parent @ np.asarray(parent_anchor_pos_mm, dtype=np.float64)
    delta_world = F_p_world @ np.asarray(delta_mm, dtype=np.float64)
    child_pos_mm = anchor_p_world + delta_world - R_child @ np.asarray(child_anchor_pos_mm, dtype=np.float64)

    child_quat_xyzw = rotmat_to_quat_np(R_child)
    approach_vec = (-F_p_world[:, 2]).astype(np.float32)
    return child_pos_mm.astype(np.float32), child_quat_xyzw, approach_vec


def world_pose_to_contact_manifold(
    parent_pos_mm: np.ndarray,
    parent_quat_xyzw: np.ndarray,
    parent_anchor_pos_mm: np.ndarray,
    parent_anchor_normal: np.ndarray,
    child_pos_mm: np.ndarray,
    child_quat_xyzw: np.ndarray,
    child_anchor_pos_mm: np.ndarray,
    child_anchor_normal: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytical inverse of `contact_manifold_to_world_pose`.

    Recovers `(cos_sin [2], delta_mm [3])` in the parent anchor's local frame `F_p_world`
    so Stage 1/2 contact-manifold supervision matches inference kinematics to `<1e-5 mm`.
    """
    R_parent = quat_to_rotmat_np(parent_quat_xyzw).astype(np.float64)
    p_parent = np.asarray(parent_pos_mm, dtype=np.float64)
    R_child = quat_to_rotmat_np(child_quat_xyzw).astype(np.float64)
    p_child = np.asarray(child_pos_mm, dtype=np.float64)

    F_p_local = _orthonormal_frame_from_normal(np.asarray(parent_anchor_normal, dtype=np.float64))
    F_p_world = R_parent @ F_p_local
    F_c_local = _orthonormal_frame_from_normal(-np.asarray(child_anchor_normal, dtype=np.float64))

    # Invert R_child = F_p_world @ R_spin @ F_c_local.T -> R_spin = F_p_world.T @ R_child @ F_c_local
    R_spin = F_p_world.T @ R_child @ F_c_local
    cos_raw = 0.5 * (R_spin[0, 0] + R_spin[1, 1])
    sin_raw = 0.5 * (R_spin[1, 0] - R_spin[0, 1])
    norm_cs = math.hypot(cos_raw, sin_raw)
    if norm_cs > 1e-8:
        cos_theta = cos_raw / norm_cs
        sin_theta = sin_raw / norm_cs
    else:
        cos_theta, sin_theta = 1.0, 0.0

    # Invert anchor coincidence + micro-displacement delta in F_p_world
    anchor_p_world = p_parent + R_parent @ np.asarray(parent_anchor_pos_mm, dtype=np.float64)
    anchor_c_world = p_child + R_child @ np.asarray(child_anchor_pos_mm, dtype=np.float64)
    delta_mm = F_p_world.T @ (anchor_c_world - anchor_p_world)

    return (
        np.array([cos_theta, sin_theta], dtype=np.float32),
        delta_mm.astype(np.float32),
    )
