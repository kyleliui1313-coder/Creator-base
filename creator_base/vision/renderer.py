"""Pure-NumPy + PIL vectorized Z-buffer multi-view renderer & camera geometry for Stage 2.

Zero OpenGL / Blender / pyrender dependencies: runs identically on headless Linux and Windows.

Coordinate & Camera Contract:
  - World frame: Creator 2 canonical right-handed Y-up mm (+X right, +Y up, +Z out).
  - Camera frame (OpenCV convention): +X right, +Y down, +Z forward along optical axis.
      p_cam = R_cam @ p_world + t_cam_mm
      x_px  = fx * (X_c / Z_c) + cx
      y_px  = fy * (Y_c / Z_c) + cy
  - Normalized NDC coordinates match `torch.nn.functional.grid_sample(..., align_corners=True)`:
      u = 2 * x_px / (W - 1) - 1  in [-1, 1]
      v = 2 * y_px / (H - 1) - 1  in [-1, 1]
  - Normalized 16D camera_params vector (all entries O(1) for stable neural conditioning):
      [R_cam.reshape(9), t_cam_mm / 500.0 (3), fx / W, fy / H, cx / W, cy / H (4)]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from creator_base.geometry.mesh_io import TriangleMesh

CAMERA_TRANS_SCALE_MM: float = 500.0
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Standard LDraw color code -> linear-friendly sRGB [0..255]
LDRAW_COLOR_RGB: dict[int, tuple[int, int, int]] = {
    0: (33, 35, 38),      # Black
    1: (0, 85, 191),      # Blue
    2: (35, 120, 65),     # Green
    3: (0, 143, 155),     # Dark Turquoise
    4: (201, 26, 9),      # Red
    5: (200, 112, 160),   # Dark Pink
    6: (88, 57, 39),      # Brown
    7: (155, 161, 157),   # Light Gray
    8: (109, 110, 92),    # Dark Gray
    9: (180, 210, 227),   # Light Blue
    10: (75, 159, 74),    # Bright Green
    14: (242, 205, 55),   # Yellow
    15: (244, 244, 244),  # White
    16: (160, 165, 169),  # Main Color fallback
    17: (194, 218, 184),  # Light Green
    19: (228, 205, 158),  # Tan
    22: (129, 0, 123),    # Purple
    24: (33, 35, 38),     # Edge fallback
    25: (254, 138, 24),   # Orange
    26: (146, 57, 120),   # Magenta
    27: (187, 233, 11),   # Lime
    28: (149, 138, 115),  # Dark Tan
    33: (64, 120, 210),   # Trans-Dark Blue
    34: (65, 175, 95),    # Trans-Green
    36: (215, 40, 40),    # Trans-Red
    38: (245, 140, 30),   # Trans-Neon Orange
    40: (95, 95, 95),     # Trans-Black
    41: (130, 195, 235),  # Trans-Medium Blue
    42: (190, 240, 60),   # Trans-Neon Green
    43: (165, 220, 245),  # Trans-Very Lt Blue
    46: (245, 225, 70),   # Trans-Yellow
    47: (220, 235, 245),  # Trans-Clear
    57: (245, 130, 30),   # Trans-Orange
    70: (88, 42, 18),     # Reddish Brown
    71: (160, 165, 169),  # Light Bluish Gray
    72: (108, 110, 104),  # Dark Bluish Gray
    85: (63, 54, 145),    # Dark Purple
    154: (114, 14, 15),   # Dark Red
    179: (180, 184, 188), # Flat Silver
    182: (240, 155, 45),  # Trans-Bright Orange
    191: (248, 187, 61),  # Bright Light Orange
    212: (134, 193, 231), # Bright Light Blue
    226: (255, 240, 120), # Bright Light Yellow
    256: (35, 38, 42),    # Rubber Black
    272: (13, 50, 91),    # Dark Blue
    288: (24, 70, 50),    # Dark Green
    297: (170, 127, 46),  # Pearl Gold
    308: (53, 33, 0),     # Dark Brown
    320: (114, 14, 15),   # Dark Red
    321: (7, 139, 201),   # Dark Azure
    322: (54, 174, 191),  # Medium Azure
    378: (160, 188, 172), # Sand Green
    379: (96, 116, 161),  # Sand Blue
    484: (169, 85, 0),    # Dark Orange
}

# Fallback semantic color role RGBs (0..7)
SEMANTIC_ROLE_RGB: dict[int, tuple[int, int, int]] = {
    0: (220, 72, 36),    # primary
    1: (240, 242, 245),  # secondary
    2: (36, 122, 214),   # racing_stripe / accent
    3: (64, 68, 74),     # carbon_structural
    4: (150, 210, 240),  # glass
    5: (245, 224, 96),   # headlight
    6: (215, 38, 42),    # taillight
    7: (158, 126, 92),   # interior
}


def ldraw_color_to_rgb(color_id: int | None, color_role: int = 0) -> tuple[int, int, int]:
    """Resolve an LDraw color code (or semantic role fallback) to an sRGB triple."""
    if color_id is not None and int(color_id) in LDRAW_COLOR_RGB:
        return LDRAW_COLOR_RGB[int(color_id)]
    if color_id is not None:
        from creator_base.train.omr_steps import ldraw_color_to_semantic_role

        role = ldraw_color_to_semantic_role(int(color_id))
        return SEMANTIC_ROLE_RGB.get(role, (170, 174, 180))
    return SEMANTIC_ROLE_RGB.get(int(color_role) % 8, (170, 174, 180))


@dataclass
class CameraView:
    """Pinhole camera parameters in OpenCV camera frame (+X right, +Y down, +Z forward)."""

    R_cam: np.ndarray     # [3, 3] float32 world -> camera rotation
    t_cam_mm: np.ndarray  # [3] float32 world -> camera translation in mm
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 640
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0

    def params_16d(self) -> np.ndarray:
        return encode_camera_params_16d(
            self.R_cam, self.t_cam_mm, self.fx, self.fy, self.cx, self.cy, self.width, self.height
        )


@dataclass
class DomainRandomizationConfig:
    """Lightweight RGB domain randomization for synthetic-to-real transfer."""

    enabled: bool = False
    bg_rgb_base: tuple[int, int, int] = (238, 240, 244)
    bg_jitter: int = 24
    light_azimuth_jitter_deg: float = 25.0
    brightness_jitter: float = 0.12
    contrast_jitter: float = 0.12
    color_tint_jitter: float = 0.06


@dataclass
class RenderResult:
    """Single-view software Z-buffer render output + exact occlusion part projections."""

    rgb: np.ndarray           # [H, W, 3] uint8
    depth_mm: np.ndarray      # [H, W] float32 (+inf for background)
    part_id_buf: np.ndarray   # [H, W] int32 (-1 for background, 0..N-1 for parts)
    camera_params: np.ndarray # [16] float32 normalized camera descriptor
    part_uv: np.ndarray       # [N, 2] float32 NDC [-1, 1] per-part 3D center projection
    part_vis: np.ndarray      # [N] float32 binary visibility (occlusion-tested via part_id_buf)
    part_visible_px: np.ndarray  # [N] int32 exact visible pixel count per part


def encode_camera_params_16d(
    R_cam: np.ndarray,
    t_cam_mm: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int = 640,
    height: int = 640,
) -> np.ndarray:
    """Encode camera extrinsics & normalized intrinsics into an O(1)-scaled 16D vector."""
    R = np.asarray(R_cam, dtype=np.float32).reshape(9)
    t = np.asarray(t_cam_mm, dtype=np.float32).reshape(3) / float(CAMERA_TRANS_SCALE_MM)
    intr = np.array(
        [
            float(fx) / max(float(width), 1.0),
            float(fy) / max(float(height), 1.0),
            float(cx) / max(float(width), 1.0),
            float(cy) / max(float(height), 1.0),
        ],
        dtype=np.float32,
    )
    return np.concatenate([R, t, intr], axis=0).astype(np.float32)


def decode_camera_params_16d(
    params: np.ndarray,
    width: int = 640,
    height: int = 640,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Decode a normalized 16D camera descriptor back to (R_cam, t_cam_mm, fx, fy, cx, cy)."""
    p = np.asarray(params, dtype=np.float32).reshape(16)
    R_cam = p[:9].reshape(3, 3)
    t_cam_mm = p[9:12] * float(CAMERA_TRANS_SCALE_MM)
    fx = float(p[12]) * float(width)
    fy = float(p[13]) * float(height)
    cx = float(p[14]) * float(width)
    cy = float(p[15]) * float(height)
    return R_cam, t_cam_mm, fx, fy, cx, cy


def project_points_to_ndc_torch(
    points_mm: torch.Tensor,
    camera_params: torch.Tensor,
    image_size: int = 640,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch 3D->2D pinhole projection matching `decode_camera_params_16d`.

    Args:
        points_mm:     [B, L, 3] world coordinates in mm
        camera_params: [B, 16] or [B, V, 16] normalized 16D camera descriptors
        image_size:    square render resolution (default 640)

    Returns:
        uv:       [B, V, L, 2] NDC coordinates in [-1, 1] matching `grid_sample(align_corners=True)`
        in_view:  [B, V, L] bool mask (True iff non-wild camera, Z_c > 1mm, and inside frame)
        depth_mm: [B, V, L] camera-space Z depth in mm (clamped >= 1e-3 for safe division)
    """
    cam = camera_params.float()
    if cam.ndim == 2:
        cam = cam.unsqueeze(1)  # [B, 1, 16]
    pts = points_mm.float()  # [B, L, 3]
    B, V, _ = cam.shape
    L = pts.shape[1]

    is_known_cam = cam.abs().sum(dim=-1, keepdim=True) > 1e-6  # [B, V, 1]
    R_cam = cam[..., :9].view(B, V, 3, 3)                      # [B, V, 3, 3]
    t_cam = cam[..., 9:12] * float(CAMERA_TRANS_SCALE_MM)      # [B, V, 3]
    fx_n = cam[..., 12:13]                                     # fx / W, [B, V, 1]
    fy_n = cam[..., 13:14]                                     # fy / H, [B, V, 1]
    cx_n = cam[..., 14:15]                                     # cx / W, [B, V, 1]
    cy_n = cam[..., 15:16]                                     # cy / H, [B, V, 1]

    # p_cam = R_cam @ p_world + t_cam -> [B, V, L, 3]
    p_cam = torch.einsum("bvij,blj->bvli", R_cam, pts) + t_cam.unsqueeze(2)
    z_raw = p_cam[..., 2]                                      # [B, V, L]
    z_safe = z_raw.clamp_min(1e-3)

    # Exact pixel-center NDC: u = 2 * ((fx_n * (X/Z) + cx_n) * W / (W - 1)) - 1
    scale_ndc = 2.0 * float(image_size) / max(float(image_size - 1), 1.0)
    u_raw = (fx_n * (p_cam[..., 0] / z_safe) + cx_n) * scale_ndc - 1.0
    v_raw = (fy_n * (p_cam[..., 1] / z_safe) + cy_n) * scale_ndc - 1.0

    in_view = (
        is_known_cam
        & (z_raw > 1.0)
        & (u_raw.abs() <= 1.05)
        & (v_raw.abs() <= 1.05)
    )
    uv = torch.stack([u_raw.clamp(-1.0, 1.0), v_raw.clamp(-1.0, 1.0)], dim=-1)
    return uv, in_view, z_safe


def compute_plucker_rays_torch(
    camera_params: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Compute per-patch 6D world-space Plücker ray coordinates `(d_w, o_w x d_w)`.

    Matches `decode_camera_params_16d` and `transform_camera_params_se3` exactly:
      - OpenCV camera ray at patch center `(u_n, v_n) = ((c + 0.5) / grid_w, (r + 0.5) / grid_h)`:
          d_c = normalize([(u_n - cx_n) / fx_n, (v_n - cy_n) / fy_n, 1.0])
      - World direction and O(1)-scaled camera origin (`o_w / 500 mm`):
          d_w = normalize(R_cam^T @ d_c),   o_w = -R_cam^T @ (t_cam_mm / 500.0)
      - Plücker 6D vector `[d_w (3), o_w x d_w (3)]`, identically zero on wild/all-zero cameras.
      - Executes strictly in FP32 with bounded unit fallbacks for wild cameras so FP16/BF16
        autocast can never overflow `rx^2 + ry^2` or produce `inf * 0 = NaN`.
      - Pure tensor arithmetic (explicit cross product, no dynamic control flow) for ONNX opset 17.

    Args:
        camera_params: `[B, 16]` or `[B, V, 16]` normalized 16D camera descriptors.
        grid_h:        vertical patch grid resolution (e.g., 10 for V=1 or 5 for V=4).
        grid_w:        horizontal patch grid resolution (e.g., 10 for V=1 or 5 for V=4).

    Returns:
        plucker: `[B, V, grid_h * grid_w, 6]` float32 world-space Plücker ray tensor.
    """
    dev_type = camera_params.device.type if camera_params.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        cam = camera_params.float()
        if cam.ndim == 2:
            cam = cam.unsqueeze(1)  # [B, 1, 16]
        B, V, _ = cam.shape
        device = cam.device

        is_known_bool = cam.abs().sum(dim=-1, keepdim=True) > 1e-6  # [B, V, 1]
        is_known = is_known_bool.to(dtype=torch.float32)

        # Substitute safe identity rotation & unit focal length on wild (all-zero) cameras so
        # intermediate rays stay O(1) and never divide by tiny values or overflow under AMP.
        eye3 = torch.eye(3, device=device, dtype=torch.float32).view(1, 1, 3, 3)
        R_raw = cam[..., :9].reshape(B, V, 3, 3)
        R_cam = torch.where(is_known_bool.unsqueeze(-1), R_raw, eye3)
        t_n = torch.where(is_known_bool, cam[..., 9:12], torch.zeros_like(cam[..., 9:12]))
        ones1 = torch.ones_like(cam[..., 12:13])
        zeros1 = torch.zeros_like(cam[..., 12:13])
        fx_n = torch.where(is_known_bool, cam[..., 12:13].clamp_min(1e-2), ones1)
        fy_n = torch.where(is_known_bool, cam[..., 13:14].clamp_min(1e-2), ones1)
        cx_n = torch.where(is_known_bool, cam[..., 14:15], zeros1)
        cy_n = torch.where(is_known_bool, cam[..., 15:16], zeros1)

        ys = (torch.arange(int(grid_h), device=device, dtype=torch.float32) + 0.5) / float(grid_h)
        xs = (torch.arange(int(grid_w), device=device, dtype=torch.float32) + 0.5) / float(grid_w)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        u_n = gx.reshape(1, 1, -1)  # [1, 1, N]
        v_n = gy.reshape(1, 1, -1)  # [1, 1, N]

        rx = (u_n - cx_n) / fx_n    # [B, V, N]
        ry = (v_n - cy_n) / fy_n    # [B, V, N]
        rz = torch.ones_like(rx)
        d_c = torch.stack([rx, ry, rz], dim=-1)  # [B, V, N, 3]
        d_c = d_c * torch.rsqrt((d_c * d_c).sum(dim=-1, keepdim=True).clamp_min(1e-12))

        # Row-vector multiplication: v @ R_cam == R_cam^T @ v
        d_w = torch.matmul(d_c, R_cam)  # [B, V, N, 3]
        d_w = d_w * torch.rsqrt((d_w * d_w).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        o_w = -torch.matmul(t_n.unsqueeze(-2), R_cam)  # [B, V, 1, 3]

        ox, oy, oz = o_w[..., 0], o_w[..., 1], o_w[..., 2]
        dx, dy, dz = d_w[..., 0], d_w[..., 1], d_w[..., 2]
        m_w = torch.stack(
            [oy * dz - oz * dy, oz * dx - ox * dz, ox * dy - oy * dx],
            dim=-1,
        )  # [B, V, N, 3]

        plucker = torch.cat([d_w, m_w], dim=-1)  # [B, V, N, 6]
        return plucker * is_known.unsqueeze(-1)



def camera_from_params_16d(
    params: np.ndarray,
    width: int = 640,
    height: int = 640,
) -> CameraView:
    """Reconstruct a `CameraView` directly from a normalized 16D camera descriptor."""
    R_cam, t_cam_mm, fx, fy, cx, cy = decode_camera_params_16d(params, width=width, height=height)
    return CameraView(
        R_cam=R_cam,
        t_cam_mm=t_cam_mm,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=int(width),
        height=int(height),
    )


def transform_camera_params_se3(
    params_16d: np.ndarray,
    R_world: np.ndarray,
    t_world_mm: np.ndarray,
) -> np.ndarray:
    """Update normalized 16D camera params under a global SE(3) world transform p' = R_w p + t_w.

    Guarantees exact camera-space invariance:
        R_cam' @ (R_w @ p + t_w) + t_cam' == R_cam @ p + t_cam
    Supports `[16]` or `[V, 16]` inputs.
    """
    arr = np.asarray(params_16d, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    Rw = np.asarray(R_world, dtype=np.float32).reshape(3, 3)
    tw = np.asarray(t_world_mm, dtype=np.float32).reshape(3)
    Rw_T = Rw.T

    out = arr.copy()
    for v in range(arr.shape[0]):
        R_c = arr[v, :9].reshape(3, 3)
        t_c = arr[v, 9:12] * float(CAMERA_TRANS_SCALE_MM)
        R_new = R_c @ Rw_T
        t_new = t_c - R_new @ tw
        out[v, :9] = R_new.reshape(9)
        out[v, 9:12] = t_new / float(CAMERA_TRANS_SCALE_MM)
    return out[0] if single else out


def make_lookat_camera(
    eye_mm: np.ndarray,
    target_mm: np.ndarray,
    *,
    fov_deg: float = 40.0,
    width: int = 640,
    height: int = 640,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
) -> CameraView:
    """Construct a right-handed OpenCV pinhole camera looking from `eye_mm` to `target_mm`."""
    eye = np.asarray(eye_mm, dtype=np.float64)
    tgt = np.asarray(target_mm, dtype=np.float64)
    fwd = tgt - eye
    dist = float(np.linalg.norm(fwd))
    if dist < 1e-6:
        fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        fwd = fwd / dist

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(fwd, world_up))) > 0.995:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    right = np.cross(fwd, world_up)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    # In OpenCV camera frame, +Y points DOWN in the image: down = fwd x right -> det([right; down; fwd]) = +1
    down = np.cross(fwd, right)
    down = down / max(float(np.linalg.norm(down)), 1e-12)

    R_cam = np.stack([right, down, fwd], axis=0).astype(np.float32)  # [3, 3]
    t_cam = (-R_cam.astype(np.float64) @ eye).astype(np.float32)

    fov_rad = np.deg2rad(float(fov_deg))
    f = 0.5 * float(min(width, height)) / float(np.tan(0.5 * fov_rad))
    cx = 0.5 * float(width - 1)
    cy = 0.5 * float(height - 1)
    return CameraView(
        R_cam=R_cam,
        t_cam_mm=t_cam,
        fx=f,
        fy=f,
        cx=cx,
        cy=cy,
        width=int(width),
        height=int(height),
        azimuth_deg=float(azimuth_deg),
        elevation_deg=float(elevation_deg),
    )


def build_canonical_cameras(
    bbox_min_mm: np.ndarray,
    bbox_max_mm: np.ndarray,
    *,
    num_views: int = 4,
    width: int = 640,
    height: int = 640,
    fov_deg: float = 40.0,
    margin: float = 1.28,
    azimuth_jitter_deg: float = 0.0,
    elevation_jitter_deg: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[CameraView]:
    """Build canonical multi-view cameras framing the entire assembly bounding sphere cleanly.

    Default `num_views=4` uses the 4 isometric 3/4 views (45, 135, 225, 315 deg @ 25 deg elev).
    `num_views=6` appends front (0 deg) and right-side (90 deg) lower-elevation views (12 deg).
    """
    lo = np.asarray(bbox_min_mm, dtype=np.float64)
    hi = np.asarray(bbox_max_mm, dtype=np.float64)
    center = 0.5 * (lo + hi)
    radius = max(0.5 * float(np.linalg.norm(hi - lo)), 12.0)

    half_fov = np.deg2rad(0.5 * float(fov_deg))
    dist = float(margin) * radius / max(float(np.sin(half_fov)), 0.15)

    if num_views == 1:
        specs = [(45.0, 25.0)]
    elif num_views == 4:
        specs = [(45.0, 25.0), (135.0, 25.0), (225.0, 25.0), (315.0, 25.0)]
    elif num_views == 6:
        specs = [
            (45.0, 25.0),
            (135.0, 25.0),
            (225.0, 25.0),
            (315.0, 25.0),
            (0.0, 12.0),
            (90.0, 12.0),
        ]
    else:
        specs = [(float(i) * (360.0 / float(num_views)) + 45.0, 25.0) for i in range(num_views)]

    views: list[CameraView] = []
    for az, el in specs:
        az_use = az
        el_use = el
        if rng is not None:
            if azimuth_jitter_deg > 0.0:
                az_use += float(rng.uniform(-azimuth_jitter_deg, azimuth_jitter_deg))
            if elevation_jitter_deg > 0.0:
                el_use = float(np.clip(el_use + rng.uniform(-elevation_jitter_deg, elevation_jitter_deg), 5.0, 65.0))
        az_r = np.deg2rad(az_use)
        el_r = np.deg2rad(el_use)
        offset = np.array(
            [
                dist * np.cos(el_r) * np.sin(az_r),
                dist * np.sin(el_r),
                dist * np.cos(el_r) * np.cos(az_r),
            ],
            dtype=np.float64,
        )
        views.append(
            make_lookat_camera(
                eye_mm=center + offset,
                target_mm=center,
                fov_deg=fov_deg,
                width=width,
                height=height,
                azimuth_deg=az_use,
                elevation_deg=el_use,
            )
        )
    return views


def project_points_ndc(
    points_world_mm: np.ndarray,
    camera: CameraView,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world 3D points `[N, 3]` into NDC `uv [N, 2]`, depth `z_cam [N]`, and `in_bounds [N]`."""
    pts = np.asarray(points_world_mm, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=bool),
        )
    p_cam = pts @ camera.R_cam.astype(np.float64).T + camera.t_cam_mm.astype(np.float64)[None, :]
    z = p_cam[:, 2]
    safe_z = np.where(z > 1e-3, z, 1e-3)
    x_px = camera.fx * (p_cam[:, 0] / safe_z) + camera.cx
    y_px = camera.fy * (p_cam[:, 1] / safe_z) + camera.cy
    u = 2.0 * x_px / max(float(camera.width - 1), 1.0) - 1.0
    v = 2.0 * y_px / max(float(camera.height - 1), 1.0) - 1.0
    in_bounds = (z > 1e-3) & (np.abs(u) <= 1.0) & (np.abs(v) <= 1.0)
    uv = np.stack([np.clip(u, -1.0, 1.0), np.clip(v, -1.0, 1.0)], axis=-1).astype(np.float32)
    return uv, z.astype(np.float32), in_bounds


def _rasterize_chunk_zbuffer(
    x0: np.ndarray,
    y0: np.ndarray,
    z0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    z1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    z2: np.ndarray,
    tri_indices: np.ndarray,
    z_buf: np.ndarray,
    tri_buf: np.ndarray,
    W: int,
    H: int,
    chunk_px: int = 400_000,
) -> None:
    """Vectorized chunked barycentric Z-buffer rasterization into `z_buf` & `tri_buf`."""
    n = len(tri_indices)
    if n == 0:
        return

    xmin = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32), 0, W - 1)
    xmax = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32), 0, W - 1)
    ymin = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32), 0, H - 1)
    ymax = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32), 0, H - 1)

    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    area_px = (bw * bh).astype(np.int64)
    valid = (bw > 0) & (bh > 0)
    if not np.any(valid):
        return

    # Fast splat path for sub-pixel / tiny triangles (<= 4 bbox pixels, e.g., small LEGO studs)
    tiny = valid & (area_px <= 4)
    if np.any(tiny):
        cx_t = np.clip(np.round((x0[tiny] + x1[tiny] + x2[tiny]) / 3.0).astype(np.int32), 0, W - 1)
        cy_t = np.clip(np.round((y0[tiny] + y1[tiny] + y2[tiny]) / 3.0).astype(np.int32), 0, H - 1)
        cz_t = ((z0[tiny] + z1[tiny] + z2[tiny]) / 3.0).astype(np.float32)
        tidx_t = tri_indices[tiny]
        # Sort back-to-front so closer triangles overwrite farther ones deterministically
        order = np.argsort(-cz_t)
        cx_t, cy_t, cz_t, tidx_t = cx_t[order], cy_t[order], cz_t[order], tidx_t[order]
        flat = cy_t * W + cx_t
        z_flat = z_buf.ravel()
        t_flat = tri_buf.ravel()
        closer = cz_t < z_flat[flat]
        if np.any(closer):
            # Apply back-to-front overwrite on strictly closer tiny triangles
            # (sorting back-to-front ensures last write at duplicate pixel is the nearest!)
            z_flat[flat[closer]] = cz_t[closer]
            t_flat[flat[closer]] = tidx_t[closer]

    big = valid & (~tiny)
    if np.any(big):
        # Pre-compute 2D signed triangle areas once per triangle so edge-on / zero-area
        # triangles are culled BEFORE expanding bounding-box pixels.
        denom_all = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        big = big & (np.abs(denom_all) > 1e-6)
    else:
        denom_all = None
    big_ids = np.flatnonzero(big)
    if len(big_ids) == 0:
        return

    # Sort remaining triangles back-to-front by centroid depth so colliding writes inside a chunk
    # always resolve to the closest triangle without needing atomic CAS.
    z_mid = (z0[big_ids] + z1[big_ids] + z2[big_ids]) / 3.0
    big_ids = big_ids[np.argsort(-z_mid)]

    z_flat = z_buf.ravel()
    t_flat = tri_buf.ravel()

    cum_px = np.cumsum(area_px[big_ids])
    start = 0
    total_big = len(big_ids)
    while start < total_big:
        base_px = int(cum_px[start - 1]) if start > 0 else 0
        end = int(np.searchsorted(cum_px, base_px + chunk_px, side="right"))
        if end <= start:
            end = start + 1
        sel = big_ids[start:end]
        start = end

        c_xmin = xmin[sel]
        c_ymin = ymin[sel]
        c_bw = bw[sel]
        c_area = area_px[sel]
        total_p = int(c_area.sum())
        if total_p <= 0:
            continue

        # Pre-compute per-triangle inverse area and barycentric linear edge slopes once per triangle
        # instead of repeating division & edge deltas across every bounding-box pixel.
        ax_t = x0[sel]
        ay_t = y0[sel]
        bx_t = x1[sel]
        by_t = y1[sel]
        cx_t = x2[sel]
        cy_t = y2[sel]
        inv_d_t = (1.0 / denom_all[sel]).astype(np.float32)  # type: ignore[index]
        a0_t = (by_t - cy_t) * inv_d_t
        b0_t = (cx_t - bx_t) * inv_d_t
        a1_t = (cy_t - ay_t) * inv_d_t
        b1_t = (ax_t - cx_t) * inv_d_t

        rep_tri = np.repeat(np.arange(len(sel), dtype=np.int32), c_area)
        offsets = np.arange(total_p, dtype=np.int64) - np.repeat(
            np.cumsum(c_area) - c_area, c_area
        )
        local_x = (offsets % c_bw[rep_tri]).astype(np.int32)
        local_y = (offsets // c_bw[rep_tri]).astype(np.int32)
        px = c_xmin[rep_tri] + local_x
        py = c_ymin[rep_tri] + local_y

        dx = (px.astype(np.float32) + 0.5) - cx_t[rep_tri]
        dy = (py.astype(np.float32) + 0.5) - cy_t[rep_tri]

        w0 = a0_t[rep_tri] * dx + b0_t[rep_tri] * dy
        w1 = a1_t[rep_tri] * dx + b1_t[rep_tri] * dy
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        px = px[inside]
        py = py[inside]
        w0, w1, w2 = w0[inside], w1[inside], w2[inside]
        sel_idx = sel[rep_tri[inside]]

        # Perspective-correct-like linear z interpolation (accurate under narrow 40-deg FOV)
        z_val = (w0 * z0[sel_idx] + w1 * z1[sel_idx] + w2 * z2[sel_idx]).astype(np.float32)
        flat = py * W + px

        # Strictly resolve depth: sort chunk hits back-to-front by exact pixel z_val so even
        # overlapping triangles within the same chunk always leave the nearest pixel on top.
        closer = z_val < z_flat[flat]
        if not np.any(closer):
            continue
        flat_c = flat[closer]
        z_c = z_val[closer]
        tri_c = tri_indices[sel_idx[closer]]

        if len(flat_c) > 1:
            ord_z = np.argsort(-z_c)
            z_flat[flat_c[ord_z]] = z_c[ord_z]
            t_flat[flat_c[ord_z]] = tri_c[ord_z]
        else:
            z_flat[flat_c] = z_c
            t_flat[flat_c] = tri_c


@dataclass
class PackedSceneGeometry:
    """Pre-concatenated scene geometry reused across multi-view renders without copying."""

    vertices: np.ndarray      # [V, 3] float32 unique vertices across all parts
    faces: np.ndarray         # [F, 3] int32 shifted vertex indices
    tri_part_id: np.ndarray   # [F] int32 owning part index per triangle
    tri_base_rgb: np.ndarray  # [F, 3] float32 per-triangle base RGB [0..255]
    num_parts: int


def pack_scene_geometry(
    part_meshes_world: Sequence[TriangleMesh],
    part_colors_rgb: Sequence[tuple[int, int, int]],
) -> PackedSceneGeometry:
    """Concatenate per-part meshes once into a flat vertex/face representation for fast rendering."""
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_pid: list[np.ndarray] = []
    all_col: list[np.ndarray] = []
    v_offset = 0
    for p_idx, mesh in enumerate(part_meshes_world):
        if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
            continue
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        all_verts.append(verts)
        all_faces.append(faces + v_offset)
        v_offset += int(verts.shape[0])
        n_f = int(faces.shape[0])
        all_pid.append(np.full(n_f, p_idx, dtype=np.int32))
        rgb_f = np.asarray(part_colors_rgb[p_idx], dtype=np.float32)
        all_col.append(np.broadcast_to(rgb_f, (n_f, 3)).copy())

    if not all_faces:
        return PackedSceneGeometry(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            tri_part_id=np.zeros((0,), dtype=np.int32),
            tri_base_rgb=np.zeros((0, 3), dtype=np.float32),
            num_parts=len(part_meshes_world),
        )
    return PackedSceneGeometry(
        vertices=np.concatenate(all_verts, axis=0),
        faces=np.concatenate(all_faces, axis=0),
        tri_part_id=np.concatenate(all_pid, axis=0),
        tri_base_rgb=np.concatenate(all_col, axis=0),
        num_parts=len(part_meshes_world),
    )


def rasterize_assembly_view(
    part_meshes_world: Sequence[TriangleMesh],
    part_colors_rgb: Sequence[tuple[int, int, int]],
    part_centers_world_mm: np.ndarray,
    camera: CameraView,
    *,
    min_visible_px: int = 12,
    seam_darken: float = 0.62,
    domain_rand: DomainRandomizationConfig | None = None,
    rng: np.random.Generator | None = None,
    packed_scene: PackedSceneGeometry | None = None,
) -> RenderResult:
    """Render an assembled 3D scene from `camera` with pure NumPy Z-buffer + brick seam outlines.

    Returns crisp RGB `[H, W, 3]`, depth `[H, W]`, exact per-pixel `part_id_buf`, normalized
    16D `camera_params`, and occlusion-verified `(part_uv, part_vis, part_visible_px)`.
    """
    W, H = int(camera.width), int(camera.height)
    packed = packed_scene if packed_scene is not None else pack_scene_geometry(part_meshes_world, part_colors_rgb)
    n_parts = packed.num_parts
    dr = domain_rand or DomainRandomizationConfig(enabled=False)

    bg = np.array(dr.bg_rgb_base, dtype=np.float32)
    if dr.enabled and rng is not None and dr.bg_jitter > 0:
        bg = np.clip(bg + rng.integers(-dr.bg_jitter, dr.bg_jitter + 1, size=3), 15, 250).astype(np.float32)

    z_buf = np.full((H, W), np.inf, dtype=np.float32)
    tri_buf = np.full((H, W), -1, dtype=np.int32)

    if len(packed.faces) > 0:
        faces = packed.faces
        tri_part_id = packed.tri_part_id
        tri_base_rgb = packed.tri_base_rgb

        R = camera.R_cam.astype(np.float32)
        t = camera.t_cam_mm.astype(np.float32)
        # Transform & project each unique vertex ONCE instead of 3x per triangle face.
        verts_cam = packed.vertices @ R.T + t[None, :]
        vz = verts_cam[:, 2]
        v_front = vz > 1.0

        f0 = faces[:, 0]
        f1 = faces[:, 1]
        f2 = faces[:, 2]
        front = v_front[f0] & v_front[f1] & v_front[f2]

        if np.any(front):
            inv_z = np.where(v_front, 1.0 / np.where(v_front, vz, 1.0), 0.0)
            vx_px = (camera.fx * (verts_cam[:, 0] * inv_z) + camera.cx).astype(np.float32)
            vy_px = (camera.fy * (verts_cam[:, 1] * inv_z) + camera.cy).astype(np.float32)

            f_idx = np.flatnonzero(front).astype(np.int32)
            i0 = f0[f_idx]
            i1 = f1[f_idx]
            i2 = f2[f_idx]
            x0, y0, z0 = vx_px[i0], vy_px[i0], vz[i0]
            x1, y1, z1 = vx_px[i1], vy_px[i1], vz[i1]
            x2, y2, z2 = vx_px[i2], vy_px[i2], vz[i2]

            # Screen frustum cull
            on_screen = (
                (np.maximum(np.maximum(x0, x1), x2) >= 0.0)
                & (np.minimum(np.minimum(x0, x1), x2) < float(W))
                & (np.maximum(np.maximum(y0, y1), y2) >= 0.0)
                & (np.minimum(np.minimum(y0, y1), y2) < float(H))
            )
            if np.any(on_screen):
                f_vis = f_idx[on_screen]
                _rasterize_chunk_zbuffer(
                    x0[on_screen],
                    y0[on_screen],
                    z0[on_screen],
                    x1[on_screen],
                    y1[on_screen],
                    z1[on_screen],
                    x2[on_screen],
                    y2[on_screen],
                    z2[on_screen],
                    f_vis,
                    z_buf,
                    tri_buf,
                    W,
                    H,
                )

        # Compute 3-point + hemisphere double-sided plastic shading ONLY for Z-buffer-visible
        # triangles (typically 1%-5% of total scene faces; mathematically bit-identical output).
        light_dir = np.array([0.42, -0.75, -0.51], dtype=np.float32)  # camera-space top-right key light
        if dr.enabled and rng is not None and dr.light_azimuth_jitter_deg > 0.0:
            ang = np.deg2rad(float(rng.uniform(-dr.light_azimuth_jitter_deg, dr.light_azimuth_jitter_deg)))
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            rot_l = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
            light_dir = rot_l @ light_dir
        light_dir = light_dir / max(float(np.linalg.norm(light_dir)), 1e-6)
        fill_dir = np.array([-0.60, -0.35, -0.72], dtype=np.float32)
        fill_dir = fill_dir / max(float(np.linalg.norm(fill_dir)), 1e-6)

        rgb_f = np.broadcast_to(bg, (H, W, 3)).copy()
        part_id_buf = np.full((H, W), -1, dtype=np.int32)
        hit = tri_buf >= 0
        if np.any(hit):
            hit_t = tri_buf[hit]
            vis_tris, inv_vis = np.unique(hit_t, return_inverse=True)
            vc0 = verts_cam[f0[vis_tris]]
            vc1 = verts_cam[f1[vis_tris]]
            vc2 = verts_cam[f2[vis_tris]]

            e1 = vc1 - vc0
            e2 = vc2 - vc0
            fn = np.cross(e1, e2)
            fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = fn / np.where(fn_norm > 1e-8, fn_norm, 1.0)
            # Double-sided diffuse + subtle specular sheen (non-watertight LDraw shells have mixed winding)
            ndotl = np.abs(fn @ light_dir)
            ndotf = np.abs(fn @ fill_dir)
            # Hemisphere sky/ground tint based on camera-up (-Y_cam)
            hemi = 0.5 * (1.0 - fn[:, 1])
            intensity = 0.28 + 0.14 * hemi + 0.56 * ndotl + 0.16 * ndotf
            # Subtle specular highlight along half-vector toward camera (-Z_cam)
            view_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            half_vec = light_dir + view_dir
            half_vec = half_vec / max(float(np.linalg.norm(half_vec)), 1e-6)
            spec = np.power(np.abs(fn @ half_vec), 24.0) * 28.0
            vis_shaded_rgb = np.clip(
                tri_base_rgb[vis_tris] * intensity[:, None] + spec[:, None], 0.0, 255.0
            )

            rgb_f[hit] = vis_shaded_rgb[inv_vis]
            part_id_buf[hit] = tri_part_id[hit_t]

            # Crisp LEGO brick seam outlines & silhouette edge darkening (~3 ms)
            if seam_darken < 1.0:
                seam = np.zeros((H, W), dtype=bool)
                seam[:, :-1] |= (part_id_buf[:, :-1] != part_id_buf[:, 1:]) & (
                    (part_id_buf[:, :-1] >= 0) | (part_id_buf[:, 1:] >= 0)
                )
                seam[:-1, :] |= (part_id_buf[:-1, :] != part_id_buf[1:, :]) & (
                    (part_id_buf[:-1, :] >= 0) | (part_id_buf[1:, :] >= 0)
                )
                rgb_f[seam & hit] *= float(seam_darken)
    else:
        rgb_f = np.broadcast_to(bg, (H, W, 3)).copy()
        part_id_buf = np.full((H, W), -1, dtype=np.int32)

    # Optional mild photometric domain randomization (training only)
    if dr.enabled and rng is not None:
        if dr.brightness_jitter > 0.0:
            rgb_f *= float(1.0 + rng.uniform(-dr.brightness_jitter, dr.brightness_jitter))
        if dr.contrast_jitter > 0.0:
            c_fac = float(1.0 + rng.uniform(-dr.contrast_jitter, dr.contrast_jitter))
            mean_v = float(rgb_f.mean())
            rgb_f = (rgb_f - mean_v) * c_fac + mean_v
        if dr.color_tint_jitter > 0.0:
            tint = 1.0 + rng.uniform(-dr.color_tint_jitter, dr.color_tint_jitter, size=(1, 1, 3))
            rgb_f *= tint.astype(np.float32)

    rgb_u8 = np.clip(np.round(rgb_f), 0, 255).astype(np.uint8)

    # Exact occlusion-aware 2D-3D projection ground truth for all N parts
    part_uv, part_z, in_bounds = project_points_ndc(part_centers_world_mm, camera)
    vis_px = np.zeros(n_parts, dtype=np.int32)
    fg_ids = part_id_buf[part_id_buf >= 0]
    if fg_ids.size > 0:
        counts = np.bincount(fg_ids, minlength=n_parts)
        vis_px = counts[:n_parts].astype(np.int32)
    part_vis = ((vis_px >= int(min_visible_px)) & in_bounds & (part_z > 1e-3)).astype(np.float32)

    return RenderResult(
        rgb=rgb_u8,
        depth_mm=z_buf,
        part_id_buf=part_id_buf,
        camera_params=camera.params_16d(),
        part_uv=part_uv,
        part_vis=part_vis,
        part_visible_px=vis_px,
    )


def render_assembly_multiview(
    part_meshes_world: Sequence[TriangleMesh],
    part_colors_rgb: Sequence[tuple[int, int, int]],
    part_centers_world_mm: np.ndarray,
    *,
    num_views: int = 4,
    width: int = 640,
    height: int = 640,
    fov_deg: float = 40.0,
    margin: float = 1.28,
    min_visible_px: int = 12,
    domain_rand: DomainRandomizationConfig | None = None,
    azimuth_jitter_deg: float = 0.0,
    elevation_jitter_deg: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[RenderResult]:
    """Render `num_views` canonical views of an assembled 3D model."""
    packed = pack_scene_geometry(part_meshes_world, part_colors_rgb)
    if len(packed.vertices) > 0:
        lo = packed.vertices.min(axis=0)
        hi = packed.vertices.max(axis=0)
    else:
        lo = np.array([-20.0, 0.0, -20.0], dtype=np.float32)
        hi = np.array([20.0, 40.0, 20.0], dtype=np.float32)

    cameras = build_canonical_cameras(
        lo,
        hi,
        num_views=num_views,
        width=width,
        height=height,
        fov_deg=fov_deg,
        margin=margin,
        azimuth_jitter_deg=azimuth_jitter_deg,
        elevation_jitter_deg=elevation_jitter_deg,
        rng=rng,
    )
    return [
        rasterize_assembly_view(
            part_meshes_world,
            part_colors_rgb,
            part_centers_world_mm,
            cam,
            min_visible_px=min_visible_px,
            domain_rand=domain_rand,
            rng=rng,
            packed_scene=packed,
        )
        for cam in cameras
    ]


def save_rgb_jpeg(rgb_u8: np.ndarray, path: str | Path, quality: int = 95) -> None:
    """Save a `[H, W, 3] uint8` RGB array as a crisp JPEG (or PNG if `.png` suffix)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.asarray(rgb_u8, dtype=np.uint8), mode="RGB")
    if p.suffix.lower() == ".png":
        img.save(p, format="PNG")
    else:
        img.save(p, format="JPEG", quality=int(quality), subsampling=0)


def normalize_rgb_tensor(rgb_float01: torch.Tensor) -> torch.Tensor:
    """Apply standard ImageNet RGB normalization to `[..., 3, H, W]` float01 or uint8 tensor."""
    if rgb_float01.dtype == torch.uint8:
        rgb_float01 = rgb_float01.to(dtype=torch.float32) * (1.0 / 255.0)
    mean = rgb_float01.new_tensor(IMAGENET_MEAN).view(*([1] * (rgb_float01.ndim - 3)), 3, 1, 1)
    std = rgb_float01.new_tensor(IMAGENET_STD).view(*([1] * (rgb_float01.ndim - 3)), 3, 1, 1)
    return (rgb_float01 - mean) / std


def prepare_images_tensor(
    images: torch.Tensor | None,
    device: torch.device | str,
) -> torch.Tensor | None:
    """Move an image tensor to `device`, applying GPU-side ImageNet normalization if `uint8`."""
    if images is None:
        return None
    out = images.to(device, non_blocking=True)
    if out.dtype == torch.uint8:
        out = normalize_rgb_tensor(out)
    return out


def augment_images_gpu(
    images: torch.Tensor | None,
    *,
    brightness: float = 0.20,
    contrast: float = 0.20,
    color_jitter: float = 0.10,
    erasing_prob: float = 0.50,
    erasing_scale: tuple[float, float] = (0.02, 0.15),
    erasing_ratio: tuple[float, float] = (0.3, 3.3),
    max_erasing_patches: int = 2,
) -> torch.Tensor | None:
    """Geometry-preserving GPU-side photometric jitter + Random Erasing on ImageNet-normalized tensors.

    Strictly preserves 2D pixel coordinates so `camera_params` and `target_proj_uv` stay exact,
    while breaking per-set JPEG lighting/texture fingerprinting during Stage 2A training.
    Accepts `[B, 3, H, W]` or `[B, V, 3, H, W]` float tensors on CPU or CUDA.
    """
    if images is None:
        return None
    orig_dtype = images.dtype
    orig_shape = images.shape
    if images.ndim < 4 or images.shape[-3] != 3:
        raise ValueError(f"Expected [..., 3, H, W] image tensor, got {tuple(orig_shape)}")

    H, W = int(orig_shape[-2]), int(orig_shape[-1])
    x = images.reshape(-1, 3, H, W).float()
    N = int(x.shape[0])
    dev = x.device

    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    rgb = (x * std + mean).clamp(0.0, 1.0)

    if brightness > 0.0:
        b_scale = 1.0 + (torch.rand((N, 1, 1, 1), device=dev) * 2.0 - 1.0) * float(brightness)
        rgb = rgb * b_scale
    if contrast > 0.0:
        c_scale = 1.0 + (torch.rand((N, 1, 1, 1), device=dev) * 2.0 - 1.0) * float(contrast)
        img_mean = rgb.mean(dim=(-2, -1), keepdim=True)
        rgb = (rgb - img_mean) * c_scale + img_mean
    if color_jitter > 0.0:
        # Mild white-balance / lighting tint preserves LEGO semantic color roles while breaking exact RGB fingerprints
        tint = 1.0 + (torch.rand((N, 3, 1, 1), device=dev) * 2.0 - 1.0) * float(color_jitter)
        rgb = rgb * tint

    rgb = rgb.clamp(0.0, 1.0)
    out = (rgb - mean) / std

    if erasing_prob > 0.0 and max_erasing_patches > 0 and H >= 8 and W >= 8:
        area = float(H * W)
        s_lo, s_hi = float(erasing_scale[0]), float(erasing_scale[1])
        log_r_lo = math.log(max(float(erasing_ratio[0]), 1e-3))
        log_r_hi = math.log(max(float(erasing_ratio[1]), 1e-3))
        do_erase = torch.rand(N, device=dev) < float(erasing_prob)
        erase_indices = torch.nonzero(do_erase, as_tuple=False).flatten().tolist()
        for idx in erase_indices:
            n_patches = int(torch.randint(1, int(max_erasing_patches) + 1, (1,)).item())
            for _ in range(n_patches):
                target_area = area * (s_lo + float(torch.rand(()).item()) * max(s_hi - s_lo, 0.0))
                aspect = math.exp(log_r_lo + float(torch.rand(()).item()) * (log_r_hi - log_r_lo))
                eh = max(1, min(H - 1, int(round(math.sqrt(target_area * aspect)))))
                ew = max(1, min(W - 1, int(round(math.sqrt(target_area / max(aspect, 1e-6))))))
                top = int(torch.randint(0, H - eh + 1, (1,)).item())
                left = int(torch.randint(0, W - ew + 1, (1,)).item())
                # 0.0 in ImageNet-normalized space corresponds to neutral ImageNet mean color
                out[idx, :, top : top + eh, left : left + ew] = 0.0

    return out.reshape(orig_shape).to(dtype=orig_dtype)


def load_rgb_image_u8(
    path: str | Path,
    image_size: int = 640,
) -> torch.Tensor:
    """Load an RGB image from disk as compact `[3, H, W]` contiguous `uint8` tensor."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (int(image_size), int(image_size)):
            im = im.resize((int(image_size), int(image_size)), resample=Image.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_rgb_image_tensor(
    path: str | Path,
    image_size: int = 640,
    normalize_imagenet: bool = True,
) -> torch.Tensor:
    """Load an RGB image from disk as `[3, H, W]` float32 (optionally ImageNet-normalized)."""
    u8 = load_rgb_image_u8(path, image_size=image_size)
    if normalize_imagenet:
        return normalize_rgb_tensor(u8)
    return u8.to(dtype=torch.float32) * (1.0 / 255.0)
