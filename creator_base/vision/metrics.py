"""Render-and-Compare multi-view visual verifier & dual-stream live render utilities.

Provides geometry-grounded, zero-part-ID-whitelist visual evaluation metrics for:
  1. Stage 2A closed-loop visual assembly evaluation (`0 -> 1 -> 2 -> 4 -> 6` views);
  2. Zero-retrain Render-and-Compare Visual Best-of-N inference-time scaling;
  3. Stage 2 dual-stream live self-correction (`make_current_render_fn`);
  4. Verifiable visual rewards for Stage 3A / 3B online RLVR and external 3D CAD targets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
import torch

from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.kinematics import quat_to_rotmat_np
from creator_base.geometry.mesh_io import TriangleMesh, make_box_mesh
from creator_base.vision.renderer import (
    CameraView,
    RenderResult,
    ldraw_color_to_rgb,
    normalize_rgb_tensor,
    pack_scene_geometry,
    rasterize_assembly_view,
)
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


@dataclass
class ViewCompareMetrics:
    """Single-view Render-and-Compare similarity metrics between predicted and target renders."""

    view_index: int
    silhouette_iou: float
    silhouette_dice: float
    silhouette_precision: float
    silhouette_recall: float
    masked_rgb_similarity: float
    union_rgb_similarity: float
    pred_fg_pixels: int
    target_fg_pixels: int
    intersection_pixels: int
    union_pixels: int
    depth_mae_mm: float | None = None
    depth_within_tol_rate: float | None = None
    composite_visual_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RenderAndCompareMetrics:
    """Macro-averaged multi-view Render-and-Compare visual verification report."""

    num_views: int
    silhouette_iou: float
    silhouette_dice: float
    silhouette_precision: float
    silhouette_recall: float
    masked_rgb_similarity: float
    union_rgb_similarity: float
    depth_mae_mm: float | None
    depth_within_tol_rate: float | None
    composite_visual_score: float
    per_view: list[ViewCompareMetrics]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["per_view"] = [v.to_dict() for v in self.per_view]
        return d


def extract_foreground_mask(
    rgb_u8: np.ndarray,
    *,
    bg_rgb: tuple[float, float, float] | np.ndarray | None = None,
    tol: float = 12.0,
) -> np.ndarray:
    """Extract a boolean foreground silhouette mask `[H, W]` from an RGB image.

    When `bg_rgb` is omitted, estimates the background color robustly as the channel-wise
    median of the outer 2-pixel image border, matching both synthetic renders and studio photos.
    """
    arr = np.asarray(rgb_u8, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected [H, W, 3] RGB array, got shape {arr.shape}")
    h, w, _ = arr.shape
    if bg_rgb is None:
        bw = min(2, h)
        bh = min(2, w)
        border = np.concatenate(
            [
                arr[:bw, :, :].reshape(-1, 3),
                arr[h - bw :, :, :].reshape(-1, 3),
                arr[:, :bh, :].reshape(-1, 3),
                arr[:, w - bh :, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg = np.median(border, axis=0).astype(np.float32)
    else:
        bg = np.asarray(bg_rgb, dtype=np.float32).reshape(3)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=-1)
    return dist > float(tol)


def _resize_rgb(rgb_u8: np.ndarray, width: int, height: int) -> np.ndarray:
    if rgb_u8.shape[0] == height and rgb_u8.shape[1] == width:
        return np.asarray(rgb_u8, dtype=np.uint8)
    im = Image.fromarray(np.asarray(rgb_u8, dtype=np.uint8), mode="RGB")
    im = im.resize((int(width), int(height)), resample=Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape[0] == height and mask.shape[1] == width:
        return np.asarray(mask, dtype=bool)
    im = Image.fromarray((np.asarray(mask, dtype=bool).astype(np.uint8) * 255), mode="L")
    im = im.resize((int(width), int(height)), resample=Image.NEAREST)
    return np.asarray(im, dtype=np.uint8) > 127


def _resize_depth(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    if depth.shape[0] == height and depth.shape[1] == width:
        return np.asarray(depth, dtype=np.float32)
    ys = np.linspace(0, depth.shape[0] - 1, height).round().astype(np.int32)
    xs = np.linspace(0, depth.shape[1] - 1, width).round().astype(np.int32)
    return np.asarray(depth[np.ix_(ys, xs)], dtype=np.float32)


def compare_single_view(
    pred_rgb: np.ndarray,
    target_rgb: np.ndarray,
    *,
    view_index: int = 0,
    pred_mask: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
    pred_depth_mm: np.ndarray | None = None,
    target_depth_mm: np.ndarray | None = None,
    bg_tol: float = 12.0,
    depth_tol_mm: float = 8.0,
) -> ViewCompareMetrics:
    """Compare one predicted view against one target view (silhouette, RGB, optional depth)."""
    p_rgb = np.asarray(pred_rgb, dtype=np.uint8)
    H, W = int(p_rgb.shape[0]), int(p_rgb.shape[1])
    t_rgb = _resize_rgb(np.asarray(target_rgb, dtype=np.uint8), W, H)

    p_fg = (
        _resize_mask(pred_mask, W, H)
        if pred_mask is not None
        else extract_foreground_mask(p_rgb, tol=bg_tol)
    )
    t_fg = (
        _resize_mask(target_mask, W, H)
        if target_mask is not None
        else extract_foreground_mask(t_rgb, tol=bg_tol)
    )

    inter = p_fg & t_fg
    union = p_fg | t_fg
    p_px = int(p_fg.sum())
    t_px = int(t_fg.sum())
    i_px = int(inter.sum())
    u_px = int(union.sum())

    if u_px == 0:
        iou = 1.0
        dice = 1.0
        prec = 1.0
        rec = 1.0
    else:
        iou = float(i_px) / float(u_px)
        dice = float(2 * i_px) / float(max(p_px + t_px, 1))
        prec = float(i_px) / float(p_px) if p_px > 0 else 0.0
        rec = float(i_px) / float(t_px) if t_px > 0 else 0.0

    p_f = p_rgb.astype(np.float32)
    t_f = t_rgb.astype(np.float32)
    abs_diff = np.abs(p_f - t_f).mean(axis=-1) / 255.0
    if i_px > 0:
        masked_rgb_sim = float(np.clip(1.0 - float(abs_diff[inter].mean()), 0.0, 1.0))
    else:
        masked_rgb_sim = 0.0
    if u_px > 0:
        union_rgb_sim = float(np.clip(1.0 - float(abs_diff[union].mean()), 0.0, 1.0))
    else:
        union_rgb_sim = 1.0

    depth_mae: float | None = None
    depth_within_tol: float | None = None
    if pred_depth_mm is not None and target_depth_mm is not None:
        p_d = _resize_depth(pred_depth_mm, W, H)
        t_d = _resize_depth(target_depth_mm, W, H)
        valid_d = inter & np.isfinite(p_d) & np.isfinite(t_d)
        if np.any(valid_d):
            err = np.abs(p_d[valid_d] - t_d[valid_d])
            depth_mae = float(err.mean())
            depth_within_tol = float((err <= float(depth_tol_mm)).mean())
        else:
            depth_mae = None
            depth_within_tol = 0.0

    # Composite bounded [0, 1] score; color/depth components are gated by silhouette overlap
    # to prevent single-pixel reward hacking.
    if depth_within_tol is not None:
        composite = float(
            0.55 * iou
            + 0.25 * (iou * depth_within_tol)
            + 0.20 * (iou * masked_rgb_sim)
        )
    else:
        composite = float(0.75 * iou + 0.25 * (iou * masked_rgb_sim))

    return ViewCompareMetrics(
        view_index=int(view_index),
        silhouette_iou=iou,
        silhouette_dice=dice,
        silhouette_precision=prec,
        silhouette_recall=rec,
        masked_rgb_similarity=masked_rgb_sim,
        union_rgb_similarity=union_rgb_sim,
        pred_fg_pixels=p_px,
        target_fg_pixels=t_px,
        intersection_pixels=i_px,
        union_pixels=u_px,
        depth_mae_mm=depth_mae,
        depth_within_tol_rate=depth_within_tol,
        composite_visual_score=float(np.clip(composite, 0.0, 1.0)),
    )


def compare_multiview_renders(
    pred_renders: Sequence[RenderResult | np.ndarray],
    target_renders: Sequence[RenderResult | np.ndarray],
    *,
    target_masks: Sequence[np.ndarray | None] | None = None,
    target_depths: Sequence[np.ndarray | None] | None = None,
    bg_tol: float = 12.0,
    depth_tol_mm: float = 8.0,
) -> RenderAndCompareMetrics:
    """Compare aligned multi-view predicted renders against target views.

    Accepts either `RenderResult` objects (using exact `part_id_buf >= 0` masks and depth maps)
    or raw `[H, W, 3] uint8` RGB arrays (extracting foreground silhouettes automatically).
    """
    n_views = min(len(pred_renders), len(target_renders))
    if n_views <= 0:
        return RenderAndCompareMetrics(
            num_views=0,
            silhouette_iou=0.0,
            silhouette_dice=0.0,
            silhouette_precision=0.0,
            silhouette_recall=0.0,
            masked_rgb_similarity=0.0,
            union_rgb_similarity=0.0,
            depth_mae_mm=None,
            depth_within_tol_rate=None,
            composite_visual_score=0.0,
            per_view=[],
        )

    per_view: list[ViewCompareMetrics] = []
    for vi in range(n_views):
        p = pred_renders[vi]
        t = target_renders[vi]
        if isinstance(p, RenderResult):
            p_rgb = p.rgb
            p_mask = p.part_id_buf >= 0
            p_depth = p.depth_mm
        else:
            p_rgb = np.asarray(p, dtype=np.uint8)
            p_mask = None
            p_depth = None

        if isinstance(t, RenderResult):
            t_rgb = t.rgb
            t_mask = t.part_id_buf >= 0
            t_depth = t.depth_mm
        else:
            t_rgb = np.asarray(t, dtype=np.uint8)
            t_mask = target_masks[vi] if target_masks is not None and vi < len(target_masks) else None
            t_depth = target_depths[vi] if target_depths is not None and vi < len(target_depths) else None

        per_view.append(
            compare_single_view(
                p_rgb,
                t_rgb,
                view_index=vi,
                pred_mask=p_mask,
                target_mask=t_mask,
                pred_depth_mm=p_depth,
                target_depth_mm=t_depth,
                bg_tol=bg_tol,
                depth_tol_mm=depth_tol_mm,
            )
        )

    depth_maes = [v.depth_mae_mm for v in per_view if v.depth_mae_mm is not None]
    depth_tols = [v.depth_within_tol_rate for v in per_view if v.depth_within_tol_rate is not None]

    return RenderAndCompareMetrics(
        num_views=n_views,
        silhouette_iou=float(np.mean([v.silhouette_iou for v in per_view])),
        silhouette_dice=float(np.mean([v.silhouette_dice for v in per_view])),
        silhouette_precision=float(np.mean([v.silhouette_precision for v in per_view])),
        silhouette_recall=float(np.mean([v.silhouette_recall for v in per_view])),
        masked_rgb_similarity=float(np.mean([v.masked_rgb_similarity for v in per_view])),
        union_rgb_similarity=float(np.mean([v.union_rgb_similarity for v in per_view])),
        depth_mae_mm=float(np.mean(depth_maes)) if depth_maes else None,
        depth_within_tol_rate=float(np.mean(depth_tols)) if depth_tols else None,
        composite_visual_score=float(np.mean([v.composite_visual_score for v in per_view])),
        per_view=per_view,
    )


def parts_to_world_meshes_and_colors(
    parts: Sequence[AssemblyPartState],
    vocab: DynamicPartVocab,
) -> tuple[list[TriangleMesh], list[tuple[int, int, int]], np.ndarray]:
    """Convert live `AssemblyPartState` instances into world-frame meshes, RGBs, and centers."""
    meshes: list[TriangleMesh] = []
    colors: list[tuple[int, int, int]] = []
    centers = np.zeros((len(parts), 3), dtype=np.float32)

    for idx, part in enumerate(parts):
        R = quat_to_rotmat_np(part.quat_xyzw)
        t = np.asarray(part.pos_mm, dtype=np.float32)
        centers[idx] = t

        entry = None
        if 0 <= int(part.vocab_index) < len(vocab):
            entry = vocab.get_by_index(int(part.vocab_index))
        elif part.part_id in vocab:
            entry = vocab.get(part.part_id)

        if entry is not None and entry.mesh is not None and len(entry.mesh.faces) > 0:
            centered = TriangleMesh(
                vertices=(entry.mesh.vertices - entry.centroid_mm[None, :]).astype(np.float32),
                faces=entry.mesh.faces,
                name=entry.part_id,
            )
            world_mesh = centered.transformed(R, t)
        else:
            local_box = make_box_mesh(
                size_mm=np.asarray(part.bbox_size_mm, dtype=np.float32).tolist(),
                center_mm=np.asarray(part.obb_center_offset_mm, dtype=np.float32).tolist(),
                name=part.part_id,
            )
            world_mesh = local_box.transformed(R, t)

        meshes.append(world_mesh)
        colors.append(ldraw_color_to_rgb(None, color_role=int(part.color_role)))

    return meshes, colors, centers


def render_assembly_states(
    parts: Sequence[AssemblyPartState],
    vocab: DynamicPartVocab,
    cameras: Sequence[CameraView],
    *,
    min_visible_px: int = 12,
    seam_darken: float = 0.62,
) -> list[RenderResult]:
    """Render live `AssemblyPartState`s from an aligned list of `CameraView`s (pack once)."""
    meshes, colors, centers = parts_to_world_meshes_and_colors(parts, vocab)
    packed = pack_scene_geometry(meshes, colors)
    return [
        rasterize_assembly_view(
            meshes,
            colors,
            centers,
            cam,
            min_visible_px=min_visible_px,
            seam_darken=seam_darken,
            packed_scene=packed,
        )
        for cam in cameras
    ]


def make_current_render_fn(
    vocab: DynamicPartVocab,
    cameras: Sequence[CameraView],
    *,
    normalize_imagenet: bool = True,
    seam_darken: float = 0.62,
) -> Callable[[Sequence[AssemblyPartState]], tuple[torch.Tensor, torch.Tensor]]:
    """Build a dual-stream live `current_render_fn(parts)` callback for `Creator2AssemblyEngine.assemble`.

    Returns `(images [1, V, 3, H, W], camera_params [1, V, 16])` aligned 1-to-1 with `cameras`.
    """
    cams = list(cameras)
    cam_params = torch.from_numpy(
        np.stack([c.params_16d() for c in cams], axis=0).astype(np.float32)
    ).unsqueeze(0)  # [1, V, 16]

    def _render(parts: Sequence[AssemblyPartState]) -> tuple[torch.Tensor, torch.Tensor]:
        renders = render_assembly_states(parts, vocab, cams, seam_darken=seam_darken)
        u8 = np.stack([r.rgb for r in renders], axis=0)  # [V, H, W, 3]
        t = torch.from_numpy(u8).permute(0, 3, 1, 2).contiguous()  # [V, 3, H, W]
        if normalize_imagenet:
            t = normalize_rgb_tensor(t)
        else:
            t = t.to(dtype=torch.float32) * (1.0 / 255.0)
        return t.unsqueeze(0), cam_params

    return _render
