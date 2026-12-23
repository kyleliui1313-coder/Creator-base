"""Constant O(1) Multi-Scale 3D Context Builder (<=256 local fine + 64 global macro-blocks)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from creator_base.config import PHYSICAL_SCALE_MM
from creator_base.geometry.kinematics import quat_to_rotmat_torch, rotmat_to_6d_torch


@dataclass
class AssemblyPartState:
    """State of a single placed part (or folded subassembly) in the 3D scene."""

    instance_id: int
    part_id: str
    vocab_index: int
    pos_mm: np.ndarray          # [3] world centroid / origin in mm
    quat_xyzw: np.ndarray       # [4] world unit quaternion
    bbox_size_mm: np.ndarray    # [3] local extents in mm
    color_role: int = 0         # 0..7 semantic color role
    color_hex: str = "#cccccc"
    is_folded: bool = False
    step_placed: int = 0
    grounded: bool = False
    subassembly_id: str = "root"
    obb_center_offset_mm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    # Optional multi-OBB decomposition in local centroid frame: (center_mm[3], size_mm[3], rot3x3[3,3])
    collision_boxes_local: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None


@dataclass
class MultiScaleContext:
    """Fixed-size O(1) multi-scale context for RecurrentUnifiedBackbone (<=464 tokens)."""

    local_indices: np.ndarray        # [L] indices into scene parts (L <= 256)
    local_e_part: torch.Tensor       # [1, L_max, 448]
    local_meta: torch.Tensor         # [1, L_max, 16]
    local_pos_mm: torch.Tensor       # [1, L_max, 3]
    local_quat_xyzw: torch.Tensor    # [1, L_max, 4]
    local_contact_types: torch.Tensor  # [1, L_max, L_max] int64 in 0..6
    local_mask: torch.Tensor         # [1, L_max] bool (True = valid part)
    macro_e_part: torch.Tensor       # [1, 64, 448]
    macro_meta: torch.Tensor         # [1, 64, 13]
    macro_mask: torch.Tensor         # [1, 64] bool (True = valid block)
    macro_clusters: list[np.ndarray] = field(default_factory=list)  # scene indices per valid macro-block


def compute_bfs_hops(
    num_parts: int,
    adjacency: dict[int, list[tuple[int, int]]],
    focus_idx: int,
) -> np.ndarray:
    """Compute shortest contact-graph hop distance from focus_idx to all parts."""
    hops = np.full(num_parts, 1e6, dtype=np.float32)
    if num_parts == 0 or focus_idx < 0 or focus_idx >= num_parts:
        return hops
    hops[focus_idx] = 0.0
    q: deque[int] = deque([focus_idx])
    while q:
        u = q.popleft()
        du = hops[u]
        for v, _etype in adjacency.get(u, ()):
            if 0 <= v < num_parts and hops[v] > du + 1.0:
                hops[v] = du + 1.0
                q.append(v)
    return hops


def _cluster_into_macro_blocks(
    indices: np.ndarray,
    positions_mm: np.ndarray,
    max_blocks: int = 64,
) -> list[np.ndarray]:
    """Partition out-of-window parts into <=64 3D octree-like spatial clusters."""
    if len(indices) == 0:
        return []
    if len(indices) <= max_blocks:
        return [np.array([idx], dtype=np.int64) for idx in indices]

    # Recursive spatial bisection along the longest bounding-box axis (deterministic 3D KD/octree).
    clusters: list[np.ndarray] = [indices]
    while len(clusters) < max_blocks:
        # Pick the cluster with the largest number of parts (breaking ties by spatial span)
        best_i = -1
        best_score = -1.0
        for i, cl in enumerate(clusters):
            if len(cl) <= 1:
                continue
            pts = positions_mm[cl]
            span = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
            score = len(cl) * (1.0 + span / 100.0)
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break

        cl = clusters.pop(best_i)
        pts = positions_mm[cl]
        axis = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
        order = np.argsort(pts[:, axis])
        mid = len(order) // 2
        clusters.append(cl[order[:mid]])
        clusters.append(cl[order[mid:]])
    return clusters


def build_multiscale_context(
    parts: Sequence[AssemblyPartState],
    e_vocab: torch.Tensor,
    adjacency: dict[int, list[tuple[int, int]]] | None = None,
    focus_idx: int | None = None,
    max_local_parts: int = 256,
    num_global_blocks: int = 64,
    current_step: int = 0,
    device: torch.device | str = "cpu",
) -> MultiScaleContext:
    """Build fixed-budget multi-scale context (<=256 local fine + 64 global macro-blocks).

    Scales smoothly from 10-part microstructures to 4,000+ part ultra-detailed models
    at constant O(1) Transformer sequence cost.
    """
    adjacency = adjacency or {}
    N = len(parts)
    d_vocab = e_vocab.shape[-1]
    dev = torch.device(device)

    local_e = torch.zeros(1, max_local_parts, d_vocab, device=dev)
    local_meta = torch.zeros(1, max_local_parts, 16, device=dev)
    local_pos = torch.zeros(1, max_local_parts, 3, device=dev)
    local_quat = torch.zeros(1, max_local_parts, 4, device=dev)
    local_quat[..., 3] = 1.0  # identity quaternion for padded slots
    local_contact = torch.zeros(1, max_local_parts, max_local_parts, dtype=torch.long, device=dev)
    local_mask = torch.zeros(1, max_local_parts, dtype=torch.bool, device=dev)

    macro_e = torch.zeros(1, num_global_blocks, d_vocab, device=dev)
    macro_meta = torch.zeros(1, num_global_blocks, 13, device=dev)
    macro_mask = torch.zeros(1, num_global_blocks, dtype=torch.bool, device=dev)
    macro_clusters: list[np.ndarray] = []

    if N == 0:
        return MultiScaleContext(
            local_indices=np.zeros(0, dtype=np.int64),
            local_e_part=local_e,
            local_meta=local_meta,
            local_pos_mm=local_pos,
            local_quat_xyzw=local_quat,
            local_contact_types=local_contact,
            local_mask=local_mask,
            macro_e_part=macro_e,
            macro_meta=macro_meta,
            macro_mask=macro_mask,
            macro_clusters=macro_clusters,
        )

    positions = np.stack([p.pos_mm for p in parts], axis=0).astype(np.float32)  # [N, 3]
    if focus_idx is None or focus_idx < 0 or focus_idx >= N:
        focus_idx = N - 1

    if N <= max_local_parts:
        local_indices = np.arange(N, dtype=np.int64)
        outside_indices = np.zeros(0, dtype=np.int64)
    else:
        dists_mm = np.linalg.norm(positions - positions[focus_idx][None, :], axis=1)
        hops = compute_bfs_hops(N, adjacency, focus_idx)
        # Combined relevance: 1 graph hop ~ 25 mm spatial proximity
        relevance = dists_mm / PHYSICAL_SCALE_MM + 0.5 * np.minimum(hops, 20.0)
        order = np.argsort(relevance)
        local_indices = order[:max_local_parts].astype(np.int64)
        outside_indices = order[max_local_parts:].astype(np.int64)

    # Populate Local Fine Stream
    global_to_local = {int(g_idx): l_idx for l_idx, g_idx in enumerate(local_indices)}
    for l_idx, g_idx in enumerate(local_indices):
        p = parts[int(g_idx)]
        local_e[0, l_idx] = e_vocab[p.vocab_index].to(dev)
        local_pos[0, l_idx] = torch.from_numpy(p.pos_mm).to(dev)
        local_quat[0, l_idx] = torch.from_numpy(p.quat_xyzw).to(dev)
        local_mask[0, l_idx] = True

        # 16D local part metadata
        meta = np.zeros(16, dtype=np.float32)
        meta[p.color_role % 8] = 1.0
        meta[8] = min(len(adjacency.get(int(g_idx), ())) / 8.0, 1.0)
        meta[9] = 1.0 if p.is_folded else 0.0
        age = max(current_step - p.step_placed, 0)
        meta[10] = float(np.log1p(age) / 6.0)
        meta[11] = 1.0 if p.grounded else 0.0
        meta[12:15] = p.bbox_size_mm / PHYSICAL_SCALE_MM
        meta[15] = 1.0
        local_meta[0, l_idx] = torch.from_numpy(meta).to(dev)

        for nbr_g, edge_type in adjacency.get(int(g_idx), ()):
            nbr_l = global_to_local.get(int(nbr_g))
            if nbr_l is not None:
                local_contact[0, l_idx, nbr_l] = int(edge_type) % 7

    # Populate Global Macro-Blocks (64 super-tokens) for out-of-window parts
    if len(outside_indices) > 0:
        scene_center = positions.mean(axis=0)
        clusters = _cluster_into_macro_blocks(outside_indices, positions, max_blocks=num_global_blocks)
        macro_clusters = clusters
        for b_idx, cl in enumerate(clusters):
            v_indices = [parts[int(i)].vocab_index for i in cl]
            macro_e[0, b_idx] = e_vocab[v_indices].mean(dim=0).to(dev)

            cl_pts = positions[cl]
            centroid = cl_pts.mean(axis=0)
            lo = cl_pts.min(axis=0)
            hi = cl_pts.max(axis=0)
            bbox_sz = np.maximum(hi - lo, 1.0)
            outward = centroid - scene_center
            out_norm = float(np.linalg.norm(outward))
            outward = outward / out_norm if out_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            density = float(len(cl) / max(float(np.prod(bbox_sz / 16.0)), 1.0))
            grounded_ratio = float(np.mean([1.0 if parts[int(i)].grounded else 0.0 for i in cl]))

            m = np.zeros(13, dtype=np.float32)
            m[0:3] = (centroid - positions[focus_idx]) / PHYSICAL_SCALE_MM
            m[3:6] = bbox_sz / PHYSICAL_SCALE_MM
            m[6:9] = outward
            m[9] = min(density, 5.0) / 5.0
            m[10] = float(np.log1p(len(cl)) / 6.0)
            m[11] = grounded_ratio
            m[12] = 1.0
            macro_meta[0, b_idx] = torch.from_numpy(m).to(dev)
            macro_mask[0, b_idx] = True

    return MultiScaleContext(
        local_indices=local_indices,
        local_e_part=local_e,
        local_meta=local_meta,
        local_pos_mm=local_pos,
        local_quat_xyzw=local_quat,
        local_contact_types=local_contact,
        local_mask=local_mask,
        macro_e_part=macro_e,
        macro_meta=macro_meta,
        macro_mask=macro_mask,
        macro_clusters=macro_clusters,
    )


def compute_pairwise_3d_features(
    pos_mm: torch.Tensor,
    quat_xyzw: torch.Tensor,
    contact_types: torch.Tensor | None = None,
    physical_scale_mm: float = PHYSICAL_SCALE_MM,
) -> torch.Tensor:
    """Compute translation-invariant 24D pairwise 3D geometry & contact features [B, L, L, 24].

    Features per pair (i, j):
      - Local-frame relative displacement R_i^T (p_j - p_i) / 50   (3D)
      - Distance RBF across 8 centers in [0, 4.0] (0..200 mm)      (8D)
      - Relative orientation R_i^T R_j in continuous 6D repr       (6D)
      - Contact edge type one-hot (7 classes: none..seam)          (7D)
    """
    B, L, _ = pos_mm.shape
    R = quat_to_rotmat_torch(quat_xyzw)  # [B, L, 3, 3]

    # World relative displacement: dp[b, i, j] = p_j - p_i
    dp_world = pos_mm.unsqueeze(1) - pos_mm.unsqueeze(2)  # [B, L, L, 3]
    # Rotate into part i's local frame: R_i^T @ dp_world (pure matmul, ONNX-clean)
    R_i_T = R.unsqueeze(2).transpose(-2, -1)  # [B, L, 1, 3, 3]
    rel_pos = torch.matmul(R_i_T, dp_world.unsqueeze(-1)).squeeze(-1) / float(physical_scale_mm)

    # Distance RBF (8 Gaussian centers from 0 to 4.0 in 50mm units = 0..200mm)
    dist = torch.sqrt(rel_pos.pow(2).sum(dim=-1, keepdim=True) + 1e-6)  # [B, L, L, 1]
    centers = torch.linspace(0.0, 4.0, 8, device=pos_mm.device, dtype=pos_mm.dtype).view(1, 1, 1, 8)
    dist_rbf = torch.exp(-((dist - centers) ** 2) / (2.0 * 0.5 ** 2))  # [B, L, L, 8]

    # Relative rotation R_rel = R_i^T @ R_j -> [B, L, L, 3, 3] -> 6D
    R_rel = torch.matmul(R_i_T, R.unsqueeze(1))  # [B, L, L, 3, 3]
    rel_rot_6d = rotmat_to_6d_torch(R_rel)       # [B, L, L, 6]

    if contact_types is None:
        contact_oh = torch.zeros(B, L, L, 7, device=pos_mm.device, dtype=pos_mm.dtype)
        contact_oh[..., 0] = 1.0
    else:
        contact_oh = torch.nn.functional.one_hot(contact_types.clamp(0, 6), num_classes=7).to(pos_mm.dtype)

    return torch.cat([rel_pos, dist_rbf, rel_rot_6d, contact_oh], dim=-1)  # [B, L, L, 24]
