"""Central configuration dataclasses for Creator 2 (~39.8M) architecture."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


# Physical normalization constant in mm (never normalize to unit sphere).
PHYSICAL_SCALE_MM: float = 50.0

# 6 local contact anchor physical roles.
ANCHOR_ROLES: tuple[str, ...] = (
    "stud",          # 凸点
    "tube_hole",     # 孔槽
    "flat_face",     # 平面贴合面
    "axle_hinge",    # 轴与铰链
    "ball_joint",    # 球头
    "smooth_outer",  # 光滑外观面
)

# 5 reversible atomic assembly operations.
ASSEMBLY_OPS: tuple[str, ...] = (
    "ADD",      # 拼装新件 / 折叠子组件
    "MERGE",    # 碎片合并简化
    "REPLACE",  # 替换修顺外观
    "DELETE",   # 删冗余非承重件
    "FOLD",     # 将刚性子模块折叠入词表
)

# 8 semantic color roles.
SEMANTIC_COLOR_ROLES: tuple[str, ...] = (
    "primary",            # 主色
    "secondary",          # 辅色
    "racing_stripe",      # 赛车拉花
    "carbon_structural",  # 碳黑结构
    "glass",              # 玻璃
    "headlight",          # 前灯
    "taillight",          # 尾灯
    "interior",           # 内饰
)


@dataclass
class Mesh2TokenConfig:
    """Module 1: Open 3D part encoder (~4.2M)."""

    num_surface_points: int = 1024
    uniform_ratio: float = 0.60
    sharp_edge_ratio: float = 0.40
    physical_scale_mm: float = PHYSICAL_SCALE_MM
    point_feat_dim: int = 7        # [x/50, y/50, z/50, nx, ny, nz, edge_sharpness]
    global_feat_dim: int = 4       # [dx/50, dy/50, dz/50, vol_ratio]
    fourier_num_bands: int = 8
    point_mlp_hidden: int = 512
    d_mesh: int = 256
    n_heads: int = 4
    d_ff: int = 896                # SwiGLU hidden size (~4.24M total for Mesh2Token)
    num_self_attn_layers: int = 2
    num_anchors: int = 16
    num_anchor_types: int = len(ANCHOR_ROLES)
    anchor_feat_dim: int = 64
    d_vocab: int = 448
    dropout: float = 0.0


@dataclass
class VisionStemConfig:
    """Module 2: Native 640x640 VisionStem (~10.0M)."""

    image_size: int = 640
    in_channels: int = 3
    # ConvNeXt-Pico specification: dims [64, 128, 256, 512], depths [2, 2, 6, 2]
    dims: tuple[int, int, int, int] = (64, 128, 256, 512)
    depths: tuple[int, int, int, int] = (2, 2, 6, 2)
    d_model: int = 448
    num_global_tokens: int = 100      # 10x10 single-view or 4x(5x5) multi-view
    num_fovea_tokens: int = 36        # 6x6 deformable high-res sampling from 40x40
    num_dual_global_tokens: int = 50  # dual-stream: 50+18=68 per stream, 136 total
    num_dual_fovea_tokens: int = 18
    camera_param_dim: int = 16        # 12 extrinsics (3x4) + 4 intrinsics (fx, fy, cx, cy)
    style_dim: int = 64
    pretrained: bool = False
    drop_path_rate: float = 0.0

    @property
    def total_vision_tokens(self) -> int:
        return self.num_global_tokens + self.num_fovea_tokens


@dataclass
class BackboneConfig:
    """Module 3: RecurrentUnifiedBackbone (~21.8M, physical 8L d=448)."""

    d_model: int = 448
    n_heads: int = 8
    d_ff: int = 1216               # SwiGLU hidden dimension
    prelude_layers: int = 2
    core_layers: int = 4
    coda_layers: int = 2
    max_recurrence: int = 4        # R = 1..4
    default_recurrence: int = 2
    num_vision_tokens: int = 136
    num_mode_style_tokens: int = 8
    num_global_blocks: int = 64
    max_local_parts: int = 256
    # Shared 3D relative geometry & contact pairwise bias
    pairwise_in_dim: int = 24      # rel_pos(3) + dist_rbf(8) + rel_rot_6d(6) + contact_type(7)
    pairwise_hidden_dim: int = 128
    # Global macro-block aggregator
    macro_agg_hidden: int = 384
    macro_meta_dim: int = 13       # centroid(3) + bbox_size(3) + outward_normal(3) + density(1) + count_log(1) + grounded(1) + valid(1)
    # Local part metadata projection (beyond e_part)
    part_meta_dim: int = 16        # color_role(8) + local_degree(1) + is_folded(1) + step_age(1) + grounded(1) + scale(3) + mask(1)
    dropout: float = 0.0

    @property
    def max_seq_len(self) -> int:
        return (
            self.num_vision_tokens
            + self.num_mode_style_tokens
            + self.num_global_blocks
            + self.max_local_parts
        )


@dataclass
class ActionHeadsConfig:
    """Module 4: Action, Arbitrary-Angle Contact Manifold, MTP, and 3D Critic (~3.8M)."""

    d_model: int = 448
    d_vocab: int = 448
    num_ops: int = len(ASSEMBLY_OPS)
    num_color_roles: int = len(SEMANTIC_COLOR_ROLES)
    num_anchors: int = 16
    anchor_feat_dim: int = 64
    anchor_num_types: int = len(ANCHOR_ROLES)
    contact_hidden_dim: int = 384
    max_delta_mm: float = 2.0      # bounded micro-displacement residual
    mtp_steps: int = 2             # lightweight k=2 lookahead (<0.8M)
    mtp_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    num_critic_dims: int = 3       # [structural_stability, part_parsimony, visual_aesthetics]
    vocab_temperature: float = 0.07


@dataclass
class VerifierConfig:
    """External 0.05 mm general 3D mesh safety net & RLVR reward weights."""

    penetration_tolerance_mm: float = 0.05
    contact_snap_tolerance_mm: float = 0.50
    min_support_contacts: int = 1
    ground_y_tolerance_mm: float = 0.20
    reward_collision_penalty: float = -2.0
    reward_connectivity_weight: float = 1.0
    reward_parsimony_weight: float = 0.5
    reward_aesthetic_weight: float = 0.5

    @property
    def ground_z_tolerance_mm(self) -> float:
        """Backward-compatible alias for Y-up ground tolerance."""
        return self.ground_y_tolerance_mm


@dataclass
class Creator2Config:
    """Top-level configuration for the full ~39.8M Creator 2 Foundation."""

    mesh2token: Mesh2TokenConfig = field(default_factory=Mesh2TokenConfig)
    vision: VisionStemConfig = field(default_factory=VisionStemConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    heads: ActionHeadsConfig = field(default_factory=ActionHeadsConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Creator2Config:
        vision_data = dict(data.get("vision", {}))
        if "dims" in vision_data:
            vision_data["dims"] = tuple(vision_data["dims"])
        if "depths" in vision_data:
            vision_data["depths"] = tuple(vision_data["depths"])
        verifier_data = dict(data.get("verifier", {}))
        if "ground_z_tolerance_mm" in verifier_data and "ground_y_tolerance_mm" not in verifier_data:
            verifier_data["ground_y_tolerance_mm"] = verifier_data.pop("ground_z_tolerance_mm")
        else:
            verifier_data.pop("ground_z_tolerance_mm", None)
        return cls(
            mesh2token=Mesh2TokenConfig(**data.get("mesh2token", {})),
            vision=VisionStemConfig(**vision_data),
            backbone=BackboneConfig(**data.get("backbone", {})),
            heads=ActionHeadsConfig(**data.get("heads", {})),
            verifier=VerifierConfig(**verifier_data),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Creator2Config:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)
