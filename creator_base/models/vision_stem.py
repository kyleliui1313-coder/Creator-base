"""Module 2: Native 640x640 VisionStem (~10.0M) with ConvNeXt-Pico & Pose-Free Foveation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from creator_base.config import VisionStemConfig
from creator_base.models.layers import RMSNorm


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for ConvNeXt feature maps [B, C, H, W] (ONNX friendly)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) * torch.rsqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class ConvNeXtBlock(nn.Module):
    """Standard ConvNeXt block: 7x7 DWConv -> LayerNorm -> 1x1 MLP (4x) -> LayerScale."""

    def __init__(self, dim: int, layer_scale_init: float = 1e-6) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # [B, C, H, W]
        return residual + x


class ConvNeXtPicoBackbone(nn.Module):
    """Pure PyTorch ConvNeXt-Pico pyramid backbone (~8.5M) taking 640x640 RGB images.

    Outputs:
        feat_40x40: [B, 256, 40, 40] (stride 16, high-resolution detail map)
        feat_20x20: [B, 512, 20, 20] (stride 32, global semantic map)
    """

    def __init__(
        self,
        in_channels: int = 3,
        dims: tuple[int, int, int, int] = (64, 128, 256, 512),
        depths: tuple[int, int, int, int] = (2, 2, 6, 2),
    ) -> None:
        super().__init__()
        self.dims = dims
        self.downsample_layers = nn.ModuleList()

        # Stem: stride 4 (640 -> 160)
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4),
                LayerNorm2d(dims[0]),
            )
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    LayerNorm2d(dims[i]),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )

        self.stages = nn.ModuleList(
            [
                nn.Sequential(*[ConvNeXtBlock(dims[i]) for _ in range(depths[i])])
                for i in range(4)
            ]
        )

    def freeze_shallow(self, num_stages: int = 2) -> None:
        """Freeze early conv stages during Stage 2 warmup."""
        for i in range(min(num_stages, 4)):
            for p in self.downsample_layers[i].parameters():
                p.requires_grad = False
            for p in self.stages[i].parameters():
                p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 3, 640, 640]
        feat_40x40 = x
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i == 2:
                feat_40x40 = x  # [B, 256, 40, 40]
        feat_20x20 = x          # [B, 512, 20, 20]
        return feat_40x40, feat_20x20


@dataclass
class CachedVisionPyramid:
    """Cached multi-scale pyramid computed once per reference image."""

    feat_40x40: torch.Tensor     # [B, V, d_model, 40, 40]
    feat_20x20: torch.Tensor     # [B, V, d_model, 20, 20]
    global_tokens: torch.Tensor  # [B, 100, d_model] (or [B, 50, d_model] in dual-stream)


class PoseFreeDeformableFoveation(nn.Module):
    """Pose-Free Deformable High-Res Foveation sampling 6x6=36 tokens from 40x40 pyramid.

    Supports both:
      - Known camera views (initialized from 3D->2D projected anchor (u0, v0))
      - Pose-free wild images (uses learnable wild Camera Token + learned 2D offsets)
    """

    def __init__(self, cfg: VisionStemConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        n_fov = cfg.num_fovea_tokens

        # Camera Token encoder (known 16D pose params or learnable wild token)
        self.cam_proj = nn.Sequential(
            nn.Linear(cfg.camera_param_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
            RMSNorm(d),
        )
        self.wild_camera_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Base 6x6 regular offset grid centered around anchor
        grid_side = int(round(n_fov ** 0.5))
        coords = torch.linspace(-0.22, 0.22, grid_side)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).reshape(1, grid_side * grid_side, 2)
        self.register_buffer("base_grid", base_grid, persistent=False)

        # Predicts per-sample 2D offsets (du, dv) and view selection weight
        self.offset_mlp = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, n_fov * 2),
        )
        self.fovea_pos_proj = nn.Linear(2, d)
        self.out_norm = RMSNorm(d)

        # Coarse pose estimator for wild images (auxiliary / interpretability)
        self.coarse_pose_head = nn.Linear(d, cfg.camera_param_dim)

    def encode_camera(
        self,
        batch_size: int,
        num_views: int,
        device: torch.device,
        camera_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode camera parameters [B, V, 16] or return learnable wild Camera Token [B, V, d]."""
        if camera_params is None:
            return self.wild_camera_token.expand(batch_size, num_views, -1).to(device)
        return self.cam_proj(camera_params)

    def forward(
        self,
        feat_40x40: torch.Tensor,
        focus_query: torch.Tensor,
        camera_params: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
        num_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample high-resolution foveation tokens from 40x40 feature map.

        Args:
            feat_40x40:    [B, V, d_model, 40, 40]
            focus_query:   [B, d_model] current 3D focus representation
            camera_params: optional [B, V, 16] known extrinsics/intrinsics
            anchor_uv:     optional [B, 2] known 3D->2D projected anchor in [-1, 1]
            num_tokens:    number of foveation tokens to output (default 36, or 18 for dual-stream)

        Returns:
            fovea_tokens: [B, num_tokens, d_model]
            sample_uv:    [B, num_tokens, 2] sampled normalized coordinates in [-1, 1]
        """
        B, V, d, H, W = feat_40x40.shape
        n_out = num_tokens or self.cfg.num_fovea_tokens

        cam_tokens = self.encode_camera(B, V, feat_40x40.device, camera_params)  # [B, V, d]
        cam_summary = cam_tokens.mean(dim=1)  # [B, d]

        cond = torch.cat([focus_query, cam_summary], dim=-1)  # [B, 2d]
        raw_offsets = torch.tanh(self.offset_mlp(cond)).view(B, self.cfg.num_fovea_tokens, 2) * 0.35

        anchor = anchor_uv.unsqueeze(1) if anchor_uv is not None else torch.zeros(B, 1, 2, device=feat_40x40.device)
        uv = torch.clamp(anchor + self.base_grid.to(feat_40x40.device) + raw_offsets, -1.0, 1.0)
        uv = uv[:, :n_out, :]  # [B, n_out, 2]

        # Fuse multi-view 40x40 maps (weighted average across views for single grid_sample)
        fmap = feat_40x40.mean(dim=1) if V > 1 else feat_40x40[:, 0]  # [B, d, 40, 40]

        grid = uv.unsqueeze(2)  # [B, n_out, 1, 2]
        sampled = F.grid_sample(
            fmap,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # [B, d, n_out, 1]
        tokens = sampled.squeeze(-1).transpose(1, 2)  # [B, n_out, d]
        tokens = self.out_norm(tokens + self.fovea_pos_proj(uv) + cam_summary.unsqueeze(1))
        return tokens, uv


class VisionStem(nn.Module):
    """Module 2: Native 640x640 VisionStem (~10.0M total, no pixel reconstruction head).

    Produces a constant 136 visual tokens across all operating modes:
      1. Single wild reference image:   100 global (10x10) + 36 fovea (6x6) = 136
      2. 4-view real-time inspection:   4x25=100 global    + 36 fovea (6x6) = 136
      3. Dual-stream target vs current: (50+18) target + (50+18) current    = 136
      4. No-image free blind-box mode:  136 learnable [NO_IMAGE] + style tokens
    """

    def __init__(self, cfg: VisionStemConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VisionStemConfig()
        c = self.cfg

        self.backbone = ConvNeXtPicoBackbone(
            in_channels=c.in_channels,
            dims=c.dims,
            depths=c.depths,
        )
        # 1x1 pyramid projections to d_model (448)
        self.proj_40x40 = nn.Sequential(
            nn.Conv2d(c.dims[2], c.d_model, kernel_size=1, bias=False),
            LayerNorm2d(c.d_model),
        )
        self.proj_20x20 = nn.Sequential(
            nn.Conv2d(c.dims[3], c.d_model, kernel_size=1, bias=False),
            LayerNorm2d(c.d_model),
        )

        # Learned 2D positional embedding for 10x10 global tokens
        self.global_pos_emb = nn.Parameter(torch.randn(1, c.num_global_tokens, c.d_model) * 0.02)
        self.view_type_emb = nn.Parameter(torch.randn(4, c.d_model) * 0.02)
        self.stream_type_emb = nn.Parameter(torch.randn(2, c.d_model) * 0.02)  # 0=target, 1=current

        # No-image blind-box placeholder + style modulation
        self.no_image_tokens = nn.Parameter(torch.randn(1, c.total_vision_tokens, c.d_model) * 0.02)
        self.style_proj = nn.Linear(c.style_dim, c.d_model)

        # Pose-Free Deformable High-Res Foveation
        self.foveation = PoseFreeDeformableFoveation(c)
        self.out_norm = RMSNorm(c.d_model)

    def encode_pyramid(self, images: torch.Tensor) -> CachedVisionPyramid:
        """Run ConvNeXt-Pico ONCE on reference image(s) and cache the feature pyramid.

        Args:
            images: [B, 3, 640, 640] (single view) or [B, V, 3, 640, 640] (multi-view, V=1 or 4).
        """
        if images.ndim == 4:
            images = images.unsqueeze(1)
        B, V, C, H, W = images.shape
        flat = images.reshape(B * V, C, H, W)
        f40, f20 = self.backbone(flat)
        p40 = self.proj_40x40(f40).view(B, V, self.cfg.d_model, f40.shape[-2], f40.shape[-1])
        p20 = self.proj_20x20(f20).view(B, V, self.cfg.d_model, f20.shape[-2], f20.shape[-1])

        global_tokens = self._pool_global_tokens(p20)
        return CachedVisionPyramid(feat_40x40=p40, feat_20x20=p20, global_tokens=global_tokens)

    def _pool_global_tokens(self, p20: torch.Tensor, target_tokens: int = 100) -> torch.Tensor:
        """Pool 20x20 pyramid across V views into a fixed number of global tokens (100 or 50)."""
        B, V, d, _, _ = p20.shape
        if target_tokens == 100:
            if V == 1:
                pooled = F.adaptive_avg_pool2d(p20[:, 0], (10, 10))  # [B, d, 10, 10]
                toks = pooled.flatten(2).transpose(1, 2)  # [B, 100, d]
                return toks + self.global_pos_emb
            # Multi-view (e.g. V=4 -> 4 * (5x5) = 100 tokens)
            per_view_side = max(1, int(round((target_tokens / V) ** 0.5)))
            view_toks = []
            for v in range(V):
                pv = F.adaptive_avg_pool2d(p20[:, v], (per_view_side, per_view_side))
                tv = pv.flatten(2).transpose(1, 2) + self.view_type_emb[v % 4]
                view_toks.append(tv)
            toks = torch.cat(view_toks, dim=1)
            if toks.shape[1] != target_tokens:
                toks = F.interpolate(
                    toks.transpose(1, 2), size=target_tokens, mode="linear", align_corners=False
                ).transpose(1, 2)
            return toks + self.global_pos_emb
        else:
            # Dual-stream half-budget (50 tokens per stream: 5x10 pool)
            f_mean = p20.mean(dim=1) if V > 1 else p20[:, 0]
            pooled = F.adaptive_avg_pool2d(f_mean, (5, 10))  # [B, d, 5, 10]
            toks = pooled.flatten(2).transpose(1, 2)  # [B, 50, d]
            return toks + self.global_pos_emb[:, :target_tokens, :]

    def forward_from_pyramid(
        self,
        pyramid: CachedVisionPyramid,
        focus_query: torch.Tensor,
        camera_params: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble constant 136 visual tokens from a cached pyramid (fast per-step path)."""
        fovea_tokens, uv = self.foveation(
            pyramid.feat_40x40,
            focus_query=focus_query,
            camera_params=camera_params,
            anchor_uv=anchor_uv,
            num_tokens=self.cfg.num_fovea_tokens,
        )
        vis_tokens = torch.cat([pyramid.global_tokens, fovea_tokens], dim=1)  # [B, 136, d]
        return self.out_norm(vis_tokens), uv

    def forward_dual_stream(
        self,
        target_pyramid: CachedVisionPyramid,
        current_pyramid: CachedVisionPyramid,
        focus_query: torch.Tensor,
        target_cam: torch.Tensor | None = None,
        current_cam: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dual-stream equal-weight comparison: Target (68) + Current Render (68) = 136 tokens."""
        g_tgt = self._pool_global_tokens(target_pyramid.feat_20x20, target_tokens=self.cfg.num_dual_global_tokens)
        g_cur = self._pool_global_tokens(current_pyramid.feat_20x20, target_tokens=self.cfg.num_dual_global_tokens)

        f_tgt, _ = self.foveation(
            target_pyramid.feat_40x40,
            focus_query=focus_query,
            camera_params=target_cam,
            anchor_uv=anchor_uv,
            num_tokens=self.cfg.num_dual_fovea_tokens,
        )
        f_cur, _ = self.foveation(
            current_pyramid.feat_40x40,
            focus_query=focus_query,
            camera_params=current_cam,
            anchor_uv=anchor_uv,
            num_tokens=self.cfg.num_dual_fovea_tokens,
        )

        tgt_stream = torch.cat([g_tgt, f_tgt], dim=1) + self.stream_type_emb[0]  # [B, 68, d]
        cur_stream = torch.cat([g_cur, f_cur], dim=1) + self.stream_type_emb[1]  # [B, 68, d]
        return self.out_norm(torch.cat([tgt_stream, cur_stream], dim=1))         # [B, 136, d]

    def forward_no_image(
        self,
        batch_size: int,
        device: torch.device,
        style_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """No-image blind-box mode: 136 learnable [NO_IMAGE] tokens + optional style latent."""
        toks = self.no_image_tokens.expand(batch_size, -1, -1).to(device)
        if style_latent is not None:
            toks = toks + self.style_proj(style_latent).unsqueeze(1)
        return self.out_norm(toks)

    def forward(
        self,
        images: torch.Tensor | None = None,
        focus_query: torch.Tensor | None = None,
        camera_params: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
        style_latent: torch.Tensor | None = None,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Unified forward returning constant [B, 136, d_model] visual tokens."""
        if images is None:
            B = batch_size or (focus_query.shape[0] if focus_query is not None else 1)
            device = focus_query.device if focus_query is not None else self.no_image_tokens.device
            return self.forward_no_image(B, device, style_latent=style_latent)

        pyramid = self.encode_pyramid(images)
        B = pyramid.global_tokens.shape[0]
        if focus_query is None:
            focus_query = torch.zeros(B, self.cfg.d_model, device=images.device, dtype=images.dtype)
        vis_tokens, _ = self.forward_from_pyramid(
            pyramid,
            focus_query=focus_query,
            camera_params=camera_params,
            anchor_uv=anchor_uv,
        )
        return vis_tokens


class Projection2D3DAuxHead(nn.Module):
    """Training-only 2D-3D projection alignment head (removed at inference/ONNX).

    Predicts (u, v) image coordinates and visibility logit for each 3D local part token
    in known-pose views, anchoring vision-3D spatial alignment without pixel reconstruction.
    """

    def __init__(self, d_model: int = 448) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.Linear(256, 3),  # [u, v, vis_logit]
        )

    def forward(self, part_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mlp(part_tokens)
        uv = torch.tanh(out[..., :2])
        vis_logit = out[..., 2]
        return uv, vis_logit
