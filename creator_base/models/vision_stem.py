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


class DropPath(nn.Module):
    """Stochastic depth per sample (identity during eval or when drop_prob == 0)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x * rand.floor() / keep_prob


class ConvNeXtBlock(nn.Module):
    """Standard ConvNeXt block: 7x7 DWConv -> LayerNorm -> 1x1 MLP (4x) -> LayerScale -> DropPath."""

    def __init__(self, dim: int, layer_scale_init: float = 1e-6, drop_path: float = 0.0) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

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
        return residual + self.drop_path(x)


class ConvNeXtPicoBackbone(nn.Module):
    """Pure PyTorch ConvNeXt-Pico pyramid backbone (~8.5M) taking 640x640 RGB images.

    Supports optional `timm` pretrained `convnext_pico` initialization and stochastic depth.

    Outputs:
        feat_40x40: [B, 256, 40, 40] (stride 16, high-resolution detail map)
        feat_20x20: [B, 512, 20, 20] (stride 32, global semantic map)
    """

    def __init__(
        self,
        in_channels: int = 3,
        dims: tuple[int, int, int, int] = (64, 128, 256, 512),
        depths: tuple[int, int, int, int] = (2, 2, 6, 2),
        drop_path_rate: float = 0.0,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.depths = depths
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

        total_blocks = sum(depths)
        dp_rates = (
            torch.linspace(0.0, float(drop_path_rate), total_blocks).tolist()
            if total_blocks > 0
            else []
        )
        cur = 0
        self.stages = nn.ModuleList()
        for i in range(4):
            blocks = [
                ConvNeXtBlock(dims[i], drop_path=dp_rates[cur + j])
                for j in range(depths[i])
            ]
            cur += depths[i]
            self.stages.append(nn.Sequential(*blocks))

        if pretrained:
            self.load_pretrained_timm()

    def load_pretrained_timm(self, model_name: str = "convnext_pico") -> int:
        """Load pretrained ConvNeXt-Pico weights from `timm` into this ONNX-clean backbone.

        Returns the number of parameter tensors successfully loaded.
        """
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "Loading pretrained ConvNeXt-Pico requires `timm` (`pip install timm`)."
            ) from exc

        ref = timm.create_model(model_name, pretrained=True)
        ref_sd = ref.state_dict()
        my_sd = self.state_dict()

        # Map timm ConvNeXt keys to our ConvNeXtPicoBackbone keys
        mapped: dict[str, torch.Tensor] = {}
        key_pairs: list[tuple[str, str]] = [
            ("downsample_layers.0.0.weight", "stem.0.weight"),
            ("downsample_layers.0.0.bias", "stem.0.bias"),
            ("downsample_layers.0.1.weight", "stem.1.weight"),
            ("downsample_layers.0.1.bias", "stem.1.bias"),
        ]
        for s_idx in range(1, 4):
            key_pairs.extend(
                [
                    (f"downsample_layers.{s_idx}.0.weight", f"stages.{s_idx}.downsample.0.weight"),
                    (f"downsample_layers.{s_idx}.0.bias", f"stages.{s_idx}.downsample.0.bias"),
                    (f"downsample_layers.{s_idx}.1.weight", f"stages.{s_idx}.downsample.1.weight"),
                    (f"downsample_layers.{s_idx}.1.bias", f"stages.{s_idx}.downsample.1.bias"),
                ]
            )
        for s_idx in range(4):
            for b_idx in range(self.depths[s_idx]):
                dst_p = f"stages.{s_idx}.{b_idx}"
                src_p = f"stages.{s_idx}.blocks.{b_idx}"
                key_pairs.extend(
                    [
                        (f"{dst_p}.dwconv.weight", f"{src_p}.conv_dw.weight"),
                        (f"{dst_p}.dwconv.bias", f"{src_p}.conv_dw.bias"),
                        (f"{dst_p}.norm.weight", f"{src_p}.norm.weight"),
                        (f"{dst_p}.norm.bias", f"{src_p}.norm.bias"),
                        (f"{dst_p}.pwconv1.weight", f"{src_p}.mlp.fc1.weight"),
                        (f"{dst_p}.pwconv1.bias", f"{src_p}.mlp.fc1.bias"),
                        (f"{dst_p}.pwconv2.weight", f"{src_p}.mlp.fc2.weight"),
                        (f"{dst_p}.pwconv2.bias", f"{src_p}.mlp.fc2.bias"),
                        (f"{dst_p}.gamma", f"{src_p}.gamma"),
                    ]
                )

        loaded = 0
        for dst_k, src_k in key_pairs:
            if dst_k in my_sd and src_k in ref_sd and my_sd[dst_k].shape == ref_sd[src_k].shape:
                mapped[dst_k] = ref_sd[src_k]
                loaded += 1
        self.load_state_dict(mapped, strict=False)
        return loaded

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


def _make_symmetric_grid(rows: int, cols: int, span: float = 0.22) -> torch.Tensor:
    """Build a centered symmetric 2D sampling grid [1, rows*cols, 2] covering [-span, +span]^2."""
    ys = torch.linspace(-span, span, rows) if rows > 1 else torch.zeros(1)
    xs = torch.linspace(-span, span, cols) if cols > 1 else torch.zeros(1)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1).reshape(1, rows * cols, 2)


class PoseFreeDeformableFoveation(nn.Module):
    """Pose-Free Deformable High-Res Foveation sampling up to 36 tokens from 40x40 pyramid.

    Fixes multi-view & dual-stream sampling:
      - Never averages 40x40 feature maps across different camera views before grid_sample.
      - Single view (V=1): samples symmetric 6x6 (36) or full-coverage 3x6 (18) grid.
      - Multi-view (V>1): samples each view independently with its own camera token & anchor_uv
        (e.g. V=4 -> 4 x 3x3 = 36 crisp per-view tokens, or view-attention fused when n_out % V != 0).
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

        # Symmetric full-coverage base grids: 6x6 (36), 3x6 (18 dual-stream), 3x3 (9 per view for 4-view)
        grid_side = int(round(n_fov ** 0.5))
        self.register_buffer("base_grid", _make_symmetric_grid(grid_side, grid_side), persistent=False)
        self.register_buffer("base_grid_dual", _make_symmetric_grid(3, 6), persistent=False)
        self.register_buffer("base_grid_per_view", _make_symmetric_grid(3, 3), persistent=False)

        # Predicts per-sample 2D offsets (du, dv) conditioned on [focus_query, cam_token]
        self.offset_mlp = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, n_fov * 2),
        )
        # Learned per-view attention score when fusing views (n_out % V != 0)
        self.view_gate = nn.Linear(d * 2, 1)
        self.fovea_pos_proj = nn.Linear(2, d)
        self.out_norm = RMSNorm(d)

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
        if camera_params.ndim == 2:
            camera_params = camera_params.unsqueeze(1).expand(-1, num_views, -1)
        return self.cam_proj(camera_params)

    def _get_base_grid(self, n_pts: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if n_pts == self.cfg.num_fovea_tokens:
            return self.base_grid.to(device=device, dtype=dtype)
        if n_pts == 18:
            return self.base_grid_dual.to(device=device, dtype=dtype)
        if n_pts == 9:
            return self.base_grid_per_view.to(device=device, dtype=dtype)
        rows = max(1, int(round(n_pts ** 0.5)))
        cols = max(1, (n_pts + rows - 1) // rows)
        return _make_symmetric_grid(rows, cols).to(device=device, dtype=dtype)[:, :n_pts, :]

    def _sample_single_view(
        self,
        fmap: torch.Tensor,
        focus_query: torch.Tensor,
        cam_tok: torch.Tensor,
        anchor_uv: torch.Tensor | None,
        n_pts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run deformable bilinear sampling on a single view feature map [B, d, H, W]."""
        B, d, _, _ = fmap.shape
        cond = torch.cat([focus_query, cam_tok], dim=-1)  # [B, 2d]
        raw_offsets = torch.tanh(self.offset_mlp(cond)).view(B, self.cfg.num_fovea_tokens, 2) * 0.35
        offsets = raw_offsets[:, :n_pts, :]

        base = self._get_base_grid(n_pts, fmap.device, fmap.dtype)
        if anchor_uv is not None:
            anchor = anchor_uv.unsqueeze(1)
        else:
            anchor = torch.zeros(B, 1, 2, device=fmap.device, dtype=fmap.dtype)

        uv = torch.clamp(anchor + base + offsets, -1.0, 1.0)
        grid = uv.unsqueeze(2)  # [B, n_pts, 1, 2]
        sampled = F.grid_sample(
            fmap,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # [B, d, n_pts, 1]
        tokens = sampled.squeeze(-1).transpose(1, 2)  # [B, n_pts, d]
        tokens = self.out_norm(tokens + self.fovea_pos_proj(uv) + cam_tok.unsqueeze(1))
        return tokens, uv

    def forward(
        self,
        feat_40x40: torch.Tensor,
        focus_query: torch.Tensor,
        camera_params: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
        num_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample high-resolution foveation tokens from 40x40 feature map(s).

        Args:
            feat_40x40:    [B, V, d_model, 40, 40]
            focus_query:   [B, d_model] current 3D focus representation
            camera_params: optional [B, V, 16] or [B, 16] known extrinsics/intrinsics
            anchor_uv:     optional [B, 2] or [B, V, 2] known 3D->2D projected anchor in [-1, 1]
            num_tokens:    number of foveation tokens to output (default 36, or 18 for dual-stream)

        Returns:
            fovea_tokens: [B, num_tokens, d_model]
            sample_uv:    [B, num_tokens, 2] sampled normalized coordinates in [-1, 1]
        """
        B, V, _, _, _ = feat_40x40.shape
        n_out = num_tokens or self.cfg.num_fovea_tokens
        cam_tokens = self.encode_camera(B, V, feat_40x40.device, camera_params)  # [B, V, d]

        if V == 1:
            anc0 = anchor_uv[:, 0] if (anchor_uv is not None and anchor_uv.ndim == 3) else anchor_uv
            return self._sample_single_view(feat_40x40[:, 0], focus_query, cam_tokens[:, 0], anc0, n_out)

        # Multi-view (V > 1): sample EACH view independently (never pixel-average across cameras!)
        if n_out % V == 0:
            per_view = n_out // V
            tok_list: list[torch.Tensor] = []
            uv_list: list[torch.Tensor] = []
            for v in range(V):
                anc_v = anchor_uv[:, v] if (anchor_uv is not None and anchor_uv.ndim == 3) else anchor_uv
                tv, uvv = self._sample_single_view(
                    feat_40x40[:, v], focus_query, cam_tokens[:, v], anc_v, per_view
                )
                tok_list.append(tv)
                uv_list.append(uvv)
            return torch.cat(tok_list, dim=1), torch.cat(uv_list, dim=1)

        # General multi-view budget (e.g. dual-stream V=4, n_out=18): sample independently then view-attend
        per_view_toks: list[torch.Tensor] = []
        per_view_uvs: list[torch.Tensor] = []
        view_logits: list[torch.Tensor] = []
        for v in range(V):
            anc_v = anchor_uv[:, v] if (anchor_uv is not None and anchor_uv.ndim == 3) else anchor_uv
            tv, uvv = self._sample_single_view(
                feat_40x40[:, v], focus_query, cam_tokens[:, v], anc_v, n_out
            )
            per_view_toks.append(tv)
            per_view_uvs.append(uvv)
            view_logits.append(self.view_gate(torch.cat([focus_query, cam_tokens[:, v]], dim=-1)))

        weights = F.softmax(torch.cat(view_logits, dim=-1), dim=-1)  # [B, V]
        stacked_toks = torch.stack(per_view_toks, dim=1)  # [B, V, n_out, d]
        stacked_uvs = torch.stack(per_view_uvs, dim=1)    # [B, V, n_out, 2]
        fused_toks = (stacked_toks * weights[:, :, None, None]).sum(dim=1)
        fused_uvs = (stacked_uvs * weights[:, :, None, None]).sum(dim=1)
        return self.out_norm(fused_toks), fused_uvs


class VisionStem(nn.Module):
    """Module 2: Native 640x640 VisionStem (~10.0M total, no pixel reconstruction head).

    Produces a constant 136 visual tokens across all operating modes:
      1. Single wild reference image:   100 global (10x10) + 36 fovea (6x6) = 136
      2. 4-view real-time inspection:   4x25=100 global    + 4x9=36 fovea   = 136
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
            drop_path_rate=c.drop_path_rate,
            pretrained=c.pretrained,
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

    @staticmethod
    def _pool_2d(feat: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
        """ONNX-friendly 2D average pooling (uses static F.avg_pool2d when divisible)."""
        H, W = int(feat.shape[-2]), int(feat.shape[-1])
        if H % out_h == 0 and W % out_w == 0:
            kh, kw = H // out_h, W // out_w
            return F.avg_pool2d(feat, kernel_size=(kh, kw), stride=(kh, kw))
        return F.adaptive_avg_pool2d(feat, (out_h, out_w))

    def _pool_global_tokens(self, p20: torch.Tensor, target_tokens: int = 100) -> torch.Tensor:
        """Pool 20x20 pyramid across V views into a fixed number of global tokens (100 or 50)."""
        B, V, d, _, _ = p20.shape
        if target_tokens == 100:
            if V == 1:
                pooled = self._pool_2d(p20[:, 0], 10, 10)  # [B, d, 10, 10]
                toks = pooled.flatten(2).transpose(1, 2)  # [B, 100, d]
                return toks + self.global_pos_emb
            # Multi-view (e.g. V=4 -> 4 * (5x5) = 100 tokens)
            per_view_side = max(1, int(round((target_tokens / V) ** 0.5)))
            view_toks = []
            for v in range(V):
                pv = self._pool_2d(p20[:, v], per_view_side, per_view_side)
                tv = pv.flatten(2).transpose(1, 2) + self.view_type_emb[v % 4]
                view_toks.append(tv)
            toks = torch.cat(view_toks, dim=1)
            if toks.shape[1] != target_tokens:
                toks = F.interpolate(
                    toks.transpose(1, 2), size=target_tokens, mode="linear", align_corners=False
                ).transpose(1, 2)
            return toks + self.global_pos_emb
        else:
            # Dual-stream half-budget (50 tokens per stream: 5x10 pool for V=1, per-view for V>1)
            if V == 1:
                pooled = self._pool_2d(p20[:, 0], 5, 10)  # [B, d, 5, 10]
                toks = pooled.flatten(2).transpose(1, 2)  # [B, 50, d]
                return toks + self.global_pos_emb[:, :target_tokens, :]
            view_toks = []
            for v in range(V):
                pv = self._pool_2d(p20[:, v], 4, 4)  # 16 per view -> interpolate to target_tokens
                tv = pv.flatten(2).transpose(1, 2) + self.view_type_emb[v % 4]
                view_toks.append(tv)
            toks = torch.cat(view_toks, dim=1)
            if toks.shape[1] != target_tokens:
                toks = F.interpolate(
                    toks.transpose(1, 2), size=target_tokens, mode="linear", align_corners=False
                ).transpose(1, 2)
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
        current_anchor_uv: torch.Tensor | None = None,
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
            anchor_uv=current_anchor_uv if current_anchor_uv is not None else anchor_uv,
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
    """Training-only 2D-3D projection & coarse camera pose head (removed at inference/ONNX).

    Predicts (u, v) image coordinates and visibility logit for each 3D local part token
    in known-pose views, anchoring vision-3D spatial alignment without pixel reconstruction.
    """

    def __init__(self, d_model: int = 448, camera_param_dim: int = 16) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.Linear(256, 3),  # [u, v, vis_logit]
        )
        self.coarse_pose_head = nn.Linear(d_model, camera_param_dim)

    def forward(self, part_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mlp(part_tokens)
        uv = torch.tanh(out[..., :2])
        vis_logit = out[..., 2]
        return uv, vis_logit

    def predict_coarse_camera(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        """Predict coarse 16D camera parameters from global visual tokens."""
        return self.coarse_pose_head(vision_tokens.mean(dim=1))
