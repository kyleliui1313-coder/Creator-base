"""Module 2: Native 640x640 VisionStem (~10.0M) with ConvNeXt-Pico & Pose-Free Foveation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from creator_base.config import VisionStemConfig
from creator_base.models.layers import RMSNorm
from creator_base.vision.renderer import compute_plucker_rays_torch, project_points_to_ndc_torch


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for ConvNeXt feature maps [B, C, H, W] (ONNX friendly)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        mean = x_f.mean(dim=1, keepdim=True)
        var = (x_f - mean).pow(2).mean(dim=1, keepdim=True)
        normed = ((x_f - mean) * torch.rsqrt(var + self.eps)).to(dtype=x.dtype)
        return normed * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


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

    Supports optional `timm` pretrained `convnext_pico` initialization, offline state-dict
    loading, per-block gradient checkpointing (cuts 640x640 activation VRAM by ~7.7x),
    and stochastic depth.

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
        self._frozen_stages: int = 0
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

    def _map_timm_state_dict(self, ref_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Map a timm `convnext_pico` state_dict (linear or 1x1 conv_mlp) onto this backbone."""
        my_sd = self.state_dict()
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

        mapped: dict[str, torch.Tensor] = {}
        for dst_k, src_k in key_pairs:
            if dst_k not in my_sd or src_k not in ref_sd:
                continue
            dst_t = my_sd[dst_k]
            src_t = ref_sd[src_k]
            # timm's convnext_pico uses conv_mlp=True (4D [out, in, 1, 1] Conv2d); squeeze to 2D Linear
            if src_t.ndim == 4 and src_t.shape[2:] == (1, 1) and dst_t.ndim == 2:
                src_t = src_t.squeeze(-1).squeeze(-1)
            if dst_t.shape == src_t.shape:
                mapped[dst_k] = src_t
        return mapped

    def load_pretrained_state_dict(
        self,
        ref_sd: dict[str, torch.Tensor],
        strict_complete: bool = True,
    ) -> int:
        """Load pretrained ConvNeXt-Pico weights from a timm or native state_dict.

        Raises RuntimeError when `strict_complete=True` and any backbone tensor is missing,
        preventing silent partial-load bugs (e.g., 4D conv_mlp vs 2D Linear mismatch).
        """
        my_sd = self.state_dict()
        # Accept either already-native keys or timm-formatted keys
        if all(k in ref_sd and ref_sd[k].shape == my_sd[k].shape for k in my_sd):
            mapped = {k: ref_sd[k] for k in my_sd}
        else:
            mapped = self._map_timm_state_dict(ref_sd)

        if strict_complete and len(mapped) != len(my_sd):
            missing = sorted(set(my_sd.keys()) - set(mapped.keys()))
            raise RuntimeError(
                f"ConvNeXtPicoBackbone pretrained load incomplete: matched {len(mapped)}/{len(my_sd)} "
                f"tensors (first missing: {missing[:6]})."
            )
        self.load_state_dict(mapped, strict=False)
        return len(mapped)

    def load_pretrained_timm(
        self,
        model_name: str = "convnext_pico",
        weights_path: str | None = None,
        strict_complete: bool = True,
    ) -> int:
        """Load pretrained ConvNeXt-Pico weights from `timm` or a local `.pt`/`.safetensors` file.

        Returns the exact number of parameter tensors loaded (124 for ConvNeXt-Pico).
        """
        if weights_path is not None:
            path_str = str(weights_path)
            if path_str.endswith(".safetensors"):
                from safetensors.torch import load_file

                raw = load_file(path_str)
            else:
                raw = torch.load(path_str, map_location="cpu", weights_only=False)
            if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
                raw = raw["state_dict"]
            elif isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
                raw = raw["model"]
            return self.load_pretrained_state_dict(raw, strict_complete=strict_complete)

        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "Loading pretrained ConvNeXt-Pico requires `timm` (`pip install timm`) or a local `weights_path`."
            ) from exc

        ref = timm.create_model(model_name, pretrained=True)
        return self.load_pretrained_state_dict(ref.state_dict(), strict_complete=strict_complete)

    def freeze_shallow(self, num_stages: int = 2) -> None:
        """Freeze early conv stages during Stage 2 warmup and keep them in eval mode."""
        self._frozen_stages = max(0, min(int(num_stages), 4))
        for i in range(self._frozen_stages):
            for p in self.downsample_layers[i].parameters():
                p.requires_grad = False
            for p in self.stages[i].parameters():
                p.requires_grad = False
            self.downsample_layers[i].eval()
            self.stages[i].eval()

    def unfreeze_all(self) -> None:
        self._frozen_stages = 0
        for p in self.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._frozen_stages > 0:
            for i in range(self._frozen_stages):
                self.downsample_layers[i].eval()
                self.stages[i].eval()
        return self

    def forward(
        self,
        x: torch.Tensor,
        gradient_checkpointing: bool = False,
        return_80x80: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        # x: [B, 3, 640, 640]
        feat_80x80 = x
        feat_40x40 = x
        use_gc = bool(gradient_checkpointing and self.training)
        for i in range(4):
            ds = self.downsample_layers[i]
            if use_gc and x.requires_grad and any(p.requires_grad for p in ds.parameters()):
                x = torch.utils.checkpoint.checkpoint(ds, x, use_reentrant=False)
            else:
                x = ds(x)
            for blk in self.stages[i]:
                if use_gc and (x.requires_grad or any(p.requires_grad for p in blk.parameters())):
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
            if i == 1:
                feat_80x80 = x  # [B, 128, 80, 80] (stride 8, sharp stud/seam edges)
            elif i == 2:
                feat_40x40 = x  # [B, 256, 40, 40] (stride 16, high-res detail)
        feat_20x20 = x          # [B, 512, 20, 20] (stride 32, global semantics)
        if return_80x80:
            return feat_80x80, feat_40x40, feat_20x20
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

        # Symmetric base grids:
        #   - local grids (span=0.22) when `anchor_uv` is explicitly given
        #   - full-coverage grids (span=0.72) when `anchor_uv is None` so border pixels are reachable
        grid_side = int(round(n_fov ** 0.5))
        self.register_buffer("base_grid", _make_symmetric_grid(grid_side, grid_side, span=0.22), persistent=False)
        self.register_buffer("base_grid_dual", _make_symmetric_grid(3, 6, span=0.22), persistent=False)
        self.register_buffer("base_grid_per_view", _make_symmetric_grid(3, 3, span=0.22), persistent=False)
        self.register_buffer("base_grid_full", _make_symmetric_grid(grid_side, grid_side, span=0.72), persistent=False)
        self.register_buffer("base_grid_dual_full", _make_symmetric_grid(3, 6, span=0.72), persistent=False)
        self.register_buffer("base_grid_per_view_full", _make_symmetric_grid(3, 3, span=0.72), persistent=False)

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
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Encode camera parameters [B, V, 16] or return learnable wild Camera Token [B, V, d]."""
        if camera_params is None:
            tok = self.wild_camera_token.expand(batch_size, num_views, -1).to(device=device)
            return tok.to(dtype=dtype) if dtype is not None else tok
        if camera_params.ndim == 2:
            camera_params = camera_params.unsqueeze(1).expand(-1, num_views, -1)
        cam_in = camera_params.to(device=device, dtype=self.cam_proj[0].weight.dtype)
        tok = self.cam_proj(cam_in)
        is_wild = cam_in.abs().sum(dim=-1, keepdim=True) < 1e-6
        wild = self.wild_camera_token.expand(batch_size, num_views, -1).to(device=device, dtype=tok.dtype)
        tok = torch.where(is_wild, wild, tok)
        return tok.to(dtype=dtype) if dtype is not None else tok

    def _get_base_grid(
        self,
        n_pts: int,
        device: torch.device,
        dtype: torch.dtype,
        full_coverage: bool = False,
    ) -> torch.Tensor:
        if full_coverage:
            if n_pts == self.cfg.num_fovea_tokens:
                return self.base_grid_full.to(device=device, dtype=dtype)
            if n_pts == 18:
                return self.base_grid_dual_full.to(device=device, dtype=dtype)
            if n_pts == 9:
                return self.base_grid_per_view_full.to(device=device, dtype=dtype)
            rows = max(1, int(round(n_pts ** 0.5)))
            cols = max(1, (n_pts + rows - 1) // rows)
            return _make_symmetric_grid(rows, cols, span=0.72).to(device=device, dtype=dtype)[:, :n_pts, :]

        if n_pts == self.cfg.num_fovea_tokens:
            return self.base_grid.to(device=device, dtype=dtype)
        if n_pts == 18:
            return self.base_grid_dual.to(device=device, dtype=dtype)
        if n_pts == 9:
            return self.base_grid_per_view.to(device=device, dtype=dtype)
        rows = max(1, int(round(n_pts ** 0.5)))
        cols = max(1, (n_pts + rows - 1) // rows)
        return _make_symmetric_grid(rows, cols, span=0.22).to(device=device, dtype=dtype)[:, :n_pts, :]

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
        fq = focus_query.to(device=fmap.device, dtype=fmap.dtype)
        ct = cam_tok.to(device=fmap.device, dtype=fmap.dtype)
        cond = torch.cat([fq, ct], dim=-1)  # [B, 2d]
        raw_tanh = torch.tanh(self.offset_mlp(cond)).view(B, self.cfg.num_fovea_tokens, 2)[:, :n_pts, :]

        base_local = self._get_base_grid(n_pts, fmap.device, fmap.dtype, full_coverage=False)
        base_full = self._get_base_grid(n_pts, fmap.device, fmap.dtype, full_coverage=True)
        if anchor_uv is None:
            anchor = torch.zeros(B, 1, 2, device=fmap.device, dtype=fmap.dtype)
            base = base_full
            offsets = (raw_tanh * 0.28).to(dtype=fmap.dtype)
        else:
            # Valid anchors lie in [-1, 1]; sentinel |u| > 1.5 or |v| > 1.5 selects pose-free
            # full-coverage mode dynamically even inside exported ONNX graphs!
            anc_raw = anchor_uv.to(device=fmap.device, dtype=fmap.dtype).unsqueeze(1)  # [B, 1, 2]
            is_unanchored = anc_raw.abs().amax(dim=-1, keepdim=True) > 1.5  # [B, 1, 1]
            anchor = torch.where(is_unanchored, torch.zeros_like(anc_raw), anc_raw)
            base = torch.where(is_unanchored, base_full, base_local)
            scale = torch.where(
                is_unanchored,
                torch.full_like(anc_raw[:, :, :1], 0.28),
                torch.full_like(anc_raw[:, :, :1], 0.35),
            )
            offsets = (raw_tanh * scale).to(dtype=fmap.dtype)

        uv = torch.clamp(anchor + base + offsets, -1.0, 1.0)
        grid = uv.unsqueeze(2).to(device=fmap.device, dtype=fmap.dtype)  # [B, n_pts, 1, 2]
        sampled = F.grid_sample(
            fmap,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # [B, d, n_pts, 1]
        tokens = sampled.squeeze(-1).transpose(1, 2)  # [B, n_pts, d]
        tokens = self.out_norm(tokens + self.fovea_pos_proj(uv).to(dtype=tokens.dtype) + ct.unsqueeze(1))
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
        cam_tokens = self.encode_camera(
            B, V, feat_40x40.device, camera_params, dtype=feat_40x40.dtype
        )  # [B, V, d]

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
        fq = focus_query.to(device=feat_40x40.device, dtype=feat_40x40.dtype)
        per_view_toks: list[torch.Tensor] = []
        per_view_uvs: list[torch.Tensor] = []
        view_logits: list[torch.Tensor] = []
        for v in range(V):
            anc_v = anchor_uv[:, v] if (anchor_uv is not None and anchor_uv.ndim == 3) else anchor_uv
            tv, uvv = self._sample_single_view(
                feat_40x40[:, v], fq, cam_tokens[:, v], anc_v, n_out
            )
            per_view_toks.append(tv)
            per_view_uvs.append(uvv)
            view_logits.append(self.view_gate(torch.cat([fq, cam_tokens[:, v]], dim=-1)))

        weights = F.softmax(torch.cat(view_logits, dim=-1), dim=-1)  # [B, V]
        stacked_toks = torch.stack(per_view_toks, dim=1)  # [B, V, n_out, d]
        stacked_uvs = torch.stack(per_view_uvs, dim=1)    # [B, V, n_out, 2]
        fused_toks = (stacked_toks * weights[:, :, None, None]).sum(dim=1)
        fused_uvs = (stacked_uvs * weights[:, :, None, None]).sum(dim=1)
        return self.out_norm(fused_toks), fused_uvs


class CrossViewTokenAttention(nn.Module):
    """Lightweight QK-Norm Plücker-conditioned cross-view/global self-attention over visual tokens.

    Allows Plücker-ray-tagged tokens across views (e.g. V=4 x 25 = 100 tokens) to exchange
    cross-view information before entering the Assembly Backbone (without hard epipolar masking).
    Zero-initialized `out_proj` preserves exact step-0 identity for legacy checkpoints.
    """

    def __init__(self, d_model: int = 448, d_inner: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        if d_inner % n_heads != 0:
            raise ValueError(f"d_inner ({d_inner}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.d_inner = int(d_inner)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_inner // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm = RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_inner, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).split(self.d_inner, dim=-1)
        q = self.q_norm(q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, self.d_inner)
        return x + self.out_proj(out)


class VisionStem(nn.Module):
    """Module 2: Native 640x640 VisionStem (~9.95M total, no pixel reconstruction head).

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
        # Sharp H/8 (80x80) stud/seam edge fusion into 40x40 pyramid (zero-init residual)
        self.edge_80_to_40 = nn.Sequential(
            nn.Conv2d(
                c.dims[1], c.dims[1], kernel_size=3, stride=2, padding=1, groups=c.dims[1], bias=False
            ),
            LayerNorm2d(c.dims[1]),
            nn.Conv2d(c.dims[1], c.d_model, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.edge_80_to_40[2].weight)

        self.proj_20x20 = nn.Sequential(
            nn.Conv2d(c.dims[3], c.d_model, kernel_size=1, bias=False),
            LayerNorm2d(c.d_model),
        )

        # Learned 2D positional embedding for 10x10 global tokens
        self.global_pos_emb = nn.Parameter(torch.randn(1, c.num_global_tokens, c.d_model) * 0.02)
        self.view_type_emb = nn.Parameter(torch.randn(4, c.d_model) * 0.02)
        self.stream_type_emb = nn.Parameter(torch.randn(2, c.d_model) * 0.02)  # 0=target, 1=current

        # Per-patch 6D world-space Plücker ray projection + cross-view epipolar attention (zero-init)
        self.plucker_proj = nn.Linear(6, c.d_model, bias=False)
        nn.init.zeros_(self.plucker_proj.weight)
        self.cross_view_attn = CrossViewTokenAttention(d_model=c.d_model, d_inner=128, n_heads=4)

        # No-image blind-box placeholder + style modulation
        self.no_image_tokens = nn.Parameter(torch.randn(1, c.total_vision_tokens, c.d_model) * 0.02)
        self.style_proj = nn.Linear(c.style_dim, c.d_model)

        # Pose-Free Deformable High-Res Foveation
        self.foveation = PoseFreeDeformableFoveation(c)
        self.out_norm = RMSNorm(c.d_model)

    def encode_pyramid(
        self,
        images: torch.Tensor,
        gradient_checkpointing: bool = False,
        chunk_size: int | None = None,
    ) -> CachedVisionPyramid:
        """Run ConvNeXt-Pico ONCE on reference image(s) and cache the feature pyramid.

        Args:
            images: [B, 3, 640, 640] (single view) or [B, V, 3, 640, 640] (multi-view, V=1 or 4).
            gradient_checkpointing: enable per-block activation checkpointing inside ConvNeXt-Pico.
            chunk_size: optional micro-chunk along B*V to lower peak Stage-0 backward transient VRAM.
        """
        if images.ndim == 4:
            images = images.unsqueeze(1)
        B, V, C, H, W = images.shape
        flat = images.reshape(B * V, C, H, W)
        if chunk_size is not None and int(chunk_size) > 0 and flat.shape[0] > int(chunk_size):
            p40_chunks: list[torch.Tensor] = []
            f20_chunks: list[torch.Tensor] = []
            for start in range(0, flat.shape[0], int(chunk_size)):
                c80, c40, c20 = self.backbone(
                    flat[start : start + int(chunk_size)],
                    gradient_checkpointing=gradient_checkpointing,
                    return_80x80=True,
                )
                p40_chunks.append(self.proj_40x40(c40) + self.edge_80_to_40(c80))
                f20_chunks.append(c20)
            p40_flat = torch.cat(p40_chunks, dim=0)
            f20 = torch.cat(f20_chunks, dim=0)
        else:
            f80, f40, f20 = self.backbone(
                flat, gradient_checkpointing=gradient_checkpointing, return_80x80=True
            )
            p40_flat = self.proj_40x40(f40) + self.edge_80_to_40(f80)
        p40 = p40_flat.view(B, V, self.cfg.d_model, p40_flat.shape[-2], p40_flat.shape[-1])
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

    def _compute_global_plucker(
        self,
        num_tokens: int,
        num_views: int,
        camera_params: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute per-token 6D Plücker rays matching `_pool_global_tokens` spatial layout."""
        N = int(num_tokens)
        V = int(num_views)
        if V == 1:
            grid_h, grid_w = (5, 10) if N == 50 else (10, 10)
            rays = compute_plucker_rays_torch(camera_params, grid_h, grid_w)[:, 0]  # [B, gh*gw, 6]
        else:
            side = max(1, int(round((N / V) ** 0.5))) if N == self.cfg.num_global_tokens else 4
            rays = compute_plucker_rays_torch(camera_params, side, side).flatten(1, 2)  # [B, V*side*side, 6]
        if rays.shape[1] != N:
            rays = F.interpolate(
                rays.transpose(1, 2), size=N, mode="linear", align_corners=False
            ).transpose(1, 2)
        return rays.to(dtype=dtype)

    def inject_camera_into_global(
        self,
        global_tokens: torch.Tensor,
        num_views: int,
        camera_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Condition global visual tokens on camera tokens, 6D Plücker rays, and cross-view attention."""
        B, N, d = global_tokens.shape
        cam_tokens = self.foveation.encode_camera(
            B, num_views, global_tokens.device, camera_params, dtype=global_tokens.dtype
        )  # [B, V, d]
        if num_views == 1:
            x = global_tokens + cam_tokens[:, 0:1, :]
        elif N % num_views == 0:
            per_v = N // num_views
            cam_exp = cam_tokens.unsqueeze(2).expand(B, num_views, per_v, d).reshape(B, N, d)
            x = global_tokens + cam_exp
        else:
            x = global_tokens + cam_tokens.mean(dim=1, keepdim=True)

        if camera_params is not None:
            cam_in = camera_params.to(device=global_tokens.device)
            if cam_in.ndim == 2:
                cam_in = cam_in.unsqueeze(1).expand(-1, num_views, -1)
            rays = self._compute_global_plucker(N, num_views, cam_in, dtype=x.dtype)
            x = x + self.plucker_proj(rays)

        return self.cross_view_attn(x)

    def forward_from_pyramid(
        self,
        pyramid: CachedVisionPyramid,
        focus_query: torch.Tensor,
        camera_params: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble constant 136 visual tokens from a cached pyramid (fast per-step path)."""
        V = int(pyramid.feat_40x40.shape[1])
        global_cam = self.inject_camera_into_global(
            pyramid.global_tokens, num_views=V, camera_params=camera_params
        )
        fovea_tokens, uv = self.foveation(
            pyramid.feat_40x40,
            focus_query=focus_query,
            camera_params=camera_params,
            anchor_uv=anchor_uv,
            num_tokens=self.cfg.num_fovea_tokens,
        )
        vis_tokens = torch.cat([global_cam, fovea_tokens], dim=1)  # [B, 136, d]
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
        V_tgt = int(target_pyramid.feat_40x40.shape[1])
        V_cur = int(current_pyramid.feat_40x40.shape[1])
        g_tgt = self.inject_camera_into_global(
            self._pool_global_tokens(target_pyramid.feat_20x20, target_tokens=self.cfg.num_dual_global_tokens),
            num_views=V_tgt,
            camera_params=target_cam,
        )
        g_cur = self.inject_camera_into_global(
            self._pool_global_tokens(current_pyramid.feat_20x20, target_tokens=self.cfg.num_dual_global_tokens),
            num_views=V_cur,
            camera_params=current_cam,
        )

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
        gradient_checkpointing: bool = False,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Unified forward returning constant [B, 136, d_model] visual tokens."""
        if images is None:
            B = batch_size or (focus_query.shape[0] if focus_query is not None else 1)
            device = focus_query.device if focus_query is not None else self.no_image_tokens.device
            return self.forward_no_image(B, device, style_latent=style_latent)

        pyramid = self.encode_pyramid(
            images,
            gradient_checkpointing=gradient_checkpointing,
            chunk_size=chunk_size,
        )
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

    def lift_local_features_from_pyramid(
        self,
        feat_40x40: torch.Tensor,
        local_pos_mm: torch.Tensor,
        camera_params: torch.Tensor,
        local_mask: torch.Tensor | None = None,
        image_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Explicit 3D->2D high-res feature lifting: project each local 3D part onto 40x40 feature maps.

        Args:
            feat_40x40:    [B, V, d_model, 40, 40] high-res ConvNeXt pyramid feature maps
            local_pos_mm:  [B, L, 3] world 3D coordinates of placed local parts in mm
            camera_params: [B, 16] or [B, V, 16] known camera extrinsics/intrinsics
            local_mask:    optional [B, L] bool mask (True = valid placed part)
            image_size:    square render resolution (defaults to `self.cfg.image_size`)

        Returns:
            lifted_feat: [B, L, d_model] depth-weighted multi-view sampled 2D visual features
            valid_mask:  [B, L] bool mask (False for padded slots, wild cameras, or out-of-view parts)
        """
        B, V, d, _, _ = feat_40x40.shape
        L = int(local_pos_mm.shape[1])
        if L == 0:
            return (
                feat_40x40.new_zeros(B, 0, d),
                torch.zeros(B, 0, dtype=torch.bool, device=feat_40x40.device),
            )

        res = int(image_size if image_size is not None else self.cfg.image_size)
        uv, in_view, depth_mm = project_points_to_ndc_torch(
            local_pos_mm, camera_params, image_size=res
        )  # uv: [B, V_cam, L, 2], in_view: [B, V_cam, L], depth_mm: [B, V_cam, L]
        if uv.shape[1] != V:
            if uv.shape[1] == 1:
                uv = uv.expand(B, V, L, 2)
                in_view = in_view.expand(B, V, L)
                depth_mm = depth_mm.expand(B, V, L)
            else:
                v_min = min(int(uv.shape[1]), V)
                uv = uv[:, :v_min]
                in_view = in_view[:, :v_min]
                depth_mm = depth_mm[:, :v_min]
                feat_40x40 = feat_40x40[:, :v_min]
                V = v_min

        # Sample each view's 40x40 high-res feature map at exact projected part coordinates
        per_view_feats: list[torch.Tensor] = []
        for v in range(V):
            grid_v = uv[:, v].unsqueeze(2).to(device=feat_40x40.device, dtype=feat_40x40.dtype)  # [B, L, 1, 2]
            samp_v = F.grid_sample(
                feat_40x40[:, v],
                grid_v,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(-1).transpose(1, 2)  # [B, L, d]
            per_view_feats.append(samp_v)

        stacked = torch.stack(per_view_feats, dim=1)  # [B, V, L, d]
        # Inverse-depth weighting prioritizes closer views with sharper visibility / less occlusion
        w_raw = in_view.to(device=stacked.device, dtype=torch.float32) / depth_mm.to(
            device=stacked.device, dtype=torch.float32
        ).clamp_min(10.0)  # [B, V, L]
        w_sum = w_raw.sum(dim=1, keepdim=True)  # [B, 1, L]
        has_any_view = (w_sum.squeeze(1) > 0.0)  # [B, L]
        w_norm = (w_raw / w_sum.clamp_min(1e-8)).to(dtype=stacked.dtype)  # [B, V, L]

        lifted = (stacked * w_norm.unsqueeze(-1)).sum(dim=1)  # [B, L, d]
        valid = has_any_view
        if local_mask is not None:
            valid = valid & local_mask.to(device=valid.device, dtype=torch.bool)
        lifted = lifted * valid.to(dtype=lifted.dtype).unsqueeze(-1)
        return lifted, valid


@dataclass
class PureVisionAuxOutput:
    """Outputs of training-only non-cheatable pure-vision auxiliary heads (0 inference params)."""

    bow_logits: torch.Tensor | None   # [B, V_vocab] multi-label part bag-of-words logits
    color_hist_logits: torch.Tensor   # [B, 8] global 8-class color distribution logits
    bbox_extents_scaled: torch.Tensor # [B, 3] predicted [max(dx,dz), min(dx,dz), dy] / 50mm


class PureVisionAuxHeads(nn.Module):
    """Training-only non-cheatable pure-vision heads conditioned STRICTLY on `vision_tokens`.

    Never receives any 3D prefix (`local_tokens` / `local_pos_mm`), forcing `VisionStem`
    to genuinely encode part inventory, color distribution, and physical 3D assembly scale.
    Excluded from inference & ONNX export (0 inference parameters).
    """

    def __init__(self, d_model: int = 448, num_color_roles: int = 8) -> None:
        super().__init__()
        self.pool_norm = RMSNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            RMSNorm(d_model),
        )
        # 1) Open-vocab Part Bag-of-Words via cosine alignment with Mesh2Token `e_vocab`
        self.bow_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.bow_log_temp = nn.Parameter(torch.tensor(math.log(10.0)))
        self.bow_bias = nn.Parameter(torch.tensor(-2.0))

        # 2) Global 8-class color histogram head
        self.color_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, num_color_roles),
        )

        # 3) Global yaw-invariant 3D bounding box extents [max(dx,dz), min(dx,dz), dy] / 50mm
        self.bbox_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 3),
        )

    def forward(
        self,
        vision_tokens: torch.Tensor,
        e_vocab: torch.Tensor | None = None,
    ) -> PureVisionAuxOutput:
        h = self.pool_norm(vision_tokens)  # [B, 136, d]
        attn_w = F.softmax(self.pool_gate(h), dim=1)  # [B, 136, 1]
        pooled_attn = (h * attn_w).sum(dim=1)         # [B, d]
        pooled_max = h.amax(dim=1)                    # [B, d]
        vis_global = self.fuse_proj(torch.cat([pooled_attn, pooled_max], dim=-1))  # [B, d]

        bow_logits = None
        if e_vocab is not None and e_vocab.shape[0] > 0:
            q = F.normalize(self.bow_proj(vis_global), p=2, dim=-1, eps=1e-6)
            k = F.normalize(e_vocab.detach().to(device=q.device, dtype=q.dtype), p=2, dim=-1, eps=1e-6)
            scale = self.bow_log_temp.exp().clamp(1.0, 30.0).to(dtype=q.dtype)
            bow_logits = torch.matmul(q, k.transpose(0, 1)) * scale + self.bow_bias.to(dtype=q.dtype)

        color_hist_logits = self.color_head(vis_global)
        bbox_extents_scaled = F.softplus(self.bbox_head(vis_global))
        return PureVisionAuxOutput(
            bow_logits=bow_logits,
            color_hist_logits=color_hist_logits,
            bbox_extents_scaled=bbox_extents_scaled,
        )


class Projection2D3DAuxHead(nn.Module):
    """Training-only 2D-3D projection & coarse camera pose head (removed at inference/ONNX).

    Supports both single-view `forward(part_tokens) -> ([B, L, 2], [B, L])` and multi-view
    camera-conditioned `forward_multiview(part_tokens, cam_tokens) -> ([B, V, L, 2], [B, V, L])`
    so V=4 canonical views receive unambiguous per-view (u, v, visibility) supervision.
    """

    def __init__(self, d_model: int = 448, camera_param_dim: int = 16) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.Linear(256, 3),  # [u, v, vis_logit]
        )
        self.cam_cond_proj = nn.Linear(d_model, d_model)
        self.coarse_pose_head = nn.Linear(d_model, camera_param_dim)

    def forward(self, part_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mlp(part_tokens)
        uv = torch.tanh(out[..., :2])
        vis_logit = out[..., 2]
        return uv, vis_logit

    def forward_multiview(
        self,
        part_tokens: torch.Tensor,
        cam_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict per-view 2D NDC projections `(uv [B, V, L, 2], vis_logit [B, V, L])`."""
        cam_bias = self.cam_cond_proj(cam_tokens).unsqueeze(2)  # [B, V, 1, d]
        fused = part_tokens.unsqueeze(1) + cam_bias              # [B, V, L, d]
        out = self.mlp(fused)
        uv = torch.tanh(out[..., :2])
        vis_logit = out[..., 2]
        return uv, vis_logit

    def predict_coarse_camera(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        """Predict coarse 16D camera parameters from global visual tokens."""
        return self.coarse_pose_head(vision_tokens.mean(dim=1))
