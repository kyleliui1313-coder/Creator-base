"""Module 1: Mesh2Token (~4.2M) open-vocabulary 3D part & folded-subassembly encoder."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from creator_base.config import Mesh2TokenConfig
from creator_base.models.layers import RMSNorm, TransformerBlock


class MultiScaleFourier3D(nn.Module):
    """Deterministic multi-scale 3D Fourier positional encoding (ONNX friendly)."""

    def __init__(self, num_bands: int = 8, max_freq_log2: float = 6.0) -> None:
        super().__init__()
        freqs = 2.0 ** torch.linspace(0.0, max_freq_log2, num_bands) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = 3 * 2 * num_bands

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        # xyz: [..., 3]
        angles = xyz.unsqueeze(-1) * self.freqs  # [..., 3, num_bands]
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        return torch.cat([sin, cos], dim=-1).flatten(start_dim=-2)


@dataclass
class Mesh2TokenOutput:
    """Dual output of Mesh2Token for dynamic vocabulary E_vocab and contact manifolds."""

    e_part: torch.Tensor             # [B, 448] global geometric prototype
    anchor_pos_mm: torch.Tensor      # [B, 16, 3] local contact anchor coordinates (mm)
    anchor_normal: torch.Tensor      # [B, 16, 3] local unit normal / axis vectors
    anchor_type_logits: torch.Tensor # [B, 16, 6] anchor physical role logits
    anchor_feat: torch.Tensor        # [B, 16, 64] local anchor geometric features
    global_latent: torch.Tensor      # [B, 256] internal latent (used by Stage 0 aux heads)


class Mesh2Token(nn.Module):
    """Open 3D part encoder (~4.2M, pure standard ONNX ops).

    Inputs:
        points:      [B, 512, 7]  ([x/50, y/50, z/50, nx, ny, nz, edge_sharpness])
        global_feat: [B, 4]       ([dx/50, dy/50, dz/50, vol_ratio])

    Outputs:
        e_part [B, 448] + 16 local contact anchors {p_m, n_m, type_m, f_m}.
    """

    def __init__(self, cfg: Mesh2TokenConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Mesh2TokenConfig()
        c = self.cfg

        self.fourier = MultiScaleFourier3D(num_bands=c.fourier_num_bands)
        point_in_dim = c.point_feat_dim + self.fourier.out_dim

        # 2-layer point MLP (in -> 512 -> d_mesh=256)
        self.point_mlp = nn.Sequential(
            nn.Linear(point_in_dim, c.point_mlp_hidden),
            nn.SiLU(),
            nn.Linear(c.point_mlp_hidden, c.d_mesh),
            RMSNorm(c.d_mesh),
        )

        self.global_mlp = nn.Sequential(
            nn.Linear(c.global_feat_dim, c.d_mesh),
            nn.SiLU(),
            nn.Linear(c.d_mesh, c.d_mesh),
            RMSNorm(c.d_mesh),
        )

        # 1 global query + 16 local geometric queries
        num_queries = 1 + c.num_anchors
        self.queries = nn.Parameter(torch.randn(1, num_queries, c.d_mesh) * 0.02)

        # Perceiver Cross-Attention: (1 + 16) queries attend to 512 surface points
        self.cross_attn = TransformerBlock(
            dim=c.d_mesh,
            n_heads=c.n_heads,
            d_ff=c.d_ff,
            kv_dim=c.d_mesh,
            dropout=c.dropout,
        )

        # 3 Self-Attention layers among the 17 queries (d=256, 4 heads)
        self.self_attn_layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim=c.d_mesh,
                    n_heads=c.n_heads,
                    d_ff=c.d_ff,
                    dropout=c.dropout,
                )
                for _ in range(c.num_self_attn_layers)
            ]
        )
        self.final_norm = RMSNorm(c.d_mesh)

        # Output 1: Global geometric prototype e_part (448)
        self.part_proj = nn.Sequential(
            nn.Linear(c.d_mesh, c.d_vocab),
            RMSNorm(c.d_vocab),
        )

        # Output 2: 16 local contact anchors {p_m, n_m, type_m, f_m}
        self.anchor_trunk = nn.Sequential(
            nn.Linear(c.d_mesh, c.d_mesh),
            nn.SiLU(),
        )
        self.anchor_pos_head = nn.Linear(c.d_mesh, 3)
        self.anchor_normal_head = nn.Linear(c.d_mesh, 3)
        self.anchor_type_head = nn.Linear(c.d_mesh, c.num_anchor_types)
        self.anchor_feat_head = nn.Linear(c.d_mesh, c.anchor_feat_dim)

    def forward(
        self,
        points: torch.Tensor,
        global_feat: torch.Tensor,
    ) -> Mesh2TokenOutput:
        B = points.shape[0]
        xyz_scaled = points[..., :3]
        fourier_pe = self.fourier(xyz_scaled)
        pt_in = torch.cat([points, fourier_pe], dim=-1)
        pt_tokens = self.point_mlp(pt_in)  # [B, 512, 256]

        g_ctx = self.global_mlp(global_feat)  # [B, 256]
        q = self.queries.expand(B, -1, -1) + g_ctx.unsqueeze(1)

        q = self.cross_attn(q, context=pt_tokens)
        for layer in self.self_attn_layers:
            q = layer(q)
        q = self.final_norm(q)

        global_latent = q[:, 0]         # [B, 256]
        anchor_latents = q[:, 1:]       # [B, 16, 256]

        e_part = self.part_proj(global_latent)

        a_h = self.anchor_trunk(anchor_latents)
        anchor_pos_mm = self.anchor_pos_head(a_h) * self.cfg.physical_scale_mm
        anchor_normal = F.normalize(self.anchor_normal_head(a_h), p=2, dim=-1, eps=1e-6)
        anchor_type_logits = self.anchor_type_head(a_h)
        anchor_feat = self.anchor_feat_head(a_h)

        return Mesh2TokenOutput(
            e_part=e_part,
            anchor_pos_mm=anchor_pos_mm,
            anchor_normal=anchor_normal,
            anchor_type_logits=anchor_type_logits,
            anchor_feat=anchor_feat,
            global_latent=global_latent,
        )


class Mesh2TokenStage0AuxHeads(nn.Module):
    """Training-only Stage 0 auxiliary heads (removed when exporting part_encoder.onnx).

    Provides strong geometric supervision:
      1. Spatial occupancy prediction at arbitrary 3D query points (in mm/50).
      2. Pairwise contact affinity heatmap between two parts' 16x16 anchor pairs.
    """

    def __init__(self, cfg: Mesh2TokenConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Mesh2TokenConfig()
        c = self.cfg
        self.query_fourier = MultiScaleFourier3D(num_bands=6)
        occ_in = 3 + self.query_fourier.out_dim + c.d_mesh
        self.occupancy_mlp = nn.Sequential(
            nn.Linear(occ_in, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        # Pairwise contact heatmap head on anchor features
        self.contact_proj_a = nn.Linear(c.anchor_feat_dim + 6, 64)
        self.contact_proj_b = nn.Linear(c.anchor_feat_dim + 6, 64)

    def predict_occupancy(
        self,
        global_latent: torch.Tensor,
        query_xyz_scaled: torch.Tensor,
    ) -> torch.Tensor:
        """Predict occupancy logits [B, Q] for 3D query points query_xyz_scaled [B, Q, 3]."""
        Q = query_xyz_scaled.shape[1]
        pe = self.query_fourier(query_xyz_scaled)
        g = global_latent.unsqueeze(1).expand(-1, Q, -1)
        x = torch.cat([query_xyz_scaled, pe, g], dim=-1)
        return self.occupancy_mlp(x).squeeze(-1)

    def predict_contact_heatmap(
        self,
        out_a: Mesh2TokenOutput,
        out_b: Mesh2TokenOutput,
    ) -> torch.Tensor:
        """Predict 16x16 contact affinity logits [B, 16, 16] between part A and part B."""
        scale = self.cfg.physical_scale_mm
        fa = torch.cat(
            [out_a.anchor_feat, out_a.anchor_pos_mm / scale, out_a.anchor_normal],
            dim=-1,
        )
        fb = torch.cat(
            [out_b.anchor_feat, out_b.anchor_pos_mm / scale, out_b.anchor_normal],
            dim=-1,
        )
        qa = self.contact_proj_a(fa)
        kb = self.contact_proj_b(fb)
        return torch.matmul(qa, kb.transpose(-2, -1)) / math.sqrt(64.0)
