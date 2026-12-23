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
    global_latent: torch.Tensor      # [B, 256] internal global latent (Stage 0 aux heads)
    anchor_latents: torch.Tensor     # [B, 16, 256] internal 16 local latents (Stage 0 aux heads)

    @property
    def all_latents(self) -> torch.Tensor:
        """All 17 latent tokens [B, 17, 256] = [global_latent, anchor_latents]."""
        return torch.cat([self.global_latent.unsqueeze(1), self.anchor_latents], dim=1)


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
            anchor_latents=anchor_latents,
        )


class _ResMLPBlock(nn.Module):
    """Pre-RMSNorm residual MLP block for high-precision 3D implicit geometry decoding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class Mesh2TokenStage0AuxHeads(nn.Module):
    """Training-only Stage 0 auxiliary heads (removed when exporting part_encoder.onnx).

    Upgraded 3DShape2VecSet-style multi-latent decoder (0 extra inference params):
      1. Cross-attends each 3D query point over ALL 17 Mesh2Token latents
         ([global_latent, 16 anchor_latents]), eliminating the 256D single-vector
         bottleneck and supervising all 16 local queries directly during Stage 0A.
      2. Dual implicit geometric output:
         - Spatial Occupancy logits (for flood-fill / watertight interior supervision)
         - Normalized Truncated UDF in (0, 1) (100% immune to non-watertight LDraw
           shells, open bottoms, and overlapping studs/ribs!)
      3. Pairwise 16x16 contact affinity heatmap between two parts (Stage 0B).
    """

    def __init__(self, cfg: Mesh2TokenConfig | None = None, max_udf_mm: float = 5.0) -> None:
        super().__init__()
        self.cfg = cfg or Mesh2TokenConfig()
        self.max_udf_mm = float(max_udf_mm)
        c = self.cfg
        d = c.d_mesh

        # Anti-aliased 3D Fourier PE (max_freq_log2=4.0 avoids sub-mm MLP aliasing)
        self.query_fourier = MultiScaleFourier3D(num_bands=8, max_freq_log2=4.0)
        q_in = 3 + self.query_fourier.out_dim
        self.query_proj = nn.Sequential(
            nn.Linear(q_in, d),
            nn.SiLU(),
            nn.Linear(d, d),
            RMSNorm(d),
        )
        # Cross-attention from Q query points to all 17 Mesh2Token latents (1 global + 16 local)
        self.query_cross_attn = TransformerBlock(
            dim=d,
            n_heads=c.n_heads,
            d_ff=d * 2,
            kv_dim=d,
            dropout=c.dropout,
        )
        self.res_blocks = nn.ModuleList([_ResMLPBlock(d) for _ in range(3)])
        self.out_norm = RMSNorm(d)
        self.occ_head = nn.Linear(d, 1)
        self.udf_head = nn.Linear(d, 1)

        # Pairwise contact heatmap head on anchor features (+ optional relative pose context)
        self.contact_proj_a = nn.Linear(c.anchor_feat_dim + 6, 64)
        self.contact_proj_b = nn.Linear(c.anchor_feat_dim + 6, 64)
        self.rel_pose_proj = nn.Sequential(
            nn.Linear(9, 64),  # [rel_pos_mm / 50 (3), rel_rot_6d (6)]
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        # Global 448D e_part geometric & anchor-role supervision head:
        # predicts [dx/50, dy/50, dz/50, vol_ratio, role_hist(6)] = 10 dims
        self.e_part_geo_head = nn.Sequential(
            nn.Linear(c.d_vocab, 128),
            nn.SiLU(),
            nn.Linear(128, 4 + c.num_anchor_types),
        )

    def decode_queries(
        self,
        global_latent: torch.Tensor,
        query_xyz_scaled: torch.Tensor,
        anchor_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode (occ_logits [B, Q], udf_norm [B, Q]) by cross-attending over all 17 latents."""
        pe = self.query_fourier(query_xyz_scaled)
        q_tok = self.query_proj(torch.cat([query_xyz_scaled, pe], dim=-1))  # [B, Q, d]

        if anchor_latents is not None:
            latents = torch.cat([global_latent.unsqueeze(1), anchor_latents], dim=1)  # [B, 17, d]
        else:
            latents = global_latent.unsqueeze(1)  # [B, 1, d] backward-compatible fallback

        h = self.query_cross_attn(q_tok, context=latents)
        for block in self.res_blocks:
            h = block(h)
        h = self.out_norm(h)
        occ_logits = self.occ_head(h).squeeze(-1)
        udf_norm = torch.sigmoid(self.udf_head(h).squeeze(-1))
        return occ_logits, udf_norm

    def predict_occupancy(
        self,
        global_latent: torch.Tensor,
        query_xyz_scaled: torch.Tensor,
        anchor_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict occupancy logits [B, Q] for 3D query points query_xyz_scaled [B, Q, 3]."""
        occ_logits, _ = self.decode_queries(
            global_latent, query_xyz_scaled, anchor_latents=anchor_latents
        )
        return occ_logits

    def predict_udf(
        self,
        global_latent: torch.Tensor,
        query_xyz_scaled: torch.Tensor,
        anchor_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict normalized truncated UDF in (0, 1) [B, Q] (multiply by max_udf_mm for mm)."""
        _, udf_norm = self.decode_queries(
            global_latent, query_xyz_scaled, anchor_latents=anchor_latents
        )
        return udf_norm

    def predict_e_part_geo(self, e_part: torch.Tensor) -> torch.Tensor:
        """Predict [dx/50, dy/50, dz/50, vol_ratio, role_hist(6)] [B, 10] from 448D e_part."""
        return self.e_part_geo_head(e_part)

    def predict_contact_heatmap(
        self,
        out_a: Mesh2TokenOutput,
        out_b: Mesh2TokenOutput,
        rel_pos_mm: torch.Tensor | None = None,
        rel_rot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict 16x16 contact affinity logits [B, 16, 16] between part A and part B.

        When `rel_pos_mm [B, 3]` and `rel_rot [B, 3, 3]` (B's pose in A's frame) are
        provided, modulates anchor queries with relative pose context (matching
        ContactManifoldHead) so single-placement OMR contacts are fully well-posed.
        """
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
        if rel_pos_mm is not None and rel_rot is not None:
            rot_6d = torch.cat([rel_rot[..., :, 0], rel_rot[..., :, 1]], dim=-1)  # [B, 6]
            pose_in = torch.cat([rel_pos_mm / scale, rot_6d], dim=-1)  # [B, 9]
            pose_ctx = self.rel_pose_proj(pose_in).unsqueeze(1)  # [B, 1, 64]
            qa = qa + pose_ctx
        return torch.matmul(qa, kb.transpose(-2, -1)) / math.sqrt(64.0)
