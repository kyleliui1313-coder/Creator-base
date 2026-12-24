"""Module 1: Mesh2Token (~4.2M) open-vocabulary 3D part & folded-subassembly encoder."""

from __future__ import annotations

import math
import copy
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
class PortQueryOutput:
    """Per-port queried role & semantic features for arbitrary variable-length M 3D ports.

    Duck-types the anchor fields of `Mesh2TokenOutput` so downstream heads
    (`predict_compatibility_heatmap`, `predict_contact_heatmap`, `ContactManifoldHead`)
    operate directly on variable-length high-precision ports (e.g. 0.0395 mm detector output).
    """

    anchor_pos_mm: torch.Tensor      # [B, M, 3] port coordinates relative to part centroid (mm)
    anchor_normal: torch.Tensor      # [B, M, 3] unit port outward normals / axes
    anchor_type_logits: torch.Tensor # [B, M, 6] predicted physical connector role logits
    anchor_feat: torch.Tensor        # [B, M, 64] queried local port semantic embedding


@dataclass
class Mesh2TokenOutput:
    """Dual output of Mesh2Token for dynamic vocabulary E_vocab and contact manifolds."""

    e_part: torch.Tensor             # [B, 448] global geometric prototype
    anchor_pos_mm: torch.Tensor      # [B, 16, 3] local contact anchor coordinates (mm)
    anchor_normal: torch.Tensor      # [B, 16, 3] local unit normal / axis vectors
    anchor_type_logits: torch.Tensor # [B, 16, 6] anchor physical role logits
    anchor_feat: torch.Tensor        # [B, 16, 64] local anchor geometric features
    global_latent: torch.Tensor      # [B, 256] internal global latent (Stage 0 aux heads)
    spatial: torch.Tensor
    seed_xyz: torch.Tensor
    anchor_latents: torch.Tensor     # [B, 16, 256] internal 16 local latents (Stage 0 aux heads)

    @property
    def all_latents(self) -> torch.Tensor:
        """Legacy 17 contact tokens [B, 17, 256] = [global_latent, anchor_latents]."""
        return torch.cat([self.global_latent.unsqueeze(1), self.anchor_latents], dim=1)


class SpatialPortQueryHead(nn.Module):
    """Cross-attends arbitrary variable-length 3D port queries `(pos_mm, normal)` over Mesh2Token's 33 latents.

    Separates exact geometric localization (provided by the 28.5K 6-view depth port detector
    or exact CAD/LDraw ports) from 3D semantic understanding (provided by Stage 0A's dense
    33-token spatial field). Pure standard ONNX ops (~0.24M params).
    """

    def __init__(self, cfg: Mesh2TokenConfig, d_port: int = 128) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_port = int(d_port)
        self.fourier = MultiScaleFourier3D(num_bands=cfg.fourier_num_bands)
        q_in = 3 + 3 + self.fourier.out_dim
        self.query_proj = nn.Sequential(
            nn.Linear(q_in, self.d_port),
            nn.SiLU(),
            nn.Linear(self.d_port, self.d_port),
            RMSNorm(self.d_port),
        )
        self.seed_pos_proj = nn.Linear(self.fourier.out_dim, cfg.d_mesh)
        self.log_precision = nn.Parameter(torch.tensor(4.0))
        self.cross_attn = TransformerBlock(
            dim=self.d_port,
            n_heads=4,
            d_ff=self.d_port * 2,
            kv_dim=cfg.d_mesh,
            dropout=cfg.dropout,
        )
        self.out_norm = RMSNorm(self.d_port)
        self.type_head = nn.Linear(self.d_port, cfg.num_anchor_types)
        self.feat_head = nn.Linear(self.d_port, cfg.anchor_feat_dim)

    def forward(
        self,
        out: Mesh2TokenOutput,
        port_pos_mm: torch.Tensor,
        port_normal: torch.Tensor,
    ) -> PortQueryOutput:
        B, M, _ = port_pos_mm.shape
        device = port_pos_mm.device
        dtype = out.global_latent.dtype
        pos_mm = port_pos_mm.to(device=device, dtype=dtype)
        norm_unit = F.normalize(port_normal.to(device=device, dtype=dtype), p=2, dim=-1, eps=1e-6)

        if M == 0:
            return PortQueryOutput(
                anchor_pos_mm=pos_mm,
                anchor_normal=norm_unit,
                anchor_type_logits=torch.empty(
                    B, 0, self.cfg.num_anchor_types, device=device, dtype=dtype
                ),
                anchor_feat=torch.empty(
                    B, 0, self.cfg.anchor_feat_dim, device=device, dtype=dtype
                ),
            )

        xyz_scaled = pos_mm / float(self.cfg.physical_scale_mm)
        q_pe = self.fourier(xyz_scaled)
        q_tok = self.query_proj(torch.cat([xyz_scaled, norm_unit, q_pe], dim=-1))  # [B, M, d_port]

        latents = torch.cat([out.global_latent.unsqueeze(1), out.spatial], dim=1)  # [B, 33, d_mesh]
        seed_k = self.seed_pos_proj(self.fourier(out.seed_xyz))  # [B, 32, d_mesh]
        key_pos = torch.cat([torch.zeros_like(seed_k[:, :1]), seed_k], dim=1)  # [B, 33, d_mesh]

        dist2 = (xyz_scaled[:, :, None] - out.seed_xyz[:, None]).square().sum(-1)  # [B, M, 32]
        local_bias = -self.log_precision.exp() * dist2
        attn_bias = torch.cat([torch.zeros_like(local_bias[:, :, :1]), local_bias], dim=2)[:, None]

        h = self.out_norm(
            self.cross_attn(q_tok, context=latents, attn_bias=attn_bias, key_pos=key_pos)
        )
        return PortQueryOutput(
            anchor_pos_mm=pos_mm,
            anchor_normal=norm_unit,
            anchor_type_logits=self.type_head(h),
            anchor_feat=self.feat_head(h),
        )


class Mesh2Token(nn.Module):
    """Open 3D part encoder (~4.48M, pure standard ONNX ops).

    Inputs:
        points:      [B, 1024, 7]  ([x/50, y/50, z/50, nx, ny, nz, edge_sharpness])
        global_feat: [B, 4]       ([dx/50, dy/50, dz/50, vol_ratio])

    Outputs:
        e_part [B, 448] + 16 implicit anchors + spatial field supporting arbitrary
        variable-length 3D port queries via `query_ports(out, port_pos_mm, port_normal)`.
    """

    def __init__(self, cfg: Mesh2TokenConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Mesh2TokenConfig()
        c = self.cfg

        if c.num_self_attn_layers != 2 or not 1 <= c.num_anchors <= 32:
            raise ValueError("Spatial encoder requires 2 self-attention layers and 1..32 contact slots")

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

        # 1 global + 16 contact + 16 detail queries
        num_queries = 1 + 32
        self.queries = nn.Parameter(torch.randn(1, num_queries, c.d_mesh) * 0.02)

        # Perceiver Cross-Attention: 33 queries attend to 1024 surface points
        self.cross_attn = TransformerBlock(
            dim=c.d_mesh,
            n_heads=c.n_heads,
            d_ff=c.d_ff,
            kv_dim=c.d_mesh,
            dropout=c.dropout,
        )

        self.cross2 = copy.deepcopy(self.cross_attn)
        self.log_precision = nn.Parameter(torch.tensor(4.0))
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

        # Output 2: 16 legacy implicit contact anchors {p_m, n_m, type_m, f_m}
        self.anchor_trunk = nn.Sequential(
            nn.Linear(c.d_mesh, c.d_mesh),
            nn.SiLU(),
        )
        self.anchor_pos_head = nn.Linear(c.d_mesh, 3)
        self.anchor_normal_head = nn.Linear(c.d_mesh, 3)
        self.anchor_type_head = nn.Linear(c.d_mesh, c.num_anchor_types)
        self.anchor_feat_head = nn.Linear(c.d_mesh, c.anchor_feat_dim)

        # Output 3 (Plan B dual-branch): variable-length 3D spatial port query head
        self.port_query_head = SpatialPortQueryHead(c, d_port=128)

    def query_ports(
        self,
        out: Mesh2TokenOutput,
        port_pos_mm: torch.Tensor,
        port_normal: torch.Tensor,
    ) -> PortQueryOutput:
        """Query per-port role logits and 64D semantic features at exact 3D port coordinates."""
        return self.port_query_head(out, port_pos_mm, port_normal)

    def forward(
        self,
        points: torch.Tensor,
        global_feat: torch.Tensor,
    ) -> Mesh2TokenOutput:
        B = points.shape[0]
        xyz_scaled = points[..., :3]
        fourier_pe = self.fourier(xyz_scaled)
        pt_in = torch.cat([points, fourier_pe], dim=-1)
        pt_tokens = self.point_mlp(pt_in)  # [B, 1024, 256]

        g_ctx = self.global_mlp(global_feat)  # [B, 256]
        q = self.queries.expand(B, -1, -1) + g_ctx.unsqueeze(1)

        seeds = xyz_scaled[:, :32]
        q = torch.cat([q[:, :1], q[:, 1:] + pt_tokens[:, :32]], 1)
        dist = (seeds[:, :, None] - xyz_scaled[:, None]).square().sum(-1)
        local = -self.log_precision.exp() * dist
        bias = torch.cat([torch.zeros_like(local[:, :1]), local], 1)[:, None]
        q = self.self_attn_layers[0](self.cross_attn(q, context=pt_tokens, attn_bias=bias))
        q = self.self_attn_layers[1](self.cross2(q, context=pt_tokens, attn_bias=bias))
        q = self.final_norm(q)

        global_latent = q[:, 0]         # [B, 256]
        anchor_latents = q[:, 1:1+self.cfg.num_anchors]       # [B, 16, 256]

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
            anchor_latents=anchor_latents, spatial=q[:, 1:], seed_xyz=seeds,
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
      1. Cross-attends each 3D query point over 33 Mesh2Token latents
         ([global_latent, 32 spatial slots]), eliminating the 256D single-vector
         bottleneck and supervising all 32 local queries directly during Stage 0A.
      2. Dual implicit geometric output:
         - Spatial Occupancy logits (for flood-fill / watertight interior supervision)
         - Normalized Truncated UDF in (0, 1) (100% immune to non-watertight LDraw
           shells, open bottoms, and overlapping studs/ribs!)
      3. Pairwise 16x16 contact affinity heatmap between two parts (Stage 0B).
    """

    def __init__(self, cfg: Mesh2TokenConfig | None = None, max_udf_mm: float = 3.0) -> None:
        super().__init__()
        self.cfg = cfg or Mesh2TokenConfig()
        self.max_udf_mm = float(max_udf_mm)
        self.part_to_context = nn.Linear(self.cfg.d_vocab, self.cfg.d_mesh, bias=False)
        c = self.cfg
        d = c.d_mesh

        # Shortest Fourier wavelength is 1.5625 mm at scale 50 mm.
        self.query_fourier = MultiScaleFourier3D(num_bands=10, max_freq_log2=6.0)
        self.pos_proj = nn.Linear(self.query_fourier.out_dim, d)
        self.log_precision = nn.Parameter(torch.tensor(4.0))
        q_in = 3 + self.query_fourier.out_dim
        self.query_proj = nn.Sequential(
            nn.Linear(q_in, d),
            nn.SiLU(),
            nn.Linear(d, d),
            RMSNorm(d),
        )
        # Cross-attention from Q query points to all 33 Mesh2Token latents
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

        # Pairwise contact heatmap head:
        # - Pose-free fallback bilinear projections (used only when rel_pos/rel_rot is None)
        self.contact_proj_a = nn.Linear(c.anchor_feat_dim + 6, 64)
        self.contact_proj_b = nn.Linear(c.anchor_feat_dim + 6, 64)
        # - True SE(3)-invariant symmetric 3D pairwise pose-conditioned contact head:
        #   fuses 8D transformed pairwise geometry (dist, log1p, rbf, normal dot, axial/radial)
        #   with 16D multiplicative anchor_feat complementarity (0 extra inference params)
        self.contact_gate_a = nn.Linear(c.anchor_feat_dim, 16)
        self.contact_gate_b = nn.Linear(c.anchor_feat_dim, 16)
        self.contact_pair_mlp = nn.Sequential(
            nn.Linear(8 + 16, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Dedicated SE(3) pose-free compatibility head: depends ONLY on intrinsic anchor_feat (64D)
        # Symmetrized indefinite bilinear form allows stud<->tube (+), stud<->stud (-), tube<->tube (+)
        self.compat_proj_a = nn.Sequential(
            nn.Linear(c.anchor_feat_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.compat_proj_b = nn.Sequential(
            nn.Linear(c.anchor_feat_dim, 64),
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

    def decode_part(self, out: Mesh2TokenOutput, xyz: torch.Tensor):
        """Route geometry gradients through the deployed vocabulary projection."""
        context = out.global_latent + self.part_to_context(out.e_part)
        return self.decode_queries(context, xyz, out.spatial, out.seed_xyz)

    def decode_queries(
        self,
        global_latent: torch.Tensor,
        query_xyz_scaled: torch.Tensor,
        anchor_latents: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode (occ_logits [B, Q], udf_norm [B, Q]) by cross-attending over supplied latents."""
        pe = self.query_fourier(query_xyz_scaled)
        q_tok = self.query_proj(torch.cat([query_xyz_scaled, pe], dim=-1))  # [B, Q, d]

        if anchor_latents is not None:
            latents = torch.cat([global_latent.unsqueeze(1), anchor_latents], dim=1)  # [B, L, d]
        else:
            latents = global_latent.unsqueeze(1)  # [B, 1, d] backward-compatible fallback

        bias = pos = None
        if seeds is not None:
            k = self.pos_proj(self.query_fourier(seeds))
            pos = torch.cat([torch.zeros_like(k[:, :1]), k], 1)
            dist = (query_xyz_scaled[:, :, None] - seeds[:, None]).square().sum(-1)
            local = -self.log_precision.exp() * dist
            bias = torch.cat([torch.zeros_like(local[:, :, :1]), local], 2)[:, None]
        h = self.query_cross_attn(q_tok, context=latents, key_pos=pos, attn_bias=bias)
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

    def predict_compatibility_heatmap(
        self,
        out_a: Mesh2TokenOutput,
        out_b: Mesh2TokenOutput,
    ) -> torch.Tensor:
        """Predict pose-free 16x16 connector compatibility logits [B, 16, 16] from anchor_feat only.

        Strictly SE(3) invariant and symmetric (`compat(A, B) == compat(B, A)^T`). Trains
        `anchor_feat` to learn intrinsic connector complementarity independently of relative pose.
        """
        fa = out_a.anchor_feat
        fb = out_b.anchor_feat
        qa_a = self.compat_proj_a(fa)
        kb_b = self.compat_proj_b(fb)
        qa_b = self.compat_proj_b(fa)
        kb_a = self.compat_proj_a(fb)
        logits_ab = torch.matmul(qa_a, kb_b.transpose(-2, -1))
        logits_ba = torch.matmul(qa_b, kb_a.transpose(-2, -1))
        return 0.5 * (logits_ab + logits_ba) / math.sqrt(64.0)

    def predict_contact_heatmap(
        self,
        out_a: Mesh2TokenOutput,
        out_b: Mesh2TokenOutput,
        rel_pos_mm: torch.Tensor | None = None,
        rel_rot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict 16x16 contact affinity logits [B, 16, 16] between part A and part B.

        When `rel_pos_mm [B, 3]` and `rel_rot [B, 3, 3]` (B's pose in A's frame:
        `p_b_in_a = rel_rot @ p_b + rel_pos_mm`) are provided, transforms B's predicted
        anchors into A's local frame and computes exact SE(3)-invariant, A<->B symmetric
        pairwise 3D contact geometry fused with multiplicative `anchor_feat` complementarity.
        """
        if rel_pos_mm is not None and rel_rot is not None:
            pa = out_a.anchor_pos_mm  # [B, Ka, 3]
            na = F.normalize(out_a.anchor_normal, p=2, dim=-1, eps=1e-6)  # [B, Ka, 3]
            rot_t = rel_rot.to(dtype=pa.dtype).transpose(-1, -2)
            rel_p = rel_pos_mm.to(dtype=pa.dtype)
            pb_in_a = torch.matmul(out_b.anchor_pos_mm, rot_t) + rel_p.unsqueeze(1)  # [B, Kb, 3]
            nb_in_a = F.normalize(
                torch.matmul(out_b.anchor_normal, rot_t), p=2, dim=-1, eps=1e-6
            )  # [B, Kb, 3]

            # Pairwise displacement delta = p_b_in_a[j] - p_a[i] -> [B, Ka, Kb, 3]
            delta = pb_in_a.unsqueeze(1) - pa.unsqueeze(2)
            d2 = delta.square().sum(dim=-1)  # [B, Ka, Kb]
            dist = torch.sqrt(d2 + 1e-4)  # smooth at 0 for stable FP16/FP32 gradients
            dist_cm = (dist / 10.0).clamp_max(20.0)
            dist_log = torch.log1p(dist) / 4.0
            dist_rbf = torch.exp((-d2 / 32.0).clamp_min(-40.0))  # sigma = 4.0 mm proximity kernel

            # Normal alignment cosine [-1, 1] (-1 opposing stud/tube, +-1 coaxial pin/hole)
            n_dot = (na.unsqueeze(2) * nb_in_a.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0)

            # Axial & radial offsets along A's normal and B's transformed normal
            axial_a = (delta * na.unsqueeze(2)).sum(dim=-1)
            radial_a = torch.sqrt((d2 - axial_a.square()).clamp_min(0.0) + 1e-4)
            axial_b = ((-delta) * nb_in_a.unsqueeze(1)).sum(dim=-1)
            radial_b = torch.sqrt((d2 - axial_b.square()).clamp_min(0.0) + 1e-4)

            ax_a = (axial_a / 10.0).clamp(-20.0, 20.0)
            rad_a = (radial_a / 10.0).clamp_max(20.0)
            ax_b = (axial_b / 10.0).clamp(-20.0, 20.0)
            rad_b = (radial_b / 10.0).clamp_max(20.0)

            geo_ab = torch.stack(
                [dist_cm, dist_log, dist_rbf, n_dot, ax_a, rad_a, ax_b, rad_b],
                dim=-1,
            )  # [B, Ka, Kb, 8]
            geo_ba = torch.stack(
                [dist_cm, dist_log, dist_rbf, n_dot, ax_b, rad_b, ax_a, rad_a],
                dim=-1,
            )  # [B, Ka, Kb, 8]

            ga_a = self.contact_gate_a(out_a.anchor_feat)  # [B, Ka, 16]
            gb_b = self.contact_gate_b(out_b.anchor_feat)  # [B, Kb, 16]
            gb_a = self.contact_gate_b(out_a.anchor_feat)  # [B, Ka, 16]
            ga_b = self.contact_gate_a(out_b.anchor_feat)  # [B, Kb, 16]
            sem_ab = ga_a.unsqueeze(2) * gb_b.unsqueeze(1)  # [B, Ka, Kb, 16]
            sem_ba = gb_a.unsqueeze(2) * ga_b.unsqueeze(1)  # [B, Ka, Kb, 16]

            logits_ab = self.contact_pair_mlp(torch.cat([geo_ab, sem_ab], dim=-1)).squeeze(-1)
            logits_ba = self.contact_pair_mlp(torch.cat([geo_ba, sem_ba], dim=-1)).squeeze(-1)
            return 0.5 * (logits_ab + logits_ba)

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
