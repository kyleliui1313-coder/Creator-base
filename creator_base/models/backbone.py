"""Module 3: RecurrentUnifiedBackbone (~21.8M, physical 8L d=448, looped Core R=1..4)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from creator_base.config import PHYSICAL_SCALE_MM, BackboneConfig
from creator_base.context.multiscale_window import compute_pairwise_3d_features
from creator_base.geometry.kinematics import quat_to_rotmat_torch, rotmat_to_6d_torch
from creator_base.models.layers import RMSNorm, TransformerBlock


class SharedPairwise3DBias(nn.Module):
    """Single shared Pairwise 3D geometry & contact MLP (24 -> 8 heads) + per-layer gates.

    Shared across all 8 physical layers to save parameters & VRAM while staying 100% ONNX friendly.
    """

    def __init__(self, in_dim: int = 24, hidden_dim: int = 128, n_heads: int = 8, num_layers: int = 8) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_heads),
        )
        # Independent learnable gate per physical layer & head
        self.layer_gates = nn.Parameter(torch.ones(num_layers, n_heads))

    def compute_base_bias(self, pairwise_feat: torch.Tensor) -> torch.Tensor:
        """Compute shared base bias [B, n_heads, L_local, L_local] from pairwise_feat [B, L, L, 24]."""
        bias = self.mlp(pairwise_feat)  # [B, L, L, n_heads]
        return bias.permute(0, 3, 1, 2).contiguous()

    def apply_layer_gate(self, base_bias: torch.Tensor, layer_idx: int) -> torch.Tensor:
        gate = self.layer_gates[layer_idx].view(1, -1, 1, 1)
        return base_bias * gate


class GlobalMacroBlockAggregator(nn.Module):
    """Compresses out-of-window parts into 64 global macro super-tokens (~0.8M)."""

    def __init__(self, d_model: int = 448, meta_dim: int = 13, hidden_dim: int = 384) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d_model + meta_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
            RMSNorm(d_model),
        )
        # Lightweight cross-block context mixer so the 64 blocks encode global symmetry & proportion
        self.mixer_norm = RMSNorm(d_model)
        self.mixer_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.out_norm = RMSNorm(d_model)

    def forward(self, macro_e_part: torch.Tensor, macro_meta: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(torch.cat([macro_e_part, macro_meta], dim=-1))
        x = x + self.mixer_mlp(self.mixer_norm(x))
        return self.out_norm(x)


@dataclass
class BackboneOutput:
    """Structured output tokens from RecurrentUnifiedBackbone."""

    full_tokens: torch.Tensor    # [B, L_total, 448]
    vision_tokens: torch.Tensor  # [B, 136, 448]
    mode_tokens: torch.Tensor    # [B, 8, 448]
    macro_tokens: torch.Tensor   # [B, 64, 448]
    local_tokens: torch.Tensor   # [B, L_local, 448]
    summary_token: torch.Tensor  # [B, 448] pooled global scene decision state
    num_loops: int


class RecurrentUnifiedBackbone(nn.Module):
    """Module 3: Physical 8-layer Recurrent-Depth Transformer (~21.8M, d=448, 8 heads, SwiGLU 1216).

    Architecture:
      - Prelude (2L): fuses [Vision(136) | Mode/Style(8) | GlobalMacro(64) | LocalParts(<=256)]
      - Recurrent Core (4L weight-shared x R=1..4 loops):
          * R=1: effective 8 layers  (fast brick laying)
          * R=3: effective 16 layers (complex arbitrary-angle / refinement)
          * R=4: effective 20 layers (deepest System 2 spatial reasoning)
          * Injects loop_step_emb + gated Prelude anchor residual every iteration
      - Coda (2L): outputs final decision representation for Action & Critic heads.
    """

    def __init__(self, cfg: BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or BackboneConfig()
        c = self.cfg

        # Segment type embeddings: 0=vision, 1=mode/style, 2=global_macro, 3=local_fine
        self.segment_emb = nn.Parameter(torch.randn(4, c.d_model) * 0.02)

        # Mode & style token bank (8 tokens): 6 mode IDs x 8 tokens + continuous style proj
        self.mode_tokens_bank = nn.Parameter(torch.randn(6, c.num_mode_style_tokens, c.d_model) * 0.02)
        self.style_to_mode = nn.Linear(64, c.d_model)

        # Local part projection (e_part [448] + metadata [16] -> 448)
        self.local_part_proj = nn.Sequential(
            nn.Linear(c.d_model + c.part_meta_dim, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
            RMSNorm(c.d_model),
        )
        # Zero-initialized world-pose residual ([pos_mm/50 (3), rot6d (6)] -> d_model, +4,480 params).
        # Exactly 0.0 at init so Stage 1B checkpoints load with zero step-0 drift, while enabling
        # SE(3)-aware 2D-3D camera grounding in Stage 2 Vision SFT.
        self.world_pose_proj = nn.Linear(9, c.d_model)
        nn.init.zeros_(self.world_pose_proj.weight)
        nn.init.zeros_(self.world_pose_proj.bias)

        # Zero-initialized 3D->2D lifted high-res visual residual (~201K params, <40M budget).
        # Exactly 0.0 at init & in blind-box/wild-camera mode so Stage 1B checkpoints load with
        # zero step-0 drift, while directly injecting pixel-aligned 40x40 features into local_tokens.
        self.vis_lift_norm = RMSNorm(c.d_model)
        with torch.random.fork_rng(devices=[]):
            self.vis_lift_proj = nn.Linear(c.d_model, c.d_model)
            nn.init.zeros_(self.vis_lift_proj.weight)
            nn.init.zeros_(self.vis_lift_proj.bias)

        # Global macro-block aggregator (64 super-tokens, ~0.8M)
        self.macro_aggregator = GlobalMacroBlockAggregator(
            d_model=c.d_model,
            meta_dim=c.macro_meta_dim,
            hidden_dim=c.macro_agg_hidden,
        )

        # Shared 3D relative geometry & contact pairwise bias MLP (~0.3M)
        total_phys_layers = c.prelude_layers + c.core_layers + c.coda_layers
        self.pairwise_bias = SharedPairwise3DBias(
            in_dim=c.pairwise_in_dim,
            hidden_dim=c.pairwise_hidden_dim,
            n_heads=c.n_heads,
            num_layers=total_phys_layers,
        )

        # Physical 8-layer Transformer: Prelude(2L) + Core(4L) + Coda(2L)
        self.prelude = nn.ModuleList(
            [TransformerBlock(c.d_model, c.n_heads, c.d_ff, dropout=c.dropout) for _ in range(c.prelude_layers)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(c.d_model, c.n_heads, c.d_ff, dropout=c.dropout) for _ in range(c.core_layers)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(c.d_model, c.n_heads, c.d_ff, dropout=c.dropout) for _ in range(c.coda_layers)]
        )

        # Per-loop embedding + bounded sigmoid anchor gate (init logit ~ -1.1 => sigmoid ~ 0.25)
        self.loop_step_emb = nn.Parameter(torch.randn(c.max_recurrence, c.d_model) * 0.02)
        self.anchor_gate = nn.Parameter(torch.full((c.d_model,), -1.0986))
        self.final_norm = RMSNorm(c.d_model)

    def _build_full_attn_bias(
        self,
        base_local_bias: torch.Tensor | None,
        layer_idx: int,
        total_len: int,
        local_offset: int,
        local_len: int,
    ) -> torch.Tensor | None:
        """Embed the [B, H, L_local, L_local] 3D pairwise bias into [B, H, L_total, L_total]."""
        if base_local_bias is None or local_len == 0:
            return None
        gated = self.pairwise_bias.apply_layer_gate(base_local_bias, layer_idx)
        pad_right = total_len - local_offset - local_len
        return torch.nn.functional.pad(gated, (local_offset, pad_right, local_offset, pad_right))

    def assemble_input_sequence(
        self,
        vision_tokens: torch.Tensor,
        macro_e_part: torch.Tensor,
        macro_meta: torch.Tensor,
        macro_mask: torch.Tensor,
        local_e_part: torch.Tensor,
        local_meta: torch.Tensor,
        local_mask: torch.Tensor,
        local_pos_mm: torch.Tensor | None = None,
        local_quat_xyzw: torch.Tensor | None = None,
        local_vis_feat: torch.Tensor | None = None,
        local_vis_mask: torch.Tensor | None = None,
        mode_id: torch.Tensor | None = None,
        style_latent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct the <=464 token sequence and its key_padding_mask [B, L_total]."""
        B = vision_tokens.shape[0]
        dev = vision_tokens.device

        vis = vision_tokens + self.segment_emb[0]

        if mode_id is None:
            mode_toks = self.mode_tokens_bank[0].unsqueeze(0).expand(B, -1, -1)
        else:
            mode_toks = self.mode_tokens_bank[mode_id.clamp(0, 5)]
        if style_latent is not None:
            mode_toks = mode_toks + self.style_to_mode(style_latent).unsqueeze(1)
        mode_toks = mode_toks + self.segment_emb[1]

        macro_toks = self.macro_aggregator(macro_e_part, macro_meta) + self.segment_emb[2]
        local_toks = self.local_part_proj(torch.cat([local_e_part, local_meta], dim=-1)) + self.segment_emb[3]
        if local_pos_mm is not None and local_quat_xyzw is not None and local_e_part.shape[1] > 0:
            rot6d = rotmat_to_6d_torch(quat_to_rotmat_torch(local_quat_xyzw))
            pose_feat = torch.cat(
                [local_pos_mm / float(PHYSICAL_SCALE_MM), rot6d], dim=-1
            ).to(dtype=local_toks.dtype)
            local_toks = local_toks + self.world_pose_proj(pose_feat)
        if local_vis_feat is not None and local_e_part.shape[1] > 0:
            lifted = self.vis_lift_proj(self.vis_lift_norm(local_vis_feat.to(dtype=local_toks.dtype)))
            if local_vis_mask is not None:
                lifted = lifted * local_vis_mask.to(device=lifted.device, dtype=lifted.dtype).unsqueeze(-1)
            local_toks = local_toks + lifted

        seq = torch.cat([vis, mode_toks, macro_toks, local_toks], dim=1)

        vis_mask = torch.ones(B, vis.shape[1], dtype=torch.bool, device=dev)
        mode_mask = torch.ones(B, mode_toks.shape[1], dtype=torch.bool, device=dev)
        full_mask = torch.cat([vis_mask, mode_mask, macro_mask.to(torch.bool), local_mask.to(torch.bool)], dim=1)
        return seq, full_mask

    def forward_prelude(
        self,
        seq: torch.Tensor,
        full_mask: torch.Tensor,
        base_local_bias: torch.Tensor | None,
        local_offset: int,
        local_len: int,
    ) -> torch.Tensor:
        h = seq
        total_len = seq.shape[1]
        for i, block in enumerate(self.prelude):
            bias = self._build_full_attn_bias(base_local_bias, i, total_len, local_offset, local_len)
            h = block(h, attn_bias=bias, key_padding_mask=full_mask)
        return h

    def forward_core_step(
        self,
        h: torch.Tensor,
        h_anchor: torch.Tensor,
        loop_idx: int,
        full_mask: torch.Tensor,
        base_local_bias: torch.Tensor | None,
        local_offset: int,
        local_len: int,
    ) -> torch.Tensor:
        """Run one recurrence pass (4 layers) of Recurrent Core (used by assembly_core.onnx)."""
        total_len = h.shape[1]
        step_emb = self.loop_step_emb[min(loop_idx, self.cfg.max_recurrence - 1)]
        gate = torch.sigmoid(self.anchor_gate)
        h = (1.0 - gate) * h + gate * h_anchor + step_emb
        offset = self.cfg.prelude_layers
        for i, block in enumerate(self.core):
            bias = self._build_full_attn_bias(base_local_bias, offset + i, total_len, local_offset, local_len)
            h = block(h, attn_bias=bias, key_padding_mask=full_mask)
        return h

    def forward_coda(
        self,
        h: torch.Tensor,
        full_mask: torch.Tensor,
        base_local_bias: torch.Tensor | None,
        local_offset: int,
        local_len: int,
    ) -> torch.Tensor:
        total_len = h.shape[1]
        offset = self.cfg.prelude_layers + self.cfg.core_layers
        for i, block in enumerate(self.coda):
            bias = self._build_full_attn_bias(base_local_bias, offset + i, total_len, local_offset, local_len)
            h = block(h, attn_bias=bias, key_padding_mask=full_mask)
        return self.final_norm(h)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        macro_e_part: torch.Tensor,
        macro_meta: torch.Tensor,
        macro_mask: torch.Tensor,
        local_e_part: torch.Tensor,
        local_meta: torch.Tensor,
        local_pos_mm: torch.Tensor,
        local_quat_xyzw: torch.Tensor,
        local_mask: torch.Tensor,
        local_contact_types: torch.Tensor | None = None,
        local_vis_feat: torch.Tensor | None = None,
        local_vis_mask: torch.Tensor | None = None,
        mode_id: torch.Tensor | None = None,
        style_latent: torch.Tensor | None = None,
        num_loops: int | None = None,
        gradient_checkpointing: bool = False,
    ) -> BackboneOutput:
        R = int(num_loops if num_loops is not None else self.cfg.default_recurrence)
        R = max(1, min(R, self.cfg.max_recurrence))

        n_vis = vision_tokens.shape[1]
        n_mode = self.cfg.num_mode_style_tokens
        n_macro = macro_e_part.shape[1]
        n_local = local_e_part.shape[1]
        skip_empty_macro = (
            n_macro > 0
            and macro_mask.device.type == "cpu"
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.jit.is_tracing()
            and not torch.onnx.is_in_onnx_export()
            and not any(b.attn._record_attn_vis_len > 0 for b in (*self.prelude, *self.core, *self.coda))
            and not bool(macro_mask.any())
        )
        eff_macro_n = 0 if skip_empty_macro else n_macro
        local_offset = n_vis + n_mode + eff_macro_n

        seq, full_mask = self.assemble_input_sequence(
            vision_tokens=vision_tokens,
            macro_e_part=macro_e_part[:, :eff_macro_n],
            macro_meta=macro_meta[:, :eff_macro_n],
            macro_mask=macro_mask[:, :eff_macro_n],
            local_e_part=local_e_part,
            local_meta=local_meta,
            local_mask=local_mask,
            local_pos_mm=local_pos_mm,
            local_quat_xyzw=local_quat_xyzw,
            local_vis_feat=local_vis_feat,
            local_vis_mask=local_vis_mask,
            mode_id=mode_id,
            style_latent=style_latent,
        )

        # Compute shared 3D relative geometry & contact pairwise bias once for all layers
        if n_local > 0:
            pw_feat = compute_pairwise_3d_features(
                local_pos_mm,
                local_quat_xyzw,
                contact_types=local_contact_types,
            )
            base_local_bias = self.pairwise_bias.compute_base_bias(pw_feat)
        else:
            base_local_bias = None

        h_anchor = self.forward_prelude(seq, full_mask, base_local_bias, local_offset, n_local)
        h = h_anchor

        for r in range(R):
            if gradient_checkpointing and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    self.forward_core_step,
                    h,
                    h_anchor,
                    r,
                    full_mask,
                    base_local_bias,
                    local_offset,
                    n_local,
                    use_reentrant=False,
                )
            else:
                h = self.forward_core_step(h, h_anchor, r, full_mask, base_local_bias, local_offset, n_local)

        h = self.forward_coda(h, full_mask, base_local_bias, local_offset, n_local)

        vis_out = h[:, :n_vis]
        mode_out = h[:, n_vis : n_vis + n_mode]
        local_out = h[:, local_offset : local_offset + n_local]
        if skip_empty_macro:
            macro_out = h.new_zeros((h.shape[0], n_macro, h.shape[-1]))
            full_tokens = torch.cat([vis_out, mode_out, macro_out, local_out], dim=1)
        else:
            macro_out = h[:, n_vis + n_mode : local_offset]
            full_tokens = h
        summary_token = mode_out.mean(dim=1)

        return BackboneOutput(
            full_tokens=full_tokens,
            vision_tokens=vis_out,
            mode_tokens=mode_out,
            macro_tokens=macro_out,
            local_tokens=local_out,
            summary_token=summary_token,
            num_loops=R,
        )
