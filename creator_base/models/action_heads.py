"""Module 4: Action, Arbitrary-Angle Contact Manifold, Lightweight MTP (k=2), and 3D Critic (~3.8M)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from creator_base.config import ActionHeadsConfig, PHYSICAL_SCALE_MM
from creator_base.models.layers import RMSNorm


@dataclass
class ContactManifoldOutput:
    """Arbitrary-angle contact manifold predictions for a (parent_part, child_part) pair."""

    pair_logits: torch.Tensor    # [B, 16, 16] anchor-pair matching logits
    cos_sin: torch.Tensor        # [B, 2] unit-norm (cos theta, sin theta) on S^1
    delta_mm: torch.Tensor       # [B, 3] bounded micro-displacement residual in mm
    p_valid_logit: torch.Tensor  # [B] neural physical validity logit
    p_valid: torch.Tensor        # [B] sigmoid validity probability in (0, 1)
    angle_mode_logits: torch.Tensor | None = None  # [B, 5] {0, 90, 180, 270 deg, free_angle}
    zero_delta_logit: torch.Tensor | None = None   # [B] flush zero-displacement gate logit
    raw_cos_sin: torch.Tensor | None = None        # [B, 2] continuous angle prediction before mode lock
    raw_delta_mm: torch.Tensor | None = None       # [B, 3] continuous delta prediction before flush gate


@dataclass
class MTPOutput:
    """Lightweight k=2 Multi-Token Prediction lookahead output (<0.8M)."""

    op_logits: torch.Tensor     # [B, k, 5] future operation logits
    color_logits: torch.Tensor  # [B, k, 8] future semantic color role logits
    vocab_query: torch.Tensor   # [B, k, 448] future part retrieval query vectors
    vocab_logits: torch.Tensor | None = None  # [B, k, V_dyn] if E_vocab supplied


@dataclass
class ActionHeadsOutput:
    """Unified output of Module 4 decision, lookahead, and 3D Critic heads."""

    focus_logits: torch.Tensor          # [B, 64 + L_local] pointer over global blocks & local parts
    op_logits: torch.Tensor             # [B, 5] ADD / MERGE / REPLACE / DELETE / FOLD
    vocab_query: torch.Tensor           # [B, 448] open dynamic vocabulary query
    vocab_logits: torch.Tensor | None   # [B, V_dyn] if E_vocab provided
    color_logits: torch.Tensor          # [B, 8] semantic color role logits
    critic_scores: torch.Tensor         # [B, 3] [structural_stability, part_parsimony, visual_aesthetics]
    mtp: MTPOutput                      # k=2 lookahead predictions
    contact: ContactManifoldOutput | None = None


class FocusOpHead(nn.Module):
    """Focus pointer over 64 global blocks + <=256 local parts & 5 reversible atomic ops."""

    def __init__(self, cfg: ActionHeadsConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.scale = 1.0 / math.sqrt(d)
        self.focus_q = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.focus_k = nn.Linear(d, d, bias=False)
        self.empty_focus_token = nn.Parameter(torch.randn(1, d) * 0.02)
        self.op_head = nn.Sequential(
            RMSNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, cfg.num_ops),
        )

    def forward(
        self,
        summary_token: torch.Tensor,
        macro_tokens: torch.Tensor,
        local_tokens: torch.Tensor,
        macro_mask: torch.Tensor,
        local_mask: torch.Tensor,
        focus_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (focus_logits [B, 64+L], op_logits [B, 5], focus_feat [B, d])."""
        candidates = torch.cat([macro_tokens, local_tokens], dim=1)  # [B, 64+L, d]
        cand_mask = torch.cat([macro_mask, local_mask], dim=1).to(torch.bool)
        has_any = cand_mask.any(dim=-1, keepdim=True)  # [B, 1]

        q = self.focus_q(summary_token).unsqueeze(1)  # [B, 1, d]
        k = self.focus_k(candidates)                  # [B, 64+L, d]
        focus_logits = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) * self.scale
        focus_logits = focus_logits.masked_fill(~cand_mask, -1e4)

        if focus_index is not None:
            idx = focus_index.clamp(0, candidates.shape[1] - 1)
            batch_idx = torch.arange(candidates.shape[0], device=candidates.device)
            selected = candidates[batch_idx, idx]
        else:
            # Differentiable soft-focus attention pooling over valid candidates
            weights = F.softmax(focus_logits, dim=-1) * cand_mask.to(focus_logits.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            selected = torch.matmul(weights.unsqueeze(1), candidates).squeeze(1)

        empty_feat = self.empty_focus_token.expand(candidates.shape[0], -1)
        focus_feat = torch.where(has_any, selected, empty_feat)

        op_logits = self.op_head(torch.cat([summary_token, focus_feat], dim=-1))
        return focus_logits, op_logits, focus_feat


class HeadVisualCrossAttention(nn.Module):
    """Lightweight zero-init QK-Norm visual cross-attention for direct head-to-vision grounding.

    Lets `VocabColorHead` query all 136 Transformer-processed visual tokens (`h_out[:, :n_vis]`)
    directly without unfreezing the 20.9M Stage 1B Backbone. Zero-initialized `out_proj`
    preserves exact step-0 parity for legacy checkpoints; FP32 attention logits prevent
    FP16/BF16 AMP overflow; pure matmul+softmax ensures native ONNX opset 17 export.
    """

    def __init__(self, d_model: int = 448, d_inner: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        if d_inner % n_heads != 0:
            raise ValueError(f"d_inner ({d_inner}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.d_inner = int(d_inner)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_inner // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_norm = RMSNorm(self.d_model)
        self.kv_norm = RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_inner, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_inner, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_inner, bias=False)
        self.qk_q_norm = RMSNorm(self.head_dim)
        self.qk_k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, query_vec: torch.Tensor, vision_tokens: torch.Tensor) -> torch.Tensor:
        B, N_vis, _ = vision_tokens.shape
        q = self.q_proj(self.q_norm(query_vec)).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_norm(vision_tokens.to(dtype=query_vec.dtype))
        k = self.k_proj(kv).view(B, N_vis, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(B, N_vis, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.qk_q_norm(q)
        k = self.qk_k_norm(k)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, self.d_inner)
        return self.out_proj(ctx)


class VocabColorHead(nn.Module):
    """Open dynamic vocabulary retrieval (dot-product against E_vocab) + 8 semantic color roles."""

    def __init__(self, cfg: ActionHeadsConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.trunk = nn.Sequential(
            RMSNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.SiLU(),
        )
        self.vocab_proj = nn.Linear(d, cfg.d_vocab)
        self.color_head = nn.Linear(d, cfg.num_color_roles)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / cfg.vocab_temperature)))
        with torch.random.fork_rng(devices=[]):
            self.vis_xattn = HeadVisualCrossAttention(d_model=d, d_inner=64, n_heads=4)

    def forward(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        e_vocab: torch.Tensor | None = None,
        vision_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        h = self.trunk(torch.cat([summary_token, focus_feat], dim=-1))
        if vision_tokens is not None and vision_tokens.shape[1] > 0:
            h = h + self.vis_xattn(h, vision_tokens)
        vocab_query = self.vocab_proj(h)  # [B, 448]
        color_logits = self.color_head(h) # [B, 8]

        vocab_logits = None
        if e_vocab is not None and e_vocab.shape[0] > 0:
            q_norm = F.normalize(vocab_query, p=2, dim=-1)
            v_norm = F.normalize(e_vocab, p=2, dim=-1)
            scale = self.log_temp.exp().clamp(1.0, 50.0)
            vocab_logits = torch.matmul(q_norm, v_norm.transpose(0, 1)) * scale
        return vocab_query, vocab_logits, color_logits


class ContactManifoldHead(nn.Module):
    """Discrete-continuous arbitrary-angle contact manifold head: pairing + (mode/cosθ/sinθ, Δ) + p_valid."""

    def __init__(self, cfg: ActionHeadsConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        a_in = cfg.anchor_feat_dim + 3 + 3 + cfg.anchor_num_types  # 64 + 3 + 3 + 6 = 76
        h = cfg.contact_hidden_dim

        self.parent_anchor_proj = nn.Sequential(
            nn.Linear(a_in, h),
            nn.SiLU(),
            nn.Linear(h, h),
            RMSNorm(h),
        )
        self.child_anchor_proj = nn.Sequential(
            nn.Linear(a_in, h),
            nn.SiLU(),
            nn.Linear(h, h),
            RMSNorm(h),
        )
        self.ctx_to_pair = nn.Linear(d * 2, h * 2)

        # Hybrid discrete-continuous manifold head conditioned on selected anchor pair + context
        self.manifold_mlp = nn.Sequential(
            RMSNorm(h * 2 + d),
            nn.Linear(h * 2 + d, h),
            nn.SiLU(),
            nn.Linear(h, h // 2),
            nn.SiLU(),
        )
        self.angle_head = nn.Linear(h // 2, 2)       # continuous (cos_theta, sin_theta) for arbitrary 360-deg
        self.angle_mode_head = nn.Linear(h // 2, 5)  # {0, 90, 180, 270 deg, free_angle}
        self.delta_head = nn.Linear(h // 2, 3)       # micro-displacement residual in mm
        self.zero_delta_head = nn.Linear(h // 2, 1)  # exact flush zero-displacement gate
        # Explicitly conditions validity scoring on candidate (cos_sin, delta_mm / max_delta)
        self.valid_head = nn.Linear(h // 2 + 5, 1)
        self.register_buffer(
            "cardinal_cos_sin",
            torch.tensor(
                [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
                dtype=torch.float32,
            ),
            persistent=False,
        )
        # Legacy-checkpoint-safe default biases: prefer continuous prediction until trained
        with torch.no_grad():
            self.angle_mode_head.weight.zero_()
            self.zero_delta_head.weight.zero_()
            self.angle_mode_head.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0]))
            self.zero_delta_head.bias.fill_(-2.0)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Legacy checkpoints omit both gates. Reset even a reused, trained
        # module. Do not conceal missing keys in a partial hybrid checkpoint.
        names = ("angle_mode_head.weight", "angle_mode_head.bias",
                 "zero_delta_head.weight", "zero_delta_head.bias")
        if prefix + "angle_head.weight" in state_dict and not any(prefix + k in state_dict for k in names):
            for name in names:
                value = torch.zeros_like(self.get_parameter(name))
                if name == "angle_mode_head.bias":
                    value[-1] = 2.0
                elif name == "zero_delta_head.bias":
                    value.fill_(-2.0)
                state_dict[prefix + name] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _compose_pose(
        self,
        raw_cos_sin: torch.Tensor,
        raw_delta_mm: torch.Tensor,
        angle_mode_logits: torch.Tensor,
        zero_delta_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose exact cardinal lock / flush zero-delta in eval (pure ONNX ops), smooth in train."""
        if self.training:
            return raw_cos_sin, raw_delta_mm
        mode_idx = torch.argmax(angle_mode_logits, dim=-1)
        is_cardinal = (mode_idx < 4).unsqueeze(-1)
        card_cs = self.cardinal_cos_sin.to(dtype=raw_cos_sin.dtype)[mode_idx.clamp(0, 3)]
        cos_sin = torch.where(is_cardinal, card_cs, raw_cos_sin)

        is_zero_delta = (zero_delta_logit > 0.0).unsqueeze(-1)
        delta_mm = torch.where(is_zero_delta, torch.zeros_like(raw_delta_mm), raw_delta_mm)
        return cos_sin, delta_mm

    def _pack_anchor(
        self,
        pos_mm: torch.Tensor,
        normal: torch.Tensor,
        type_logits: torch.Tensor,
        feat: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [feat, pos_mm / PHYSICAL_SCALE_MM, normal, F.softmax(type_logits, dim=-1)],
            dim=-1,
        )

    def forward(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        parent_anchor_pos_mm: torch.Tensor,
        parent_anchor_normal: torch.Tensor,
        parent_anchor_type_logits: torch.Tensor,
        parent_anchor_feat: torch.Tensor,
        child_anchor_pos_mm: torch.Tensor,
        child_anchor_normal: torch.Tensor,
        child_anchor_type_logits: torch.Tensor,
        child_anchor_feat: torch.Tensor,
        parent_anchor_idx: torch.Tensor | None = None,
        child_anchor_idx: torch.Tensor | None = None,
        candidate_cos_sin: torch.Tensor | None = None,
        candidate_delta_mm: torch.Tensor | None = None,
    ) -> ContactManifoldOutput:
        p_raw = self._pack_anchor(
            parent_anchor_pos_mm, parent_anchor_normal, parent_anchor_type_logits, parent_anchor_feat
        )
        c_raw = self._pack_anchor(
            child_anchor_pos_mm, child_anchor_normal, child_anchor_type_logits, child_anchor_feat
        )

        # FiLM modulation yields genuine 3-way (parent_i, child_j, context) interaction
        ctx_scale, ctx_shift = self.ctx_to_pair(
            torch.cat([summary_token, focus_feat], dim=-1)
        ).chunk(2, dim=-1)
        p_emb = (
            self.parent_anchor_proj(p_raw) * (1.0 + torch.tanh(ctx_scale).unsqueeze(1))
            + ctx_shift.unsqueeze(1)
        )  # [B, 16, h]
        c_emb = self.child_anchor_proj(c_raw)  # [B, 16, h]

        pair_logits = torch.matmul(p_emb, c_emb.transpose(-2, -1)) / math.sqrt(self.cfg.contact_hidden_dim)

        B = p_emb.shape[0]
        if parent_anchor_idx is not None and child_anchor_idx is not None:
            b_idx = torch.arange(B, device=p_emb.device)
            p_sel = p_emb[b_idx, parent_anchor_idx.clamp(0, p_emb.shape[1] - 1)]
            c_sel = c_emb[b_idx, child_anchor_idx.clamp(0, c_emb.shape[1] - 1)]
        else:
            # Soft-weighted expectation over the 16x16 pair distribution
            probs = F.softmax(pair_logits.view(B, -1), dim=-1).view(B, p_emb.shape[1], c_emb.shape[1])
            p_sel = torch.einsum("bij,bih->bh", probs, p_emb)
            c_sel = torch.einsum("bij,bjh->bh", probs, c_emb)

        m_h = self.manifold_mlp(torch.cat([p_sel, c_sel, focus_feat], dim=-1))
        raw_cos_sin = F.normalize(self.angle_head(m_h), p=2, dim=-1, eps=1e-6)
        raw_delta_mm = torch.tanh(self.delta_head(m_h)) * self.cfg.max_delta_mm
        angle_mode_logits = self.angle_mode_head(m_h)
        zero_delta_logit = self.zero_delta_head(m_h).squeeze(-1)
        cos_sin, delta_mm = self._compose_pose(
            raw_cos_sin, raw_delta_mm, angle_mode_logits, zero_delta_logit
        )

        eval_cs = (
            F.normalize(candidate_cos_sin.to(dtype=m_h.dtype), p=2, dim=-1, eps=1e-6)
            if candidate_cos_sin is not None
            else cos_sin.detach()
        )
        eval_delta = (
            candidate_delta_mm.to(dtype=m_h.dtype)
            if candidate_delta_mm is not None
            else delta_mm.detach()
        )
        scale_delta = max(float(self.cfg.max_delta_mm), 1e-4)
        valid_in = torch.cat([m_h, eval_cs, eval_delta / scale_delta], dim=-1)
        p_valid_logit = self.valid_head(valid_in).squeeze(-1)
        p_valid = torch.sigmoid(p_valid_logit)

        return ContactManifoldOutput(
            pair_logits=pair_logits,
            cos_sin=cos_sin,
            delta_mm=delta_mm,
            p_valid_logit=p_valid_logit,
            p_valid=p_valid,
            angle_mode_logits=angle_mode_logits,
            zero_delta_logit=zero_delta_logit,
            raw_cos_sin=raw_cos_sin,
            raw_delta_mm=raw_delta_mm,
        )

    @torch.no_grad()
    def decode_topk_pairs(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        parent_anchor_pos_mm: torch.Tensor,
        parent_anchor_normal: torch.Tensor,
        parent_anchor_type_logits: torch.Tensor,
        parent_anchor_feat: torch.Tensor,
        child_anchor_pos_mm: torch.Tensor,
        child_anchor_normal: torch.Tensor,
        child_anchor_type_logits: torch.Tensor,
        child_anchor_feat: torch.Tensor,
        top_p: int = 4,
        pair_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `pair_logits` once (B=1) and decode Top-P `(p_a, c_a)` poses in a single batch.

        Optional `pair_bias` `[Np, Nc]` applies soft occupancy/compatibility deprioritization
        to `pair_logits` before Top-P selection without altering model weights or hard-deleting ports.

        Returns `(p_idx, c_idx, pair_scores, cos_sin, delta_mm, p_valid)` with leading dim `P`.
        """
        p_raw = self._pack_anchor(
            parent_anchor_pos_mm, parent_anchor_normal, parent_anchor_type_logits, parent_anchor_feat
        )
        c_raw = self._pack_anchor(
            child_anchor_pos_mm, child_anchor_normal, child_anchor_type_logits, child_anchor_feat
        )
        ctx_scale, ctx_shift = self.ctx_to_pair(
            torch.cat([summary_token, focus_feat], dim=-1)
        ).chunk(2, dim=-1)
        p_emb = (
            self.parent_anchor_proj(p_raw) * (1.0 + torch.tanh(ctx_scale).unsqueeze(1))
            + ctx_shift.unsqueeze(1)
        )
        c_emb = self.child_anchor_proj(c_raw)

        pair_logits = torch.matmul(p_emb, c_emb.transpose(-2, -1)) / math.sqrt(
            self.cfg.contact_hidden_dim
        )
        rank_logits = pair_logits[0]
        if pair_bias is not None:
            rank_logits = rank_logits + pair_bias.to(
                device=rank_logits.device, dtype=rank_logits.dtype
            )
        n_c = int(rank_logits.shape[1])
        flat = rank_logits.flatten()
        k = max(1, min(int(top_p), int(flat.numel())))
        scores, flat_idx = torch.topk(flat, k=k)
        p_idx = torch.div(flat_idx, n_c, rounding_mode="floor")
        c_idx = flat_idx % n_c

        p_sel = p_emb[0, p_idx]
        c_sel = c_emb[0, c_idx]
        focus_rep = focus_feat[0:1].expand(k, -1)
        m_h = self.manifold_mlp(torch.cat([p_sel, c_sel, focus_rep], dim=-1))
        raw_cos_sin = F.normalize(self.angle_head(m_h), p=2, dim=-1, eps=1e-6)
        raw_delta_mm = torch.tanh(self.delta_head(m_h)) * self.cfg.max_delta_mm
        angle_mode_logits = self.angle_mode_head(m_h)
        zero_delta_logit = self.zero_delta_head(m_h).squeeze(-1)
        cos_sin, delta_mm = self._compose_pose(
            raw_cos_sin, raw_delta_mm, angle_mode_logits, zero_delta_logit
        )
        scale_delta = max(float(self.cfg.max_delta_mm), 1e-4)
        valid_in = torch.cat([m_h, cos_sin, delta_mm / scale_delta], dim=-1)
        p_valid = torch.sigmoid(self.valid_head(valid_in).squeeze(-1))
        return p_idx, c_idx, scores, cos_sin, delta_mm, p_valid

    @torch.no_grad()
    def decode_topk_pairs_multi_angle(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        parent_anchor_pos_mm: torch.Tensor,
        parent_anchor_normal: torch.Tensor,
        parent_anchor_type_logits: torch.Tensor,
        parent_anchor_feat: torch.Tensor,
        child_anchor_pos_mm: torch.Tensor,
        child_anchor_normal: torch.Tensor,
        child_anchor_type_logits: torch.Tensor,
        child_anchor_feat: torch.Tensor,
        top_p: int = 4,
        top_a: int = 2,
        pair_bias: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Decode Top-P port pairs x Top-A `angle_mode_logits` candidates in one vectorized pass.

        Each candidate's `(cos_sin, delta_mm)` is scored by `valid_head`, returning tensors of
        leading dim `P * A`:
            `(p_idx, c_idx, pair_scores, cos_sin, delta_mm, p_valid, angle_ranks, angle_log_probs)`
        Strictly pure-model (uses only `angle_mode_logits`, `angle_head`, `delta_head`, `valid_head`).
        """
        p_raw = self._pack_anchor(
            parent_anchor_pos_mm, parent_anchor_normal, parent_anchor_type_logits, parent_anchor_feat
        )
        c_raw = self._pack_anchor(
            child_anchor_pos_mm, child_anchor_normal, child_anchor_type_logits, child_anchor_feat
        )
        ctx_scale, ctx_shift = self.ctx_to_pair(
            torch.cat([summary_token, focus_feat], dim=-1)
        ).chunk(2, dim=-1)
        p_emb = (
            self.parent_anchor_proj(p_raw) * (1.0 + torch.tanh(ctx_scale).unsqueeze(1))
            + ctx_shift.unsqueeze(1)
        )
        c_emb = self.child_anchor_proj(c_raw)

        pair_logits = torch.matmul(p_emb, c_emb.transpose(-2, -1)) / math.sqrt(
            self.cfg.contact_hidden_dim
        )
        rank_logits = pair_logits[0]
        if pair_bias is not None:
            rank_logits = rank_logits + pair_bias.to(
                device=rank_logits.device, dtype=rank_logits.dtype
            )
        n_c = int(rank_logits.shape[1])
        flat = rank_logits.flatten()
        k = max(1, min(int(top_p), int(flat.numel())))
        scores, flat_idx = torch.topk(flat, k=k)
        p_idx = torch.div(flat_idx, n_c, rounding_mode="floor")
        c_idx = flat_idx % n_c

        p_sel = p_emb[0, p_idx]
        c_sel = c_emb[0, c_idx]
        focus_rep = focus_feat[0:1].expand(k, -1)
        m_h = self.manifold_mlp(torch.cat([p_sel, c_sel, focus_rep], dim=-1))
        raw_cos_sin = F.normalize(self.angle_head(m_h), p=2, dim=-1, eps=1e-6)
        raw_delta_mm = torch.tanh(self.delta_head(m_h)) * self.cfg.max_delta_mm
        angle_mode_logits = self.angle_mode_head(m_h)  # [k, 5]
        zero_delta_logit = self.zero_delta_head(m_h).squeeze(-1)  # [k]

        is_zero_delta = (zero_delta_logit > 0.0).unsqueeze(-1)
        eff_delta = torch.where(is_zero_delta, torch.zeros_like(raw_delta_mm), raw_delta_mm)  # [k, 3]

        a_k = max(1, min(int(top_a), int(angle_mode_logits.shape[-1])))
        log_probs = F.log_softmax(angle_mode_logits, dim=-1)
        top_lp, top_modes = torch.topk(log_probs, k=a_k, dim=-1)  # [k, a_k]

        card_cs = self.cardinal_cos_sin.to(device=raw_cos_sin.device, dtype=raw_cos_sin.dtype)
        cand_card = card_cs[top_modes.clamp(0, 3)]  # [k, a_k, 2]
        cand_free = raw_cos_sin.unsqueeze(1).expand(-1, a_k, -1)  # [k, a_k, 2]
        cand_cs = torch.where((top_modes < 4).unsqueeze(-1), cand_card, cand_free)  # [k, a_k, 2]

        # Expand [k, a_k, ...] -> [k * a_k, ...] and score each candidate angle with valid_head
        m_h_exp = m_h.unsqueeze(1).expand(-1, a_k, -1).reshape(k * a_k, -1)
        cs_exp = cand_cs.reshape(k * a_k, 2)
        delta_exp = eff_delta.unsqueeze(1).expand(-1, a_k, -1).reshape(k * a_k, 3)
        scale_delta = max(float(self.cfg.max_delta_mm), 1e-4)
        valid_in = torch.cat([m_h_exp, cs_exp, delta_exp / scale_delta], dim=-1)
        p_valid = torch.sigmoid(self.valid_head(valid_in).squeeze(-1))

        p_idx_exp = p_idx.unsqueeze(1).expand(-1, a_k).reshape(k * a_k)
        c_idx_exp = c_idx.unsqueeze(1).expand(-1, a_k).reshape(k * a_k)
        scores_exp = scores.unsqueeze(1).expand(-1, a_k).reshape(k * a_k)
        angle_ranks = (
            torch.arange(a_k, device=raw_cos_sin.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(k, -1)
            .reshape(k * a_k)
        )
        angle_lp_exp = top_lp.reshape(k * a_k)
        return p_idx_exp, c_idx_exp, scores_exp, cs_exp, delta_exp, p_valid, angle_ranks, angle_lp_exp


class MTPHead(nn.Module):
    """Lightweight k=2 Multi-Token Prediction lookahead head (<0.8M).

    Trains the backbone to plan 2 steps ahead (preventing self-blocking) and enables
    speculative parallel drafting of 2-3 steps verified in batch by the PhysicsVerifier.
    """

    def __init__(self, cfg: ActionHeadsConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        h = cfg.mtp_hidden_dim
        self.k = cfg.mtp_steps

        # Sequential lightweight transition cells (t -> t+1 -> t+2)
        self.step_cells = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(d),
                    nn.Linear(d, h),
                    nn.SiLU(),
                    nn.Linear(h, d),
                )
                for _ in range(self.k)
            ]
        )
        self.op_proj = nn.Linear(d, cfg.num_ops)
        self.color_proj = nn.Linear(d, cfg.num_color_roles)
        self.vocab_proj = nn.Linear(d, cfg.d_vocab)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / cfg.vocab_temperature)))

    def forward(
        self,
        summary_token: torch.Tensor,
        focus_feat: torch.Tensor,
        e_vocab: torch.Tensor | None = None,
    ) -> MTPOutput:
        state = summary_token + focus_feat
        ops: list[torch.Tensor] = []
        colors: list[torch.Tensor] = []
        v_queries: list[torch.Tensor] = []

        for cell in self.step_cells:
            state = state + cell(state)
            ops.append(self.op_proj(state))
            colors.append(self.color_proj(state))
            v_queries.append(self.vocab_proj(state))

        op_logits = torch.stack(ops, dim=1)          # [B, k, 5]
        color_logits = torch.stack(colors, dim=1)    # [B, k, 8]
        vocab_query = torch.stack(v_queries, dim=1)  # [B, k, 448]

        vocab_logits = None
        if e_vocab is not None and e_vocab.shape[0] > 0:
            q_n = F.normalize(vocab_query, p=2, dim=-1)
            v_n = F.normalize(e_vocab, p=2, dim=-1)
            scale = self.log_temp.exp().clamp(1.0, 50.0)
            vocab_logits = torch.matmul(q_n, v_n.transpose(0, 1)) * scale

        return MTPOutput(
            op_logits=op_logits,
            color_logits=color_logits,
            vocab_query=vocab_query,
            vocab_logits=vocab_logits,
        )


class CriticHead(nn.Module):
    """3D Critic outputting [structural_stability, part_parsimony, visual_aesthetics] in (0, 1)."""

    def __init__(self, cfg: ActionHeadsConfig) -> None:
        super().__init__()
        d = cfg.d_model
        h = cfg.critic_hidden_dim
        self.net = nn.Sequential(
            RMSNorm(d * 2),
            nn.Linear(d * 2, h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, cfg.num_critic_dims),
        )

    def forward(self, summary_token: torch.Tensor, focus_feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(torch.cat([summary_token, focus_feat], dim=-1)))


class ActionAndCriticHeads(nn.Module):
    """Module 4 (~3.8M): Focus/Op Pointer + Open Vocab + Arbitrary-Angle Contact + MTP + 3D Critic."""

    def __init__(self, cfg: ActionHeadsConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ActionHeadsConfig()
        self.focus_op = FocusOpHead(self.cfg)
        self.vocab_color = VocabColorHead(self.cfg)
        self.contact_manifold = ContactManifoldHead(self.cfg)
        self.mtp = MTPHead(self.cfg)
        self.critic = CriticHead(self.cfg)

    def forward(
        self,
        summary_token: torch.Tensor,
        macro_tokens: torch.Tensor,
        local_tokens: torch.Tensor,
        macro_mask: torch.Tensor,
        local_mask: torch.Tensor,
        e_vocab: torch.Tensor | None = None,
        focus_index: torch.Tensor | None = None,
        parent_anchors: dict[str, torch.Tensor] | None = None,
        child_anchors: dict[str, torch.Tensor] | None = None,
        parent_anchor_idx: torch.Tensor | None = None,
        child_anchor_idx: torch.Tensor | None = None,
        candidate_cos_sin: torch.Tensor | None = None,
        candidate_delta_mm: torch.Tensor | None = None,
        vision_tokens: torch.Tensor | None = None,
    ) -> ActionHeadsOutput:
        focus_logits, op_logits, focus_feat = self.focus_op(
            summary_token,
            macro_tokens,
            local_tokens,
            macro_mask,
            local_mask,
            focus_index=focus_index,
        )
        vocab_query, vocab_logits, color_logits = self.vocab_color(
            summary_token, focus_feat, e_vocab=e_vocab, vision_tokens=vision_tokens
        )
        critic_scores = self.critic(summary_token, focus_feat)
        mtp_out = self.mtp(summary_token, focus_feat, e_vocab=e_vocab)

        contact_out = None
        if parent_anchors is not None and child_anchors is not None:
            contact_out = self.contact_manifold(
                summary_token=summary_token,
                focus_feat=focus_feat,
                parent_anchor_pos_mm=parent_anchors["pos_mm"],
                parent_anchor_normal=parent_anchors["normal"],
                parent_anchor_type_logits=parent_anchors["type_logits"],
                parent_anchor_feat=parent_anchors["feat"],
                child_anchor_pos_mm=child_anchors["pos_mm"],
                child_anchor_normal=child_anchors["normal"],
                child_anchor_type_logits=child_anchors["type_logits"],
                child_anchor_feat=child_anchors["feat"],
                parent_anchor_idx=parent_anchor_idx,
                child_anchor_idx=child_anchor_idx,
                candidate_cos_sin=candidate_cos_sin,
                candidate_delta_mm=candidate_delta_mm,
            )

        return ActionHeadsOutput(
            focus_logits=focus_logits,
            op_logits=op_logits,
            vocab_query=vocab_query,
            vocab_logits=vocab_logits,
            color_logits=color_logits,
            critic_scores=critic_scores,
            mtp=mtp_out,
            contact=contact_out,
        )
