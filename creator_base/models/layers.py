"""Standard ONNX-friendly neural building blocks: RMSNorm, SwiGLU, QK-Norm Attention."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (pure standard ops, ONNX friendly)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(dtype=x.dtype) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: down(silu(gate(x)) * up(x))."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class MultiHeadAttentionQKNorm(nn.Module):
    """Multi-head self/cross attention with QK-Norm and optional additive attention bias.

    Implemented using explicit matmul + softmax so ONNX export works seamlessly
    with arbitrary additive pairwise 3D geometry bias tensors.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        kv_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.dim = dim
        self.kv_dim = kv_dim or dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(self.kv_dim, dim, bias=False)
        self.v_proj = nn.Linear(self.kv_dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.dropout_p = float(dropout)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.use_sdpa: bool = True
        # Eval-only zero-overhead diagnostic probe (disabled during training & ONNX export)
        self._record_attn_vis_len: int = 0
        self._record_attn_local_offset: int = 0
        self._last_local_to_vis_attn: float | None = None

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        key_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            q_in: [B, Lq, dim]
            kv_in: [B, Lk, kv_dim] (defaults to q_in for self-attention)
            attn_bias: optional [B, n_heads, Lq, Lk] additive bias (e.g. 3D pairwise bias)
            key_padding_mask: optional [B, Lk] boolean mask where True = valid token, False = pad
        """
        if kv_in is None:
            kv_in = q_in
        B, Lq, _ = q_in.shape
        Lk = kv_in.shape[1]

        q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in if key_pos is None else kv_in + key_pos).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        use_sdpa = (
            self.use_sdpa
            and not torch.jit.is_tracing()
            and not torch.onnx.is_in_onnx_export()
            and self._record_attn_vis_len == 0
        )
        if use_sdpa:
            sdpa_mask: torch.Tensor | None = None
            if attn_bias is not None:
                sdpa_mask = attn_bias.to(dtype=q.dtype)
                if key_padding_mask is not None:
                    mask = key_padding_mask[:, None, None, :].to(dtype=torch.bool)
                    sdpa_mask = sdpa_mask.masked_fill(~mask, -1e4)
            elif key_padding_mask is not None:
                mask = key_padding_mask[:, None, None, :].to(dtype=torch.bool)
                sdpa_mask = torch.zeros((B, 1, 1, Lk), dtype=q.dtype, device=q.device).masked_fill(~mask, -1e4)
            drop_p = self.dropout_p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p, scale=self.scale
            )
            if key_padding_mask is not None:
                # Zero-sync exact match to explicit masked_fill(-1e4) on all-masked rows (uniform 1/Lk mean(v))
                row_has_valid = key_padding_mask.to(dtype=torch.bool).any(dim=-1).view(B, 1, 1, 1)
                out = torch.where(row_has_valid, out, v.mean(dim=-2, keepdim=True).expand_as(out))
            out = out.transpose(1, 2).contiguous().view(B, Lq, self.dim)
            return self.o_proj(out)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        if key_padding_mask is not None:
            # key_padding_mask: True=valid, False=masked
            mask = key_padding_mask[:, None, None, :].to(dtype=torch.bool)
            scores = scores.masked_fill(~mask, -1e4)

        attn = F.softmax(scores, dim=-1)
        if not torch.jit.is_tracing() and self._record_attn_vis_len > 0:
            v_len = int(self._record_attn_vis_len)
            l_off = int(self._record_attn_local_offset)
            if Lq > l_off and Lk >= v_len:
                vis_mass = attn[:, :, l_off:, :v_len].sum(dim=-1)  # [B, H, L_local]
                if key_padding_mask is not None and key_padding_mask.shape[1] == Lq:
                    lm = key_padding_mask[:, l_off:].to(dtype=vis_mass.dtype).unsqueeze(1)
                    denom = (lm.sum() * vis_mass.shape[1]).clamp_min(1.0)
                    self._last_local_to_vis_attn = float(((vis_mass * lm).sum() / denom).detach().item())
                else:
                    self._last_local_to_vis_attn = float(vis_mass.mean().detach().item())
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.dim)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Pre-Norm (RMSNorm) + QK-Norm Attention + SwiGLU Transformer Block."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_ff: int,
        kv_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.kv_norm = RMSNorm(kv_dim) if kv_dim is not None else None
        self.attn = MultiHeadAttentionQKNorm(dim, n_heads, kv_dim=kv_dim, dropout=dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        key_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_in = self.norm1(x)
        if context is not None:
            kv_in = self.kv_norm(context) if self.kv_norm is not None else context
        else:
            kv_in = None
        x = x + self.attn(q_in, kv_in=kv_in, attn_bias=attn_bias, key_padding_mask=key_padding_mask, key_pos=key_pos)
        x = x + self.ffn(self.norm2(x))
        return x
