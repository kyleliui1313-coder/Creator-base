"""4-Package Split ONNX Export & INT8 Quantization for ToyCreator Offline Deployment.

Exports the exact 4 ONNX artifacts defined in docs/ARCHITECTURE.md (~38-42 MB INT8 total):
  1. part_encoder.onnx           (~4.5 MB INT8): Mesh2Token (Stage 0 aux heads stripped)
  2. vision_encoder.onnx         (~10.5 MB INT8): ConvNeXt-Pico pyramid (2D-3D aux stripped)
  3. assembly_prelude_coda.onnx  (Prelude + Coda + Action/Critic heads)
  4. assembly_core.onnx          (4-layer weight-shared Recurrent Core for R=1..4 loops)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from creator_base.context.multiscale_window import compute_pairwise_3d_features
from creator_base.models.creator2 import Creator2Model


class _PartEncoderWrapper(nn.Module):
    def __init__(self, model: Creator2Model) -> None:
        super().__init__()
        self.encoder = model.mesh2token

    def forward(self, points: torch.Tensor, global_feat: torch.Tensor):
        out = self.encoder(points, global_feat)
        return (
            out.e_part,
            out.anchor_pos_mm,
            out.anchor_normal,
            out.anchor_type_logits,
            out.anchor_feat,
        )


class _VisionEncoderWrapper(nn.Module):
    def __init__(self, model: Creator2Model) -> None:
        super().__init__()
        self.vision = model.vision_stem

    def forward(self, image: torch.Tensor):
        pyr = self.vision.encode_pyramid(image)
        return pyr.feat_40x40.squeeze(1), pyr.feat_20x20.squeeze(1), pyr.global_tokens


class _AssemblyCoreWrapper(nn.Module):
    """Single recurrence pass (4 weight-shared layers) executed R=1..4 times on device."""

    def __init__(self, model: Creator2Model) -> None:
        super().__init__()
        self.backbone = model.backbone

    def forward(
        self,
        h: torch.Tensor,
        h_anchor: torch.Tensor,
        full_mask: torch.Tensor,
        base_local_bias: torch.Tensor,
        loop_idx: torch.Tensor,
    ) -> torch.Tensor:
        total_len = h.shape[1]
        local_len = base_local_bias.shape[-1]
        local_offset = total_len - local_len
        # Differentiable index gather on loop_step_emb (ONNX-friendly scalar tensor)
        step_emb = self.backbone.loop_step_emb[loop_idx.clamp(0, self.backbone.cfg.max_recurrence - 1)]
        h = h + self.backbone.anchor_gate * h_anchor + step_emb
        offset = self.backbone.cfg.prelude_layers
        for i, block in enumerate(self.backbone.core):
            bias = self.backbone._build_full_attn_bias(
                base_local_bias, offset + i, total_len, local_offset, local_len
            )
            h = block(h, attn_bias=bias, key_padding_mask=full_mask)
        return h


class _AssemblyPreludeCodaWrapper(nn.Module):
    """Combined Prelude + Coda + Decision/Critic heads (pair with R passes of assembly_core.onnx)."""

    def __init__(self, model: Creator2Model, default_loops: int = 1) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.heads = model.heads
        self.default_loops = default_loops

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
    ):
        n_vis = vision_tokens.shape[1]
        n_mode = self.backbone.cfg.num_mode_style_tokens
        n_macro = macro_e_part.shape[1]
        n_local = local_e_part.shape[1]
        local_offset = n_vis + n_mode + n_macro

        seq, full_mask = self.backbone.assemble_input_sequence(
            vision_tokens=vision_tokens,
            macro_e_part=macro_e_part,
            macro_meta=macro_meta,
            macro_mask=macro_mask,
            local_e_part=local_e_part,
            local_meta=local_meta,
            local_mask=local_mask,
        )
        pw_feat = compute_pairwise_3d_features(local_pos_mm, local_quat_xyzw)
        base_local_bias = self.backbone.pairwise_bias.compute_base_bias(pw_feat)

        h_anchor = self.backbone.forward_prelude(seq, full_mask, base_local_bias, local_offset, n_local)
        h = self.backbone.forward_coda(h_anchor, full_mask, base_local_bias, local_offset, n_local)

        mode_out = h[:, n_vis : n_vis + n_mode]
        macro_out = h[:, n_vis + n_mode : local_offset]
        local_out = h[:, local_offset : local_offset + n_local]
        summary = mode_out.mean(dim=1)

        act = self.heads(
            summary_token=summary,
            macro_tokens=macro_out,
            local_tokens=local_out,
            macro_mask=macro_mask,
            local_mask=local_mask,
        )
        return (
            h_anchor,
            full_mask,
            base_local_bias,
            act.focus_logits,
            act.op_logits,
            act.vocab_query,
            act.color_logits,
            act.critic_scores,
        )


@dataclass
class ExportedONNXBundle:
    """Paths to the 4 split ONNX artifacts."""

    part_encoder: Path
    vision_encoder: Path
    assembly_prelude_coda: Path
    assembly_core: Path


def _export_single(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    path: Path,
    input_names: list[str],
    output_names: list[str],
    opset_version: int = 18,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return path


@torch.no_grad()
def export_creator2_onnx_bundle(
    model: Creator2Model,
    output_dir: str | Path,
    local_parts_export_len: int = 32,
    opset_version: int = 17,
) -> ExportedONNXBundle:
    """Export all 4 clean ONNX subgraphs (pure standard ops, training aux heads excluded)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().to("cpu")
    cfg = model_cpu.cfg

    # 1. part_encoder.onnx
    part_wrap = _PartEncoderWrapper(model_cpu).eval()
    p_pts = torch.randn(1, cfg.mesh2token.num_surface_points, cfg.mesh2token.point_feat_dim)
    p_gf = torch.randn(1, cfg.mesh2token.global_feat_dim)
    part_path = _export_single(
        part_wrap,
        (p_pts, p_gf),
        out_dir / "part_encoder.onnx",
        input_names=["points", "global_feat"],
        output_names=["e_part", "anchor_pos_mm", "anchor_normal", "anchor_type_logits", "anchor_feat"],
        opset_version=opset_version,
    )

    # 2. vision_encoder.onnx
    vis_wrap = _VisionEncoderWrapper(model_cpu).eval()
    v_img = torch.randn(1, 3, cfg.vision.image_size, cfg.vision.image_size)
    vis_path = _export_single(
        vis_wrap,
        (v_img,),
        out_dir / "vision_encoder.onnx",
        input_names=["image_640"],
        output_names=["feat_40x40", "feat_20x20", "global_tokens"],
        opset_version=opset_version,
    )

    # 3. assembly_prelude_coda.onnx
    L = local_parts_export_len
    n_vis = cfg.backbone.num_vision_tokens
    n_macro = cfg.backbone.num_global_blocks
    d = cfg.backbone.d_model

    pc_wrap = _AssemblyPreludeCodaWrapper(model_cpu).eval()
    vis_toks = torch.randn(1, n_vis, d)
    macro_e = torch.randn(1, n_macro, d)
    macro_meta = torch.randn(1, n_macro, cfg.backbone.macro_meta_dim)
    macro_mask = torch.ones(1, n_macro, dtype=torch.bool)
    local_e = torch.randn(1, L, d)
    local_meta = torch.randn(1, L, cfg.backbone.part_meta_dim)
    local_pos = torch.randn(1, L, 3) * 20.0
    local_quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, L, 4).clone()
    local_mask = torch.ones(1, L, dtype=torch.bool)

    pc_path = _export_single(
        pc_wrap,
        (vis_toks, macro_e, macro_meta, macro_mask, local_e, local_meta, local_pos, local_quat, local_mask),
        out_dir / "assembly_prelude_coda.onnx",
        input_names=[
            "vision_tokens",
            "macro_e_part",
            "macro_meta",
            "macro_mask",
            "local_e_part",
            "local_meta",
            "local_pos_mm",
            "local_quat_xyzw",
            "local_mask",
        ],
        output_names=[
            "h_anchor",
            "full_mask",
            "base_local_bias",
            "focus_logits",
            "op_logits",
            "vocab_query",
            "color_logits",
            "critic_scores",
        ],
        opset_version=opset_version,
    )

    # 4. assembly_core.onnx (4-layer Recurrent Core, runnable R=1..4 times)
    core_wrap = _AssemblyCoreWrapper(model_cpu).eval()
    total_len = n_vis + cfg.backbone.num_mode_style_tokens + n_macro + L
    h_in = torch.randn(1, total_len, d)
    h_anc = torch.randn(1, total_len, d)
    f_mask = torch.ones(1, total_len, dtype=torch.bool)
    b_bias = torch.randn(1, cfg.backbone.n_heads, L, L)
    loop_idx = torch.tensor(0, dtype=torch.long)

    core_path = _export_single(
        core_wrap,
        (h_in, h_anc, f_mask, b_bias, loop_idx),
        out_dir / "assembly_core.onnx",
        input_names=["h", "h_anchor", "full_mask", "base_local_bias", "loop_idx"],
        output_names=["h_next"],
        opset_version=opset_version,
    )

    return ExportedONNXBundle(
        part_encoder=part_path,
        vision_encoder=vis_path,
        assembly_prelude_coda=pc_path,
        assembly_core=core_path,
    )


def quantize_onnx_bundle_int8(bundle: ExportedONNXBundle, output_dir: str | Path) -> ExportedONNXBundle:
    """Apply dynamic INT8 weight quantization to all 4 exported ONNX artifacts (~38-42 MB total)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _q(src: Path) -> Path:
        dst = out_dir / src.name.replace(".onnx", "_int8.onnx")
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
        return dst

    return ExportedONNXBundle(
        part_encoder=_q(bundle.part_encoder),
        vision_encoder=_q(bundle.vision_encoder),
        assembly_prelude_coda=_q(bundle.assembly_prelude_coda),
        assembly_core=_q(bundle.assembly_core),
    )
