"""Composable Split ONNX Export & INT8 Quantization for ToyCreator Offline Deployment.

Exports the complete end-to-end executable ONNX pipeline (training aux heads stripped):
  1. part_encoder.onnx         : Mesh2Token (1024 pts -> e_part[448] + 16 contact anchors)
  2. vision_encoder.onnx       : ConvNeXt-Pico pyramid (640x640 -> 40x40 + 20x20 + global[100])
  3. vision_foveation.onnx     : Pose-Free Deformable Foveation (cached pyramid + focus -> 136 tokens)
  4. assembly_prelude.onnx     : Sequence assembly + shared 3D pairwise bias + Prelude (2L) -> h_anchor
  5. assembly_core.onnx        : 4-layer weight-shared Recurrent Core (runnable R=1..4 times on h)
  6. assembly_coda_heads.onnx  : Coda (2L) + Focus/Op + VocabQuery + Color + Critic + MTP (consumes h_next)
  7. contact_head.onnx         : Arbitrary-angle ContactManifoldHead (16x16 pair + cos/sin + delta + p_valid)

Execution flow (100% numerically equivalent to Creator2Model.forward_step(..., num_loops=R)):
  vision_encoder -> vision_foveation -> assembly_prelude -> (assembly_core x R) -> assembly_coda_heads -> contact_head
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from creator_base.context.multiscale_window import compute_pairwise_3d_features
from creator_base.models.creator2 import Creator2Model


INT8_QUANT_POLICY: str = "qint8_per_channel_matmul_gemm_v1"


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


class _VisionFoveationWrapper(nn.Module):
    """Per-step high-resolution foveation over cached 40x40 pyramid -> constant 136 visual tokens."""

    def __init__(self, model: Creator2Model) -> None:
        super().__init__()
        self.vision = model.vision_stem

    def forward(
        self,
        feat_40x40: torch.Tensor,
        global_tokens: torch.Tensor,
        focus_query: torch.Tensor,
        camera_params: torch.Tensor,
        anchor_uv: torch.Tensor,
    ):
        f40_v = feat_40x40.unsqueeze(1)  # [B, 1, d, 40, 40]
        cam_v = camera_params.unsqueeze(1)  # [B, 1, 16]
        global_cam = self.vision.inject_camera_into_global(
            global_tokens, num_views=1, camera_params=cam_v
        )
        fovea_tokens, uv = self.vision.foveation(
            f40_v,
            focus_query=focus_query,
            camera_params=cam_v,
            anchor_uv=anchor_uv,
            num_tokens=self.vision.cfg.num_fovea_tokens,
        )
        vis_tokens = self.vision.out_norm(torch.cat([global_cam, fovea_tokens], dim=1))
        return vis_tokens, uv


class _AssemblyPreludeWrapper(nn.Module):
    """Prelude (2L) + sequence construction + shared 3D pairwise bias (feeds assembly_core.onnx)."""

    def __init__(self, model: Creator2Model) -> None:
        super().__init__()
        self.backbone = model.backbone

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
        local_contact_types: torch.Tensor,
        mode_id: torch.Tensor,
        local_vis_feat: torch.Tensor,
        local_vis_mask: torch.Tensor,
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
            local_pos_mm=local_pos_mm,
            local_quat_xyzw=local_quat_xyzw,
            local_vis_feat=local_vis_feat,
            local_vis_mask=local_vis_mask,
            mode_id=mode_id,
        )
        pw_feat = compute_pairwise_3d_features(
            local_pos_mm, local_quat_xyzw, contact_types=local_contact_types
        )
        base_local_bias = self.backbone.pairwise_bias.compute_base_bias(pw_feat)
        h_anchor = self.backbone.forward_prelude(seq, full_mask, base_local_bias, local_offset, n_local)
        return h_anchor, full_mask, base_local_bias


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
        step_emb = self.backbone.loop_step_emb[loop_idx.clamp(0, self.backbone.cfg.max_recurrence - 1)]
        gate = torch.sigmoid(self.backbone.anchor_gate)
        h = (1.0 - gate) * h + gate * h_anchor + step_emb
        offset = self.backbone.cfg.prelude_layers
        for i, block in enumerate(self.backbone.core):
            bias = self.backbone._build_full_attn_bias(
                base_local_bias, offset + i, total_len, local_offset, local_len
            )
            h = block(h, attn_bias=bias, key_padding_mask=full_mask)
        return h


class _AssemblyCodaHeadsWrapper(nn.Module):
    """Coda (2L) + Focus/Op + VocabQuery + Color + Critic + MTP consuming h from assembly_core.onnx."""

    def __init__(self, model: Creator2Model) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.heads = model.heads

    def forward(
        self,
        h: torch.Tensor,
        full_mask: torch.Tensor,
        base_local_bias: torch.Tensor,
        macro_mask: torch.Tensor,
        local_mask: torch.Tensor,
    ):
        n_vis = self.backbone.cfg.num_vision_tokens
        n_mode = self.backbone.cfg.num_mode_style_tokens
        n_macro = macro_mask.shape[1]
        n_local = local_mask.shape[1]
        local_offset = n_vis + n_mode + n_macro

        h_out = self.backbone.forward_coda(h, full_mask, base_local_bias, local_offset, n_local)
        vis_out = h_out[:, :n_vis]
        mode_out = h_out[:, n_vis : n_vis + n_mode]
        macro_out = h_out[:, n_vis + n_mode : local_offset]
        local_out = h_out[:, local_offset : local_offset + n_local]
        summary = mode_out.mean(dim=1)

        act = self.heads(
            summary_token=summary,
            macro_tokens=macro_out,
            local_tokens=local_out,
            macro_mask=macro_mask,
            local_mask=local_mask,
            vision_tokens=vis_out,
        )
        return (
            act.focus_logits,
            act.op_logits,
            act.vocab_query,
            act.color_logits,
            act.critic_scores,
            act.mtp.op_logits,
            act.mtp.color_logits,
            act.mtp.vocab_query,
            summary,
            local_out,
        )


class _ContactManifoldHeadWrapper(nn.Module):
    """Arbitrary-angle ContactManifoldHead (conditioned on selected parent/child anchor pair)."""

    def __init__(self, model: Creator2Model) -> None:
        super().__init__()
        self.contact = model.heads.contact_manifold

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
        parent_anchor_idx: torch.Tensor,
        child_anchor_idx: torch.Tensor,
    ):
        out = self.contact(
            summary_token=summary_token,
            focus_feat=focus_feat,
            parent_anchor_pos_mm=parent_anchor_pos_mm,
            parent_anchor_normal=parent_anchor_normal,
            parent_anchor_type_logits=parent_anchor_type_logits,
            parent_anchor_feat=parent_anchor_feat,
            child_anchor_pos_mm=child_anchor_pos_mm,
            child_anchor_normal=child_anchor_normal,
            child_anchor_type_logits=child_anchor_type_logits,
            child_anchor_feat=child_anchor_feat,
            parent_anchor_idx=parent_anchor_idx,
            child_anchor_idx=child_anchor_idx,
        )
        return out.pair_logits, out.cos_sin, out.delta_mm, out.p_valid


@dataclass
class ExportedONNXBundle:
    """Paths to the composable end-to-end Creator 2 ONNX artifacts."""

    part_encoder: Path
    vision_encoder: Path
    vision_foveation: Path
    assembly_prelude: Path
    assembly_core: Path
    assembly_coda_heads: Path
    contact_head: Path

    @property
    def assembly_prelude_coda(self) -> Path:
        """Backward-compatible alias pointing to assembly_coda_heads."""
        return self.assembly_coda_heads

    def all_paths(self) -> tuple[Path, ...]:
        return (
            self.part_encoder,
            self.vision_encoder,
            self.vision_foveation,
            self.assembly_prelude,
            self.assembly_core,
            self.assembly_coda_heads,
            self.contact_head,
        )

    def total_size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.all_paths() if p.is_file())

    @classmethod
    def from_dir(cls, directory: str | Path, *, int8: bool = False) -> "ExportedONNXBundle":
        """Load an ExportedONNXBundle from an existing directory."""
        d = Path(directory)
        suf = "_int8.onnx" if int8 else ".onnx"
        return cls(
            part_encoder=d / f"part_encoder{suf}",
            vision_encoder=d / f"vision_encoder{suf}",
            vision_foveation=d / f"vision_foveation{suf}",
            assembly_prelude=d / f"assembly_prelude{suf}",
            assembly_core=d / f"assembly_core{suf}",
            assembly_coda_heads=d / f"assembly_coda_heads{suf}",
            contact_head=d / f"contact_head{suf}",
        )


def _export_single(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    opset_version: int = 17,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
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
    """Export all composable ONNX subgraphs (pure standard ops, training aux heads excluded)."""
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
        dynamic_axes={
            "points": {0: "B"},
            "global_feat": {0: "B"},
            "e_part": {0: "B"},
            "anchor_pos_mm": {0: "B"},
            "anchor_normal": {0: "B"},
            "anchor_type_logits": {0: "B"},
            "anchor_feat": {0: "B"},
        },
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
        dynamic_axes={
            "image_640": {0: "B"},
            "feat_40x40": {0: "B"},
            "feat_20x20": {0: "B"},
            "global_tokens": {0: "B"},
        },
        opset_version=opset_version,
    )

    # 3. vision_foveation.onnx
    d = cfg.backbone.d_model
    fov_wrap = _VisionFoveationWrapper(model_cpu).eval()
    f40_in = torch.randn(1, d, 40, 40)
    g_toks_in = torch.randn(1, cfg.vision.num_global_tokens, d)
    fq_in = torch.randn(1, d)
    cam_in = torch.randn(1, cfg.vision.camera_param_dim)
    anc_uv_in = torch.zeros(1, 2)
    fov_path = _export_single(
        fov_wrap,
        (f40_in, g_toks_in, fq_in, cam_in, anc_uv_in),
        out_dir / "vision_foveation.onnx",
        input_names=["feat_40x40", "global_tokens", "focus_query", "camera_params", "anchor_uv"],
        output_names=["vision_tokens", "sample_uv"],
        dynamic_axes={
            "feat_40x40": {0: "B"},
            "global_tokens": {0: "B"},
            "focus_query": {0: "B"},
            "camera_params": {0: "B"},
            "anchor_uv": {0: "B"},
            "vision_tokens": {0: "B"},
            "sample_uv": {0: "B"},
        },
        opset_version=opset_version,
    )

    # 4. assembly_prelude.onnx
    L = local_parts_export_len
    n_vis = cfg.backbone.num_vision_tokens
    n_macro = cfg.backbone.num_global_blocks
    n_mode = cfg.backbone.num_mode_style_tokens
    total_len = n_vis + n_mode + n_macro + L

    pre_wrap = _AssemblyPreludeWrapper(model_cpu).eval()
    vis_toks = torch.randn(1, n_vis, d)
    macro_e = torch.randn(1, n_macro, d)
    macro_meta = torch.randn(1, n_macro, cfg.backbone.macro_meta_dim)
    macro_mask = torch.ones(1, n_macro, dtype=torch.bool)
    local_e = torch.randn(1, L, d)
    local_meta = torch.randn(1, L, cfg.backbone.part_meta_dim)
    local_pos = torch.randn(1, L, 3) * 20.0
    local_quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, L, 4).clone()
    local_mask = torch.ones(1, L, dtype=torch.bool)
    local_contact = torch.zeros(1, L, L, dtype=torch.long)
    mode_id = torch.zeros(1, dtype=torch.long)
    local_vis_feat = torch.zeros(1, L, d)
    local_vis_mask = torch.zeros(1, L, dtype=torch.bool)

    prelude_path = _export_single(
        pre_wrap,
        (
            vis_toks,
            macro_e,
            macro_meta,
            macro_mask,
            local_e,
            local_meta,
            local_pos,
            local_quat,
            local_mask,
            local_contact,
            mode_id,
            local_vis_feat,
            local_vis_mask,
        ),
        out_dir / "assembly_prelude.onnx",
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
            "local_contact_types",
            "mode_id",
            "local_vis_feat",
            "local_vis_mask",
        ],
        output_names=["h_anchor", "full_mask", "base_local_bias"],
        dynamic_axes={
            "vision_tokens": {0: "B"},
            "macro_e_part": {0: "B", 1: "L_macro"},
            "macro_meta": {0: "B", 1: "L_macro"},
            "macro_mask": {0: "B", 1: "L_macro"},
            "local_e_part": {0: "B", 1: "L_local"},
            "local_meta": {0: "B", 1: "L_local"},
            "local_pos_mm": {0: "B", 1: "L_local"},
            "local_quat_xyzw": {0: "B", 1: "L_local"},
            "local_mask": {0: "B", 1: "L_local"},
            "local_contact_types": {0: "B", 1: "L_local", 2: "L_local"},
            "mode_id": {0: "B"},
            "local_vis_feat": {0: "B", 1: "L_local"},
            "local_vis_mask": {0: "B", 1: "L_local"},
            "h_anchor": {0: "B", 1: "L_total"},
            "full_mask": {0: "B", 1: "L_total"},
            "base_local_bias": {0: "B", 2: "L_local", 3: "L_local"},
        },
        opset_version=opset_version,
    )

    # 5. assembly_core.onnx (4-layer Recurrent Core, runnable R=1..4 times)
    core_wrap = _AssemblyCoreWrapper(model_cpu).eval()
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
        dynamic_axes={
            "h": {0: "B", 1: "L_total"},
            "h_anchor": {0: "B", 1: "L_total"},
            "full_mask": {0: "B", 1: "L_total"},
            "base_local_bias": {0: "B", 2: "L_local", 3: "L_local"},
            "h_next": {0: "B", 1: "L_total"},
        },
        opset_version=opset_version,
    )

    # 6. assembly_coda_heads.onnx (consumes h_next after R passes of assembly_core.onnx)
    coda_wrap = _AssemblyCodaHeadsWrapper(model_cpu).eval()
    coda_path = _export_single(
        coda_wrap,
        (h_in, f_mask, b_bias, macro_mask, local_mask),
        out_dir / "assembly_coda_heads.onnx",
        input_names=["h", "full_mask", "base_local_bias", "macro_mask", "local_mask"],
        output_names=[
            "focus_logits",
            "op_logits",
            "vocab_query",
            "color_logits",
            "critic_scores",
            "mtp_op_logits",
            "mtp_color_logits",
            "mtp_vocab_query",
            "summary_token",
            "local_tokens",
        ],
        dynamic_axes={
            "h": {0: "B", 1: "L_total"},
            "full_mask": {0: "B", 1: "L_total"},
            "base_local_bias": {0: "B", 2: "L_local", 3: "L_local"},
            "macro_mask": {0: "B", 1: "L_macro"},
            "local_mask": {0: "B", 1: "L_local"},
            "focus_logits": {0: "B", 1: "L_cand"},
            "op_logits": {0: "B"},
            "vocab_query": {0: "B"},
            "color_logits": {0: "B"},
            "critic_scores": {0: "B"},
            "mtp_op_logits": {0: "B"},
            "mtp_color_logits": {0: "B"},
            "mtp_vocab_query": {0: "B"},
            "summary_token": {0: "B"},
            "local_tokens": {0: "B", 1: "L_local"},
        },
        opset_version=opset_version,
    )

    # 7. contact_head.onnx (arbitrary-angle 16x16 contact manifold head)
    ch_wrap = _ContactManifoldHeadWrapper(model_cpu).eval()
    n_a = cfg.heads.num_anchors
    ch_path = _export_single(
        ch_wrap,
        (
            torch.randn(1, d),
            torch.randn(1, d),
            torch.randn(1, n_a, 3),
            torch.randn(1, n_a, 3),
            torch.randn(1, n_a, cfg.heads.anchor_num_types),
            torch.randn(1, n_a, cfg.heads.anchor_feat_dim),
            torch.randn(1, n_a, 3),
            torch.randn(1, n_a, 3),
            torch.randn(1, n_a, cfg.heads.anchor_num_types),
            torch.randn(1, n_a, cfg.heads.anchor_feat_dim),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
        ),
        out_dir / "contact_head.onnx",
        input_names=[
            "summary_token",
            "focus_feat",
            "parent_anchor_pos_mm",
            "parent_anchor_normal",
            "parent_anchor_type_logits",
            "parent_anchor_feat",
            "child_anchor_pos_mm",
            "child_anchor_normal",
            "child_anchor_type_logits",
            "child_anchor_feat",
            "parent_anchor_idx",
            "child_anchor_idx",
        ],
        output_names=["pair_logits", "cos_sin", "delta_mm", "p_valid"],
        dynamic_axes={
            "summary_token": {0: "B"},
            "focus_feat": {0: "B"},
            "parent_anchor_pos_mm": {0: "B"},
            "parent_anchor_normal": {0: "B"},
            "parent_anchor_type_logits": {0: "B"},
            "parent_anchor_feat": {0: "B"},
            "child_anchor_pos_mm": {0: "B"},
            "child_anchor_normal": {0: "B"},
            "child_anchor_type_logits": {0: "B"},
            "child_anchor_feat": {0: "B"},
            "parent_anchor_idx": {0: "B"},
            "child_anchor_idx": {0: "B"},
            "pair_logits": {0: "B"},
            "cos_sin": {0: "B"},
            "delta_mm": {0: "B"},
            "p_valid": {0: "B"},
        },
        opset_version=opset_version,
    )

    return ExportedONNXBundle(
        part_encoder=part_path,
        vision_encoder=vis_path,
        vision_foveation=fov_path,
        assembly_prelude=prelude_path,
        assembly_core=core_path,
        assembly_coda_heads=coda_path,
        contact_head=ch_path,
    )


def _deduplicate_shared_gemm_initializers(src: Path, dst: Path) -> Path:
    """Clone any initializer tensor shared by >1 Gemm/MatMul node before dynamic quantization.

    Older onnxruntime.quantization releases (e.g. Python 3.10 CI builds) mutate a
    Gemm's transB=1 weight initializer in-place when lowering Gemm -> MatMulInteger.
    When two Gemm nodes share the same weight (such as MTPHead's k=2 color_proj /
    op_proj / vocab_proj), the second Gemm transposes the already-transposed weight
    a second time, failing shape inference at load time. Cloning shared initializers
    keeps the FP32 graph untouched while making dynamic INT8 quantization version-safe.
    """
    import copy
    import onnx

    model = onnx.load(str(src))
    init_map = {init.name: init for init in model.graph.initializer}
    seen_counts: dict[str, int] = {}
    modified = False
    for node in model.graph.node:
        if node.op_type not in ("Gemm", "MatMul"):
            continue
        for idx in range(1, len(node.input)):
            name = node.input[idx]
            if name not in init_map:
                continue
            c = seen_counts.get(name, 0)
            seen_counts[name] = c + 1
            if c > 0:
                clone = copy.deepcopy(init_map[name])
                new_name = f"{name}__qdup_{c}"
                while new_name in init_map:
                    c += 1
                    new_name = f"{name}__qdup_{c}"
                clone.name = new_name
                model.graph.initializer.append(clone)
                init_map[new_name] = clone
                node.input[idx] = new_name
                modified = True
    if not modified:
        return src
    onnx.save(model, str(dst))
    return dst


def quantize_onnx_bundle_int8(bundle: ExportedONNXBundle, output_dir: str | Path) -> ExportedONNXBundle:
    """Apply dynamic INT8 weight quantization to all exported ONNX artifacts."""
    import tempfile
    from onnx import TensorProto
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)

        def _q(src: Path) -> Path:
            dst = out_dir / src.name.replace(".onnx", "_int8.onnx")
            prep_src = _deduplicate_shared_gemm_initializers(src, tmp_root / src.name)
            # ORT can lose the intermediate type when splitting FP32 Gemm into
            # MatMul + Add. Keep inferred types and supply the bundle's float default.
            quantize_dynamic(
                str(prep_src),
                str(dst),
                weight_type=QuantType.QInt8,
                per_channel=True,
                op_types_to_quantize=["MatMul", "Gemm"],
                extra_options={"DefaultTensorType": TensorProto.FLOAT},
            )
            return dst

        return ExportedONNXBundle(
            part_encoder=_q(bundle.part_encoder),
            vision_encoder=_q(bundle.vision_encoder),
            vision_foveation=_q(bundle.vision_foveation),
            assembly_prelude=_q(bundle.assembly_prelude),
            assembly_core=_q(bundle.assembly_core),
            assembly_coda_heads=_q(bundle.assembly_coda_heads),
            contact_head=_q(bundle.contact_head),
        )


@torch.no_grad()
def save_onnx_runtime_meta(model: Creator2Model, output_dir: str | Path) -> Path:
    """Save lightweight constant sidecar metadata needed for standalone ORT execution.

    Stores the [NO_IMAGE] visual token tensor and learned cosine logit scales for
    VocabColorHead / MTPHead so ORT inference matches Creator2Model.forward_step 100%.
    """
    import numpy as np

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().to("cpu")
    no_img = model_cpu.vision_stem.forward_no_image(1, torch.device("cpu")).detach().cpu().numpy().astype(np.float32)
    vocab_scale = float(model_cpu.heads.vocab_color.log_temp.exp().clamp(1.0, 50.0).item())
    mtp_scale = float(model_cpu.heads.mtp.log_temp.exp().clamp(1.0, 50.0).item())
    cfg = model_cpu.cfg
    meta_path = out_dir / "runtime_meta.npz"
    np.savez(
        meta_path,
        no_image_tokens=no_img,
        vocab_logit_scale=np.array(vocab_scale, dtype=np.float32),
        mtp_logit_scale=np.array(mtp_scale, dtype=np.float32),
        d_model=np.array(cfg.backbone.d_model, dtype=np.int64),
        num_vision_tokens=np.array(cfg.backbone.num_vision_tokens, dtype=np.int64),
        num_mode_style_tokens=np.array(cfg.backbone.num_mode_style_tokens, dtype=np.int64),
        num_global_blocks=np.array(cfg.backbone.num_global_blocks, dtype=np.int64),
        max_local_parts=np.array(cfg.backbone.max_local_parts, dtype=np.int64),
        max_recurrence=np.array(cfg.backbone.max_recurrence, dtype=np.int64),
        num_anchors=np.array(cfg.heads.num_anchors, dtype=np.int64),
    )
    return meta_path
