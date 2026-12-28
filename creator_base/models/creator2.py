"""Top-level Creator 2 (~39.8M) unified multimodal 3D assembly foundation model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from creator_base.config import Creator2Config
from creator_base.models.action_heads import ActionAndCriticHeads, ActionHeadsOutput
from creator_base.models.backbone import BackboneOutput, RecurrentUnifiedBackbone
from creator_base.models.mesh2token import Mesh2Token, Mesh2TokenStage0AuxHeads
from creator_base.models.vision_stem import (
    CachedVisionPyramid,
    Projection2D3DAuxHead,
    PureVisionAuxHeads,
    PureVisionAuxOutput,
    VisionStem,
)
from creator_base.vision.renderer import project_points_to_ndc_torch


@dataclass
class Creator2StepOutput:
    """Full decision step output from Creator2Model."""

    backbone: BackboneOutput
    actions: ActionHeadsOutput
    proj_2d_uv: torch.Tensor | None = None
    proj_2d_vis_logit: torch.Tensor | None = None
    vision_aux: PureVisionAuxOutput | None = None


class Creator2Model(nn.Module):
    """Creator 2 (~39.8M) complete foundation model combining all 4 modules.

    Modules:
      1. mesh2token (~4.2M): Open 3D part & folded-subassembly encoder -> E_vocab + 16 anchors
      2. vision_stem (~10.0M): Native 640x640 ConvNeXt-Pico + Pose-Free Deformable Foveation
      3. backbone (~21.8M): Physical 8L (Prelude 2L + Core 4LxR + Coda 2L) + 64 macro + 3D bias
      4. heads (~3.8M): Focus/Op + Open Vocab/Color + Arbitrary-Angle Contact + MTP + 3D Critic

    Training-only auxiliary heads (Occupancy/Contact for Stage 0, 2D-3D Projection for Stage 2)
    are kept separate and excluded from inference & ONNX export.
    """

    def __init__(self, cfg: Creator2Config | None = None, include_aux_heads: bool = False) -> None:
        super().__init__()
        self.cfg = cfg or Creator2Config()
        self.mesh2token = Mesh2Token(self.cfg.mesh2token)
        self.vision_stem = VisionStem(self.cfg.vision)
        self.backbone = RecurrentUnifiedBackbone(self.cfg.backbone)
        self.heads = ActionAndCriticHeads(self.cfg.heads)

        self.stage0_aux: Mesh2TokenStage0AuxHeads | None = (
            Mesh2TokenStage0AuxHeads(self.cfg.mesh2token) if include_aux_heads else None
        )
        self.proj_2d3d_aux: Projection2D3DAuxHead | None = (
            Projection2D3DAuxHead(
                self.cfg.backbone.d_model,
                camera_param_dim=self.cfg.vision.camera_param_dim,
            )
            if include_aux_heads
            else None
        )
        self.vision_aux: PureVisionAuxHeads | None = (
            PureVisionAuxHeads(
                self.cfg.backbone.d_model,
                num_color_roles=self.cfg.heads.num_color_roles,
            )
            if include_aux_heads
            else None
        )

    def parameter_summary(self) -> dict[str, int]:
        """Return exact inference parameter counts per module (excluding training-only aux heads)."""
        counts = {
            "mesh2token": sum(p.numel() for p in self.mesh2token.parameters()),
            "vision_stem": sum(p.numel() for p in self.vision_stem.parameters()),
            "backbone": sum(p.numel() for p in self.backbone.parameters()),
            "heads": sum(p.numel() for p in self.heads.parameters()),
            "mtp_subhead": sum(p.numel() for p in self.heads.mtp.parameters()),
        }
        counts["total_inference"] = (
            counts["mesh2token"]
            + counts["vision_stem"]
            + counts["backbone"]
            + counts["heads"]
        )
        return counts

    def forward_step(
        self,
        macro_e_part: torch.Tensor,
        macro_meta: torch.Tensor,
        macro_mask: torch.Tensor,
        local_e_part: torch.Tensor,
        local_meta: torch.Tensor,
        local_pos_mm: torch.Tensor,
        local_quat_xyzw: torch.Tensor,
        local_mask: torch.Tensor,
        local_contact_types: torch.Tensor | None = None,
        e_vocab: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        current_images: torch.Tensor | None = None,
        cached_pyramid: CachedVisionPyramid | None = None,
        current_render_pyramid: CachedVisionPyramid | None = None,
        camera_params: torch.Tensor | None = None,
        current_camera_params: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
        current_anchor_uv: torch.Tensor | None = None,
        focus_query: torch.Tensor | None = None,
        mode_id: torch.Tensor | None = None,
        style_latent: torch.Tensor | None = None,
        num_loops: int | None = None,
        focus_index: torch.Tensor | None = None,
        parent_anchors: dict[str, torch.Tensor] | None = None,
        child_anchors: dict[str, torch.Tensor] | None = None,
        parent_anchor_idx: torch.Tensor | None = None,
        child_anchor_idx: torch.Tensor | None = None,
        candidate_cos_sin: torch.Tensor | None = None,
        candidate_delta_mm: torch.Tensor | None = None,
        gradient_checkpointing: bool = False,
        vision_chunk_size: int | None = None,
        vision_drop_mask: torch.Tensor | None = None,
    ) -> Creator2StepOutput:
        B = local_e_part.shape[0]
        device = local_e_part.device
        if focus_query is None:
            # Derive initial focus query from mean of valid local parts
            mask_f = local_mask.to(local_e_part.dtype).unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            focus_query = (local_e_part * mask_f).sum(dim=1) / denom

        # Track view count and high-res pyramid for 3D->2D feature lifting & auxiliary alignment
        num_views_for_proj = 0
        if cached_pyramid is None and images is not None:
            cached_pyramid = self.vision_stem.encode_pyramid(
                images,
                gradient_checkpointing=gradient_checkpointing,
                chunk_size=vision_chunk_size,
            )
            if current_images is not None and current_render_pyramid is None:
                current_render_pyramid = self.vision_stem.encode_pyramid(
                    current_images,
                    gradient_checkpointing=gradient_checkpointing,
                    chunk_size=vision_chunk_size,
                )

        # Auto-derive real frontier anchor_uv from the most recently placed valid local part
        # whenever known camera_params are available and caller did not supply anchor_uv.
        eff_anchor_uv = anchor_uv
        if (
            eff_anchor_uv is None
            and cached_pyramid is not None
            and camera_params is not None
            and local_pos_mm is not None
            and local_e_part.shape[1] > 0
            and bool(local_mask.any())
        ):
            # local_meta[..., 10] is log1p(age)/6 -> minimum among valid parts is active frontier
            if local_meta is not None and local_meta.shape[-1] > 10:
                ages = local_meta[..., 10].float().masked_fill(~local_mask.to(torch.bool), 1e6)
                frontier_idx = ages.argmin(dim=1)  # [B]
            else:
                idx_grid = torch.arange(local_e_part.shape[1], device=device).unsqueeze(0).expand(B, -1)
                frontier_idx = idx_grid.masked_fill(~local_mask.to(torch.bool), -1).amax(dim=1).clamp_min(0)
            b_idx = torch.arange(B, device=device)
            frontier_pos = local_pos_mm[b_idx, frontier_idx].unsqueeze(1)  # [B, 1, 3]
            f_uv, f_in, _ = project_points_to_ndc_torch(
                frontier_pos, camera_params, image_size=self.cfg.vision.image_size
            )  # [B, V_cam, 1, 2], [B, V_cam, 1]
            has_part = local_mask.to(torch.bool).any(dim=1).view(B, 1, 1)
            f_valid = f_in & has_part
            sentinel = torch.full_like(f_uv, -2.0)
            eff_anchor_uv = torch.where(f_valid.unsqueeze(-1), f_uv, sentinel).squeeze(2)  # [B, V_cam, 2]
            if eff_anchor_uv.shape[1] == 1:
                eff_anchor_uv = eff_anchor_uv[:, 0]  # [B, 2]

        if cached_pyramid is not None and current_render_pyramid is not None:
            num_views_for_proj = int(cached_pyramid.feat_40x40.shape[1])
            vision_tokens = self.vision_stem.forward_dual_stream(
                target_pyramid=cached_pyramid,
                current_pyramid=current_render_pyramid,
                focus_query=focus_query,
                target_cam=camera_params,
                current_cam=current_camera_params,
                anchor_uv=eff_anchor_uv,
                current_anchor_uv=current_anchor_uv,
            )
        elif cached_pyramid is not None:
            num_views_for_proj = int(cached_pyramid.feat_40x40.shape[1])
            vision_tokens, _ = self.vision_stem.forward_from_pyramid(
                cached_pyramid,
                focus_query=focus_query,
                camera_params=camera_params,
                anchor_uv=eff_anchor_uv,
            )
        else:
            vision_tokens = self.vision_stem.forward_no_image(B, device, style_latent=style_latent)

        # Explicit 3D->2D high-res feature lifting onto placed local_tokens (0 in blind/wild mode)
        local_vis_feat: torch.Tensor | None = None
        local_vis_mask: torch.Tensor | None = None
        if (
            cached_pyramid is not None
            and camera_params is not None
            and local_pos_mm is not None
            and local_e_part.shape[1] > 0
        ):
            local_vis_feat, local_vis_mask = self.vision_stem.lift_local_features_from_pyramid(
                cached_pyramid.feat_40x40,
                local_pos_mm=local_pos_mm,
                camera_params=camera_params,
                local_mask=local_mask,
                image_size=self.cfg.vision.image_size,
            )

        # Optional per-sample blind-box vision dropout mask ([B] bool: True -> replace with [NO_IMAGE])
        if vision_drop_mask is not None and bool(vision_drop_mask.any()):
            no_img_toks = self.vision_stem.forward_no_image(
                B, device, style_latent=style_latent
            ).to(dtype=vision_tokens.dtype)
            drop_b = vision_drop_mask.to(device=device, dtype=torch.bool).view(B, 1, 1)
            vision_tokens = torch.where(drop_b, no_img_toks, vision_tokens)
            if local_vis_mask is not None:
                local_vis_mask = local_vis_mask & (~drop_b.squeeze(-1))

        bb_out = self.backbone(
            vision_tokens=vision_tokens,
            macro_e_part=macro_e_part,
            macro_meta=macro_meta,
            macro_mask=macro_mask,
            local_e_part=local_e_part,
            local_meta=local_meta,
            local_pos_mm=local_pos_mm,
            local_quat_xyzw=local_quat_xyzw,
            local_mask=local_mask,
            local_contact_types=local_contact_types,
            local_vis_feat=local_vis_feat,
            local_vis_mask=local_vis_mask,
            mode_id=mode_id,
            style_latent=style_latent,
            num_loops=num_loops,
            gradient_checkpointing=gradient_checkpointing,
        )

        act_out = self.heads(
            summary_token=bb_out.summary_token,
            macro_tokens=bb_out.macro_tokens,
            local_tokens=bb_out.local_tokens,
            macro_mask=macro_mask,
            local_mask=local_mask,
            e_vocab=e_vocab,
            focus_index=focus_index,
            parent_anchors=parent_anchors,
            child_anchors=child_anchors,
            parent_anchor_idx=parent_anchor_idx,
            child_anchor_idx=child_anchor_idx,
            candidate_cos_sin=candidate_cos_sin,
            candidate_delta_mm=candidate_delta_mm,
        )

        proj_uv = None
        proj_vis = None
        if self.proj_2d3d_aux is not None:
            if num_views_for_proj > 1:
                cam_toks = self.vision_stem.foveation.encode_camera(
                    B,
                    num_views_for_proj,
                    device,
                    camera_params,
                    dtype=bb_out.local_tokens.dtype,
                )
                proj_uv, proj_vis = self.proj_2d3d_aux.forward_multiview(
                    bb_out.local_tokens, cam_toks
                )
            else:
                proj_uv, proj_vis = self.proj_2d3d_aux(bb_out.local_tokens)

        vis_aux_out = None
        if self.vision_aux is not None and cached_pyramid is not None:
            # Strictly 3D-independent visual representation (zero foveation / focus_query / anchor_uv):
            # uses only global_tokens + camera conditioning + global spatial mean of feat_40x40
            # so PureVisionAuxHeads cannot leak or cheat from current 3D assembly state while sending
            # direct gradients into ConvNeXt-Pico, proj_20x20, proj_40x40, and camera projection.
            V_aux = int(cached_pyramid.feat_40x40.shape[1])
            pure_global = self.vision_stem.inject_camera_into_global(
                cached_pyramid.global_tokens, num_views=V_aux, camera_params=camera_params
            )  # [B, 100, d]
            pure_f40 = cached_pyramid.feat_40x40.mean(dim=(-2, -1)).to(dtype=pure_global.dtype)  # [B, V, d]
            pure_vis_tokens = self.vision_stem.out_norm(torch.cat([pure_global, pure_f40], dim=1))
            vis_aux_out = self.vision_aux(pure_vis_tokens, e_vocab=e_vocab)

        return Creator2StepOutput(
            backbone=bb_out,
            actions=act_out,
            proj_2d_uv=proj_uv,
            proj_2d_vis_logit=proj_vis,
            vision_aux=vis_aux_out,
        )
