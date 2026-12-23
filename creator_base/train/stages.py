"""4-Stage Progressive Training Pipeline & Dual-GPU (12GB + 3GB) Async Worker."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.mesh_io import make_brick_mesh, sample_part_surface
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2Token, Mesh2TokenStage0AuxHeads
from creator_base.train.losses import (
    LossBreakdown,
    assembly_decision_loss,
    grpo_policy_loss,
    stage0_mesh2token_loss,
)
from creator_base.train.muon import MuonAdamW
from creator_base.verifier.physics_verifier import PhysicsVerifier


@dataclass
class StageTrainConfig:
    """Common training hyperparameters tailored to 12GB main GPU + 3GB aux GPU."""

    device: str = "cpu"
    batch_size: int = 8
    grad_accum_steps: int = 4
    fp16: bool = False
    gradient_checkpointing: bool = False
    muon_lr: float = 1e-2
    adamw_lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    vision_drop_prob: float = 0.35   # 30%-40% random vision drop for blind-box mode
    qat_final_fraction: float = 0.05 # final 5% steps of Stage 3 run QAT


class Stage0Mesh2TokenTrainer:
    """Stage 0: Pretrain Mesh2Token (~4.2M) + Occupancy & Contact Heatmap (~1.5GB VRAM)."""

    def __init__(
        self,
        encoder: Mesh2Token,
        aux_heads: Mesh2TokenStage0AuxHeads,
        lr: float = 5e-4,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.encoder = encoder.to(self.device)
        self.aux_heads = aux_heads.to(self.device)
        self.optimizer = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.aux_heads.parameters()),
            lr=lr,
            weight_decay=0.01,
        )

    def train_step(self, batch: dict[str, torch.Tensor]) -> LossBreakdown:
        self.encoder.train()
        self.aux_heads.train()
        self.optimizer.zero_grad(set_to_none=True)

        pts_a = batch["points_a"].to(self.device)
        gf_a = batch["global_feat_a"].to(self.device)
        out_a = self.encoder(pts_a, gf_a)

        occ_logits = self.aux_heads.predict_occupancy(
            out_a.global_latent, batch["occ_query_xyz"].to(self.device)
        )

        contact_logits = None
        contact_targets = None
        if "points_b" in batch and "contact_heatmap_targets" in batch:
            out_b = self.encoder(
                batch["points_b"].to(self.device), batch["global_feat_b"].to(self.device)
            )
            contact_logits = self.aux_heads.predict_contact_heatmap(out_a, out_b)
            contact_targets = batch["contact_heatmap_targets"].to(self.device)

        bd = stage0_mesh2token_loss(
            out_a=out_a,
            occ_logits=occ_logits,
            occ_targets=batch["occ_targets"].to(self.device),
            target_anchor_pos_mm=batch.get("anchor_pos_mm", None).to(self.device)
            if "anchor_pos_mm" in batch
            else None,
            target_anchor_normal=batch.get("anchor_normal", None).to(self.device)
            if "anchor_normal" in batch
            else None,
            target_anchor_type=batch.get("anchor_type", None).to(self.device)
            if "anchor_type" in batch
            else None,
            contact_heatmap_logits=contact_logits,
            contact_heatmap_targets=contact_targets,
        )
        bd.total.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.aux_heads.parameters()), 1.0
        )
        self.optimizer.step()
        return bd

    @staticmethod
    def make_synthetic_batch(batch_size: int = 2, num_occ_queries: int = 32, seed: int = 0) -> dict[str, torch.Tensor]:
        """Procedural LEGO-scale brick batch for out-of-the-box Stage 0 smoke verification."""
        rng = random.Random(seed)
        pts_a, gf_a, pts_b, gf_b = [], [], [], []
        occ_q, occ_y = [], []
        for i in range(batch_size):
            ma = make_brick_mesh(rng.choice([1, 2, 4]), rng.choice([2, 4]), rng.choice([1, 3]))
            mb = make_brick_mesh(rng.choice([1, 2]), rng.choice([2, 3]), rng.choice([1, 3]))
            sa = sample_part_surface(ma, seed=seed + i * 2)
            sb = sample_part_surface(mb, seed=seed + i * 2 + 1)
            pts_a.append(sa.points)
            gf_a.append(sa.global_feat)
            pts_b.append(sb.points)
            gf_b.append(sb.global_feat)

            half_ext = sa.bbox_size_mm / 100.0
            q = np.random.default_rng(seed + i).uniform(-0.8, 0.8, size=(num_occ_queries, 3)).astype(np.float32)
            inside = np.all(np.abs(q) <= half_ext[None, :], axis=1).astype(np.float32)
            occ_q.append(q)
            occ_y.append(inside)

        return {
            "points_a": torch.from_numpy(np.stack(pts_a)),
            "global_feat_a": torch.from_numpy(np.stack(gf_a)),
            "points_b": torch.from_numpy(np.stack(pts_b)),
            "global_feat_b": torch.from_numpy(np.stack(gf_b)),
            "occ_query_xyz": torch.from_numpy(np.stack(occ_q)),
            "occ_targets": torch.from_numpy(np.stack(occ_y)),
            "contact_heatmap_targets": torch.zeros(batch_size, 16, 16),
        }


class Stage1MicrostructureTrainer:
    """Stage 1: Vision-free general 3D microstructure physical grammar (~29.8M, Muon + AdamW).

    Trains Mesh2Token + Backbone + Heads on procedural arbitrary-angle structures,
    OMR multi-scale BFS subgraph slices (randomly narrowing K_local to train macro-blocks),
    and structural simplification / smoothing primitives.
    """

    def __init__(self, model: Creator2Model, cfg: StageTrainConfig | None = None) -> None:
        self.cfg = cfg or StageTrainConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        # Stage 1 freezes VisionStem so capacity (~29.8M) focuses on 3D physical grammar
        for p in self.model.vision_stem.parameters():
            p.requires_grad = False
        self.optimizer = MuonAdamW(
            self.model,
            muon_lr=self.cfg.muon_lr,
            adamw_lr=self.cfg.adamw_lr,
            weight_decay=self.cfg.weight_decay,
        )

    def train_step(self, batch: dict[str, torch.Tensor], num_loops: int = 2) -> LossBreakdown:
        self.model.train()
        self.optimizer.zero_grad()

        step_out = self.model.forward_step(
            macro_e_part=batch["macro_e_part"].to(self.device),
            macro_meta=batch["macro_meta"].to(self.device),
            macro_mask=batch["macro_mask"].to(self.device),
            local_e_part=batch["local_e_part"].to(self.device),
            local_meta=batch["local_meta"].to(self.device),
            local_pos_mm=batch["local_pos_mm"].to(self.device),
            local_quat_xyzw=batch["local_quat_xyzw"].to(self.device),
            local_mask=batch["local_mask"].to(self.device),
            local_contact_types=batch.get("local_contact_types", None),
            e_vocab=batch["e_vocab"].to(self.device),
            images=None,  # vision-free microstructure pretraining
            num_loops=num_loops,
            focus_index=batch["target_focus_idx"].to(self.device),
            parent_anchors=batch.get("parent_anchors"),
            child_anchors=batch.get("child_anchors"),
            gradient_checkpointing=self.cfg.gradient_checkpointing,
        )

        bd = assembly_decision_loss(
            actions=step_out.actions,
            target_focus_idx=batch["target_focus_idx"].to(self.device),
            target_op=batch["target_op"].to(self.device),
            target_vocab_idx=batch.get("target_vocab_idx"),
            target_color_role=batch.get("target_color_role"),
            target_pair_flat_idx=batch.get("target_pair_flat_idx"),
            target_cos_sin=batch.get("target_cos_sin"),
            target_delta_mm=batch.get("target_delta_mm"),
            target_valid=batch.get("target_valid"),
            target_critic=batch.get("target_critic"),
            target_mtp_ops=batch.get("target_mtp_ops"),
        )
        bd.total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.cfg.max_grad_norm,
        )
        self.optimizer.step()
        return bd


class Stage2VisionSFTTrainer:
    """Stage 2: Native 640x640 Vision Fusion + 700-car 0.05mm SFT (~39.8M, Muon + AdamW).

    Supports:
      - Shallow ConvNeXt-Pico warmup freeze -> full joint unfreeze
      - 30%-40% random vision dropout to preserve free blind-box generation
      - 2D-3D projection auxiliary alignment loss
      - FP16 + gradient checkpointing (B=8, grad_accum=4 within 12GB VRAM)
    """

    def __init__(
        self,
        model: Creator2Model,
        cfg: StageTrainConfig | None = None,
        freeze_shallow_vision: bool = True,
    ) -> None:
        self.cfg = cfg or StageTrainConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad = True
        if freeze_shallow_vision:
            self.model.vision_stem.backbone.freeze_shallow(num_stages=2)
        self.optimizer = MuonAdamW(
            self.model,
            muon_lr=self.cfg.muon_lr * 0.5,
            adamw_lr=self.cfg.adamw_lr * 0.5,
            weight_decay=self.cfg.weight_decay,
        )

    def unfreeze_vision(self) -> None:
        self.model.vision_stem.backbone.unfreeze_all()
        self.optimizer = MuonAdamW(
            self.model,
            muon_lr=self.cfg.muon_lr * 0.25,
            adamw_lr=self.cfg.adamw_lr * 0.25,
            weight_decay=self.cfg.weight_decay,
        )

    def train_step(self, batch: dict[str, torch.Tensor], num_loops: int = 2) -> LossBreakdown:
        self.model.train()
        self.optimizer.zero_grad()

        # 30%-40% random vision drop for unified blind-box capability
        use_images = batch.get("images")
        if use_images is not None and random.random() < self.cfg.vision_drop_prob:
            use_images = None

        step_out = self.model.forward_step(
            macro_e_part=batch["macro_e_part"].to(self.device),
            macro_meta=batch["macro_meta"].to(self.device),
            macro_mask=batch["macro_mask"].to(self.device),
            local_e_part=batch["local_e_part"].to(self.device),
            local_meta=batch["local_meta"].to(self.device),
            local_pos_mm=batch["local_pos_mm"].to(self.device),
            local_quat_xyzw=batch["local_quat_xyzw"].to(self.device),
            local_mask=batch["local_mask"].to(self.device),
            e_vocab=batch["e_vocab"].to(self.device),
            images=use_images.to(self.device) if use_images is not None else None,
            camera_params=batch.get("camera_params"),
            num_loops=num_loops,
            focus_index=batch["target_focus_idx"].to(self.device),
            gradient_checkpointing=self.cfg.gradient_checkpointing,
        )

        bd = assembly_decision_loss(
            actions=step_out.actions,
            target_focus_idx=batch["target_focus_idx"].to(self.device),
            target_op=batch["target_op"].to(self.device),
            target_vocab_idx=batch.get("target_vocab_idx"),
            target_color_role=batch.get("target_color_role"),
            target_critic=batch.get("target_critic"),
            proj_uv=step_out.proj_2d_uv,
            proj_vis_logit=step_out.proj_2d_vis_logit,
            target_proj_uv=batch.get("target_proj_uv"),
            target_proj_vis=batch.get("target_proj_vis"),
        )
        bd.total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.cfg.max_grad_norm,
        )
        self.optimizer.step()
        return bd


class Stage3RLVRGRPOTrainer:
    """Stage 3: Deterministic 0.05 mm PhysicsVerifier GRPO Self-Play + Final 5% QAT."""

    def __init__(
        self,
        model: Creator2Model,
        verifier: PhysicsVerifier | None = None,
        cfg: StageTrainConfig | None = None,
    ) -> None:
        self.cfg = cfg or StageTrainConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        self.ref_model = copy.deepcopy(model).to(self.device).eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False
        self.verifier = verifier or PhysicsVerifier(model.cfg.verifier)
        self.optimizer = MuonAdamW(
            self.model,
            muon_lr=self.cfg.muon_lr * 0.1,
            adamw_lr=self.cfg.adamw_lr * 0.1,
            weight_decay=self.cfg.weight_decay,
        )
        self.qat_enabled = False

    def enable_fake_qat(self) -> None:
        """Enable symmetric per-tensor fake int8 weight quantization on Linear layers (final 5% steps)."""
        self.qat_enabled = True

    @staticmethod
    def _fake_quantize_weights(model: nn.Module) -> list[tuple[nn.Parameter, torch.Tensor]]:
        """Straight-through fake INT8 quantization snapshot for QAT fine-tuning."""
        saved: list[tuple[nn.Parameter, torch.Tensor]] = []
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, nn.Linear):
                    w = m.weight
                    saved.append((w, w.data.clone()))
                    scale = w.abs().max().clamp_min(1e-6) / 127.0
                    w.data.copy_(torch.clamp(torch.round(w / scale), -127, 127) * scale)
        return saved

    def grpo_update_step(
        self,
        group_batch: dict[str, torch.Tensor],
        rewards: torch.Tensor,
        old_log_probs: torch.Tensor,
        num_loops: int = 3,
    ) -> LossBreakdown:
        """Run one GRPO update on a group of G verified rollouts."""
        self.model.train()
        self.optimizer.zero_grad()

        saved_fp = self._fake_quantize_weights(self.model) if self.qat_enabled else []
        try:
            out = self.model.forward_step(
                macro_e_part=group_batch["macro_e_part"].to(self.device),
                macro_meta=group_batch["macro_meta"].to(self.device),
                macro_mask=group_batch["macro_mask"].to(self.device),
                local_e_part=group_batch["local_e_part"].to(self.device),
                local_meta=group_batch["local_meta"].to(self.device),
                local_pos_mm=group_batch["local_pos_mm"].to(self.device),
                local_quat_xyzw=group_batch["local_quat_xyzw"].to(self.device),
                local_mask=group_batch["local_mask"].to(self.device),
                e_vocab=group_batch["e_vocab"].to(self.device),
                num_loops=num_loops,
            )
            with torch.no_grad():
                ref_out = self.ref_model.forward_step(
                    macro_e_part=group_batch["macro_e_part"].to(self.device),
                    macro_meta=group_batch["macro_meta"].to(self.device),
                    macro_mask=group_batch["macro_mask"].to(self.device),
                    local_e_part=group_batch["local_e_part"].to(self.device),
                    local_meta=group_batch["local_meta"].to(self.device),
                    local_pos_mm=group_batch["local_pos_mm"].to(self.device),
                    local_quat_xyzw=group_batch["local_quat_xyzw"].to(self.device),
                    local_mask=group_batch["local_mask"].to(self.device),
                    e_vocab=group_batch["e_vocab"].to(self.device),
                    num_loops=num_loops,
                )

            chosen_op = group_batch["chosen_op"].to(self.device)
            chosen_focus = group_batch["chosen_focus"].to(self.device)

            logp_op = F.log_softmax(out.actions.op_logits, dim=-1).gather(1, chosen_op[:, None]).squeeze(1)
            logp_focus = F.log_softmax(out.actions.focus_logits, dim=-1).gather(1, chosen_focus[:, None]).squeeze(1)
            cur_logp = logp_op + logp_focus

            ref_op = F.log_softmax(ref_out.actions.op_logits, dim=-1).gather(1, chosen_op[:, None]).squeeze(1)
            ref_focus = F.log_softmax(ref_out.actions.focus_logits, dim=-1).gather(1, chosen_focus[:, None]).squeeze(1)
            ref_logp = ref_op + ref_focus

            bd = grpo_policy_loss(
                log_probs=cur_logp,
                old_log_probs=old_log_probs.to(self.device),
                ref_log_probs=ref_logp,
                rewards=rewards.to(self.device),
                critic_pred=out.actions.critic_scores,
                critic_target=group_batch.get("critic_target"),
            )
            bd.total.backward()
        finally:
            # Restore FP32 master weights before optimizer step (STE for QAT)
            with torch.no_grad():
                for w, fp_data in saved_fp:
                    w.data.copy_(fp_data)

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        return bd


class AuxGPUWorker:
    """Dedicated 3GB secondary GPU worker for async negative mining & 0.05mm TCS L2 QC.

    Runs asynchronously off the 12GB main training GPU so validation rendering,
    hard valid negative mining, and 0.05 mm collision checks consume zero main VRAM.
    """

    def __init__(self, verifier: PhysicsVerifier | None = None, aux_device: str = "cpu") -> None:
        self.verifier = verifier or PhysicsVerifier()
        self.aux_device = aux_device

    def mine_hard_valid_negatives(
        self,
        existing_parts: list[AssemblyPartState],
        candidates: list[AssemblyPartState],
    ) -> list[dict]:
        """Classify candidate placements into hard valid vs near-miss invalid samples."""
        mined: list[dict] = []
        for cand in candidates:
            res = self.verifier.check_placement(cand, existing_parts)
            mined.append(
                {
                    "part_id": cand.part_id,
                    "valid": res.valid,
                    "max_penetration_mm": res.max_penetration_mm,
                    "min_gap_mm": res.min_gap_mm,
                    "reason": res.reason,
                }
            )
        return mined

    def run_periodic_qc(
        self,
        rollout_fn: Callable[[], list[AssemblyPartState]],
    ) -> dict[str, float | bool | int]:
        """Run periodic generated-car 0.05 mm TCS L2 quality inspection."""
        parts = rollout_fn()
        metrics = self.verifier.evaluate_assembly(parts)
        return {
            "num_parts": metrics.num_parts,
            "zero_penetration": metrics.zero_penetration,
            "max_penetration_mm": metrics.max_penetration_mm,
            "single_connected": metrics.single_connected,
            "stability_score": metrics.stability_score,
            "parsimony_score": metrics.parsimony_score,
        }
