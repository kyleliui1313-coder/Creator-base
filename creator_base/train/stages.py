"""4-Stage Progressive Training Pipeline & Dual-GPU (12GB + 3GB) Async Worker."""

from __future__ import annotations

import copy
import json
import random
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.mesh_io import make_brick_mesh, sample_part_surface
from creator_base.geometry.stage0_labels import (
    compute_calibrated_occupancy_metrics,
    sample_stage0_geometry_queries,
)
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
from creator_base.vision.renderer import augment_images_gpu, prepare_images_tensor


def _to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors and nested dicts/lists to target device (CUDA-safe)."""
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_device(v, device) for v in obj)
    return obj


def _make_autocast(device: torch.device, enabled: bool, *, bf16: bool = False):
    if not enabled and not bf16:
        return nullcontext()
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    if bf16 or dev_type == "cpu":
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    return torch.amp.autocast(device_type=dev_type, dtype=dtype)


def _resolve_live_vocab(model: Creator2Model, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Use live Mesh2Token forward if raw `vocab_points` are provided, else use precomputed `e_vocab`."""
    if "vocab_points" in batch and "vocab_global_feat" in batch:
        v_out = model.mesh2token(
            _to_device(batch["vocab_points"], device),
            _to_device(batch["vocab_global_feat"], device),
        )
        return v_out.e_part
    return _to_device(batch["e_vocab"], device)


class ZeroLeakageFilter:
    """Read-only training-data blacklist synced with Creator-Benchmark `splits_lock.json`."""

    def __init__(self, lock_data: dict[str, Any]) -> None:
        if "zero_leakage_exclusions" in lock_data:
            summary = lock_data.get("corpus_summary", {})
            lock_data = lock_data["zero_leakage_exclusions"]
            for key, field in (("heldout_omr_sets_count", "heldout_omr_set_ids"),
                               ("t4_unseen_ldraw_parts_count", "excluded_ldraw_part_ids")):
                if not lock_data.get(field):
                    raise ValueError(f"Missing benchmark exclusions: {field}")
                group = lock_data[field]
                values = [x for ids in group.values() for x in ids] if isinstance(group, dict) else group
                if key in summary and len(set(values)) != summary[key]:
                    raise ValueError(f"Benchmark exclusion count mismatch: {field}")
        heldout = lock_data.get("heldout_omr_set_ids", [])
        if isinstance(heldout, dict):
            heldout = [x for ids in heldout.values() for x in ids]
        self.excluded_ldraw_part_ids: set[str] = {
            self._part_key(str(x)) for x in lock_data.get("excluded_ldraw_part_ids", [])
        }
        self.heldout_omr_set_ids: set[str] = {
            self.set_key(str(x)) for x in heldout
        }
        self.heldout_real_world_image_hashes: set[str] = {
            str(x).lower() for x in lock_data.get("heldout_real_world_image_hashes", [])
        }
        self.excluded_external_mesh_hashes: set[str] = {
            str(x).lower() for x in lock_data.get("excluded_external_mesh_hashes", [])
        }

    @classmethod
    def from_lock_file(cls, path: str | Path) -> ZeroLeakageFilter:
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @staticmethod
    def _part_key(name: str) -> str:
        return Path(name.replace("\\", "/")).name.lower().removesuffix(".dat") + ".dat"

    @staticmethod
    def set_key(name: str) -> str:
        stem = Path(name.replace("\\", "/")).name.lower().removesuffix(".mpd").removesuffix(".ldr")
        match = re.match(r"^(\d+-\d+)(?=$|[ _.-])", stem)
        return match[1] if match else stem

    def is_part_allowed(self, part_id: str | None = None, mesh_sha256: str | None = None) -> bool:
        if part_id is not None and self._part_key(part_id) in self.excluded_ldraw_part_ids:
            return False
        if mesh_sha256 is not None and mesh_sha256.lower() in self.excluded_external_mesh_hashes:
            return False
        return True

    def is_omr_set_allowed(self, set_id: str) -> bool:
        return self.set_key(set_id) not in self.heldout_omr_set_ids

    def is_image_allowed(self, image_sha256: str) -> bool:
        return image_sha256.lower() not in self.heldout_real_world_image_hashes


@dataclass
class StageTrainConfig:
    """Common training hyperparameters tailored to 12GB main GPU + 3GB aux GPU."""

    device: str = "cpu"
    batch_size: int = 8
    grad_accum_steps: int = 1
    fp16: bool = False
    bf16: bool = False
    gradient_checkpointing: bool = False
    muon_lr: float = 1e-2
    adamw_lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.0
    proj_weight: float = 0.3
    vis_aux_weight: float = 0.5
    image_aug: bool = False
    image_aug_brightness: float = 0.20
    image_aug_contrast: float = 0.20
    image_aug_color_jitter: float = 0.10
    image_aug_erasing_prob: float = 0.50
    freeze_mesh2token: bool = True   # Lock Stage 0A/0B geometry IoU & port semantics in Stage 1
    vision_drop_prob: float = 0.35   # 30%-40% random vision drop for blind-box mode
    color_meta_drop_prob: float = 0.0  # Drop local_meta[:,0:8] color one-hots on image-present steps only
    qat_final_fraction: float = 0.05 # final 5% steps of Stage 3 run QAT
    stochastic_recurrence: bool = False
    recurrence_probs: tuple[float, float, float, float] = (0.15, 0.35, 0.30, 0.20)
    deep_supervision_weight: float = 0.0


class Stage0Mesh2TokenTrainer:
    """Pretrain Mesh2Token with 33-token Occupancy/UDF and contact heatmap supervision."""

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

        pts_a = _to_device(batch["points_a"], self.device)
        gf_a = _to_device(batch["global_feat_a"], self.device)
        out_a = self.encoder(pts_a, gf_a)

        # Cross-attend over all 33 spatial tokens -> (occ_logits, udf_norm)
        occ_logits, udf_pred = self.aux_heads.decode_part(out_a, _to_device(batch["occ_query_xyz"], self.device))

        contact_logits = None
        contact_targets = None
        if "points_b" in batch and "contact_heatmap_targets" in batch:
            out_b = self.encoder(
                _to_device(batch["points_b"], self.device),
                _to_device(batch["global_feat_b"], self.device),
            )
            contact_logits = self.aux_heads.predict_contact_heatmap(out_a, out_b)
            contact_targets = _to_device(batch["contact_heatmap_targets"], self.device)

        bd = stage0_mesh2token_loss(
            out_a=out_a,
            occ_logits=occ_logits,
            occ_targets=_to_device(batch["occ_targets"], self.device),
            udf_pred=udf_pred if "udf_targets" in batch else None,
            udf_targets=_to_device(batch.get("udf_targets"), self.device),
            target_anchor_pos_mm=_to_device(batch.get("anchor_pos_mm"), self.device),
            target_anchor_normal=_to_device(batch.get("anchor_normal"), self.device),
            target_anchor_type=_to_device(batch.get("anchor_type"), self.device),
            contact_heatmap_logits=contact_logits,
            contact_heatmap_targets=contact_targets,
        )
        bd.total.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.aux_heads.parameters()), 1.0
        )
        self.optimizer.step()
        return bd

    @torch.no_grad()
    def evaluate_batch(
        self,
        batch: dict[str, torch.Tensor],
        train_pos_ratio: float | None = None,
    ) -> dict[str, float]:
        """Evaluate calibrated Occupancy Micro IoU/BCE and Truncated UDF MAE (in mm)."""
        was_enc = self.encoder.training
        was_aux = self.aux_heads.training
        self.encoder.eval()
        self.aux_heads.eval()
        try:
            pts_a = _to_device(batch["points_a"], self.device)
            gf_a = _to_device(batch["global_feat_a"], self.device)
            out_a = self.encoder(pts_a, gf_a)
            occ_logits, udf_pred = self.aux_heads.decode_part(out_a, _to_device(batch["occ_query_xyz"], self.device))
            metrics = compute_calibrated_occupancy_metrics(
                logits=occ_logits.cpu().numpy(),
                targets=batch["occ_targets"].cpu().numpy(),
                train_pos_ratio=train_pos_ratio,
            )
            if "udf_targets" in batch:
                udf_tgt = batch["udf_targets"].to(self.device).float()
                udf_mae_mm = float((udf_pred - udf_tgt).abs().mean().item() * self.aux_heads.max_udf_mm)
                metrics["udf_mae_mm"] = udf_mae_mm
            return metrics
        finally:
            if was_enc:
                self.encoder.train()
            if was_aux:
                self.aux_heads.train()

    @staticmethod
    def make_synthetic_batch(
        batch_size: int = 2,
        num_occ_queries: int = 64,
        seed: int = 0,
        voxel_resolution: int = 32,
    ) -> dict[str, torch.Tensor]:
        """Procedural LEGO-scale brick batch with overlap-immune Flood-Fill Occupancy & exact UDF."""
        rng = random.Random(seed)
        pts_a, gf_a, pts_b, gf_b = [], [], [], []
        occ_q, occ_y, udf_y = [], [], []
        for i in range(batch_size):
            ma = make_brick_mesh(rng.choice([1, 2, 4]), rng.choice([2, 4]), rng.choice([1, 3]))
            mb = make_brick_mesh(rng.choice([1, 2]), rng.choice([2, 3]), rng.choice([1, 3]))
            sa = sample_part_surface(ma, seed=seed + i * 2)
            sb = sample_part_surface(mb, seed=seed + i * 2 + 1)
            pts_a.append(sa.points)
            gf_a.append(sa.global_feat)
            pts_b.append(sb.points)
            gf_b.append(sb.global_feat)

            geo = sample_stage0_geometry_queries(
                ma,
                num_queries=num_occ_queries,
                voxel_resolution=voxel_resolution,
                seed=seed + i,
            )
            occ_q.append(geo.query_xyz_scaled)
            occ_y.append(geo.occupancy)
            udf_y.append(geo.udf_norm)

        return {
            "points_a": torch.from_numpy(np.stack(pts_a)),
            "global_feat_a": torch.from_numpy(np.stack(gf_a)),
            "points_b": torch.from_numpy(np.stack(pts_b)),
            "global_feat_b": torch.from_numpy(np.stack(gf_b)),
            "occ_query_xyz": torch.from_numpy(np.stack(occ_q)),
            "occ_targets": torch.from_numpy(np.stack(occ_y)),
            "udf_targets": torch.from_numpy(np.stack(udf_y)),
            "contact_heatmap_targets": torch.zeros(batch_size, 16, 16),
        }


class Stage1MicrostructureTrainer:
    """Stage 1: Vision-free general 3D microstructure physical grammar (Muon + AdamW).

    Trains RecurrentUnifiedBackbone (~20.7M) + ActionAndCriticHeads (~4.17M) with
    VisionStem frozen and Mesh2Token optionally frozen (`freeze_mesh2token=True` by
    default) to lock Stage 0A/0B geometry IoU & port semantics with zero drift.
    """

    def __init__(self, model: Creator2Model, cfg: StageTrainConfig | None = None) -> None:
        self.cfg = cfg or StageTrainConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad = True
        # Stage 1 freezes VisionStem so capacity focuses purely on 3D physical grammar
        for p in self.model.vision_stem.parameters():
            p.requires_grad = False
        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
        self.optimizer = MuonAdamW(
            self.model,
            muon_lr=self.cfg.muon_lr,
            adamw_lr=self.cfg.adamw_lr,
            weight_decay=self.cfg.weight_decay,
        )
        use_scaler = bool(self.cfg.fp16 and not self.cfg.bf16 and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self._accum_step = 0
        self.last_grad_norm: float | None = None
        self.optimizer.zero_grad()

    def load_stage0b_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Load trained Stage 0B (or Stage 0A) Mesh2Token weights into `model.mesh2token`."""
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc_state = None
        if isinstance(raw, dict):
            for key in ("mesh2token", "encoder", "enc", "model_state_dict"):
                if key in raw and isinstance(raw[key], dict):
                    enc_state = raw[key]
                    break
            if enc_state is None and "model" in raw and isinstance(raw["model"], dict):
                sd = raw["model"]
                if any(k.startswith("mesh2token.") for k in sd):
                    enc_state = {
                        k[len("mesh2token.") :]: v
                        for k, v in sd.items()
                        if k.startswith("mesh2token.")
                    }
                else:
                    enc_state = sd
            elif enc_state is None and any(k.startswith("point_mlp.") for k in raw):
                enc_state = raw
        if enc_state is None:
            raise ValueError(f"Could not locate Mesh2Token weights inside {ckpt_path}")
        res = self.model.mesh2token.load_state_dict(enc_state, strict=False)
        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
            self.model.mesh2token.eval()
        return {
            "loaded_mesh2token": True,
            "missing": list(res.missing_keys),
            "unexpected": list(res.unexpected_keys),
            "mesh2token_frozen": bool(self.cfg.freeze_mesh2token),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int = 0,
        metrics: dict[str, float] | None = None,
    ) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": int(epoch),
                "model": self.model.state_dict(),
                "mesh2token": self.model.mesh2token.state_dict(),
                "stage1_cfg": {
                    "muon_lr": self.cfg.muon_lr,
                    "adamw_lr": self.cfg.adamw_lr,
                    "weight_decay": self.cfg.weight_decay,
                    "freeze_mesh2token": self.cfg.freeze_mesh2token,
                },
                "metrics": metrics or {},
            },
            p,
        )

    def load_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        res = self.model.load_state_dict(sd, strict=False)
        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
        return {
            "loaded_model": True,
            "missing": list(res.missing_keys),
            "unexpected": list(res.unexpected_keys),
            "epoch": int(raw.get("epoch", 0)) if isinstance(raw, dict) else 0,
        }

    def flush_grad(self) -> bool:
        """Apply any pending accumulated gradients at the end of an epoch."""
        if self._accum_step % max(1, int(self.cfg.grad_accum_steps)) == 0:
            return False
        self.optimizer.clip_and_step(self.cfg.max_grad_norm, scaler=self.scaler)
        self.optimizer.zero_grad()
        self._accum_step = 0
        return True

    def train_step(self, batch: dict[str, Any], num_loops: int = 2) -> LossBreakdown:
        self.model.train()
        self.model.vision_stem.eval()
        if self.cfg.freeze_mesh2token:
            self.model.mesh2token.eval()
        eff_loops = int(num_loops)
        if self.cfg.stochastic_recurrence:
            max_r = int(self.model.cfg.backbone.max_recurrence)
            probs = torch.tensor(self.cfg.recurrence_probs[:max_r], dtype=torch.float32)
            probs = probs / probs.sum().clamp_min(1e-6)
            eff_loops = int(torch.multinomial(probs, num_samples=1).item()) + 1
        accum = max(1, int(self.cfg.grad_accum_steps))
        local_mask = _to_device(batch["local_mask"], self.device)

        with _make_autocast(self.device, self.cfg.fp16 or self.cfg.bf16, bf16=self.cfg.bf16):
            e_vocab = _resolve_live_vocab(self.model, batch, self.device)
            common_step_kwargs = dict(
                macro_e_part=_to_device(batch["macro_e_part"], self.device),
                macro_meta=_to_device(batch["macro_meta"], self.device),
                macro_mask=_to_device(batch["macro_mask"], self.device),
                local_e_part=_to_device(batch["local_e_part"], self.device),
                local_meta=_to_device(batch["local_meta"], self.device),
                local_pos_mm=_to_device(batch["local_pos_mm"], self.device),
                local_quat_xyzw=_to_device(batch["local_quat_xyzw"], self.device),
                local_mask=local_mask,
                local_contact_types=_to_device(batch.get("local_contact_types"), self.device),
                e_vocab=e_vocab,
                images=None,  # vision-free microstructure pretraining
                focus_index=_to_device(batch["target_focus_idx"], self.device),
                parent_anchors=_to_device(batch.get("parent_anchors"), self.device),
                child_anchors=_to_device(batch.get("child_anchors"), self.device),
                parent_anchor_idx=_to_device(batch.get("parent_anchor_idx"), self.device),
                child_anchor_idx=_to_device(batch.get("child_anchor_idx"), self.device),
                candidate_cos_sin=_to_device(batch.get("candidate_cos_sin"), self.device),
                candidate_delta_mm=_to_device(batch.get("candidate_delta_mm"), self.device),
                gradient_checkpointing=self.cfg.gradient_checkpointing,
            )
            step_out = self.model.forward_step(**common_step_kwargs, num_loops=eff_loops)

            loss_kwargs = dict(
                target_focus_idx=_to_device(batch["target_focus_idx"], self.device),
                target_op=_to_device(batch["target_op"], self.device),
                target_vocab_idx=_to_device(batch.get("target_vocab_idx"), self.device),
                target_color_role=_to_device(batch.get("target_color_role"), self.device),
                target_pair_flat_idx=_to_device(batch.get("target_pair_flat_idx"), self.device),
                target_cos_sin=_to_device(batch.get("target_cos_sin"), self.device),
                target_angle_mode=_to_device(batch.get("target_angle_mode"), self.device),
                target_delta_mm=_to_device(batch.get("target_delta_mm"), self.device),
                target_zero_delta=_to_device(batch.get("target_zero_delta"), self.device),
                target_valid=_to_device(batch.get("target_valid"), self.device),
                target_critic=_to_device(batch.get("target_critic"), self.device),
                target_mtp_ops=_to_device(batch.get("target_mtp_ops"), self.device),
                target_mtp_colors=_to_device(batch.get("target_mtp_colors"), self.device),
                target_mtp_vocab=_to_device(batch.get("target_mtp_vocab"), self.device),
                local_mask=local_mask,
                parent_anchor_mask=_to_device(batch.get("parent_anchor_mask"), self.device),
                child_anchor_mask=_to_device(batch.get("child_anchor_mask"), self.device),
            )
            bd = assembly_decision_loss(actions=step_out.actions, **loss_kwargs)
            bd.terms["num_loops"] = float(eff_loops)

            ds_w = float(self.cfg.deep_supervision_weight)
            if ds_w > 0.0 and eff_loops > 1:
                out_r1 = self.model.forward_step(**common_step_kwargs, num_loops=1)
                bd_r1 = assembly_decision_loss(actions=out_r1.actions, **loss_kwargs)
                bd.total = bd.total + ds_w * bd_r1.total
                bd.terms["deep_sup_r1"] = float(bd_r1.total.detach().item())
            scaled_loss = bd.total / float(accum)

        if self.scaler is not None:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        self._accum_step += 1
        if self._accum_step % accum == 0:
            self.optimizer.clip_and_step(self.cfg.max_grad_norm, scaler=self.scaler)
            self.last_grad_norm = self.optimizer.last_grad_norm
            self.optimizer.zero_grad()
        return bd


class Stage2VisionSFTTrainer:
    """Stage 2: Native 640x640 Vision Fusion + Multimodal Assembly SFT (~39.0M, Muon + AdamW).

    Supports:
      - Permanent Stage 0B Mesh2Token freeze (`cfg.freeze_mesh2token=True`) to prevent geometry forgetting
      - Two-phase schedule:
          * Phase 1 (`adapter_warmup=True`): freeze ConvNeXt backbone, Transformer backbone & ActionHeads;
            train only vision adapters, foveation, world_pose_proj, and 2D-3D projection head.
          * Phase 2 (`unfreeze_backbone_and_heads()` / `unfreeze_vision()`): state-preserving joint
            fine-tuning with discriminative AdamW LR for pretrained ConvNeXt-Pico (never sent to Muon!).
      - Safe Stage 1B -> pretrained ConvNeXt-Pico checkpoint loading order (preserves `no_image_tokens`)
      - Per-sample random vision dropout (suppressing 2D-3D projection loss only on dropped samples)
      - Full variable-length `parent_anchor_mask` & `child_anchor_mask` forwarding
      - FP16 AMP + gradient accumulation + Vision/Backbone gradient checkpointing (< 4.5 GB on 3060 12GB)
    """

    def __init__(
        self,
        model: Creator2Model,
        cfg: StageTrainConfig | None = None,
        freeze_shallow_vision: bool = True,
        adapter_warmup: bool = False,
        freeze_backbone: bool = False,
        vision_backbone_lr: float | None = None,
        vision_chunk_size: int | None = 4,
        joint_muon_lr: float | None = None,
        joint_adamw_lr: float | None = None,
        joint_vision_backbone_lr: float | None = None,
    ) -> None:
        self.cfg = cfg or StageTrainConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        self.vision_chunk_size = vision_chunk_size
        self._adapter_warmup = bool(adapter_warmup)
        self._freeze_shallow_vision = bool(freeze_shallow_vision)
        self._freeze_backbone = bool(freeze_backbone)
        self._joint_muon_lr = float(joint_muon_lr) if joint_muon_lr is not None else None
        self._joint_adamw_lr = float(joint_adamw_lr) if joint_adamw_lr is not None else None
        self._joint_vision_backbone_lr = (
            float(joint_vision_backbone_lr) if joint_vision_backbone_lr is not None else None
        )

        for p in self.model.parameters():
            p.requires_grad = True

        # Always keep Stage 0B Mesh2Token frozen when requested (prevents geometry IoU forgetting)
        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
            self.model.mesh2token.eval()
        if self.model.stage0_aux is not None:
            for p in self.model.stage0_aux.parameters():
                p.requires_grad = False
            self.model.stage0_aux.eval()

        if adapter_warmup:
            # Phase 1: align vision adapters, foveation, world_pose_proj, vis_lift, vis_xattn, mode_tokens, aux heads
            self.model.vision_stem.backbone.freeze_shallow(num_stages=4)
            for p in self.model.backbone.parameters():
                p.requires_grad = False
            for p in self.model.backbone.world_pose_proj.parameters():
                p.requires_grad = True
            for p in self.model.backbone.vis_lift_norm.parameters():
                p.requires_grad = True
            for p in self.model.backbone.vis_lift_proj.parameters():
                p.requires_grad = True
            self.model.backbone.mode_tokens_bank.requires_grad = True
            for p in self.model.heads.parameters():
                p.requires_grad = False
            for p in self.model.heads.vocab_color.vis_xattn.parameters():
                p.requires_grad = True
        else:
            if freeze_shallow_vision:
                self.model.vision_stem.backbone.freeze_shallow(num_stages=2)
            if self._freeze_backbone:
                self._apply_frozen_backbone_mask()

        vis_lr = (
            float(vision_backbone_lr)
            if vision_backbone_lr is not None
            else float(self.cfg.adamw_lr) * 0.20
        )
        self._init_vis_lr = vis_lr
        init_muon_lr = (
            self._joint_muon_lr
            if (not adapter_warmup and self._joint_muon_lr is not None)
            else self.cfg.muon_lr * 0.25
        )
        init_adamw_lr = (
            self._joint_adamw_lr
            if (not adapter_warmup and self._joint_adamw_lr is not None)
            else self.cfg.adamw_lr * 0.5
        )
        init_vis_lr = (
            self._joint_vision_backbone_lr
            if (not adapter_warmup and self._joint_vision_backbone_lr is not None)
            else vis_lr
        )
        self.optimizer = MuonAdamW(
            self.model,
            muon_lr=init_muon_lr,
            adamw_lr=init_adamw_lr,
            weight_decay=self.cfg.weight_decay,
            vision_backbone_lr=init_vis_lr,
        )
        use_scaler = bool(self.cfg.fp16 and not self.cfg.bf16 and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        self._accum_step = 0
        self.last_grad_norm: float | None = None
        self.optimizer.zero_grad()

    def _apply_frozen_backbone_mask(self) -> None:
        """Freeze the 20.9M Stage 1B Backbone & non-vocab heads while keeping visual bridges & VocabColorHead trainable."""
        for p in self.model.backbone.parameters():
            p.requires_grad = False
        for p in self.model.backbone.world_pose_proj.parameters():
            p.requires_grad = True
        for p in self.model.backbone.vis_lift_norm.parameters():
            p.requires_grad = True
        for p in self.model.backbone.vis_lift_proj.parameters():
            p.requires_grad = True
        self.model.backbone.mode_tokens_bank.requires_grad = True
        for p in self.model.heads.parameters():
            p.requires_grad = False
        for p in self.model.heads.vocab_color.parameters():
            p.requires_grad = True

    def load_stage1_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        preserve_vision_backbone: bool = True,
    ) -> dict[str, Any]:
        """Load Stage 1B weights (mesh2token, backbone, heads, no_image_tokens) cleanly.

        When `preserve_vision_backbone=True` (default), Stage 1's untrained random
        `vision_stem.backbone.*` weights are NOT loaded over a pretrained ConvNeXt-Pico,
        while `vision_stem.no_image_tokens` and `vision_stem.out_norm` ARE preserved so
        Stage 1B blind-box behavior stays calibrated at step 0. Also seeds vision mode slots
        `mode_tokens_bank[1/2]` from Stage 1B's trained `mode_tokens_bank[0]` to prevent
        untrained Gaussian noise distribution shift at step 0.
        """
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        if not isinstance(sd, dict) or "stage2_cfg" in raw:
            raise ValueError("Expected a Stage 1 model checkpoint")
        expected = self.model.state_dict()
        optional = (
            "stage0_aux.",
            "proj_2d3d_aux.",
            "vision_aux.",
            "backbone.world_pose_proj.",
            "backbone.vis_lift_norm.",
            "backbone.vis_lift_proj.",
            "vision_stem.edge_80_to_40.",
            "vision_stem.plucker_proj.",
            "vision_stem.cross_view_attn.",
            "heads.vocab_color.vis_xattn.",
        )
        skip = ("vision_stem.backbone.",) if preserve_vision_backbone else ()
        filtered = {k: v for k, v in sd.items() if not k.startswith(skip)}
        missing = [k for k in expected if not k.startswith(optional + skip) and k not in filtered]
        invalid = [k for k, v in filtered.items() if k not in expected
                   or not torch.is_tensor(v) or v.shape != expected[k].shape]
        if missing or invalid:
            raise ValueError(f"Incompatible Stage 1 checkpoint: missing={missing[:8]}, invalid={invalid[:8]}")
        res = self.model.load_state_dict(filtered, strict=False)
        with torch.no_grad():
            bank = self.model.backbone.mode_tokens_bank
            bank[1].copy_(bank[0])
            bank[2].copy_(bank[0])
        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
            self.model.mesh2token.eval()
        return {
            "loaded_stage1": True,
            "loaded_tensors": len(filtered),
            "missing": list(res.missing_keys),
            "unexpected": list(res.unexpected_keys),
            "epoch": int(raw.get("epoch", 0)) if isinstance(raw, dict) else 0,
        }

    def load_pretrained_vision(
        self,
        model_name: str = "convnext_pico",
        weights_path: str | Path | None = None,
        strict_complete: bool = True,
    ) -> dict[str, Any]:
        """Load 100% of pretrained ConvNeXt-Pico weights (asserting zero silent drops)."""
        loaded = self.model.vision_stem.backbone.load_pretrained_timm(
            model_name=model_name,
            weights_path=str(weights_path) if weights_path is not None else None,
            strict_complete=strict_complete,
        )
        return {"loaded_vision_tensors": int(loaded), "model_name": model_name}

    def unfreeze_joint_finetune(
        self,
        unfreeze_deep_vision_stages: int = 2,
        *,
        joint_muon_lr: float | None = None,
        joint_adamw_lr: float | None = None,
        joint_vision_backbone_lr: float | None = None,
    ) -> int:
        """Transition Phase 1 -> Phase 2: unfreeze deep ConvNeXt stages and (unless frozen) Backbone/Heads."""
        self._adapter_warmup = False
        if self._freeze_backbone:
            self._apply_frozen_backbone_mask()
        else:
            for p in self.model.backbone.parameters():
                p.requires_grad = True
            for p in self.model.heads.parameters():
                p.requires_grad = True
        keep_frozen = max(0, 4 - int(unfreeze_deep_vision_stages))
        self.model.vision_stem.backbone.unfreeze_all()
        if keep_frozen > 0:
            self.model.vision_stem.backbone.freeze_shallow(num_stages=keep_frozen)
        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
            self.model.mesh2token.eval()
        j_muon = float(joint_muon_lr) if joint_muon_lr is not None else self._joint_muon_lr
        j_adamw = float(joint_adamw_lr) if joint_adamw_lr is not None else self._joint_adamw_lr
        j_vis = (
            float(joint_vision_backbone_lr)
            if joint_vision_backbone_lr is not None
            else self._joint_vision_backbone_lr
        )
        if j_muon is not None or j_adamw is not None or j_vis is not None:
            self.optimizer.set_base_lrs(
                muon_lr=j_muon,
                adamw_lr=j_adamw,
                vision_backbone_lr=j_vis,
            )
        return self.optimizer.add_parameters(self.model.named_parameters(), lr_scale=1.0)

    def unfreeze_vision(self) -> int:
        """Unfreeze all ConvNeXt-Pico stages while preserving existing optimizer states."""
        self._freeze_shallow_vision = False
        self.model.vision_stem.backbone.unfreeze_all()
        self.optimizer.scale_lr(0.5)
        added = self.optimizer.add_parameters(self.model.named_parameters(), lr_scale=1.0)
        return added

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int = 0,
        phase: str = "joint",
        metrics: dict[str, float] | None = None,
        global_step: int = 0,
        best_score: float = -float("inf"),
        selection: dict[str, Any] | None = None,
        phase2_start_step: int | None = None,
    ) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": int(epoch),
                "phase": str(phase),
                "global_step": int(global_step),
                "phase2_start_step": (
                    int(phase2_start_step) if phase2_start_step is not None else None
                ),
                "best_score": float(best_score),
                "selection": selection,
                "adapter_warmup": bool(self._adapter_warmup),
                "freeze_shallow_vision": bool(self._freeze_shallow_vision),
                "model": self.model.state_dict(),
                "mesh2token": self.model.mesh2token.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict() if self.scaler is not None else None,
                "stage2_cfg": {
                    "muon_lr": self.cfg.muon_lr,
                    "adamw_lr": self.cfg.adamw_lr,
                    "joint_muon_lr": self._joint_muon_lr,
                    "joint_adamw_lr": self._joint_adamw_lr,
                    "joint_vision_backbone_lr": self._joint_vision_backbone_lr,
                    "weight_decay": self.cfg.weight_decay,
                    "label_smoothing": self.cfg.label_smoothing,
                    "image_aug": self.cfg.image_aug,
                    "fp16": self.cfg.fp16,
                    "bf16": self.cfg.bf16,
                    "freeze_mesh2token": self.cfg.freeze_mesh2token,
                    "freeze_backbone": bool(self._freeze_backbone),
                    "vision_drop_prob": self.cfg.vision_drop_prob,
                    "color_meta_drop_prob": self.cfg.color_meta_drop_prob,
                },
                "metrics": metrics or {},
            },
            p,
        )

    @staticmethod
    def _opt_group_shapes(opt: MuonAdamW) -> tuple[tuple[int, ...], tuple[int, ...]]:
        m_sh = tuple(len(g["params"]) for g in opt.muon.param_groups) if opt.muon is not None else ()
        a_sh = tuple(len(g["params"]) for g in opt.adamw.param_groups) if opt.adamw is not None else ()
        return m_sh, a_sh

    @staticmethod
    def _state_group_shapes(opt_state: dict[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        m_st = opt_state.get("muon")
        a_st = opt_state.get("adamw")
        m_sh = tuple(len(g["params"]) for g in m_st["param_groups"]) if isinstance(m_st, dict) else ()
        a_sh = tuple(len(g["params"]) for g in a_st["param_groups"]) if isinstance(a_st, dict) else ()
        return m_sh, a_sh

    def _apply_phase_requires_grad(
        self,
        phase: str,
        unfreeze_deep_vision_stages: int = 2,
    ) -> None:
        """Set model parameter requires_grad flags to match a target Stage 2 phase."""
        for p in self.model.parameters():
            p.requires_grad = True
        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
            self.model.mesh2token.eval()
        if self.model.stage0_aux is not None:
            for p in self.model.stage0_aux.parameters():
                p.requires_grad = False
            self.model.stage0_aux.eval()

        if phase == "warmup":
            self._adapter_warmup = True
            self._freeze_shallow_vision = True
            self.model.vision_stem.backbone.freeze_shallow(num_stages=4)
            for p in self.model.backbone.parameters():
                p.requires_grad = False
            for p in self.model.backbone.world_pose_proj.parameters():
                p.requires_grad = True
            for p in self.model.backbone.vis_lift_norm.parameters():
                p.requires_grad = True
            for p in self.model.backbone.vis_lift_proj.parameters():
                p.requires_grad = True
            self.model.backbone.mode_tokens_bank.requires_grad = True
            for p in self.model.heads.parameters():
                p.requires_grad = False
            for p in self.model.heads.vocab_color.vis_xattn.parameters():
                p.requires_grad = True
        elif phase == "joint":
            self._adapter_warmup = False
            self._freeze_shallow_vision = True
            keep_frozen = max(0, 4 - int(unfreeze_deep_vision_stages))
            self.model.vision_stem.backbone.unfreeze_all()
            if keep_frozen > 0:
                self.model.vision_stem.backbone.freeze_shallow(num_stages=keep_frozen)
            if self._freeze_backbone:
                self._apply_frozen_backbone_mask()
        elif phase == "joint_full_vis":
            self._adapter_warmup = False
            self._freeze_shallow_vision = False
            self.model.vision_stem.backbone.unfreeze_all()
            if self._freeze_backbone:
                self._apply_frozen_backbone_mask()

    def _align_optimizer_layout_for_state(
        self,
        opt_state: dict[str, Any],
        phase: str,
        unfreeze_deep_vision_stages: int = 2,
    ) -> None:
        """Match optimizer param-group layout to a saved checkpoint before `load_state_dict`.

        Handles seamless Colab disconnect resumes across both 1-shot layouts (from
        `--reset-optimizer-on-resume` or `--warmup-epochs 0`) and 2-phase layouts
        (from Phase 1 warmup -> `unfreeze_joint_finetune`).
        """
        target = self._state_group_shapes(opt_state)
        if self._opt_group_shapes(self.optimizer) == target:
            return

        # Candidate 1: 1-shot layout over current phase's trainable params
        self._apply_phase_requires_grad(phase, unfreeze_deep_vision_stages=unfreeze_deep_vision_stages)
        cand_oneshot = MuonAdamW(
            self.model,
            muon_lr=self.cfg.muon_lr * 0.25,
            adamw_lr=self.cfg.adamw_lr * 0.5,
            weight_decay=self.cfg.weight_decay,
            vision_backbone_lr=self._init_vis_lr,
        )
        if self._opt_group_shapes(cand_oneshot) == target:
            self.optimizer = cand_oneshot
            return

        # Candidate 2: 2-phase layout (Phase 1 warmup -> unfreeze_joint_finetune [-> unfreeze_vision])
        if phase in ("joint", "joint_full_vis"):
            self._apply_phase_requires_grad("warmup", unfreeze_deep_vision_stages=unfreeze_deep_vision_stages)
            self.optimizer = MuonAdamW(
                self.model,
                muon_lr=self.cfg.muon_lr * 0.25,
                adamw_lr=self.cfg.adamw_lr * 0.5,
                weight_decay=self.cfg.weight_decay,
                vision_backbone_lr=self._init_vis_lr,
            )
            self.unfreeze_joint_finetune(unfreeze_deep_vision_stages=unfreeze_deep_vision_stages)
            if phase == "joint_full_vis":
                self.unfreeze_vision()
            if self._opt_group_shapes(self.optimizer) == target:
                return

        # Candidate 3: 1-shot joint -> unfreeze_vision (for warmup_epochs=0 + unfreeze_all_vision_epoch)
        if phase == "joint_full_vis":
            self._apply_phase_requires_grad("joint", unfreeze_deep_vision_stages=unfreeze_deep_vision_stages)
            self.optimizer = MuonAdamW(
                self.model,
                muon_lr=self.cfg.muon_lr * 0.25,
                adamw_lr=self.cfg.adamw_lr * 0.5,
                weight_decay=self.cfg.weight_decay,
                vision_backbone_lr=self._init_vis_lr,
            )
            self.unfreeze_vision()

    def load_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        restore_training_state: bool = False,
        unfreeze_deep_vision_stages: int = 2,
        reset_optimizer: bool = False,
        override_optimizer_hparams: bool = True,
    ) -> dict[str, Any]:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        if restore_training_state and not (raw.get("optimizer") and raw.get("selection")):
            raise ValueError("Stage 2 resume requires optimizer and original no-image baseline")
        opt_new_prefixes = (
            "backbone.vis_lift_norm.",
            "backbone.vis_lift_proj.",
            "vision_aux.",
            "vision_stem.edge_80_to_40.",
            "vision_stem.plucker_proj.",
            "vision_stem.cross_view_attn.",
            "heads.vocab_color.vis_xattn.",
        )
        expected = self.model.state_dict()
        missing_non_opt = [
            k for k in expected if k not in sd and not k.startswith(opt_new_prefixes)
        ]
        unexpected_keys = [k for k in sd if k not in expected]
        if missing_non_opt or unexpected_keys:
            res = self.model.load_state_dict(sd, strict=True)
        else:
            res = self.model.load_state_dict(sd, strict=False)
        phase = str(raw.get("phase", "")) if isinstance(raw, dict) else ""

        if restore_training_state and isinstance(raw, dict):
            # Re-align parameter freeze/unfreeze phase before restoring/resetting optimizer state
            if phase == "joint":
                if self._adapter_warmup:
                    self.unfreeze_joint_finetune(
                        unfreeze_deep_vision_stages=unfreeze_deep_vision_stages
                    )
            elif phase == "joint_full_vis":
                if self._adapter_warmup:
                    self.unfreeze_joint_finetune(
                        unfreeze_deep_vision_stages=unfreeze_deep_vision_stages
                    )
                if self._freeze_shallow_vision:
                    self.unfreeze_vision()

            if reset_optimizer:
                # Re-initialize fresh optimizer & scaler for clean Phase 2 restart (e.g. from Epoch 1 best)
                if phase in ("joint", "joint_full_vis"):
                    scale_full = 0.5 if phase == "joint_full_vis" else 1.0
                    eff_muon = (
                        self._joint_muon_lr if self._joint_muon_lr is not None else self.cfg.muon_lr * 0.25
                    ) * scale_full
                    eff_adamw = (
                        self._joint_adamw_lr if self._joint_adamw_lr is not None else self.cfg.adamw_lr * 0.5
                    ) * scale_full
                    eff_vis = (
                        self._joint_vision_backbone_lr
                        if self._joint_vision_backbone_lr is not None
                        else self._init_vis_lr
                    ) * scale_full
                else:
                    eff_muon = self.cfg.muon_lr * 0.25
                    eff_adamw = self.cfg.adamw_lr * 0.5
                    eff_vis = self._init_vis_lr
                self.optimizer = MuonAdamW(
                    self.model,
                    muon_lr=eff_muon,
                    adamw_lr=eff_adamw,
                    weight_decay=self.cfg.weight_decay,
                    vision_backbone_lr=eff_vis,
                )
                use_scaler = bool(self.cfg.fp16 and not self.cfg.bf16 and self.device.type == "cuda")
                self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
            else:
                if res.missing_keys:
                    raise ValueError(
                        f"Checkpoint is missing new Stage 2 architecture keys ({res.missing_keys[:4]}...); "
                        "pass --reset-optimizer-on-resume to initialize fresh optimizer states for them"
                    )
                self._align_optimizer_layout_for_state(
                    raw["optimizer"],
                    phase=phase,
                    unfreeze_deep_vision_stages=unfreeze_deep_vision_stages,
                )
                self.optimizer.load_state_dict(raw["optimizer"])
                if raw.get("scaler") is not None and self.scaler is not None:
                    self.scaler.load_state_dict(raw["scaler"])
                if override_optimizer_hparams:
                    # Ensure newly configured CLI LRs & weight_decay are never silently clobbered by old ckpts
                    self.optimizer.set_weight_decay(self.cfg.weight_decay)
                    if phase in ("joint", "joint_full_vis"):
                        scale_full = 0.5 if phase == "joint_full_vis" else 1.0
                        j_muon = (
                            self._joint_muon_lr * scale_full
                            if self._joint_muon_lr is not None
                            else None
                        )
                        j_adamw = (
                            self._joint_adamw_lr * scale_full
                            if self._joint_adamw_lr is not None
                            else None
                        )
                        j_vis = (
                            self._joint_vision_backbone_lr * scale_full
                            if self._joint_vision_backbone_lr is not None
                            else None
                        )
                        if j_muon is not None or j_adamw is not None or j_vis is not None:
                            self.optimizer.set_base_lrs(
                                muon_lr=j_muon,
                                adamw_lr=j_adamw,
                                vision_backbone_lr=j_vis,
                            )
                    else:
                        self.optimizer.set_base_lrs(
                            muon_lr=self.cfg.muon_lr * 0.25,
                            adamw_lr=self.cfg.adamw_lr * 0.5,
                            vision_backbone_lr=self._init_vis_lr,
                        )

        if self.cfg.freeze_mesh2token:
            for p in self.model.mesh2token.parameters():
                p.requires_grad = False
            self.model.mesh2token.eval()

        saved_global_step = int(raw.get("global_step", 0)) if isinstance(raw, dict) else 0
        saved_p2_start = (
            int(raw["phase2_start_step"])
            if isinstance(raw, dict) and raw.get("phase2_start_step") is not None
            else None
        )
        # Re-anchor Phase 2 warmup when resetting optimizer OR resuming a legacy v1 joint ckpt lacking phase2_start_step
        if restore_training_state and phase in ("joint", "joint_full_vis"):
            if reset_optimizer or saved_p2_start is None:
                saved_p2_start = saved_global_step

        return {
            "loaded_model": True,
            "missing": list(res.missing_keys),
            "unexpected": list(res.unexpected_keys),
            "epoch": int(raw.get("epoch", 0)) if isinstance(raw, dict) else 0,
            "phase": phase,
            "selection": raw.get("selection"),
            "global_step": saved_global_step,
            "phase2_start_step": saved_p2_start,
            "reset_optimizer": bool(reset_optimizer),
            "best_score": float(raw.get("best_score", -float("inf"))) if isinstance(raw, dict) else -float("inf"),
        }

    def flush_grad(self) -> bool:
        """Apply any pending accumulated gradients at the end of an epoch."""
        if self._accum_step % max(1, int(self.cfg.grad_accum_steps)) == 0:
            return False
        self.optimizer.clip_and_step(self.cfg.max_grad_norm, scaler=self.scaler)
        self.optimizer.zero_grad()
        self._accum_step = 0
        return True

    def train_step(
        self,
        batch: dict[str, Any],
        num_loops: int = 2,
        vision_drop_prob_override: float | None = None,
    ) -> LossBreakdown:
        self.model.train()
        if self.cfg.freeze_mesh2token:
            self.model.mesh2token.eval()
        if self.model.stage0_aux is not None:
            self.model.stage0_aux.eval()
        # ConvNeXtPicoBackbone.train(True) automatically keeps frozen shallow stages in .eval()
        accum = max(1, int(self.cfg.grad_accum_steps))
        local_mask = _to_device(batch["local_mask"], self.device)
        B = int(local_mask.shape[0])

        raw_images = batch.get("images")
        raw_cur_images = batch.get("current_images")
        drop_p = (
            float(vision_drop_prob_override)
            if vision_drop_prob_override is not None
            else float(self.cfg.vision_drop_prob)
        )

        # Sample-level random vision drop (or explicit batch vision_drop_mask)
        drop_mask: torch.Tensor | None = batch.get("vision_drop_mask")
        if drop_mask is not None:
            drop_mask = drop_mask.to(device=self.device, dtype=torch.bool)
        elif raw_images is not None and drop_p > 0.0:
            drop_mask = torch.rand(B, device=self.device) < drop_p

        all_dropped = raw_images is None or (drop_mask is not None and bool(drop_mask.all()))
        use_images = None if all_dropped else raw_images
        use_cur_images = None if all_dropped else raw_cur_images

        # Reset mode_id -> 0 (blind-box Stage 1B mode) on vision-dropped samples
        mode_id = _to_device(batch.get("mode_id"), self.device)
        if mode_id is not None:
            if all_dropped:
                mode_id = torch.zeros_like(mode_id)
            elif drop_mask is not None and bool(drop_mask.any()):
                mode_id = mode_id.masked_fill(drop_mask, 0)

        prep_imgs = prepare_images_tensor(use_images, self.device)
        prep_cur_imgs = prepare_images_tensor(use_cur_images, self.device)
        if self.cfg.image_aug:
            if prep_imgs is not None:
                prep_imgs = augment_images_gpu(
                    prep_imgs,
                    brightness=self.cfg.image_aug_brightness,
                    contrast=self.cfg.image_aug_contrast,
                    color_jitter=self.cfg.image_aug_color_jitter,
                    erasing_prob=self.cfg.image_aug_erasing_prob,
                )
            if prep_cur_imgs is not None:
                prep_cur_imgs = augment_images_gpu(
                    prep_cur_imgs,
                    brightness=self.cfg.image_aug_brightness,
                    contrast=self.cfg.image_aug_contrast,
                    color_jitter=self.cfg.image_aug_color_jitter,
                    erasing_prob=self.cfg.image_aug_erasing_prob,
                )

        local_meta_in = _to_device(batch["local_meta"], self.device)
        if float(self.cfg.color_meta_drop_prob) > 0.0 and not all_dropped and local_meta_in.shape[-1] >= 8:
            has_img = (
                (~drop_mask)
                if drop_mask is not None
                else torch.ones(B, dtype=torch.bool, device=self.device)
            )
            drop_col = has_img & (torch.rand(B, device=self.device) < float(self.cfg.color_meta_drop_prob))
            if bool(drop_col.any()):
                local_meta_in = local_meta_in.clone()
                local_meta_in[drop_col, :, :8] = 0.0

        with _make_autocast(self.device, self.cfg.fp16 or self.cfg.bf16, bf16=self.cfg.bf16):
            e_vocab = _resolve_live_vocab(self.model, batch, self.device)
            step_out = self.model.forward_step(
                macro_e_part=_to_device(batch["macro_e_part"], self.device),
                macro_meta=_to_device(batch["macro_meta"], self.device),
                macro_mask=_to_device(batch["macro_mask"], self.device),
                local_e_part=_to_device(batch["local_e_part"], self.device),
                local_meta=local_meta_in,
                local_pos_mm=_to_device(batch["local_pos_mm"], self.device),
                local_quat_xyzw=_to_device(batch["local_quat_xyzw"], self.device),
                local_mask=local_mask,
                local_contact_types=_to_device(batch.get("local_contact_types"), self.device),
                e_vocab=e_vocab,
                images=prep_imgs,
                current_images=prep_cur_imgs,
                camera_params=_to_device(batch.get("camera_params"), self.device) if not all_dropped else None,
                current_camera_params=_to_device(batch.get("current_camera_params"), self.device)
                if not all_dropped
                else None,
                anchor_uv=_to_device(batch.get("anchor_uv"), self.device) if not all_dropped else None,
                current_anchor_uv=_to_device(batch.get("current_anchor_uv"), self.device)
                if not all_dropped
                else None,
                mode_id=mode_id,
                num_loops=num_loops,
                focus_index=_to_device(batch["target_focus_idx"], self.device),
                parent_anchors=_to_device(batch.get("parent_anchors"), self.device),
                child_anchors=_to_device(batch.get("child_anchors"), self.device),
                parent_anchor_idx=_to_device(batch.get("parent_anchor_idx"), self.device),
                child_anchor_idx=_to_device(batch.get("child_anchor_idx"), self.device),
                candidate_cos_sin=_to_device(batch.get("candidate_cos_sin"), self.device),
                candidate_delta_mm=_to_device(batch.get("candidate_delta_mm"), self.device),
                gradient_checkpointing=self.cfg.gradient_checkpointing,
                vision_chunk_size=self.vision_chunk_size,
                vision_drop_mask=None if all_dropped else drop_mask,
            )

            # Never supervise 2D-3D projection or pure-vision aux on samples whose image was dropped!
            apply_proj = not all_dropped
            t_proj_uv = _to_device(batch.get("target_proj_uv"), self.device) if apply_proj else None
            t_proj_vis = _to_device(batch.get("target_proj_vis"), self.device) if apply_proj else None
            if t_proj_vis is not None and drop_mask is not None and bool(drop_mask.any()):
                t_proj_vis = t_proj_vis.clone()
                t_proj_vis[drop_mask] = -1.0

            vis_aux_valid = (
                (~drop_mask)
                if (apply_proj and drop_mask is not None)
                else (
                    torch.ones(B, dtype=torch.bool, device=self.device)
                    if apply_proj
                    else torch.zeros(B, dtype=torch.bool, device=self.device)
                )
            )

            bd = assembly_decision_loss(
                actions=step_out.actions,
                target_focus_idx=_to_device(batch["target_focus_idx"], self.device),
                target_op=_to_device(batch["target_op"], self.device),
                target_vocab_idx=_to_device(batch.get("target_vocab_idx"), self.device),
                target_color_role=_to_device(batch.get("target_color_role"), self.device),
                target_pair_flat_idx=_to_device(batch.get("target_pair_flat_idx"), self.device),
                target_cos_sin=_to_device(batch.get("target_cos_sin"), self.device),
                target_angle_mode=_to_device(batch.get("target_angle_mode"), self.device),
                target_delta_mm=_to_device(batch.get("target_delta_mm"), self.device),
                target_zero_delta=_to_device(batch.get("target_zero_delta"), self.device),
                target_valid=_to_device(batch.get("target_valid"), self.device),
                target_critic=_to_device(batch.get("target_critic"), self.device),
                target_mtp_ops=_to_device(batch.get("target_mtp_ops"), self.device),
                target_mtp_colors=_to_device(batch.get("target_mtp_colors"), self.device),
                target_mtp_vocab=_to_device(batch.get("target_mtp_vocab"), self.device),
                proj_uv=step_out.proj_2d_uv if apply_proj else None,
                proj_vis_logit=step_out.proj_2d_vis_logit if apply_proj else None,
                target_proj_uv=t_proj_uv,
                target_proj_vis=t_proj_vis,
                local_mask=local_mask,
                parent_anchor_mask=_to_device(batch.get("parent_anchor_mask"), self.device),
                child_anchor_mask=_to_device(batch.get("child_anchor_mask"), self.device),
                proj_weight=self.cfg.proj_weight,
                label_smoothing=self.cfg.label_smoothing,
                vision_aux=step_out.vision_aux if apply_proj else None,
                target_vis_bow=_to_device(batch.get("target_vis_bow"), self.device) if apply_proj else None,
                target_vis_color_hist=_to_device(batch.get("target_vis_color_hist"), self.device)
                if apply_proj
                else None,
                target_vis_bbox_mm=_to_device(batch.get("target_vis_bbox_mm"), self.device)
                if apply_proj
                else None,
                vis_aux_valid_mask=vis_aux_valid if apply_proj else None,
                vis_aux_label_valid_mask=_to_device(batch.get("target_vis_labels_valid"), self.device)
                if apply_proj
                else None,
                vis_aux_weight=self.cfg.vis_aux_weight,
            )
            scaled_loss = bd.total / float(accum)

        if self.scaler is not None:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        self._accum_step += 1
        if self._accum_step % accum == 0:
            self.optimizer.clip_and_step(self.cfg.max_grad_norm, scaler=self.scaler)
            self.last_grad_norm = self.optimizer.last_grad_norm
            self.optimizer.zero_grad()
        return bd


def ranked_proposal_logp(logits: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Plackett-Luce likelihood of ordered draws, including rejected candidates."""
    remaining = logits.float()
    terms = []
    for index in order.long().unbind(dim=1):
        col = index[:, None]
        terms.append(remaining.log_softmax(-1).gather(1, col).squeeze(1))
        remaining = remaining.scatter(1, col, float("-inf"))
    return torch.stack(terms, dim=1).sum(1)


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
        for p in self.model.parameters():
            p.requires_grad = True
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
        use_scaler = bool(self.cfg.fp16 and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        self.qat_enabled = False

    def enable_fake_qat(self) -> None:
        """Enable symmetric fake int8 weight quantization on Linear & Conv2d layers (final 5% steps)."""
        self.qat_enabled = True

    @staticmethod
    def _fake_quantize_weights(model: nn.Module) -> list[tuple[nn.Parameter, torch.Tensor]]:
        """Per-channel symmetric fake INT8 quantization snapshot for QAT fine-tuning (Linear, matching ORT MatMul/Gemm)."""
        saved: list[tuple[nn.Parameter, torch.Tensor]] = []
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, nn.Linear):
                    w = m.weight
                    saved.append((w, w.data.clone()))
                    reduce_dims = tuple(range(1, w.ndim))
                    scale = w.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-6) / 127.0
                    w.data.copy_(torch.clamp(torch.round(w / scale), -127, 127) * scale)
        return saved

    @staticmethod
    def _compute_joint_action_logp(
        actions,
        chosen_focus: torch.Tensor,
        chosen_op: torch.Tensor,
        chosen_vocab: torch.Tensor | None = None,
        chosen_color: torch.Tensor | None = None,
        chosen_pair: torch.Tensor | None = None,
        chosen_angle_mode: torch.Tensor | None = None,
        parent_anchor_mask: torch.Tensor | None = None,
        child_anchor_mask: torch.Tensor | None = None,
        *,
        focus_allowed_mask: torch.Tensor | None = None,
        op_forced: bool = False,
        color_deterministic: bool = False,
        vocab_temperature: float = 1.0,
        vocab_logit_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute joint action log-prob with exact padding masks and optional sampling-transform alignment.

        For explicit categorical action batches only. Verified search uses
        ranked_proposal_logp because acceptance is not a categorical draw.
        """
        f_logits = actions.focus_logits
        if focus_allowed_mask is not None:
            fm = focus_allowed_mask.to(device=f_logits.device, dtype=torch.bool)
            f_logits = f_logits.masked_fill(~fm, -1e4)
        logp = F.log_softmax(f_logits, dim=-1).gather(1, chosen_focus[:, None]).squeeze(1)
        if not op_forced:
            logp = logp + F.log_softmax(actions.op_logits, dim=-1).gather(1, chosen_op[:, None]).squeeze(1)
        if chosen_vocab is not None and actions.vocab_logits is not None:
            v_logits = actions.vocab_logits
            if vocab_logit_bias is not None:
                v_logits = v_logits + vocab_logit_bias.to(device=v_logits.device, dtype=v_logits.dtype)
            temp = max(float(vocab_temperature), 1e-4)
            if abs(temp - 1.0) > 1e-6:
                v_logits = v_logits / temp
            logp = logp + F.log_softmax(v_logits, dim=-1).gather(1, chosen_vocab[:, None]).squeeze(1)
        if chosen_color is not None and not color_deterministic:
            logp = logp + F.log_softmax(actions.color_logits, dim=-1).gather(1, chosen_color[:, None]).squeeze(1)
        if chosen_pair is not None and actions.contact is not None:
            pl = actions.contact.pair_logits
            if parent_anchor_mask is not None or child_anchor_mask is not None:
                pm = (
                    parent_anchor_mask.to(device=pl.device, dtype=torch.bool)
                    if parent_anchor_mask is not None
                    else torch.ones(pl.shape[:2], dtype=torch.bool, device=pl.device)
                )
                cm = (
                    child_anchor_mask.to(device=pl.device, dtype=torch.bool)
                    if child_anchor_mask is not None
                    else torch.ones((pl.shape[0], pl.shape[2]), dtype=torch.bool, device=pl.device)
                )
                pl = pl.masked_fill(~(pm.unsqueeze(2) & cm.unsqueeze(1)), -1e4)
            pair_flat = pl.flatten(1)
            logp = logp + F.log_softmax(pair_flat, dim=-1).gather(1, chosen_pair[:, None]).squeeze(1)
        if (
            chosen_angle_mode is not None
            and actions.contact is not None
            and actions.contact.angle_mode_logits is not None
        ):
            logp = logp + F.log_softmax(actions.contact.angle_mode_logits, dim=-1).gather(
                1, chosen_angle_mode[:, None]
            ).squeeze(1)
        return logp

    def grpo_update_step(
        self,
        group_batch: dict[str, Any],
        rewards: torch.Tensor,
        old_log_probs: torch.Tensor,
        num_loops: int | None = None,
        *,
        advantages: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> LossBreakdown:
        """Run one GRPO update on a group of G verified rollouts (full action distribution + vision)."""
        order = _to_device(group_batch.get("proposal_order"), self.device)
        # Replay the collector's soft focus and dropout-free distribution, with gradients.
        was_training = self.model.training
        self.model.train(order is None)
        self.optimizer.zero_grad()

        eff_num_loops = int(num_loops if num_loops is not None else group_batch.get("num_loops", 2))
        chosen_op = _to_device(group_batch.get("chosen_op"), self.device)
        chosen_focus = _to_device(group_batch.get("chosen_focus"), self.device)
        chosen_vocab = _to_device(group_batch.get("chosen_vocab"), self.device)
        chosen_color = _to_device(group_batch.get("chosen_color"), self.device)
        chosen_pair = _to_device(group_batch.get("chosen_pair"), self.device)
        chosen_angle_mode = _to_device(group_batch.get("chosen_angle_mode"), self.device)
        pa_mask = _to_device(group_batch.get("parent_anchor_mask"), self.device)
        ca_mask = _to_device(group_batch.get("child_anchor_mask"), self.device)
        focus_allowed_mask = _to_device(group_batch.get("focus_allowed_mask"), self.device)
        vocab_logit_bias = _to_device(group_batch.get("vocab_logit_bias"), self.device)
        op_forced = bool(group_batch.get("op_forced", False))
        color_deterministic = bool(group_batch.get("color_deterministic", False))
        vocab_temp = float(group_batch.get("vocab_temperature", 1.0))
        eff_sample_weights = sample_weights if sample_weights is not None else group_batch.get("sample_weights")

        common_kwargs = dict(
            macro_e_part=_to_device(group_batch["macro_e_part"], self.device),
            macro_meta=_to_device(group_batch["macro_meta"], self.device),
            macro_mask=_to_device(group_batch["macro_mask"], self.device),
            local_e_part=_to_device(group_batch["local_e_part"], self.device),
            local_meta=_to_device(group_batch["local_meta"], self.device),
            local_pos_mm=_to_device(group_batch["local_pos_mm"], self.device),
            local_quat_xyzw=_to_device(group_batch["local_quat_xyzw"], self.device),
            local_mask=_to_device(group_batch["local_mask"], self.device),
            local_contact_types=_to_device(group_batch.get("local_contact_types"), self.device),
            e_vocab=_to_device(group_batch["e_vocab"], self.device),
            images=_to_device(group_batch.get("images"), self.device),
            camera_params=_to_device(group_batch.get("camera_params"), self.device),
            mode_id=_to_device(group_batch.get("mode_id"), self.device),
            focus_index=chosen_focus,
            parent_anchors=_to_device(group_batch.get("parent_anchors"), self.device),
            child_anchors=_to_device(group_batch.get("child_anchors"), self.device),
            parent_anchor_idx=_to_device(group_batch.get("parent_anchor_idx"), self.device),
            child_anchor_idx=_to_device(group_batch.get("child_anchor_idx"), self.device),
            num_loops=eff_num_loops,
        )
        logp_kwargs = dict(
            chosen_focus=chosen_focus,
            chosen_op=chosen_op,
            chosen_vocab=chosen_vocab,
            chosen_color=chosen_color,
            chosen_pair=chosen_pair,
            chosen_angle_mode=chosen_angle_mode,
            parent_anchor_mask=pa_mask,
            child_anchor_mask=ca_mask,
            focus_allowed_mask=focus_allowed_mask,
            op_forced=op_forced,
            color_deterministic=color_deterministic,
            vocab_temperature=vocab_temp,
            vocab_logit_bias=vocab_logit_bias,
        )

        saved_fp = self._fake_quantize_weights(self.model) if self.qat_enabled else []
        try:
            with _make_autocast(self.device, order is None and self.cfg.fp16, bf16=order is None and self.cfg.bf16):
                out = self.model.forward_step(
                    **common_kwargs,
                    gradient_checkpointing=self.cfg.gradient_checkpointing,
                )
                with torch.no_grad():
                    ref_out = self.ref_model.forward_step(**common_kwargs)

                def logp(actions):
                    if order is None:
                        return self._compute_joint_action_logp(actions, **logp_kwargs)
                    return ranked_proposal_logp(
                        (actions.vocab_logits.float() + vocab_logit_bias) / vocab_temp, order
                    )

                cur_logp = logp(out.actions)
                ref_logp = logp(ref_out.actions)

                bd = grpo_policy_loss(
                    log_probs=cur_logp,
                    old_log_probs=_to_device(old_log_probs, self.device),
                    ref_log_probs=ref_logp,
                    rewards=_to_device(rewards, self.device),
                    critic_pred=out.actions.critic_scores,
                    critic_target=_to_device(group_batch.get("critic_target"), self.device),
                    precomputed_advantages=_to_device(advantages, self.device) if advantages is not None else None,
                    critic_mask=_to_device(group_batch.get("critic_mask"), self.device),
                    sample_weights=_to_device(eff_sample_weights, self.device) if eff_sample_weights is not None else None,
                )
            if self.scaler is not None:
                self.scaler.scale(bd.total).backward()
            else:
                bd.total.backward()
        finally:
            if order is not None:
                self.model.train(was_training)
            # Restore FP32 master weights before optimizer step (STE for QAT)
            with torch.no_grad():
                for w, fp_data in saved_fp:
                    w.data.copy_(fp_data)

        if self.scaler is not None:
            self.optimizer.unscale_(self.scaler)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step(scaler=self.scaler)
        return bd


def run_kl_anchored_per_channel_qat(
    model: Creator2Model,
    batches: list[dict[str, Any]],
    *,
    device: str = "cpu",
    lr: float = 4e-5,
    max_grad_norm: float = 1.0,
    loop_schedule: tuple[int, ...] = (2, 2, 1),
    freeze_mesh2token: bool = True,
    freeze_vision_stem: bool = True,
) -> dict[str, float]:
    """Dedicated KL-anchored Per-Channel STE QAT pass producing an INT8-ready checkpoint.

    Key design guarantees (addressing optimizer pollution & dual-precision conflict):
      1. Deep-copies a frozen FP32 teacher from `model` BEFORE any parameter updates.
      2. Allocates a brand-new `AdamW` optimizer with zero inherited momentum state.
      3. Applies exact Straight-Through Estimator (STE) per-channel INT8 fake quantization on
         `nn.Linear` layers (matching ORT `MatMul/Gemm`), restoring FP32 master weights BEFORE
         gradient clipping and `optimizer.step()`.
      4. Distills quantized action logits across all 6 decision heads + contact `delta_mm` + `critic`
         to match the frozen FP32 teacher (keep the original FP32 checkpoint for FP32 serving).
    """
    from time import perf_counter

    dev = torch.device(device)
    model = model.to(dev)
    was_training = model.training
    orig_req_grad = {id(p): bool(p.requires_grad) for p in model.parameters()}
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    t0 = perf_counter()
    kl_vals: list[float] = []
    try:
        if freeze_mesh2token:
            for p in model.mesh2token.parameters():
                p.requires_grad_(False)
        if freeze_vision_stem:
            for p in model.vision_stem.parameters():
                p.requires_grad_(False)

        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable or not batches:
            return {"steps": 0.0, "kl_start": 0.0, "kl_end": 0.0, "seconds": 0.0}
        opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.0)

        def _kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
            return F.kl_div(
                F.log_softmax(student_logits, dim=-1),
                F.softmax(teacher_logits, dim=-1),
                reduction="batchmean",
            )

        for step_idx, batch in enumerate(batches):
            num_loops = int(loop_schedule[step_idx % max(1, len(loop_schedule))])
            kw = dict(
                macro_e_part=_to_device(batch["macro_e_part"], dev),
                macro_meta=_to_device(batch["macro_meta"], dev),
                macro_mask=_to_device(batch["macro_mask"], dev),
                local_e_part=_to_device(batch["local_e_part"], dev),
                local_meta=_to_device(batch["local_meta"], dev),
                local_pos_mm=_to_device(batch["local_pos_mm"], dev),
                local_quat_xyzw=_to_device(batch["local_quat_xyzw"], dev),
                local_mask=_to_device(batch["local_mask"], dev),
                local_contact_types=_to_device(batch.get("local_contact_types"), dev),
                e_vocab=_to_device(batch["e_vocab"], dev),
                images=_to_device(batch.get("images"), dev),
                current_images=_to_device(batch.get("current_images"), dev),
                camera_params=_to_device(batch.get("camera_params"), dev),
                current_camera_params=_to_device(batch.get("current_camera_params"), dev),
                anchor_uv=_to_device(batch.get("anchor_uv"), dev),
                current_anchor_uv=_to_device(batch.get("current_anchor_uv"), dev),
                mode_id=_to_device(batch.get("mode_id"), dev),
                style_latent=_to_device(batch.get("style_latent"), dev),
                focus_index=_to_device(batch["target_focus_idx"], dev),
                parent_anchors=_to_device(batch.get("parent_anchors"), dev),
                child_anchors=_to_device(batch.get("child_anchors"), dev),
                parent_anchor_idx=_to_device(batch.get("parent_anchor_idx"), dev),
                child_anchor_idx=_to_device(batch.get("child_anchor_idx"), dev),
                num_loops=num_loops,
            )
            pa_mask = _to_device(batch.get("parent_anchor_mask"), dev)
            ca_mask = _to_device(batch.get("child_anchor_mask"), dev)
            with torch.no_grad():
                t_out = teacher.forward_step(**kw)

            opt.zero_grad(set_to_none=True)
            model.train()
            if freeze_mesh2token:
                model.mesh2token.eval()
            if freeze_vision_stem:
                model.vision_stem.eval()
            saved = Stage3RLVRGRPOTrainer._fake_quantize_weights(model)
            try:
                s_out = model.forward_step(**kw)
                ta, sa = t_out.actions, s_out.actions
                loss = (
                    _kl(sa.focus_logits, ta.focus_logits)
                    + _kl(sa.op_logits, ta.op_logits)
                    + _kl(sa.color_logits, ta.color_logits)
                    + F.mse_loss(sa.critic_scores, ta.critic_scores)
                )
                if sa.vocab_logits is not None and ta.vocab_logits is not None:
                    loss = loss + _kl(sa.vocab_logits, ta.vocab_logits)
                if sa.contact is not None and ta.contact is not None:
                    s_pl, t_pl = sa.contact.pair_logits, ta.contact.pair_logits
                    if pa_mask is not None or ca_mask is not None:
                        pm = (
                            pa_mask.to(device=s_pl.device, dtype=torch.bool)
                            if pa_mask is not None
                            else torch.ones(s_pl.shape[:2], dtype=torch.bool, device=s_pl.device)
                        )
                        cm = (
                            ca_mask.to(device=s_pl.device, dtype=torch.bool)
                            if ca_mask is not None
                            else torch.ones((s_pl.shape[0], s_pl.shape[2]), dtype=torch.bool, device=s_pl.device)
                        )
                        valid_pair = pm.unsqueeze(2) & cm.unsqueeze(1)
                        s_pl = s_pl.masked_fill(~valid_pair, -1e4)
                        t_pl = t_pl.masked_fill(~valid_pair, -1e4)
                    loss = (
                        loss
                        + _kl(s_pl.flatten(1), t_pl.flatten(1))
                        + 5.0 * F.mse_loss(sa.contact.delta_mm, ta.contact.delta_mm)
                        + F.mse_loss(sa.contact.cos_sin, ta.contact.cos_sin)
                        + F.binary_cross_entropy_with_logits(
                            sa.contact.p_valid_logit,
                            torch.sigmoid(ta.contact.p_valid_logit.detach()),
                        )
                    )
                    if sa.contact.angle_mode_logits is not None and ta.contact.angle_mode_logits is not None:
                        loss = loss + _kl(sa.contact.angle_mode_logits, ta.contact.angle_mode_logits)
                    if sa.contact.zero_delta_logit is not None and ta.contact.zero_delta_logit is not None:
                        loss = loss + F.binary_cross_entropy_with_logits(
                            sa.contact.zero_delta_logit,
                            torch.sigmoid(ta.contact.zero_delta_logit.detach()),
                        )
                loss.backward()
            finally:
                with torch.no_grad():
                    for w, fp_d in saved:
                        w.data.copy_(fp_d)

            torch.nn.utils.clip_grad_norm_(trainable, float(max_grad_norm))
            opt.step()
            kl_vals.append(float(loss.detach().item()))
    finally:
        for p in model.parameters():
            if id(p) in orig_req_grad:
                p.requires_grad_(orig_req_grad[id(p)])
        model.train(was_training)

    return {
        "steps": float(len(kl_vals)),
        "kl_start": float(kl_vals[0]) if kl_vals else 0.0,
        "kl_end": float(kl_vals[-1]) if kl_vals else 0.0,
        "seconds": round(float(perf_counter() - t0), 3),
    }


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
