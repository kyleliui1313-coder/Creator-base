"""Tests for 4-stage progressive training (Muon+AdamW, GRPO, QAT) and 4-package ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from creator_base.config import Creator2Config
from creator_base.export.onnx_export import export_creator2_onnx_bundle
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2TokenStage0AuxHeads
from creator_base.train.stages import (
    Stage0Mesh2TokenTrainer,
    Stage1MicrostructureTrainer,
    Stage2VisionSFTTrainer,
    Stage3RLVRGRPOTrainer,
    StageTrainConfig,
)


def _make_dummy_decision_batch(B: int = 2, L: int = 6, V: int = 8, with_images: bool = False) -> dict[str, torch.Tensor]:
    batch = {
        "macro_e_part": torch.randn(B, 64, 448),
        "macro_meta": torch.randn(B, 64, 13),
        "macro_mask": torch.zeros(B, 64, dtype=torch.bool),
        "local_e_part": torch.randn(B, L, 448),
        "local_meta": torch.randn(B, L, 16),
        "local_pos_mm": torch.randn(B, L, 3) * 20.0,
        "local_quat_xyzw": torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(B, L, 4).clone(),
        "local_mask": torch.ones(B, L, dtype=torch.bool),
        "e_vocab": torch.randn(V, 448),
        "target_focus_idx": torch.full((B,), 64, dtype=torch.long),
        "target_op": torch.zeros(B, dtype=torch.long),
        "target_vocab_idx": torch.randint(0, V, (B,)),
        "target_color_role": torch.randint(0, 8, (B,)),
        "target_critic": torch.rand(B, 3),
        "target_mtp_ops": torch.randint(0, 5, (B, 2)),
    }
    if with_images:
        batch["images"] = torch.randn(B, 3, 640, 640)
        batch["target_proj_uv"] = torch.rand(B, L, 2) * 2.0 - 1.0
        batch["target_proj_vis"] = torch.ones(B, L)
    return batch


def test_stage0_through_stage3_smoke_steps() -> None:
    cfg = Creator2Config()
    # Use a compact vision_size only for Stage 2 fast CPU smoke, while keeping exact 448 backbone dims
    model = Creator2Model(cfg, include_aux_heads=True)

    # Stage 0: Mesh2Token + Occupancy + Contact Heatmap
    s0 = Stage0Mesh2TokenTrainer(model.mesh2token, model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token))
    b0 = s0.make_synthetic_batch(batch_size=2, num_occ_queries=16, seed=7)
    out0 = s0.train_step(b0)
    assert np.isfinite(out0.terms["total"])

    # Stage 1: Vision-free Microstructure Physical Grammar (Muon + AdamW)
    s1 = Stage1MicrostructureTrainer(model, StageTrainConfig(device="cpu"))
    b1 = _make_dummy_decision_batch(B=2, L=6, V=8, with_images=False)
    out1 = s1.train_step(b1, num_loops=1)
    assert np.isfinite(out1.terms["total"])

    # Stage 2: Native 640x640 Vision Fusion + 2D-3D Projection Aux Loss
    s2 = Stage2VisionSFTTrainer(model, StageTrainConfig(device="cpu", vision_drop_prob=0.0))
    b2 = _make_dummy_decision_batch(B=1, L=4, V=8, with_images=True)
    out2 = s2.train_step(b2, num_loops=1)
    assert np.isfinite(out2.terms["total"])
    assert "proj_2d3d" in out2.terms

    # Stage 3: RLVR GRPO + QAT STE
    s3 = Stage3RLVRGRPOTrainer(model, cfg=StageTrainConfig(device="cpu"))
    s3.enable_fake_qat()
    g_batch = _make_dummy_decision_batch(B=2, L=4, V=8, with_images=False)
    g_batch["chosen_op"] = torch.zeros(2, dtype=torch.long)
    g_batch["chosen_focus"] = torch.full((2,), 64, dtype=torch.long)
    g_batch["critic_target"] = torch.rand(2, 3)
    out3 = s3.grpo_update_step(
        group_batch=g_batch,
        rewards=torch.tensor([1.8, 0.4]),
        old_log_probs=torch.tensor([-2.0, -2.1]),
        num_loops=2,
    )
    assert np.isfinite(out3.terms["total"])


def test_four_package_onnx_export_and_ort_execution(tmp_path: Path) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=False).eval()
    bundle = export_creator2_onnx_bundle(model, tmp_path / "onnx", local_parts_export_len=8)

    for artifact in (
        bundle.part_encoder,
        bundle.vision_encoder,
        bundle.assembly_prelude_coda,
        bundle.assembly_core,
    ):
        assert artifact.is_file()
        assert artifact.stat().st_size > 0

    # Verify ONNXRuntime executes part_encoder.onnx & assembly_core.onnx cleanly
    sess_part = ort.InferenceSession(str(bundle.part_encoder), providers=["CPUExecutionProvider"])
    part_outs = sess_part.run(
        None,
        {
            "points": np.random.randn(1, 512, 7).astype(np.float32),
            "global_feat": np.random.randn(1, 4).astype(np.float32),
        },
    )
    assert part_outs[0].shape == (1, 448)
    assert part_outs[1].shape == (1, 16, 3)

    sess_core = ort.InferenceSession(str(bundle.assembly_core), providers=["CPUExecutionProvider"])
    total_len = 136 + 8 + 64 + 8
    core_outs = sess_core.run(
        None,
        {
            "h": np.random.randn(1, total_len, 448).astype(np.float32),
            "h_anchor": np.random.randn(1, total_len, 448).astype(np.float32),
            "full_mask": np.ones((1, total_len), dtype=bool),
            "base_local_bias": np.random.randn(1, 8, 8, 8).astype(np.float32),
            "loop_idx": np.array(1, dtype=np.int64),
        },
    )
    assert core_outs[0].shape == (1, total_len, 448)
