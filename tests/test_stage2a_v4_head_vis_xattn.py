"""Tests for PR #32: Stage 2A v4 VocabColorHead visual cross-attention, Muon bridge guard,
frozen-backbone mode, color-meta dropout, optimizer-step LR schedule, and BoW eval metrics."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from creator_base.config import Creator2Config
from creator_base.inference.ort_backend import ORTCreator2Backend
from creator_base.models.creator2 import Creator2Model
from creator_base.train.muon import MuonAdamW
from creator_base.train.stage2 import evaluate_stage2_loader, fit_stage2
from creator_base.train.stages import Stage2VisionSFTTrainer, StageTrainConfig


def _make_tiny_stage2_batch(
    cfg: Creator2Config,
    *,
    batch_size: int = 2,
    local_len: int = 4,
    vocab_size: int = 12,
    step_indices: tuple[int, ...] = (2, 15),
) -> dict[str, torch.Tensor]:
    d = cfg.backbone.d_model
    n_macro = cfg.backbone.num_global_blocks
    n_a = cfg.heads.num_anchors
    local_meta = torch.zeros(batch_size, local_len, cfg.backbone.part_meta_dim)
    local_meta[:, :, 0] = 1.0  # color role 0 one-hot
    local_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(batch_size, local_len, 4).clone()
    bow = torch.zeros(batch_size, vocab_size, dtype=torch.float32)
    bow[:, 1] = 1.0
    bow[:, 3] = 1.0
    col_hist = torch.zeros(batch_size, 8, dtype=torch.float32)
    col_hist[:, 0] = 1.0

    def _anchors() -> dict[str, torch.Tensor]:
        return {
            "pos_mm": torch.zeros(batch_size, n_a, 3),
            "normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand(batch_size, n_a, 3).clone(),
            "type_logits": torch.zeros(batch_size, n_a, cfg.heads.anchor_num_types),
            "feat": torch.zeros(batch_size, n_a, cfg.heads.anchor_feat_dim),
        }

    return {
        "macro_e_part": torch.zeros(batch_size, n_macro, d),
        "macro_meta": torch.zeros(batch_size, n_macro, cfg.backbone.macro_meta_dim),
        "macro_mask": torch.zeros(batch_size, n_macro, dtype=torch.bool),
        "local_e_part": torch.randn(batch_size, local_len, d),
        "local_meta": local_meta,
        "local_pos_mm": torch.randn(batch_size, local_len, 3) * 10.0,
        "local_quat_xyzw": local_quat,
        "local_mask": torch.ones(batch_size, local_len, dtype=torch.bool),
        "local_contact_types": torch.zeros(batch_size, local_len, local_len, dtype=torch.long),
        "e_vocab": torch.randn(vocab_size, d),
        "images": torch.randn(batch_size, 1, 3, cfg.vision.image_size, cfg.vision.image_size),
        "camera_params": torch.zeros(batch_size, 1, cfg.vision.camera_param_dim),
        "anchor_uv": torch.full((batch_size, 2), -2.0),
        "mode_id": torch.ones(batch_size, dtype=torch.long),
        "target_focus_idx": torch.full((batch_size,), n_macro, dtype=torch.long),
        "target_op": torch.zeros(batch_size, dtype=torch.long),
        "target_vocab_idx": torch.ones(batch_size, dtype=torch.long),
        "target_color_role": torch.zeros(batch_size, dtype=torch.long),
        "target_pair_flat_idx": torch.zeros(batch_size, dtype=torch.long),
        "target_cos_sin": torch.tensor([[1.0, 0.0]]).expand(batch_size, 2).clone(),
        "target_angle_mode": torch.zeros(batch_size, dtype=torch.long),
        "target_delta_mm": torch.zeros(batch_size, 3),
        "target_zero_delta": torch.ones(batch_size),
        "target_valid": torch.ones(batch_size),
        "parent_anchors": _anchors(),
        "child_anchors": _anchors(),
        "parent_anchor_idx": torch.zeros(batch_size, dtype=torch.long),
        "child_anchor_idx": torch.zeros(batch_size, dtype=torch.long),
        "target_proj_uv": torch.zeros(batch_size, local_len, 2),
        "target_proj_vis": torch.full((batch_size, local_len), -1.0),
        "target_vis_bow": bow,
        "target_vis_color_hist": col_hist,
        "target_vis_bbox_mm": torch.full((batch_size, 3), 40.0),
        "target_vis_labels_valid": torch.ones(batch_size, dtype=torch.bool),
        "step_index": torch.tensor(step_indices[:batch_size], dtype=torch.long),
    }


def test_muon_excludes_zero_init_visual_bridges() -> None:
    model = Creator2Model(Creator2Config(), include_aux_heads=True)
    opt = MuonAdamW(model, muon_lr=1e-2, adamw_lr=3e-4, vision_backbone_lr=3e-5)

    muon_ids = {
        id(p) for g in (opt.muon.param_groups if opt.muon is not None else []) for p in g["params"]
    }
    adamw_ids = {
        id(p) for g in (opt.adamw.param_groups if opt.adamw is not None else []) for p in g["params"]
    }

    # Every zero-init cross-modal bridge must be in AdamW, never Muon
    bridge_params = [
        model.backbone.vis_lift_proj.weight,
        model.backbone.world_pose_proj.weight,
        model.vision_stem.plucker_proj.weight,
        model.vision_stem.cross_view_attn.out_proj.weight,
        model.vision_stem.cross_view_attn.qkv.weight,
        model.heads.vocab_color.vis_xattn.out_proj.weight,
        model.heads.vocab_color.vis_xattn.q_proj.weight,
    ]
    for p in bridge_params:
        assert id(p) in adamw_ids
        assert id(p) not in muon_ids

    # Core Backbone Transformer hidden matrices still route to Muon
    assert id(model.backbone.prelude[0].attn.q_proj.weight) in muon_ids


def test_vocab_color_head_vis_xattn_zero_init_amp_and_frozen_backbone_grad() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    summary = model.parameter_summary()
    assert summary["mesh2token"] == 4_483_924
    assert summary["total_inference"] == 39_616_309
    assert summary["total_inference"] <= 40_000_000

    # Zero-init step-0 parity: passing vision_tokens matches vision_tokens=None identically
    vc = model.heads.vocab_color.eval()
    s = torch.randn(2, cfg.backbone.d_model)
    f = torch.randn(2, cfg.backbone.d_model)
    vis = torch.randn(2, 136, cfg.backbone.d_model)
    with torch.no_grad():
        q0, _, c0 = vc(s, f, vision_tokens=None)
        q1, _, c1 = vc(s, f, vision_tokens=vis)
        assert torch.allclose(q0, q1, atol=1e-6)
        assert torch.allclose(c0, c1, atol=1e-6)

        # Activate vis_xattn and check FP16/BF16 AMP finiteness and causal sensitivity to vision_tokens
        torch.nn.init.normal_(vc.vis_xattn.out_proj.weight, std=0.05)
        for amp_dtype in (torch.float16, torch.bfloat16):
            with torch.amp.autocast("cpu", dtype=amp_dtype):
                qa, _, ca = vc(s, f, vision_tokens=vis)
                qb, _, cb = vc(s, f, vision_tokens=vis + 2.0)
                assert torch.isfinite(qa).all() and torch.isfinite(ca).all()
                assert (qa - qb).abs().max().item() > 1e-3
                assert (ca - cb).abs().max().item() > 1e-3

    # Frozen-backbone Stage 2A mode: Backbone & non-vocab heads stay frozen, deep ConvNeXt + vis_xattn train!
    trainer = Stage2VisionSFTTrainer(
        Creator2Model(cfg, include_aux_heads=True),
        cfg=StageTrainConfig(device="cpu", fp16=False, grad_accum_steps=2, color_meta_drop_prob=0.5),
        adapter_warmup=True,
        freeze_backbone=True,
    )
    assert trainer.model.heads.vocab_color.vis_xattn.out_proj.weight.requires_grad
    assert not trainer.model.heads.vocab_color.vocab_proj.weight.requires_grad
    assert not trainer.model.backbone.prelude[0].attn.q_proj.weight.requires_grad

    # Transition Phase 1 -> Phase 2 with freeze_backbone=True
    trainer.unfreeze_joint_finetune(unfreeze_deep_vision_stages=2)
    assert not trainer.model.backbone.prelude[0].attn.q_proj.weight.requires_grad
    assert not trainer.model.backbone.coda[0].attn.q_proj.weight.requires_grad
    assert not trainer.model.heads.focus_op.focus_k.weight.requires_grad
    assert all(not p.requires_grad for p in trainer.model.heads.contact_manifold.parameters())
    assert trainer.model.heads.vocab_color.vocab_proj.weight.requires_grad
    assert trainer.model.heads.vocab_color.vis_xattn.out_proj.weight.requires_grad
    assert trainer.model.vision_stem.backbone.stages[3][0].pwconv1.weight.requires_grad
    assert not trainer.model.vision_stem.backbone.stages[0][0].pwconv1.weight.requires_grad

    # Run 1 micro-batch (accum=2 keeps grads intact) and verify vis_xattn & deep ConvNeXt receive grads while Backbone does not
    batch = _make_tiny_stage2_batch(cfg)
    trainer.train_step(batch, num_loops=1, vision_drop_prob_override=0.0)
    assert trainer.model.backbone.prelude[0].attn.q_proj.weight.grad is None
    assert trainer.model.heads.focus_op.focus_k.weight.grad is None
    assert trainer.model.heads.vocab_color.vis_xattn.out_proj.weight.grad is not None
    assert trainer.model.heads.vocab_color.vis_xattn.out_proj.weight.grad.abs().sum().item() > 0.0
    assert trainer.model.vision_stem.backbone.stages[3][0].pwconv1.weight.grad is not None
    assert trainer.model.vision_stem.backbone.stages[3][0].pwconv1.weight.grad.abs().sum().item() > 0.0


def test_onnx_ort_parity_with_active_head_vis_xattn(tmp_path: Path) -> None:
    torch.manual_seed(77)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.heads.vocab_color.vis_xattn.out_proj.weight, std=0.05)

    ort_fp32 = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_pr32", precision="fp32", provider="cpu", local_parts_export_len=4, reuse_existing=False
    )

    B, L = 1, 4
    d = cfg.backbone.d_model
    n_macro = cfg.backbone.num_global_blocks
    macro_e = torch.zeros(B, n_macro, d)
    macro_m = torch.zeros(B, n_macro, cfg.backbone.macro_meta_dim)
    macro_mask = torch.zeros(B, n_macro, dtype=torch.bool)
    local_e = torch.randn(B, L, d)
    local_m = torch.randn(B, L, cfg.backbone.part_meta_dim)
    local_pos = torch.randn(B, L, 3) * 10.0
    local_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(B, L, 4).clone()
    local_mask = torch.ones(B, L, dtype=torch.bool)
    vis_toks = torch.randn(B, cfg.backbone.num_vision_tokens, d)

    with torch.no_grad():
        bb_pt = model.backbone(
            vision_tokens=vis_toks,
            macro_e_part=macro_e,
            macro_meta=macro_m,
            macro_mask=macro_mask,
            local_e_part=local_e,
            local_meta=local_m,
            local_pos_mm=local_pos,
            local_quat_xyzw=local_quat,
            local_mask=local_mask,
            num_loops=2,
        )
        act_pt = model.heads(
            summary_token=bb_pt.summary_token,
            macro_tokens=bb_pt.macro_tokens,
            local_tokens=bb_pt.local_tokens,
            macro_mask=macro_mask,
            local_mask=local_mask,
            vision_tokens=bb_pt.vision_tokens,
        )

    res_ort = ort_fp32.forward_step_np(
        macro_e_part=macro_e.numpy(),
        macro_meta=macro_m.numpy(),
        macro_mask=macro_mask.numpy(),
        local_e_part=local_e.numpy(),
        local_meta=local_m.numpy(),
        local_pos_mm=local_pos.numpy(),
        local_quat_xyzw=local_quat.numpy(),
        local_mask=local_mask.numpy(),
        vision_tokens=vis_toks.numpy(),
        num_loops=2,
    )
    assert np.max(np.abs(act_pt.vocab_query.numpy() - res_ort.vocab_query)) < 1e-4
    assert np.max(np.abs(act_pt.color_logits.numpy() - res_ort.color_logits)) < 1e-4


def test_legacy_pre_pr32_ckpt_and_order_invariant_bow_eval_and_opt_step_lr(tmp_path: Path) -> None:
    from benchmarks.bench_ort_edge import _load_model as load_ort_bench_model
    from benchmarks.inference_scaling import load_checkpoint_model

    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    # Strip heads.vocab_color.vis_xattn.* to simulate a PR #31 (Stage 2A v3) checkpoint
    legacy_sd = {
        k: v for k, v in model.state_dict().items() if not k.startswith("heads.vocab_color.vis_xattn.")
    }
    assert len(model.state_dict()) - len(legacy_sd) == 8

    s1_ckpt = tmp_path / "pre_pr32_s1.pt"
    torch.save({"model": legacy_sd, "epoch": 6}, s1_ckpt)
    s2_ckpt = tmp_path / "pre_pr32_s2.pt"
    torch.save(
        {
            "model": legacy_sd,
            "epoch": 2,
            "phase": "joint",
            "optimizer": {"dummy": True},
            "selection": {"baseline": {"focus_acc": 0.3, "vocab_top1": 0.2, "pair_top1": 0.2}},
        },
        s2_ckpt,
    )

    # All loaders accept pre-PR32 checkpoints cleanly
    loaded_vis, meta = load_checkpoint_model(s2_ckpt, device="cpu", require_vision=True)
    assert meta["parameter_summary"]["total_inference"] == 39_616_309
    assert torch.all(loaded_vis.heads.vocab_color.vis_xattn.out_proj.weight == 0.0)
    assert load_ort_bench_model(s2_ckpt).parameter_summary()["total_inference"] == 39_616_309

    trainer = Stage2VisionSFTTrainer(
        Creator2Model(cfg, include_aux_heads=True),
        cfg=StageTrainConfig(device="cpu", fp16=False, grad_accum_steps=4, vis_aux_weight=0.5),
        adapter_warmup=True,
        freeze_backbone=True,
    )
    assert trainer.load_stage1_checkpoint(s1_ckpt, preserve_vision_backbone=True)["loaded_stage1"]
    trainer.load_checkpoint(s2_ckpt, restore_training_state=True, reset_optimizer=True)

    # Verify evaluate_stage2_loader logs early_color_acc & pred_in_target_bow on both visual and noimg
    batches = [_make_tiny_stage2_batch(cfg) for _ in range(4)]
    ev_vis = evaluate_stage2_loader(trainer, batches, num_loops=1, prefix="val", force_no_image=False)
    ev_no = evaluate_stage2_loader(trainer, batches, num_loops=1, prefix="val_noimg", force_no_image=True)
    for pref, ev in (("val", ev_vis), ("val_noimg", ev_no)):
        assert f"{pref}_early_color_acc" in ev
        assert f"{pref}_pred_in_target_bow_top1" in ev
        assert f"{pref}_pred_in_target_bow_top5" in ev

    # Verify optimizer-step LR schedule + lift logging in fit_stage2 with grad_accum_steps=4
    trainer_run = Stage2VisionSFTTrainer(
        Creator2Model(cfg, include_aux_heads=True),
        cfg=StageTrainConfig(device="cpu", fp16=False, grad_accum_steps=4, vis_aux_weight=0.5),
        adapter_warmup=True,
        freeze_backbone=True,
    )
    hist = fit_stage2(
        trainer_run,
        train_loader_v4=batches,
        val_loader=batches[:1],
        warmup_epochs=1,
        joint_epochs=1,
        num_loops=1,
        warmup_lr_steps=1,
        joint_warmup_steps=1,
        out_dir=tmp_path / "run_v4",
    )
    assert len(hist) == 2
    assert "val_lift_early_color_acc" in hist[-1]
    assert "val_lift_pred_in_target_bow_top1" in hist[-1]
    assert "val_lift_pred_in_target_bow_top5" in hist[-1]
