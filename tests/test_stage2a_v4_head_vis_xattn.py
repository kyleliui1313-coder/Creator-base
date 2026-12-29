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
from creator_base.train.stage2 import (
    Stage2VisionDataset,
    collate_stage2_batch,
    evaluate_stage2_loader,
    evaluate_stage2_visual_lift,
    fit_stage2,
    select_stratified_stage2_indices,
)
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
    rem_bow = torch.zeros(batch_size, vocab_size, dtype=torch.float32)
    rem_bow[:, 1] = 1.0
    is_novel = torch.ones(batch_size, dtype=torch.bool)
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
        "target_rem_bow": rem_bow,
        "target_is_novel": is_novel,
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

    # Verify evaluate_stage2_loader logs early_color_acc, rem_bow, and novel_vocab on both visual and noimg
    batches = [_make_tiny_stage2_batch(cfg) for _ in range(4)]
    ev_vis = evaluate_stage2_loader(trainer, batches, num_loops=1, prefix="val", force_no_image=False)
    ev_no = evaluate_stage2_loader(trainer, batches, num_loops=1, prefix="val_noimg", force_no_image=True)
    for pref, ev in (("val", ev_vis), ("val_noimg", ev_no)):
        assert f"{pref}_early_color_acc" in ev
        assert f"{pref}_rem_bow_top1" in ev
        assert f"{pref}_rem_bow_top5" in ev
        assert f"{pref}_novel_vocab_top1" in ev
        assert f"{pref}_novel_vocab_top5" in ev
        assert f"{pref}_novel_frac" in ev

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
    assert "val_lift_rem_bow_top1" in hist[-1]
    assert "val_lift_rem_bow_top5" in hist[-1]
    assert "val_lift_novel_vocab_top1" in hist[-1]
    assert "val_lift_novel_vocab_top5" in hist[-1]


def test_engine_secondary_focus_passes_vision_tokens() -> None:
    """PR #32 review P0: closed-loop Tier-2 focus search (f_rank >= 1) must forward vision_tokens."""
    from creator_base.context.multiscale_window import AssemblyPartState
    from creator_base.geometry.mesh_io import make_brick_mesh
    from creator_base.inference.engine import Creator2AssemblyEngine
    from creator_base.vocab.dynamic_vocab import DynamicPartVocab

    torch.manual_seed(0)
    cfg = Creator2Config()
    cfg.vision.image_size = 64
    model = Creator2Model(cfg, include_aux_heads=False).eval()
    with torch.no_grad():
        model.heads.vocab_color.vis_xattn.out_proj.weight.normal_(0.0, 0.2)

    vocab = DynamicPartVocab(model.mesh2token)
    vocab.register_mesh("3001_brick_2x4", make_brick_mesh(2, 4, 3, name="3001_brick_2x4"))
    vocab.register_mesh("3003_brick_2x2", make_brick_mesh(2, 2, 3, name="3003_brick_2x2"))
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, device="cpu")

    e0 = vocab.get_by_index(0)
    e1 = vocab.get_by_index(1)
    p0 = engine._make_part_state(
        entry=e0,
        instance_id=0,
        pos_mm=np.array([0.0, 4.8, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=0,
        color_hex="#D01012",
        step_placed=0,
        grounded=True,
        subassembly_id="main",
    )
    p1 = engine._make_part_state(
        entry=e1,
        instance_id=1,
        pos_mm=np.array([0.0, 14.4, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        color_role=1,
        color_hex="#1B2A34",
        step_placed=1,
        grounded=False,
        subassembly_id="main",
    )
    parts: list[AssemblyPartState] = [p0, p1]

    # Spy on direct vocab_color calls from engine._get_focus_bundle(f_rank >= 1)
    recorded_vis_tokens: list[torch.Tensor | None] = []
    orig_vc_forward = model.heads.vocab_color.forward

    def _spy_vc(summary_token, focus_feat, e_vocab=None, vision_tokens=None):
        recorded_vis_tokens.append(vision_tokens)
        return orig_vc_forward(
            summary_token, focus_feat, e_vocab=e_vocab, vision_tokens=vision_tokens
        )

    model.heads.vocab_color.forward = _spy_vc  # type: ignore[method-assign]
    # Force all placement checks invalid so Tier-2 definitely visits f_rank == 1
    orig_check = engine.verifier.check_placement

    class _FailCheck:
        valid = False
        grounded = False
        support_indices: list[int] = []
        reason = "forced_tier2"

    engine.verifier.check_placement = lambda *a, **kw: _FailCheck()  # type: ignore[method-assign]
    try:
        ref_img = torch.randn(1, 3, 64, 64)
        pyr = model.vision_stem.encode_pyramid(ref_img)
        engine.step_build(
            parts,
            step_id=2,
            cached_pyramid=pyr,
            num_loops=1,
            top_f_focus=2,
            top_k_candidates=1,
            top_p_pairs=1,
            top_a_angles=1,
            adaptive_search=False,
            allow_fallback=False,
            force_op="ADD",
        )
    finally:
        model.heads.vocab_color.forward = orig_vc_forward  # type: ignore[method-assign]
        engine.verifier.check_placement = orig_check  # type: ignore[method-assign]

    # Call 0 came from forward_step (f_rank == 0); Call 1 must come from _get_focus_bundle(f_rank == 1)
    assert len(recorded_vis_tokens) >= 2
    for vt in recorded_vis_tokens:
        assert vt is not None
        assert vt.shape == (1, cfg.backbone.num_vision_tokens, cfg.backbone.d_model)


def test_remaining_bow_novel_part_wrong_image_lift_and_stratified_sampling(tmp_path: Path) -> None:
    """PR #32 review P0/P1: Remaining BoW defeats repeat-last loophole, Novel Part Acc,
    Wrong Image Lift in fit_stage2, and deterministic cross-set stratified sampling."""
    from functools import partial
    from torch.utils.data import DataLoader
    from creator_base.geometry.mesh_io import make_brick_mesh
    from creator_base.train.stage1 import Stage1PartBank, Stage1SequenceDataset
    from creator_base.vision.renderer import save_rgb_jpeg

    cfg = Creator2Config()
    cfg.vision.image_size = 64
    d = cfg.backbone.d_model
    n_a = cfg.heads.num_anchors

    # Build tiny 4-part Stage1PartBank
    part_ids = ["part_a", "part_b", "part_c", "part_d"]
    entries = []
    for pid in part_ids:
        mesh = make_brick_mesh(2, 2, 3, name=pid)
        entries.append(
            {
                "part_id": pid,
                "bbox_size_mm": np.array([16.0, 9.6, 16.0], dtype=np.float32),
                "centroid_mm": np.zeros(3, dtype=np.float32),
                "obb_center_offset_mm": np.zeros(3, dtype=np.float32),
                "port_pos_mm": torch.zeros(n_a, 3),
                "port_normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 3).expand(n_a, 3).clone(),
                "port_type_logits": torch.zeros(n_a, cfg.heads.anchor_num_types),
                "port_feat": torch.zeros(n_a, cfg.heads.anchor_feat_dim),
                "port_mask": torch.ones(n_a, dtype=torch.bool),
                "port_kind": np.zeros(n_a, dtype=np.int64),
                "n_active_ports": n_a,
            }
        )
    bank = Stage1PartBank(
        part_ids=part_ids,
        e_vocab=torch.randn(len(part_ids), d),
        entries=entries,
    )
    s1_dir = tmp_path / "s1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    bank.save(s1_dir / "part_bank.pt")

    vis_dir = tmp_path / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 val sets, each with sequence [0, 0, 1, 2]:
    # - step 1: prior=[0], child=0 (NOT novel; 0 still remaining because total has 2 of 0)
    # - step 2: prior=[0, 0], child=1 (NOVEL; 0 is EXHAUSTED so 0 is NOT in rem_bow!)
    # - step 3: prior=[0, 0, 1], child=2 (NOVEL; neither 0 nor 1 is in rem_bow!)
    val_steps = []
    views_meta: dict[str, dict] = {}
    set_ids = ["set_01", "set_02", "set_03", "set_04"]
    seq = [0, 0, 1, 2]
    for s_idx, sid in enumerate(set_ids):
        rel = f"images/{sid}/view_0.jpg"
        rgb = np.full((64, 64, 3), 40 + s_idx * 50, dtype=np.uint8)
        save_rgb_jpeg(rgb, vis_dir / rel, quality=90)
        positions = np.array([[0.0, 4.8 + k * 9.6, 0.0] for k in range(len(seq))], dtype=np.float32)
        views_meta[sid] = {
            "split": "val",
            "image_relpaths": [rel],
            "camera_params": np.zeros((1, 16), dtype=np.float32),
            "part_pos_mm": positions,
            "part_vocab_idx": np.array(seq, dtype=np.int32),
            "part_color_role": np.array([s_idx % 8] * len(seq), dtype=np.uint8),
            "part_uv": np.zeros((1, len(seq), 2), dtype=np.float16),
            "part_vis": np.ones((1, len(seq)), dtype=np.uint8),
            "dominant_color_role": s_idx % 8,
            "dominant_ldraw_color_id": 4,
            "num_parts": len(seq),
        }
        for step_k in range(1, len(seq)):
            val_steps.append(
                {
                    "set_id": sid,
                    "prior_vocab_idx": np.array(seq[:step_k], dtype=np.int64),
                    "prior_pos_mm": positions[:step_k].copy(),
                    "prior_quat_xyzw": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (step_k, 1)),
                    "prior_color_role": np.array([s_idx % 8] * step_k, dtype=np.int64),
                    "prior_step": np.arange(step_k, dtype=np.int64),
                    "focus_idx_in_prior": step_k - 1,
                    "child_vocab_idx": int(seq[step_k]),
                    "child_pos_mm": positions[step_k].copy(),
                    "child_quat_xyzw": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                    "child_color_role": int(s_idx % 8),
                    "child_step": int(step_k),
                    "parent_port_idx": 0,
                    "child_port_idx": 0,
                    "world_normal_dot": -1.0,
                    "target_cos_sin": np.array([1.0, 0.0], dtype=np.float32),
                    "target_delta_mm": np.zeros(3, dtype=np.float32),
                    "mtp_ops": np.array([0, 0], dtype=np.int64),
                    "mtp_colors": np.array([s_idx % 8, s_idx % 8], dtype=np.int64),
                    "mtp_vocab": np.array([seq[step_k], seq[step_k]], dtype=np.int64),
                }
            )
    torch.save(val_steps, s1_dir / "steps_val.pt")
    torch.save(views_meta, vis_dir / "views_meta.pt")

    ds = Stage2VisionDataset(
        s1_dir, vis_dir, split="val", num_views=1, image_size=64,
        part_bank=bank, views_meta=views_meta, max_local_parts=8, hard_neg_prob=0.0,
    )
    # 1) Remaining BoW + Novel Part checks on set_01 (indices 0, 1, 2 -> steps 1, 2, 3)
    it1 = ds[0]  # step 1: prior=[0], child=0 -> 0 still remaining, NOT novel
    it2 = ds[1]  # step 2: prior=[0, 0], child=1 -> 0 exhausted! NOVEL!
    it3 = ds[2]  # step 3: prior=[0, 0, 1], child=2 -> 0 & 1 exhausted! NOVEL!
    assert bool(it1["target_rem_bow"][0].item() > 0.5)
    assert not bool(it1["target_is_novel"].item())
    # Repeat-last policy at step 2 predicts part 0 -> MUST score 0 on Remaining BoW!
    assert float(it2["target_rem_bow"][0].item()) == 0.0
    assert float(it2["target_rem_bow"][1].item()) == 1.0
    assert float(it2["target_rem_bow"][2].item()) == 1.0
    assert bool(it2["target_is_novel"].item())
    # Repeat-last policy at step 3 predicts part 1 -> MUST score 0 on Remaining BoW!
    assert float(it3["target_rem_bow"][0].item()) == 0.0
    assert float(it3["target_rem_bow"][1].item()) == 0.0
    assert float(it3["target_rem_bow"][2].item()) == 1.0
    assert bool(it3["target_is_novel"].item())

    # 2) skip_images=True must still emit identical target_rem_bow & target_is_novel
    ds.skip_images = True
    it2_noimg = ds[1]
    ds.skip_images = False
    assert torch.equal(it2_noimg["target_rem_bow"], it2["target_rem_bow"])
    assert torch.equal(it2_noimg["target_is_novel"], it2["target_is_novel"])
    assert bool(it2_noimg["target_vis_labels_valid"].item())

    # 3) Cross-set stratified sampling covers all 4/4 sets within 4 samples & is prefix-consistent
    idx4 = select_stratified_stage2_indices(ds, max_samples=4, seed=42)
    idx8 = select_stratified_stage2_indices(ds, max_samples=8, seed=42)
    assert len(idx4) == 4
    assert idx8[:4] == idx4
    assert idx4 == select_stratified_stage2_indices(ds, max_samples=4, seed=42)
    sets_in_4 = {str(ds.base.steps[ds.valid_indices[i]]["set_id"]) for i in idx4}
    assert len(sets_in_4) == 4

    # 4) fit_stage2 with real Stage2VisionDataset logs val_wrong_img_* and val_wrong_img_lift_*
    collate_fn = partial(collate_stage2_batch, e_vocab=bank.e_vocab)
    val_loader = DataLoader(
        torch.utils.data.Subset(ds, idx4), batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_fn
    )
    trainer = Stage2VisionSFTTrainer(
        Creator2Model(cfg, include_aux_heads=True),
        cfg=StageTrainConfig(device="cpu", fp16=False, grad_accum_steps=1, vis_aux_weight=0.5),
        adapter_warmup=True,
        freeze_backbone=True,
    )
    hist = fit_stage2(
        trainer,
        train_loader_v4=val_loader,
        val_loader=val_loader,
        warmup_epochs=1,
        joint_epochs=0,
        num_loops=1,
        warmup_lr_steps=1,
        eval_wrong_image=True,
        out_dir=tmp_path / "run_wrong_img",
    )
    row = hist[-1]
    for key in (
        "val_rem_bow_top1",
        "val_noimg_rem_bow_top1",
        "val_wrong_img_rem_bow_top1",
        "val_lift_rem_bow_top1",
        "val_wrong_img_lift_rem_bow_top1",
        "val_novel_vocab_top1",
        "val_noimg_novel_vocab_top1",
        "val_wrong_img_novel_vocab_top1",
        "val_lift_novel_vocab_top1",
        "val_wrong_img_lift_novel_vocab_top1",
        "val_wrong_img_lift_vocab_top1",
        "val_wrong_img_lift_color_acc",
    ):
        assert key in row, f"Missing expected Stage 2 metric {key}"

    # 5) evaluate_stage2_visual_lift uses stratified sampling by default and reports all new lifts
    lift = evaluate_stage2_visual_lift(
        trainer,
        s1_dir,
        vis_dir,
        split="val",
        num_views=1,
        image_size=64,
        batch_size=2,
        max_local_parts=8,
        num_loops=1,
        max_batches=2,
        part_bank=bank,
        views_meta=views_meta,
        stratified=True,
        seed=42,
    )
    assert lift["control_coverage"]["steps"] == 4
    assert lift["control_coverage"]["unique_sets"] == 4
    assert lift["control_coverage"]["total_sets"] == 4
    assert lift["control_coverage"]["stratified"] is True
    for key in (
        "rem_bow_top1_vs_no_image",
        "rem_bow_top1_vs_random_wrong",
        "novel_vocab_top1_vs_no_image",
        "novel_vocab_top1_vs_random_wrong",
        "color_acc_vs_random_wrong",
    ):
        assert lift["visual_lift"][key] is not None
    assert lift["control_coverage"]["placed_idx_aligned_steps"] == 4
    assert lift["control_coverage"]["placed_idx_unaligned_steps"] == 0


def test_placed_idx_resolution_handles_mpd_step_reset_and_past_96_window(tmp_path: Path) -> None:
    """Reproduces the 10015-1 counterexample: placed_idx=188 with MPD reset child_step=0,
    part_vocab_idx[0] == part_vocab_idx[188], prior_vocab_idx truncated to 96 parts, and
    early-prefix parts falling outside the 96-part window."""
    from creator_base.train.stage1 import Stage1PartBank
    from creator_base.vision.renderer import save_rgb_jpeg

    cfg = Creator2Config()
    cfg.vision.image_size = 64
    d = cfg.backbone.d_model
    n_a = cfg.heads.num_anchors
    vocab_size = 21

    part_ids = [f"part_{i:02d}" for i in range(vocab_size)]
    entries = [
        {
            "part_id": pid,
            "bbox_size_mm": np.array([16.0, 9.6, 16.0], dtype=np.float32),
            "centroid_mm": np.zeros(3, dtype=np.float32),
            "obb_center_offset_mm": np.zeros(3, dtype=np.float32),
            "port_pos_mm": torch.zeros(n_a, 3),
            "port_normal": torch.tensor([0.0, 1.0, 0.0]).view(1, 3).expand(n_a, 3).clone(),
            "port_type_logits": torch.zeros(n_a, cfg.heads.anchor_num_types),
            "port_feat": torch.zeros(n_a, cfg.heads.anchor_feat_dim),
            "port_mask": torch.ones(n_a, dtype=torch.bool),
            "port_kind": np.zeros(n_a, dtype=np.int64),
            "n_active_ports": n_a,
        }
        for pid in part_ids
    ]
    bank = Stage1PartBank(part_ids=part_ids, e_vocab=torch.randn(vocab_size, d), entries=entries)
    s1_dir = tmp_path / "s1_mpd"
    s1_dir.mkdir(parents=True, exist_ok=True)
    bank.save(s1_dir / "part_bank.pt")

    vis_dir = tmp_path / "vis_mpd"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Construct 191-part sequence covering all 21 vocab IDs:
    # - idx 0 has vocab 2 (same vocab as idx 188 so naive child_step=0 collides!)
    # - idx 5 has vocab 19 (placed BEFORE the 96-part window [93:189] -> NOT novel at idx 189!)
    # - indices 1..187 contain vocab 0..19 (never vocab 20)
    # - indices 188, 189, 190 are [2, 19, 20] -> exactly 3 unique remaining types at idx 188!
    seq = [2] + [i % 19 for i in range(1, 188)] + [2, 19, 20]
    seq[5] = 19
    assert len(seq) == 191
    assert len(set(seq)) == 21
    assert 19 not in seq[93:189]  # part 19 fell outside the 96-part prior window!
    assert 20 not in seq[:190]    # part 20 truly appears for the first time at idx 190!

    positions = np.array([[float(k * 8.0), 4.8, 0.0] for k in range(len(seq))], dtype=np.float32)
    colors = np.array([k % 8 for k in range(len(seq))], dtype=np.uint8)
    rel = "images/10015-1/view_0.jpg"
    save_rgb_jpeg(np.full((64, 64, 3), 120, dtype=np.uint8), vis_dir / rel, quality=90)
    views_meta = {
        "10015-1": {
            "split": "val",
            "image_relpaths": [rel],
            "camera_params": np.zeros((1, 16), dtype=np.float32),
            "part_pos_mm": positions,
            "part_vocab_idx": np.array(seq, dtype=np.int32),
            "part_color_role": colors,
            "part_uv": np.zeros((1, len(seq), 2), dtype=np.float16),
            "part_vis": np.ones((1, len(seq)), dtype=np.uint8),
            "dominant_color_role": 0,
            "dominant_ldraw_color_id": 4,
            "num_parts": len(seq),
        }
    }

    def _make_rec(k: int, ldraw_step_counter: int) -> dict:
        w_start = max(0, k - 96)
        m = k - w_start
        return {
            "set_id": "10015-1",
            "prior_vocab_idx": np.array(seq[w_start:k], dtype=np.int64),
            "prior_pos_mm": positions[w_start:k].copy(),
            "prior_quat_xyzw": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (m, 1)),
            "prior_color_role": colors[w_start:k].astype(np.int64),
            "prior_step": np.zeros(m, dtype=np.int64),  # MPD submodel step reset
            "focus_idx_in_prior": m - 1,
            "child_vocab_idx": int(seq[k]),
            "child_pos_mm": positions[k].copy(),
            "child_quat_xyzw": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "child_color_role": int(colors[k]),
            "child_step": int(ldraw_step_counter),
            "parent_port_idx": 0,
            "child_port_idx": 0,
            "world_normal_dot": -1.0,
            "target_cos_sin": np.array([1.0, 0.0], dtype=np.float32),
            "target_delta_mm": np.zeros(3, dtype=np.float32),
            "mtp_ops": np.array([0, 0], dtype=np.int64),
            "mtp_colors": np.array([0, 0], dtype=np.int64),
            "mtp_vocab": np.array([int(seq[k]), int(seq[k])], dtype=np.int64),
        }

    # Include skipped indices (jump 1 -> 188) and MPD reset child_step=0 at k=188, 189, 190
    val_steps = [
        _make_rec(1, ldraw_step_counter=0),
        _make_rec(188, ldraw_step_counter=0),
        _make_rec(189, ldraw_step_counter=0),
        _make_rec(190, ldraw_step_counter=1),
    ]
    torch.save(val_steps, s1_dir / "steps_val.pt")
    torch.save(views_meta, vis_dir / "views_meta.pt")

    ds = Stage2VisionDataset(
        s1_dir, vis_dir, split="val", num_views=1, image_size=64,
        part_bank=bank, views_meta=views_meta, max_local_parts=8, hard_neg_prob=0.0,
    )
    assert ds.placed_idx_aligned_count == 4
    assert ds.placed_idx_unaligned_count == 0
    assert ds._valid_placed_idx == [1, 188, 189, 190]

    # k=188: child_step=0 collided with seq[0]==2 in old code -> must now have 3 remaining types, NOT 21!
    it188 = ds[1]
    assert int(it188["target_rem_bow"].sum().item()) == 3
    assert set(torch.nonzero(it188["target_rem_bow"] > 0.5).flatten().tolist()) == {2, 19, 20}
    assert bool(it188["target_rem_bow_valid"].item())
    assert not bool(it188["target_is_novel"].item())
    assert int(it188["step_index"].item()) == 188

    # k=189: vocab 19 appeared at idx 5 (before 96-part window) -> must NOT be falsely marked novel!
    it189 = ds[2]
    assert int(it189["target_rem_bow"].sum().item()) == 2
    assert set(torch.nonzero(it189["target_rem_bow"] > 0.5).flatten().tolist()) == {19, 20}
    assert not bool(it189["target_is_novel"].item())
    assert int(it189["step_index"].item()) == 189

    # k=190: vocab 20 genuinely appears for the first time -> MUST be marked novel!
    it190 = ds[3]
    assert int(it190["target_rem_bow"].sum().item()) == 1
    assert set(torch.nonzero(it190["target_rem_bow"] > 0.5).flatten().tolist()) == {20}
    assert bool(it190["target_is_novel"].item())
    assert int(it190["step_index"].item()) == 190


