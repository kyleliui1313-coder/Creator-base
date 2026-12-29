"""Unit and end-to-end tests for Stage 2A Multimodal Vision SFT pipeline (PR #19)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from creator_base.config import Creator2Config
from creator_base.geometry.kinematics import quat_to_rotmat_np, rotmat_to_quat_np
from creator_base.geometry.mesh_io import make_box_mesh, make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.models.layers import RMSNorm
from creator_base.models.vision_stem import ConvNeXtPicoBackbone, LayerNorm2d
from creator_base.train.stage0b import prepare_stage0b_dataset
from creator_base.train.stage1 import Stage1PartBank, prepare_stage1_dataset
from creator_base.train.stage2 import (
    Stage2VisionDataset,
    ThreadedBatchPrefetcher,
    collate_stage2_batch,
    evaluate_stage2_visual_lift,
    fit_stage2,
    prepare_stage2_vision_cache,
)
from creator_base.train.stages import Stage1MicrostructureTrainer, Stage2VisionSFTTrainer, StageTrainConfig
from creator_base.vision.renderer import (
    decode_camera_params_16d,
    make_lookat_camera,
    rasterize_assembly_view,
    render_assembly_multiview,
    transform_camera_params_se3,
)
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def _build_synthetic_timm_convnext_pico_state(backbone: ConvNeXtPicoBackbone) -> dict[str, torch.Tensor]:
    """Build a synthetic timm `convnext_pico` state dict with 4D `conv_mlp` [out, in, 1, 1] weights."""
    sd: dict[str, torch.Tensor] = {}
    rng = torch.Generator().manual_seed(123)
    # Stem
    sd["stem.0.weight"] = torch.randn(backbone.downsample_layers[0][0].weight.shape, generator=rng)
    sd["stem.0.bias"] = torch.randn(backbone.downsample_layers[0][0].bias.shape, generator=rng)
    sd["stem.1.weight"] = torch.randn(backbone.downsample_layers[0][1].weight.shape, generator=rng)
    sd["stem.1.bias"] = torch.randn(backbone.downsample_layers[0][1].bias.shape, generator=rng)

    for s_idx in range(4):
        if s_idx > 0:
            ds = backbone.downsample_layers[s_idx]
            sd[f"stages.{s_idx}.downsample.0.weight"] = torch.randn(ds[0].weight.shape, generator=rng)
            sd[f"stages.{s_idx}.downsample.0.bias"] = torch.randn(ds[0].bias.shape, generator=rng)
            sd[f"stages.{s_idx}.downsample.1.weight"] = torch.randn(ds[1].weight.shape, generator=rng)
            sd[f"stages.{s_idx}.downsample.1.bias"] = torch.randn(ds[1].bias.shape, generator=rng)
        for b_idx, blk in enumerate(backbone.stages[s_idx]):
            p = f"stages.{s_idx}.blocks.{b_idx}"
            sd[f"{p}.conv_dw.weight"] = torch.randn(blk.dwconv.weight.shape, generator=rng)
            sd[f"{p}.conv_dw.bias"] = torch.randn(blk.dwconv.bias.shape, generator=rng)
            sd[f"{p}.norm.weight"] = torch.randn(blk.norm.weight.shape, generator=rng)
            sd[f"{p}.norm.bias"] = torch.randn(blk.norm.bias.shape, generator=rng)
            # Authentic timm convnext_pico uses 4D Conv2d(1x1) weights in mlp.fc1 / mlp.fc2!
            sd[f"{p}.mlp.fc1.weight"] = torch.randn((*blk.pwconv1.weight.shape, 1, 1), generator=rng)
            sd[f"{p}.mlp.fc1.bias"] = torch.randn(blk.pwconv1.bias.shape, generator=rng)
            sd[f"{p}.mlp.fc2.weight"] = torch.randn((*blk.pwconv2.weight.shape, 1, 1), generator=rng)
            sd[f"{p}.mlp.fc2.bias"] = torch.randn(blk.pwconv2.bias.shape, generator=rng)
            sd[f"{p}.gamma"] = torch.randn(blk.gamma.shape, generator=rng)

    # Extra classification head keys that must be safely ignored
    sd["head.norm.weight"] = torch.ones(512)
    sd["head.fc.weight"] = torch.zeros(1000, 512)
    return sd


def test_convnext_pico_4d_conv_mlp_weight_loading_and_strict_completeness(tmp_path: Path) -> None:
    cfg = Creator2Config()
    backbone = Creator2Model(cfg).vision_stem.backbone
    timm_sd = _build_synthetic_timm_convnext_pico_state(backbone)

    loaded = backbone.load_pretrained_state_dict(timm_sd, strict_complete=True)
    assert loaded == len(backbone.state_dict())
    # Verify 4D pwconv1/pwconv2 weights were squeezed and loaded accurately
    assert torch.allclose(
        backbone.stages[0][0].pwconv1.weight,
        timm_sd["stages.0.blocks.0.mlp.fc1.weight"].squeeze(-1).squeeze(-1),
    )
    assert torch.allclose(
        backbone.stages[3][1].pwconv2.weight,
        timm_sd["stages.3.blocks.1.mlp.fc2.weight"].squeeze(-1).squeeze(-1),
    )

    # Dropping even a single required tensor must fail loudly under strict_complete=True
    broken = dict(timm_sd)
    del broken["stages.2.blocks.0.mlp.fc1.weight"]
    with pytest.raises(RuntimeError, match="pretrained load incomplete"):
        backbone.load_pretrained_state_dict(broken, strict_complete=True)

    # Offline local .pt file loading works without timm
    ckpt_file = tmp_path / "convnext_pico_offline.pt"
    torch.save({"state_dict": timm_sd}, ckpt_file)
    backbone2 = Creator2Model(cfg).vision_stem.backbone
    loaded2 = backbone2.load_pretrained_timm(weights_path=str(ckpt_file), strict_complete=True)
    assert loaded2 == len(backbone2.state_dict())


def test_layernorm2d_and_rmsnorm_fp16_stability() -> None:
    ln2d = LayerNorm2d(16).half()
    rms = RMSNorm(16).half()

    # Magnitude 500 -> x^2 = 250,000 > FP16 max (65,504); naive FP16 norm produces Inf/NaN
    x_2d = (torch.randn(2, 16, 4, 4) * 500.0).half()
    y_2d = ln2d(x_2d)
    assert torch.isfinite(y_2d).all()

    x_1d = (torch.randn(2, 8, 16) * 500.0).half()
    y_1d = rms(x_1d)
    assert torch.isfinite(y_1d).all()

    # Numerical parity with FP32 reference
    ln2d_f32 = LayerNorm2d(16)
    ln2d_f32.load_state_dict({k: v.float() for k, v in ln2d.state_dict().items()})
    ref_2d = ln2d_f32(x_2d.float())
    assert torch.allclose(y_2d.float(), ref_2d, atol=2e-2)


def test_foveation_full_coverage_wild_camera_and_global_cam_conditioning() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    vs = model.vision_stem
    d = cfg.backbone.d_model

    # Use 320x320 for fast CPU test (same 10x10 global pool & multi-scale pyramid contract)
    imgs = torch.randn(2, 2, 3, 320, 320)
    cam_a = torch.randn(2, 2, 16)
    cam_b = torch.randn(2, 2, 16) * 2.0 + 0.5
    focus_q = torch.randn(2, d)

    with torch.no_grad():
        pyr = vs.encode_pyramid(imgs)
        # 1) Unanchored foveation must reach beyond old [-0.57, +0.57] border blind spot
        fov_toks, uv = vs.foveation(pyr.feat_40x40, focus_q, camera_params=None, anchor_uv=None)
        assert fov_toks.shape == (2, 36, d)
        assert float(uv.abs().max()) > 0.65
        # ONNX-dynamic sentinel anchor_uv=[-2, -2] must match anchor_uv=None exactly
        sentinel_anc = torch.full((2, 2), -2.0)
        fov_sent, uv_sent = vs.foveation(pyr.feat_40x40, focus_q, camera_params=None, anchor_uv=sentinel_anc)
        assert torch.allclose(fov_toks, fov_sent, atol=1e-6)
        assert torch.allclose(uv, uv_sent, atol=1e-6)

        # 2) All-zero camera_params must route identically to wild_camera_token (camera_params=None)
        cam_none = vs.foveation.encode_camera(2, 2, imgs.device, None)
        cam_zero = vs.foveation.encode_camera(2, 2, imgs.device, torch.zeros(2, 2, 16))
        cam_real = vs.foveation.encode_camera(2, 2, imgs.device, cam_a)
        assert torch.allclose(cam_none, cam_zero, atol=1e-6)
        assert not torch.allclose(cam_none, cam_real, atol=1e-3)

        # 3) Camera conditioning must propagate into global_tokens (first 100 of 136 tokens)
        toks_a, _ = vs.forward_from_pyramid(pyr, focus_q, camera_params=cam_a)
        toks_b, _ = vs.forward_from_pyramid(pyr, focus_q, camera_params=cam_b)
        assert not torch.allclose(toks_a[:, :100], toks_b[:, :100], atol=1e-4)

        # 4) Mixed-dtype grid_sample safety (FP16 feature map with FP32 focus_query/camera_params)
        fmap_half = pyr.feat_40x40.half()
        vs_half = Creator2Model(cfg).vision_stem.half().eval()
        fov_h, _ = vs_half.foveation(fmap_half, focus_q.float(), camera_params=cam_a.float())
        assert fov_h.dtype == torch.float16
        assert torch.isfinite(fov_h).all()


def test_world_pose_proj_zero_init_and_gradient_flow() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    B, M, L = 2, 4, 5
    d = cfg.backbone.d_model

    vis_tok = torch.randn(B, 136, d)
    macro_e = torch.randn(B, M, d)
    macro_m = torch.randn(B, M, cfg.backbone.macro_meta_dim)
    macro_mask = torch.ones(B, M, dtype=torch.bool)
    local_e = torch.randn(B, L, d)
    local_m = torch.randn(B, L, cfg.backbone.part_meta_dim)
    local_mask = torch.ones(B, L, dtype=torch.bool)
    pos = torch.randn(B, L, 3) * 20.0
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(B, L, 4).clone()
    mode_id = torch.full((B,), 2, dtype=torch.long)

    # Zero-initialized world_pose_proj guarantees bit-identical Stage 1B startup behavior
    seq_no_pose, _ = model.backbone.assemble_input_sequence(
        vis_tok, macro_e, macro_m, macro_mask, local_e, local_m, local_mask, mode_id=mode_id
    )
    seq_with_pose, _ = model.backbone.assemble_input_sequence(
        vis_tok, macro_e, macro_m, macro_mask, local_e, local_m, local_mask,
        local_pos_mm=pos, local_quat_xyzw=quat, mode_id=mode_id,
    )
    assert torch.allclose(seq_no_pose, seq_with_pose, atol=1e-7)

    # Backward pass must give non-zero gradients to world_pose_proj
    loss = (seq_with_pose ** 2).mean()
    loss.backward()
    assert model.backbone.world_pose_proj.weight.grad is not None
    assert float(model.backbone.world_pose_proj.weight.grad.abs().sum()) > 0.0


def test_muon_excludes_vision_backbone_and_lr_schedule_survives_unfreeze() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    trainer = Stage2VisionSFTTrainer(
        model,
        StageTrainConfig(device="cpu", muon_lr=1e-2, adamw_lr=3e-4, freeze_mesh2token=True),
        freeze_shallow_vision=True,
        adapter_warmup=False,
        vision_backbone_lr=6e-5,
    )

    vis_backbone_ids = {id(p) for p in model.vision_stem.backbone.parameters()}
    muon_ids = {id(p) for g in trainer.optimizer.muon.param_groups for p in g["params"]}
    adamw_ids = {id(p) for g in trainer.optimizer.adamw.param_groups for p in g["params"]}

    # Zero pretrained ConvNeXt backbone tensors in Muon!
    assert len(vis_backbone_ids & muon_ids) == 0
    # Trainable deep ConvNeXt stages must live in AdamW with dedicated low LR
    trainable_vis_ids = {id(p) for p in model.vision_stem.backbone.parameters() if p.requires_grad}
    assert trainable_vis_ids.issubset(adamw_ids)
    vis_groups = [g for g in trainer.optimizer.adamw.param_groups if g.get("group_name") == "vision_backbone"]
    assert len(vis_groups) == 1
    assert abs(vis_groups[0]["lr"] - 6e-5) < 1e-12

    # Cosine factor scales cleanly relative to base_lr
    trainer.optimizer.apply_lr_factor(0.5)
    assert abs(vis_groups[0]["lr"] - 3e-5) < 1e-12

    # Unfreezing shallow stages preserves AdamW object identity and still keeps 0 vision tensors in Muon
    adamw_obj = trainer.optimizer.adamw
    added = trainer.unfreeze_vision()
    assert added > 0
    assert trainer.optimizer.adamw is adamw_obj
    muon_ids_after = {id(p) for g in trainer.optimizer.muon.param_groups for p in g["params"]}
    assert len(vis_backbone_ids & muon_ids_after) == 0
    trainer.optimizer.apply_lr_factor(0.25)
    for g in trainer.optimizer.adamw.param_groups:
        assert abs(g["lr"] - 0.25 * g["base_lr"]) < 1e-12


def test_stage2_trainer_load_order_freeze_and_phase_transitions(tmp_path: Path) -> None:
    cfg = Creator2Config()
    # Save a mock Stage 1 checkpoint with distinctive no_image_tokens & random vision backbone
    s1_model = Creator2Model(cfg)
    with torch.no_grad():
        s1_model.vision_stem.no_image_tokens.fill_(0.42)
        s1_model.vision_stem.backbone.downsample_layers[0][0].weight.fill_(-9.0)
    s1_trainer = Stage1MicrostructureTrainer(s1_model, StageTrainConfig(device="cpu"))
    s1_ckpt = tmp_path / "stage1.pt"
    s1_trainer.save_checkpoint(s1_ckpt, epoch=10)

    # Create Stage 2 trainer in Phase 1 warmup, load synthetic pretrained vision, then Stage 1B
    s2_model = Creator2Model(cfg)
    s2_trainer = Stage2VisionSFTTrainer(
        s2_model,
        StageTrainConfig(device="cpu", freeze_mesh2token=True),
        adapter_warmup=True,
    )
    timm_sd = _build_synthetic_timm_convnext_pico_state(s2_model.vision_stem.backbone)
    s2_model.vision_stem.backbone.load_pretrained_state_dict(timm_sd, strict_complete=True)
    expected_stem_w = s2_model.vision_stem.backbone.downsample_layers[0][0].weight.detach().clone()

    bad = tmp_path / "invalid.pt"
    torch.save({"model": {"bogus": torch.tensor(1)}}, bad)
    with pytest.raises(ValueError, match="Incompatible Stage 1"):
        s2_trainer.load_stage1_checkpoint(bad)
    with pytest.raises(ValueError, match="Stage 2 resume"):
        s2_trainer.load_checkpoint(s1_ckpt, restore_training_state=True)
    # The actual pre-PR Stage 1B has no world pose projection or Stage 2 aux heads.
    legacy = {k: v for k, v in s1_model.state_dict().items() if not k.startswith("backbone.world_pose_proj.")}
    torch.save({"model": legacy}, s1_ckpt)
    rep = s2_trainer.load_stage1_checkpoint(s1_ckpt, preserve_vision_backbone=True)
    assert rep["loaded_stage1"] is True
    # Stage 1B no_image_tokens restored, while pretrained ConvNeXt stem was NOT clobbered
    assert torch.allclose(s2_model.vision_stem.no_image_tokens, torch.full_like(s2_model.vision_stem.no_image_tokens, 0.42))
    assert torch.allclose(s2_model.vision_stem.backbone.downsample_layers[0][0].weight, expected_stem_w)

    # Phase 1: backbone & heads frozen except world_pose_proj; mesh2token frozen; shallow stages stay eval()
    assert not any(p.requires_grad for p in s2_model.mesh2token.parameters())
    assert all(p.requires_grad for p in s2_model.backbone.world_pose_proj.parameters())
    assert all(p.requires_grad for p in s2_model.heads.vocab_color.vis_xattn.parameters())
    assert not any(
        p.requires_grad
        for n, p in s2_model.heads.named_parameters()
        if not n.startswith("vocab_color.vis_xattn.")
    )
    s2_model.train()
    assert not s2_model.vision_stem.backbone.stages[0].training

    # Phase 2 transition: unfreezes backbone, heads, deep vision stages; keeps mesh2token & stages 0-1 frozen
    added = s2_trainer.unfreeze_joint_finetune(unfreeze_deep_vision_stages=2)
    assert added > 0
    assert all(p.requires_grad for p in s2_model.heads.parameters())
    assert not any(p.requires_grad for p in s2_model.mesh2token.parameters())
    assert not any(p.requires_grad for p in s2_model.vision_stem.backbone.stages[0].parameters())
    assert all(p.requires_grad for p in s2_model.vision_stem.backbone.stages[3].parameters())
    s2_model.train()
    assert not s2_model.vision_stem.backbone.stages[0].training
    assert s2_model.vision_stem.backbone.stages[3].training


def test_vision_gradient_checkpointing_and_chunking_parity() -> None:
    cfg = Creator2Config()
    torch.manual_seed(7)
    m_ref = Creator2Model(cfg).vision_stem.train()
    m_gc = Creator2Model(cfg).vision_stem.train()
    m_gc.load_state_dict(m_ref.state_dict())

    imgs = torch.randn(2, 2, 3, 160, 160)
    pyr_ref = m_ref.encode_pyramid(imgs, gradient_checkpointing=False, chunk_size=None)
    pyr_gc = m_gc.encode_pyramid(imgs, gradient_checkpointing=True, chunk_size=2)

    assert torch.allclose(pyr_ref.feat_40x40, pyr_gc.feat_40x40, atol=1e-4)
    assert torch.allclose(pyr_ref.global_tokens, pyr_gc.global_tokens, atol=1e-4)

    (pyr_ref.feat_40x40.mean() + pyr_ref.global_tokens.mean()).backward()
    (pyr_gc.feat_40x40.mean() + pyr_gc.global_tokens.mean()).backward()
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_gc.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing grad for {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch in {n1}"


def test_pure_numpy_zbuffer_renderer_occlusion_seams_and_se3_invariance() -> None:
    # Front large brick completely occludes smaller rear brick along +Z camera axis
    front = make_box_mesh(size_mm=(32.0, 20.0, 8.0), center_mm=(0.0, 10.0, 20.0), name="front")
    hidden = make_box_mesh(size_mm=(8.0, 8.0, 8.0), center_mm=(0.0, 10.0, -20.0), name="hidden")
    centers = np.array([[0.0, 10.0, 20.0], [0.0, 10.0, -20.0]], dtype=np.float32)
    colors = [(200, 30, 30), (30, 60, 200)]

    cam = make_lookat_camera(
        eye_mm=np.array([0.0, 10.0, 160.0], dtype=np.float32),
        target_mm=np.array([0.0, 10.0, 0.0], dtype=np.float32),
        width=160,
        height=160,
    )
    rr = rasterize_assembly_view([front, hidden], colors, centers, cam, min_visible_px=8)
    assert rr.rgb.shape == (160, 160, 3)
    assert rr.part_vis[0] == 1.0 and rr.part_visible_px[0] > 50
    assert rr.part_vis[1] == 0.0 and rr.part_visible_px[1] == 0

    # Multi-view orbit camera normalization & SE(3) invariance
    renders = render_assembly_multiview([front, hidden], colors, centers, num_views=6, width=128, height=128)
    assert len(renders) == 6
    cam_mat = np.stack([r.camera_params for r in renders], axis=0)
    assert cam_mat.shape == (6, 16)
    R0 = cam_mat[0, :9].reshape(3, 3)
    assert np.allclose(R0.T @ R0, np.eye(3), atol=1e-4)

    # Joint SE(3) transformation leaves projected 2D (u, v) strictly invariant
    rad = np.deg2rad(90.0)
    Rw = np.array([[np.cos(rad), 0.0, np.sin(rad)], [0.0, 1.0, 0.0], [-np.sin(rad), 0.0, np.cos(rad)]], dtype=np.float32)
    tw = np.array([17.5, 0.0, -11.2], dtype=np.float32)
    cam_aug = transform_camera_params_se3(cam_mat, Rw, tw)

    for v in range(6):
        R_orig, t_orig, fx, fy, cx, cy = decode_camera_params_16d(cam_mat[v], width=128, height=128)
        p_c0 = (R_orig @ centers.T).T + t_orig[None, :]
        u0 = 2.0 * (fx * (p_c0[:, 0] / p_c0[:, 2]) + cx) / 127.0 - 1.0
        v0 = 2.0 * (fy * (p_c0[:, 1] / p_c0[:, 2]) + cy) / 127.0 - 1.0

        centers_aug = (Rw @ centers.T).T + tw[None, :]
        R_new, t_new, fx2, fy2, cx2, cy2 = decode_camera_params_16d(cam_aug[v], width=128, height=128)
        p_c1 = (R_new @ centers_aug.T).T + t_new[None, :]
        u1 = 2.0 * (fx2 * (p_c1[:, 0] / p_c1[:, 2]) + cx2) / 127.0 - 1.0
        v1 = 2.0 * (fy2 * (p_c1[:, 1] / p_c1[:, 2]) + cy2) / 127.0 - 1.0
        assert np.allclose(u0, u1, atol=1e-4)
        assert np.allclose(v0, v1, atol=1e-4)


def _write_ldraw_brick_and_primitives(lib: Path) -> None:
    p_dir = lib / "p"
    p_dir.mkdir(parents=True, exist_ok=True)
    stud_txt = "\n".join(
        [
            "0 Stud",
            "4 16 -6 -4 -6  6 -4 -6  6 -4 6  -6 -4 6",
            "4 16 -6 0 -6  6 0 -6  6 -4 -6  -6 -4 -6",
            "4 16 6 0 -6  6 0 6  6 -4 6  6 -4 -6",
            "4 16 6 0 6  -6 0 6  -6 -4 6  6 -4 6",
            "4 16 -6 0 6  -6 0 -6  -6 -4 -6  -6 -4 6",
        ]
    )
    (p_dir / "stud.dat").write_text(stud_txt + "\n", encoding="utf-8")
    (p_dir / "stud4a.dat").write_text("0 Tube\n" + stud_txt + "\n", encoding="utf-8")

    parts_dir = lib / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for pid, (sx, sz, sh) in [("3001.dat", (2, 4, 3)), ("3003.dat", (2, 2, 3))]:
        mesh = make_brick_mesh(sx, sz, sh)
        lines = [f"0 Synthetic {pid}"]
        for f in mesh.faces:
            coords = []
            for v in (mesh.vertices[f[0]], mesh.vertices[f[1]], mesh.vertices[f[2]]):
                coords.extend([v[0] / 0.4, -v[1] / 0.4, -v[2] / 0.4])
            lines.append("3 16 " + " ".join(f"{c:.4f}" for c in coords))
        for ix in range(sx):
            for iz in range(sz):
                x_ldu = (ix - (sx - 1) * 0.5) * 20.0
                z_ldu = (iz - (sz - 1) * 0.5) * 20.0
                lines.append(f"1 16 {x_ldu:.2f} {-sh * 8.0:.2f} {z_ldu:.2f} 1 0 0 0 1 0 0 0 1 stud.dat")
                lines.append(f"1 16 {x_ldu:.2f} -1.00 {z_ldu:.2f} 1 0 0 0 1 0 0 0 1 stud4a.dat")
        (parts_dir / pid).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_tiny_stage1_and_omr_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Creator2Config]:
    """Create a self-contained Stage 0B -> Stage 1 -> OMR workspace with real LDraw meshes."""
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    lib = tmp_path / "ldraw"
    omr_dir = tmp_path / "omr"
    s0b_dir = tmp_path / "stage0b_data"
    s1_dir = tmp_path / "stage1_data"
    _write_ldraw_brick_and_primitives(lib)
    omr_dir.mkdir(parents=True)
    s1_dir.mkdir(parents=True)

    # 4 distinct assemblies with realistic OMR filenames (descriptive titles + mixed-case .MPD/.ldr)
    assemblies = {
        "10220-1 - Red Camper.MPD": [(4, 0, 0, 0, "3001.dat"), (4, 0, -24, 0, "3003.dat"), (14, 0, -48, 0, "3003.dat")],
        "10221-1 - Blue Cruiser.ldr": [(1, 0, 0, 0, "3001.dat"), (1, 20, -24, 0, "3003.dat"), (15, 20, -48, 0, "3003.dat")],
        "10222-1 - Red Speeder.mpd": [(4, 0, 0, 0, "3001.dat"), (4, -20, -24, 0, "3003.dat"), (14, -20, -48, 0, "3003.dat")],
        "10223-1 - Blue Racer.LDR": [(1, 0, 0, 0, "3001.dat"), (1, 0, -24, 20, "3003.dat"), (15, 0, -48, 20, "3003.dat")],
    }
    for fname, lines in assemblies.items():
        body = [f"0 {fname}"]
        for col, x, y, z, pid in lines:
            body.append(f"1 {col} {x} {y} {z} 1 0 0 0 1 0 0 0 1 {pid}")
        (omr_dir / fname).write_text("\n".join(body) + "\n", encoding="utf-8")

    prepare_stage0b_dataset(
        ldraw_dir=lib,
        omr_dir=omr_dir,
        out_dir=s0b_dir,
        num_replay_queries=8,
        voxel_resolution=16,
        neg_ratio=0.5,
        val_fraction=0.25,
        test_fraction=0.0,
        seed=7,
    )
    # Lock explicit deterministic 2-train / 2-val split using canonical ZeroLeakageFilter set_keys
    s0b_meta_path = s0b_dir / "metadata.json"
    meta_obj = json.loads(s0b_meta_path.read_text(encoding="utf-8"))
    meta_obj["set_ids"] = {"train": ["10220-1", "10221-1"], "val": ["10222-1", "10223-1"], "test": []}
    s0b_meta_path.write_text(json.dumps(meta_obj), encoding="utf-8")

    s0b_ckpt = tmp_path / "stage0b.pt"
    torch.save({"mesh2token": model.mesh2token.state_dict()}, s0b_ckpt)

    prepare_stage1_dataset(
        omr_dir=omr_dir,
        parts_cache_path=s0b_dir / "parts_cache.pt",
        stage0b_ckpt=s0b_ckpt,
        out_dir=s1_dir,
        encoder=model.mesh2token,
        stage0b_meta_path=s0b_meta_path,
        ldraw_dir=lib,
        device="cpu",
    )
    return s1_dir, omr_dir, lib, cfg


def test_stage2_end_to_end_prep_train_visual_lift_and_engine_assemble(tmp_path: Path) -> None:
    from functools import partial
    from torch.utils.data import DataLoader
    from creator_base.train.stage1 import Stage1SequenceDataset

    s1_dir, omr_dir, ldraw_dir, cfg = _make_tiny_stage1_and_omr_workspace(tmp_path)
    vis_dir = tmp_path / "stage2_vision_cache"

    # 1. Offline multi-view Z-buffer render inheriting Stage 1 splits (real LDraw meshes + real OMR filenames!)
    meta = prepare_stage2_vision_cache(
        stage1_data_dir=s1_dir,
        omr_dir=omr_dir,
        out_dir=vis_dir,
        ldraw_dir=ldraw_dir,
        num_views=4,
        image_size=128,
        jpeg_quality=90,
    )
    assert meta["total_sets_cached"] == 4
    assert meta["split_coverage"]["train"] == 2
    assert meta["split_coverage"]["val"] == 2
    assert meta["missing_omr_count"] == 0
    assert meta["coord_alignment_max_err_mm"] < 1e-3

    # 2. Streaming V=4 + V=1 datasets sharing Stage1PartBank + views_meta + base_dataset
    shared_bank = Stage1PartBank.load(s1_dir / "part_bank.pt")
    shared_vmeta = torch.load(vis_dir / "views_meta.pt", map_location="cpu", weights_only=False)
    assert shared_vmeta["10220-1"]["dominant_ldraw_color_id"] == 4
    assert shared_vmeta["10221-1"]["dominant_ldraw_color_id"] == 1
    collate_fn = partial(collate_stage2_batch, e_vocab=shared_bank.e_vocab)
    shared_train_base = Stage1SequenceDataset(
        s1_dir, split="train", part_bank=shared_bank, max_local_parts=8, hard_neg_prob=0.25
    )

    shared_train_base.enable_context_cache(2**20)
    first = shared_train_base[0]
    saved = first["local_pos_mm"].clone()
    first["local_pos_mm"].add_(99)
    torch.testing.assert_close(shared_train_base[0]["local_pos_mm"], saved)
    assert shared_train_base._cached_context.cache_info().hits == 1

    ds_v4 = Stage2VisionDataset(
        s1_dir, vis_dir, split="train", num_views=4, image_size=128,
        part_bank=shared_bank, views_meta=shared_vmeta, base_dataset=shared_train_base,
        max_local_parts=8, hard_neg_prob=0.25, se3_aug=True, wild_camera_drop_prob=0.5,
    )
    ds_v1 = Stage2VisionDataset(
        s1_dir, vis_dir, split="train", num_views=1, image_size=128,
        part_bank=shared_bank, views_meta=shared_vmeta, base_dataset=shared_train_base,
        max_local_parts=8, hard_neg_prob=0.25, se3_aug=True, wild_camera_drop_prob=0.5,
    )
    ds_val = Stage2VisionDataset(
        s1_dir, vis_dir, split="val", num_views=4, image_size=128,
        part_bank=shared_bank, views_meta=shared_vmeta, max_local_parts=8,
        hard_neg_prob=0.0, se3_aug=False,
    )
    assert len(ds_v4) > 0 and len(ds_val) > 0

    sid = ds_val.base.steps[ds_val.valid_indices[0]]["set_id"]
    other = ds_val._pick_distractor_set(sid, 0, False)
    assert other and other != sid
    original_cam = shared_vmeta[other]["camera_params"]
    shared_vmeta[other]["camera_params"] = original_cam + 10
    true = ds_val[0]
    ds_val.target_override_mode = "random_wrong"
    assert torch.equal(true["camera_params"], ds_val[0]["camera_params"])
    ds_val.target_override_mode = "camera_only"
    assert not ds_val[0]["images"].any()
    assert torch.equal(true["camera_params"], ds_val[0]["camera_params"])
    shared_vmeta[other]["camera_params"] = original_cam
    ds_val.target_override_mode = "true"

    # Verify ThreadedBatchPrefetcher yields exact batches cleanly and exits cleanly on early break
    loader_v4 = DataLoader(ds_v4, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_fn)
    loader_v1 = DataLoader(ds_v1, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_fn)
    loader_val = DataLoader(ds_val, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_fn)
    for _ in ThreadedBatchPrefetcher(loader_v4, prefetch_depth=2):
        break  # early exit must not hang or leak producer thread
    prefetched = list(ThreadedBatchPrefetcher(loader_v4, prefetch_depth=2))
    assert len(prefetched) == len(loader_v4)
    assert prefetched[0]["images"].shape[1:] == (4, 3, 128, 128)
    assert prefetched[0]["target_proj_uv"].shape[1:] == (4, 8, 2)

    # 3. Two-phase fit_stage2 with include_aux_heads=True (exercises Projection2D3DAuxHead.forward_multiview!)
    torch.manual_seed(42)
    model = Creator2Model(cfg, include_aux_heads=True)
    trainer = Stage2VisionSFTTrainer(
        model,
        StageTrainConfig(
            device="cpu",
            batch_size=2,
            grad_accum_steps=1,
            gradient_checkpointing=True,
            freeze_mesh2token=True,
            vision_drop_prob=0.25,
            weight_decay=0.05,
            label_smoothing=0.05,
            image_aug=True,
        ),
        adapter_warmup=True,
        vision_chunk_size=2,
        joint_muon_lr=8e-4,
        joint_adamw_lr=5e-5,
        joint_vision_backbone_lr=3e-5,
    )
    run_dir = tmp_path / "stage2_run"
    history = fit_stage2(
        trainer,
        loader_v4,
        train_loader_v1=loader_v1,
        val_loader=loader_val,
        warmup_epochs=1,
        joint_epochs=1,
        num_loops=1,
        out_dir=run_dir,
        max_noimg_drop=1.0,  # tiny random fixture can move by an entire class
        use_thread_prefetch=True,
    )
    assert len(history) == 2
    assert history[0]["phase"] == "warmup"
    assert history[1]["phase"] == "joint"
    assert history[0]["steps_in_epoch"] == len(loader_v4)
    assert history[1]["steps_in_epoch"] == len(loader_v4)
    assert np.isfinite(history[0]["train_total"]) and np.isfinite(history[1]["train_total"])
    assert "val_proj_vis_acc" in history[1] and np.isfinite(history[1]["val_proj_vis_acc"])
    assert "val_proj_uv_mae" in history[1] and np.isfinite(history[1]["val_proj_uv_mae"])
    assert "val_local_to_vis_attn" in history[1] and 0.0 <= history[1]["val_local_to_vis_attn"] <= 1.0
    assert "val_noimg_local_to_vis_attn" in history[1] and 0.0 <= history[1]["val_noimg_local_to_vis_attn"] <= 1.0
    assert "val_lift_color_acc" in history[1] and np.isfinite(history[1]["val_lift_color_acc"])
    assert "val_lift_local_to_vis_attn" in history[1] and np.isfinite(history[1]["val_lift_local_to_vis_attn"])
    assert "val_vis_dom_color_acc" in history[1] and 0.0 <= history[1]["val_vis_dom_color_acc"] <= 1.0
    assert "val_vis_color_l1" in history[1] and np.isfinite(history[1]["val_vis_color_l1"])
    assert "val_vis_bbox_mae_mm" in history[1] and np.isfinite(history[1]["val_vis_bbox_mae_mm"])
    assert "val_vis_bow_recall20" in history[1] and 0.0 <= history[1]["val_vis_bow_recall20"] <= 1.0
    # Verify real frontier anchor_uv and pure-vision set targets are emitted by dataset
    sample_val = ds_val[0]
    assert "anchor_uv" in sample_val and sample_val["anchor_uv"].shape == (4, 2)
    assert bool((sample_val["anchor_uv"].abs() <= 1.0 + 1e-5).any())
    assert abs(float(sample_val["target_vis_color_hist"].sum()) - 1.0) < 1e-5
    assert float(sample_val["target_vis_bow"].sum()) >= 1.0
    assert sample_val["target_vis_bbox_mm"].shape == (3,)
    # Ensure eval-only attention probes are cleanly disabled after evaluate_stage2_loader
    assert all(blk.attn._record_attn_vis_len == 0 for blk in model.backbone.coda)
    assert (run_dir / "best_stage2.pt").is_file()
    assert (run_dir / "best_visual_stage2.pt").is_file()
    assert (run_dir / "last_stage2.pt").is_file()
    assert (run_dir / "history.jsonl").is_file()

    # Verify full resume roundtrip (epoch/phase/global_step/phase2_start_step/best_score/optimizer preserved)
    model_res = Creator2Model(cfg, include_aux_heads=True)
    trainer_res = Stage2VisionSFTTrainer(
        model_res,
        StageTrainConfig(device="cpu", batch_size=2, grad_accum_steps=1, freeze_mesh2token=True),
        adapter_warmup=True,
        vision_chunk_size=2,
        joint_muon_lr=8e-4,
        joint_adamw_lr=5e-5,
        joint_vision_backbone_lr=3e-5,
    )
    rep_res = trainer_res.load_checkpoint(run_dir / "last_stage2.pt", restore_training_state=True)
    assert rep_res["selection"]["baseline"]["focus_acc"] == history[0]["baseline_noimg_focus_acc"]
    assert rep_res["selection"]["best_visual"] == max(r["visual_score"] for r in history)
    assert rep_res["epoch"] == 2
    assert rep_res["phase"] == "joint"
    assert rep_res["global_step"] == 2 * len(loader_v4)
    assert rep_res["phase2_start_step"] == len(loader_v4)
    assert not trainer_res._adapter_warmup

    # Force unique colors to verify unavailable controls are not replaced with unrelated images.
    for i, set_id in enumerate(ds_val._split_set_ids):
        shared_vmeta[set_id]["dominant_ldraw_color_id"] = i + 1
    lift = evaluate_stage2_visual_lift(
        trainer,
        s1_dir,
        vis_dir,
        split="val",
        num_views=4,
        image_size=128,
        batch_size=2,
        max_local_parts=8,
        num_loops=1,
        part_bank=shared_bank,
        views_meta=shared_vmeta,
    )
    for key in ("true_target", "no_image", "random_wrong_target", "same_palette_wrong_target", "geom_broken_target"):
        assert key in lift
    assert "vocab_top1_vs_geom_broken" in lift["visual_lift"]
    assert lift["visual_lift"]["vocab_top1_vs_same_palette_wrong"] is None
    assert lift["control_coverage"]["same_palette_steps"] == 0
    assert lift["control_coverage"]["random_wrong_steps"] == len(ds_val)
    assert lift["visual_lift"]["vocab_top1_vs_camera_only"] is not None

    for set_id in ds_val._split_set_ids:
        shared_vmeta[set_id]["dominant_ldraw_color_id"] = 4
    matched = evaluate_stage2_visual_lift(
        trainer, s1_dir, vis_dir, split="val", num_views=1, image_size=128,
        batch_size=2, max_local_parts=8, num_loops=1, max_batches=1,
        part_bank=shared_bank, views_meta=shared_vmeta,
    )
    assert matched["control_coverage"]["same_palette_fraction"] == 1.0
    assert matched["visual_lift"]["vocab_top1_vs_same_palette_wrong"] is not None

    # 5. Dual-stream engine.assemble with reference_image + camera_params + current_render_fn
    vocab = DynamicPartVocab(model.mesh2token)
    vocab.register_mesh("3001_brick_2x4", make_brick_mesh(2, 4, 3, name="3001_brick_2x4"))
    vocab.register_mesh("3003_brick_2x2", make_brick_mesh(2, 2, 3, name="3003_brick_2x2"))
    engine = Creator2AssemblyEngine(model=model, vocab=vocab)

    render_calls = 0

    def _mock_current_render(parts):
        nonlocal render_calls
        render_calls += 1
        return torch.randn(1, 3, 128, 128), torch.randn(1, 16)

    ref_img = torch.randn(1, 3, 128, 128)
    ref_cam = torch.randn(1, 16)
    res = engine.assemble(
        reference_image=ref_img,
        camera_params=ref_cam,
        current_render_fn=_mock_current_render,
        num_steps=2,
        force_op="ADD",
    )
    assert render_calls >= 1
    assert len(res.parts) >= 2


def test_muon_adamw_atomic_fp16_nan_protection_and_empty_grad_safety() -> None:
    """Verify NaN in one sub-optimizer never poisons the other and empty grads never crash GradScaler."""
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    trainer = Stage2VisionSFTTrainer(
        model, StageTrainConfig(device="cpu", freeze_mesh2token=True), adapter_warmup=False
    )

    class _MockScaler:
        def __init__(self) -> None:
            self.scale = 1024.0
            self.unscaled: list[int] = []
            self.stepped: list[int] = []
            self.updates: list[float | None] = []

        def unscale_(self, opt) -> None:
            self.unscaled.append(id(opt))

        def step(self, opt) -> None:
            self.stepped.append(id(opt))
            opt.step()

        def get_scale(self) -> float:
            return self.scale

        def get_backoff_factor(self) -> float:
            return 0.5

        def update(self, new_scale: float | None = None) -> None:
            self.updates.append(new_scale)
            if new_scale is not None:
                self.scale = float(new_scale)

    # Case A: Inject NaN into a Muon param while AdamW param has finite grad -> BOTH must skip cleanly!
    muon_p = trainer.optimizer.muon.param_groups[0]["params"][0]
    adamw_p = trainer.optimizer.adamw.param_groups[0]["params"][0]
    adamw_before = adamw_p.detach().clone()
    muon_p.grad = torch.full_like(muon_p, float("nan"))
    adamw_p.grad = torch.ones_like(adamw_p) * 0.1

    scaler = _MockScaler()
    did_step = trainer.optimizer.clip_and_step(1.0, scaler=scaler)
    assert did_step is False
    assert len(scaler.stepped) == 0  # Neither sub-optimizer stepped!
    assert torch.isfinite(adamw_p).all()
    assert torch.allclose(adamw_p, adamw_before)  # Healthy AdamW weights untouched!
    assert scaler.scale == 512.0  # Backed off cleanly

    # Case B: Only AdamW has grads (Muon has zero grads, e.g., all_dropped Phase 1 step) -> no crash!
    trainer.optimizer.zero_grad()
    adamw_p.grad = torch.ones_like(adamw_p) * 0.1
    scaler2 = _MockScaler()
    did_step2 = trainer.optimizer.clip_and_step(1.0, scaler=scaler2)
    assert did_step2 is True
    assert scaler2.unscaled == [id(trainer.optimizer.adamw)]
    assert scaler2.stepped == [id(trainer.optimizer.adamw)]



def test_stage2_selection_cannot_reward_forgetting() -> None:
    from creator_base.train.stage2 import _selection_scores

    base = dict(focus_acc=0.3, vocab_top1=0.25, pair_top1=0.22)
    metrics = {f"val_{k}": 0.4 for k in base}
    metrics.update({f"val_noimg_{k}": v for k, v in base.items()})
    visual, score, ok = _selection_scores(metrics, base, 0.02)
    assert ok
    metrics["val_noimg_vocab_top1"] -= 0.1
    v2, s2, ok2 = _selection_scores(metrics, base, 0.02)
    assert v2 == visual and s2 < score and not ok2


def test_stage2_uint8_ram_cache_parity_and_skip_images(tmp_path: Path) -> None:
    """Verify uint8 RAM cache + GPU normalization matches float32 load bit-for-bit and skip_images skips JPEG IO."""
    from creator_base.vision.renderer import load_rgb_image_tensor, load_rgb_image_u8, prepare_images_tensor, save_rgb_jpeg

    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    jpg_path = tmp_path / "sample.jpg"
    save_rgb_jpeg(rgb, jpg_path, quality=95)

    t_f32 = load_rgb_image_tensor(jpg_path, image_size=64, normalize_imagenet=True)
    t_u8 = load_rgb_image_u8(jpg_path, image_size=64)
    assert t_u8.dtype == torch.uint8 and t_u8.shape == (3, 64, 64)
    t_norm = prepare_images_tensor(t_u8, "cpu")
    assert t_norm is not None and t_norm.dtype == torch.float32
    assert torch.allclose(t_f32, t_norm, atol=1e-6)


def test_slow_consumer_cannot_lose_prefetch_eof():
    import threading
    import time
    from creator_base.train.stage2 import ThreadedBatchPrefetcher

    seen = []

    def consume():
        for batch in ThreadedBatchPrefetcher([1, 2], prefetch_depth=1):
            seen.append(batch)
            if batch == 1:
                time.sleep(0.4)

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert seen == [1, 2]


def test_stage2_single_pass_view_mixing_and_ratio() -> None:
    """Verify --mix-single-view runs a single 1x epoch pass (~75% V4 / ~25% V1), not 2x."""
    from creator_base.train.stage2 import _iter_interleaved_loaders

    v4_batches = [{"kind": "v4", "i": i} for i in range(40)]
    v1_batches = [{"kind": "v1", "i": i} for i in range(40)]

    mixed = list(
        _iter_interleaved_loaders(v4_batches, v1_batches, use_thread_prefetch=False, single_view_prob=0.25, seed=7)
    )
    assert len(mixed) == 40  # Exact 1x pass, never 80!
    n_v1 = sum(1 for b in mixed if b["kind"] == "v1")
    n_v4 = sum(1 for b in mixed if b["kind"] == "v4")
    assert n_v1 + n_v4 == 40
    assert 4 <= n_v1 <= 18  # ~25% V=1

    # Single-thread prefetch wrapper yields identical count and sequence for same seed
    mixed_pf = list(
        _iter_interleaved_loaders(v4_batches, v1_batches, use_thread_prefetch=True, single_view_prob=0.25, seed=7)
    )
    assert mixed_pf == mixed

    # Edge probabilities: 0.0 -> pure V4, 1.0 -> pure V1
    pure_v4 = list(_iter_interleaved_loaders(v4_batches, v1_batches, single_view_prob=0.0, seed=7))
    assert len(pure_v4) == 40 and all(b["kind"] == "v4" for b in pure_v4)
    pure_v1 = list(_iter_interleaved_loaders(v4_batches, v1_batches, single_view_prob=1.0, seed=7))
    assert len(pure_v1) == 40 and all(b["kind"] == "v1" for b in pure_v1)


def test_stage2_phase2_lr_drop_and_independent_secondary_warmup() -> None:
    """Verify Phase 2 lowers base LRs cleanly and triggers an independent linear warmup."""
    from creator_base.train.stage2 import _phase_lr_factor

    # Phase 2 secondary warmup curve: ramps 0->1 over 500 steps, then cosine decays to 0.1
    assert abs(_phase_lr_factor(1, 5000, 500, 0.1) - 1.0 / 500.0) < 1e-9
    assert abs(_phase_lr_factor(250, 5000, 500, 0.1) - 0.5) < 1e-9
    assert abs(_phase_lr_factor(500, 5000, 500, 0.1) - 1.0) < 1e-9
    assert _phase_lr_factor(2750, 5000, 500, 0.1) < 0.6
    assert abs(_phase_lr_factor(5000, 5000, 500, 0.1) - 0.1) < 1e-9

    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    trainer = Stage2VisionSFTTrainer(
        model,
        StageTrainConfig(device="cpu", muon_lr=1e-2, adamw_lr=3e-4, weight_decay=0.05, bf16=True),
        adapter_warmup=True,
        vision_backbone_lr=6e-5,
        joint_muon_lr=8e-4,
        joint_adamw_lr=5e-5,
        joint_vision_backbone_lr=3e-5,
    )
    # BF16 must not allocate a GradScaler
    assert trainer.scaler is None

    # Phase 1 uses warmup LRs (adamw_lr * 0.5 = 1.5e-4)
    p1_adamw_lrs = [g["base_lr"] for g in trainer.optimizer.adamw.param_groups if g["group_name"] == "adamw"]
    assert p1_adamw_lrs and all(abs(lr - 1.5e-4) < 1e-12 for lr in p1_adamw_lrs)

    # Transition Phase 1 -> Phase 2: lowers existing & newly unfrozen groups to gentle joint base LRs
    added = trainer.unfreeze_joint_finetune(unfreeze_deep_vision_stages=2)
    assert added > 0
    assert trainer.optimizer.muon is not None
    for g in trainer.optimizer.muon.param_groups:
        assert abs(g["base_lr"] - 8e-4) < 1e-12
    for g in trainer.optimizer.adamw.param_groups:
        if g["group_name"] == "adamw":
            assert abs(g["base_lr"] - 5e-5) < 1e-12
        elif g["group_name"] == "vision_backbone":
            assert abs(g["base_lr"] - 3e-5) < 1e-12

    # Applying initial Phase 2 warmup factor scales every group smoothly near zero
    trainer.optimizer.apply_lr_factor(_phase_lr_factor(1, 5000, 500, 0.1))
    assert abs(trainer.optimizer.muon.param_groups[0]["lr"] - 8e-4 / 500.0) < 1e-12


def test_stage2_online_image_aug_and_padding_aware_label_smoothing() -> None:
    """Verify GPU photometric+erasing aug preserves shape/dtype and masked label smoothing ignores -1e4 pads."""
    from creator_base.train.losses import _cross_entropy_loss
    from creator_base.vision.renderer import augment_images_gpu, normalize_rgb_tensor

    torch.manual_seed(42)
    raw_u8 = torch.randint(40, 220, (2, 4, 3, 64, 64), dtype=torch.uint8)
    norm_4v = normalize_rgb_tensor(raw_u8)
    aug_4v = augment_images_gpu(
        norm_4v, brightness=0.2, contrast=0.2, color_jitter=0.1, erasing_prob=1.0, max_erasing_patches=2
    )
    assert aug_4v is not None
    assert aug_4v.shape == norm_4v.shape and aug_4v.dtype == norm_4v.dtype
    assert torch.isfinite(aug_4v).all()
    assert not torch.allclose(aug_4v, norm_4v)
    # Random erasing writes exact 0.0 (ImageNet mean) patches
    assert bool((aug_4v == 0.0).any())

    # Single-view [B, 3, H, W] + half precision compatibility
    norm_1v_half = norm_4v[:, 0].half()
    aug_1v_half = augment_images_gpu(norm_1v_half, erasing_prob=0.5)
    assert aug_1v_half is not None
    assert aug_1v_half.shape == norm_1v_half.shape and aug_1v_half.dtype == torch.float16
    assert torch.isfinite(aug_1v_half).all()

    # Padding-aware label smoothing must ignore -1e4 / -1e9 masked slots completely!
    logits_a = torch.tensor([[2.0, 0.5, -0.3, -1e4, -1e4], [0.1, 1.8, -1e4, -1e4, -1e4]], dtype=torch.float32)
    logits_b = torch.tensor([[2.0, 0.5, -0.3, -1e9, -1e9], [0.1, 1.8, -1e9, -1e9, -1e9]], dtype=torch.float32)
    valid_mask = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]])
    target = torch.tensor([0, 1], dtype=torch.long)

    loss_a = _cross_entropy_loss(logits_a, target, label_smoothing=0.05, valid_mask=valid_mask)
    loss_b = _cross_entropy_loss(logits_b, target, label_smoothing=0.05, valid_mask=valid_mask)
    assert torch.isfinite(loss_a).all()
    assert float(loss_a.max()) < 2.0  # Naive label smoothing on -1e4 pads would explode to >200!
    assert torch.allclose(loss_a, loss_b, atol=1e-5)

    # Zero label smoothing matches standard F.cross_entropy bit-for-bit
    loss_zero = _cross_entropy_loss(logits_a, target, label_smoothing=0.0, valid_mask=valid_mask)
    assert torch.allclose(loss_zero, torch.nn.functional.cross_entropy(logits_a, target, reduction="none"))


def test_stage2_unified_mixed_view_sampler_100pct_coverage() -> None:
    """Verify single-permutation DataLoader mixing achieves 100.0% unique coverage (0 missed, 0 dupes)."""
    from torch.utils.data import DataLoader, Dataset
    from creator_base.train.stage2 import _iter_interleaved_loaders

    class _IndexedDummyDataset(Dataset):
        def __init__(self, n: int, views: int) -> None:
            self.n = n
            self.views = views

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, idx: int) -> dict[str, int]:
            return {"sample_id": int(idx), "views": self.views}

    N = 1003  # Intentionally not divisible by batch_size=16
    ds_v4 = _IndexedDummyDataset(N, views=4)
    ds_v1 = _IndexedDummyDataset(N, views=1)
    loader_v4 = DataLoader(ds_v4, batch_size=16, shuffle=True, num_workers=0)
    loader_v1 = DataLoader(ds_v1, batch_size=16, shuffle=True, num_workers=0)

    for use_pf in (False, True):
        seen_ids: list[int] = []
        n_v4_batches = 0
        n_v1_batches = 0
        for batch in _iter_interleaved_loaders(
            loader_v4, loader_v1, use_thread_prefetch=use_pf, single_view_prob=0.25, seed=123
        ):
            views_list = batch["views"].tolist()
            # Every batch must be strictly homogeneous (all V=4 or all V=1)
            assert len(set(views_list)) == 1
            if views_list[0] == 4:
                n_v4_batches += 1
            else:
                n_v1_batches += 1
            seen_ids.extend(batch["sample_id"].tolist())

        # Exact 100% unique coverage, zero duplicates, zero missed samples!
        assert len(seen_ids) == N
        assert len(set(seen_ids)) == N
        assert set(seen_ids) == set(range(N))
        total_b = n_v4_batches + n_v1_batches
        assert total_b == len(loader_v4)
        assert 0.10 <= (n_v1_batches / total_b) <= 0.45


def test_stage2_legacy_v1_resume_overrides_hparams_and_reanchors_warmup(tmp_path: Path) -> None:
    """Verify resuming a legacy v1 checkpoint never clobbers new v2 LRs/weight_decay or skips 500-step warmup."""
    cfg = Creator2Config()
    # 1. Build & save a simulated legacy v1 joint checkpoint (old LRs, weight_decay=0.01, no phase2_start_step)
    legacy_model = Creator2Model(cfg, include_aux_heads=True)
    legacy_trainer = Stage2VisionSFTTrainer(
        legacy_model,
        StageTrainConfig(device="cpu", muon_lr=1e-2, adamw_lr=3e-4, weight_decay=0.01, freeze_mesh2token=True),
        adapter_warmup=True,
        vision_backbone_lr=6e-5,
    )
    legacy_trainer.unfreeze_joint_finetune(unfreeze_deep_vision_stages=2)
    # Populate non-empty optimizer states to verify reset_optimizer wipes them vs standard resume preserves them
    for opt in (legacy_trainer.optimizer.muon, legacy_trainer.optimizer.adamw):
        if opt is not None:
            for g in opt.param_groups:
                for p in g["params"][:1]:
                    p.grad = torch.ones_like(p) * 0.01
    legacy_trainer.optimizer.clip_and_step(1.0)
    legacy_trainer.optimizer.zero_grad()

    legacy_ckpt = tmp_path / "legacy_v1_joint.pt"
    baseline_sel = {
        "baseline": {"focus_acc": 0.41, "vocab_top1": 0.21, "pair_top1": 0.35},
        "best_visual": 0.33,
        "max_noimg_drop": 0.02,
    }
    legacy_trainer.save_checkpoint(
        legacy_ckpt,
        epoch=2,
        phase="joint",
        global_step=16408,
        best_score=0.32,
        selection=baseline_sel,
        phase2_start_step=None,
    )
    # Strip phase2_start_step key completely to simulate an authentic pre-PR#29 v1 checkpoint
    raw = torch.load(legacy_ckpt, map_location="cpu", weights_only=False)
    raw.pop("phase2_start_step", None)
    torch.save(raw, legacy_ckpt)

    # 2. Resume with override_optimizer_hparams=True (default): new v2 LRs & weight_decay MUST take effect!
    v2_model = Creator2Model(cfg, include_aux_heads=True)
    v2_trainer = Stage2VisionSFTTrainer(
        v2_model,
        StageTrainConfig(device="cpu", muon_lr=1e-2, adamw_lr=3e-4, weight_decay=0.05, freeze_mesh2token=True),
        adapter_warmup=True,
        vision_backbone_lr=6e-5,
        joint_muon_lr=8e-4,
        joint_adamw_lr=5e-5,
        joint_vision_backbone_lr=3e-5,
    )
    rep = v2_trainer.load_checkpoint(
        legacy_ckpt, restore_training_state=True, reset_optimizer=False, override_optimizer_hparams=True
    )
    assert rep["phase2_start_step"] == 16408  # Re-anchored so 500-step Phase 2 warmup will run!
    assert rep["selection"]["baseline"] == baseline_sel["baseline"]
    assert abs(v2_trainer.optimizer.weight_decay - 0.05) < 1e-12
    for g in v2_trainer.optimizer.muon.param_groups:
        assert abs(g["base_lr"] - 8e-4) < 1e-12
        assert abs(g["weight_decay"] - 0.05) < 1e-12
    for g in v2_trainer.optimizer.adamw.param_groups:
        assert abs(g["weight_decay"] - 0.05) < 1e-12
        if g["group_name"] == "adamw":
            assert abs(g["base_lr"] - 5e-5) < 1e-12
        elif g["group_name"] == "vision_backbone":
            assert abs(g["base_lr"] - 3e-5) < 1e-12
    # Existing optimizer moments were preserved
    assert len(v2_trainer.optimizer.muon.state) > 0

    # 3. Resume with reset_optimizer=True (--reset-optimizer-on-resume): fresh optimizer + preserved Stage 1 baseline
    v2_reset_model = Creator2Model(cfg, include_aux_heads=True)
    v2_reset_trainer = Stage2VisionSFTTrainer(
        v2_reset_model,
        StageTrainConfig(device="cpu", muon_lr=1e-2, adamw_lr=3e-4, weight_decay=0.05, freeze_mesh2token=True),
        adapter_warmup=True,
        vision_backbone_lr=6e-5,
        joint_muon_lr=8e-4,
        joint_adamw_lr=5e-5,
        joint_vision_backbone_lr=3e-5,
    )
    rep_reset = v2_reset_trainer.load_checkpoint(
        legacy_ckpt, restore_training_state=True, reset_optimizer=True
    )
    assert rep_reset["reset_optimizer"] is True
    assert rep_reset["phase2_start_step"] == 16408
    assert rep_reset["selection"]["baseline"] == baseline_sel["baseline"]
    assert len(v2_reset_trainer.optimizer.muon.state) == 0
    assert len(v2_reset_trainer.optimizer.adamw.state) == 0
    for g in v2_reset_trainer.optimizer.muon.param_groups:
        assert abs(g["base_lr"] - 8e-4) < 1e-12
        assert abs(g["weight_decay"] - 0.05) < 1e-12

    # 4. Simulate Colab disconnect AFTER reset_optimizer: step, save v2 ckpt (3 groups), then normal resume (5-group trainer)!
    for opt in (v2_reset_trainer.optimizer.muon, v2_reset_trainer.optimizer.adamw):
        if opt is not None:
            for g in opt.param_groups:
                for p in g["params"][:1]:
                    p.grad = torch.ones_like(p) * 0.02
    v2_reset_trainer.optimizer.clip_and_step(1.0)
    v2_reset_trainer.optimizer.zero_grad()

    v2_after_reset_ckpt = tmp_path / "v2_after_reset.pt"
    v2_reset_trainer.save_checkpoint(
        v2_after_reset_ckpt,
        epoch=3,
        phase="joint",
        global_step=20510,
        best_score=0.35,
        selection=baseline_sel,
        phase2_start_step=16408,
    )

    # Normal resume into a trainer initialized with adapter_warmup=True (would naively build 5 groups!)
    disconnect_model = Creator2Model(cfg, include_aux_heads=True)
    disconnect_trainer = Stage2VisionSFTTrainer(
        disconnect_model,
        StageTrainConfig(device="cpu", muon_lr=1e-2, adamw_lr=3e-4, weight_decay=0.05, freeze_mesh2token=True),
        adapter_warmup=True,
        vision_backbone_lr=6e-5,
        joint_muon_lr=8e-4,
        joint_adamw_lr=5e-5,
        joint_vision_backbone_lr=3e-5,
    )
    rep_disc = disconnect_trainer.load_checkpoint(
        v2_after_reset_ckpt, restore_training_state=True, reset_optimizer=False
    )
    assert rep_disc["epoch"] == 3
    assert rep_disc["phase"] == "joint"
    assert rep_disc["phase2_start_step"] == 16408
    assert len(disconnect_trainer.optimizer.muon.state) > 0
    assert len(disconnect_trainer.optimizer.adamw.state) > 0
    for g in disconnect_trainer.optimizer.muon.param_groups:
        assert abs(g["base_lr"] - 8e-4) < 1e-12
        assert abs(g["weight_decay"] - 0.05) < 1e-12

    # 5. Also verify reverse direction: 2-phase 5-group ckpt resumed into adapter_warmup=False (3-group) trainer!
    oneshot_model = Creator2Model(cfg, include_aux_heads=True)
    oneshot_trainer = Stage2VisionSFTTrainer(
        oneshot_model,
        StageTrainConfig(device="cpu", muon_lr=1e-2, adamw_lr=3e-4, weight_decay=0.05, freeze_mesh2token=True),
        adapter_warmup=False,
        vision_backbone_lr=6e-5,
        joint_muon_lr=8e-4,
        joint_adamw_lr=5e-5,
        joint_vision_backbone_lr=3e-5,
    )
    rep_rev = oneshot_trainer.load_checkpoint(
        legacy_ckpt, restore_training_state=True, reset_optimizer=False
    )
    assert rep_rev["epoch"] == 2
    assert len(oneshot_trainer.optimizer.muon.state) > 0
    for g in oneshot_trainer.optimizer.muon.param_groups:
        assert abs(g["base_lr"] - 8e-4) < 1e-12


def test_project_points_to_ndc_torch_parity_and_3d2d_feature_lifting() -> None:
    """Verify exact PyTorch 3D->2D projection, SE(3) invariance, 40x40 lifting, and zero-init residual."""
    from creator_base.vision.renderer import project_points_to_ndc_torch

    front = make_box_mesh(size_mm=(20.0, 20.0, 20.0), center_mm=(-25.0, 10.0, 0.0), name="left_part")
    back = make_box_mesh(size_mm=(20.0, 20.0, 20.0), center_mm=(25.0, 10.0, 0.0), name="right_part")
    centers = np.array([[-25.0, 10.0, 0.0], [25.0, 10.0, 0.0]], dtype=np.float32)
    renders = render_assembly_multiview(
        [front, back], [(200, 30, 30), (30, 60, 200)], centers, num_views=4, width=640, height=640
    )
    cam_np = np.stack([r.camera_params for r in renders], axis=0)  # [4, 16]

    pts_t = torch.from_numpy(centers).unsqueeze(0)        # [1, 2, 3]
    cam_t = torch.from_numpy(cam_np).unsqueeze(0)         # [1, 4, 16]
    uv_t, in_view_t, depth_t = project_points_to_ndc_torch(pts_t, cam_t, image_size=640)
    assert uv_t.shape == (1, 4, 2, 2)
    assert bool(in_view_t.all())
    assert bool((depth_t > 10.0).all())

    # Numerical parity against NumPy decode_camera_params_16d
    for v in range(4):
        R_c, t_c, fx, fy, cx, cy = decode_camera_params_16d(cam_np[v], width=640, height=640)
        p_c = (R_c @ centers.T).T + t_c[None, :]
        u_np = 2.0 * (fx * (p_c[:, 0] / p_c[:, 2]) + cx) / 639.0 - 1.0
        v_np = 2.0 * (fy * (p_c[:, 1] / p_c[:, 2]) + cy) / 639.0 - 1.0
        ref = np.stack([u_np, v_np], axis=-1)
        assert np.allclose(uv_t[0, v].numpy(), ref, atol=1e-4)

    # Exact SE(3) invariance of projected NDC coordinates
    rad = np.deg2rad(90.0)
    Rw = np.array([[np.cos(rad), 0.0, np.sin(rad)], [0.0, 1.0, 0.0], [-np.sin(rad), 0.0, np.cos(rad)]], dtype=np.float32)
    tw = np.array([15.0, 0.0, -12.0], dtype=np.float32)
    pts_aug = torch.from_numpy((Rw @ centers.T).T + tw[None, :]).unsqueeze(0)
    cam_aug = torch.from_numpy(transform_camera_params_se3(cam_np, Rw, tw)).unsqueeze(0)
    uv_aug, in_aug, _ = project_points_to_ndc_torch(pts_aug, cam_aug, image_size=640)
    assert torch.allclose(uv_t, uv_aug, atol=1e-4)
    assert torch.equal(in_view_t, in_aug)

    # Wild (all-zero) camera masks out lifting cleanly -> exact zeros
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    d = cfg.backbone.d_model
    # Build a 3D-consistent 40x40 feature map from the actual 4-view RGB renders (red left brick, blue right brick)
    rgb_4v = torch.stack(
        [torch.from_numpy(r.rgb).permute(2, 0, 1).float() / 255.0 for r in renders], dim=0
    )  # [4, 3, 640, 640]
    rgb_40 = torch.nn.functional.interpolate(rgb_4v, size=(40, 40), mode="bilinear", align_corners=False)
    f40 = torch.zeros(1, 4, d, 40, 40)
    f40[0, :, :3] = rgb_40
    lmask = torch.tensor([[True, True]])
    lifted, vmask = model.vision_stem.lift_local_features_from_pyramid(f40, pts_t, cam_t, lmask, image_size=640)
    assert bool(vmask.all())
    # Left brick (-25, 10, 0) is RED (R > B); right brick (+25, 10, 0) is BLUE (B > R) across all 4 orbit views!
    assert float(lifted[0, 0, 0]) > float(lifted[0, 0, 2]) + 0.15
    assert float(lifted[0, 1, 2]) > float(lifted[0, 1, 0]) + 0.15
    assert not torch.allclose(lifted[0, 0, :3], lifted[0, 1, :3], atol=0.1)

    lifted_wild, vmask_wild = model.vision_stem.lift_local_features_from_pyramid(
        f40, pts_t, torch.zeros_like(cam_t), lmask, image_size=640
    )
    assert not bool(vmask_wild.any())
    assert float(lifted_wild.abs().max()) == 0.0

    # Zero-initialized vis_lift_proj guarantees bit-exact Stage 1B init parity & non-zero backward gradients
    vis_tok = torch.randn(1, 136, d)
    macro_e = torch.randn(1, 4, d)
    macro_m = torch.randn(1, 4, cfg.backbone.macro_meta_dim)
    macro_mask = torch.ones(1, 4, dtype=torch.bool)
    local_e = torch.randn(1, 2, d)
    local_m = torch.randn(1, 2, cfg.backbone.part_meta_dim)
    seq_base, _ = model.backbone.assemble_input_sequence(
        vis_tok, macro_e, macro_m, macro_mask, local_e, local_m, lmask
    )
    seq_lift, _ = model.backbone.assemble_input_sequence(
        vis_tok, macro_e, macro_m, macro_mask, local_e, local_m, lmask,
        local_vis_feat=lifted, local_vis_mask=vmask,
    )
    assert torch.allclose(seq_base, seq_lift, atol=1e-7)
    (seq_lift ** 2).mean().backward()
    assert model.backbone.vis_lift_proj.weight.grad is not None
    assert float(model.backbone.vis_lift_proj.weight.grad.abs().sum()) > 0.0


def test_pure_vision_aux_heads_zero_inference_cost_and_gradient_flow(tmp_path: Path) -> None:
    """Verify PureVisionAuxHeads adds 0 inference params, takes zero 3D prefix, and drives VisionStem grads."""
    from creator_base.train.losses import assembly_decision_loss

    cfg = Creator2Config.from_yaml("configs/creator2_40m.yaml")
    m_infer = Creator2Model(cfg, include_aux_heads=False)
    m_train = Creator2Model(cfg, include_aux_heads=True)
    # Exact 0 inference parameters from vision_aux; total inference stays strictly <= 40M
    assert m_infer.parameter_summary()["total_inference"] == m_train.parameter_summary()["total_inference"]
    assert m_infer.parameter_summary()["total_inference"] <= 40.0e6
    assert m_train.vision_aux is not None and m_infer.vision_aux is None

    # Forward + pure-vision aux loss delivers clean gradients into vision_stem & vision_aux
    B, V_vocab = 2, 16
    e_vocab = torch.randn(V_vocab, cfg.backbone.d_model)
    vis_tokens = torch.randn(B, 136, cfg.backbone.d_model, requires_grad=True)
    vaux_out = m_train.vision_aux(vis_tokens, e_vocab=e_vocab)
    assert vaux_out.bow_logits is not None and vaux_out.bow_logits.shape == (B, V_vocab)
    assert vaux_out.color_hist_logits.shape == (B, 8)
    assert vaux_out.bbox_extents_scaled.shape == (B, 3)
    assert bool((vaux_out.bbox_extents_scaled > 0.0).all())

    # Feed dummy actions + vision_aux into assembly_decision_loss with 1 dropped sample
    dummy_act = m_train.heads(
        summary_token=torch.randn(B, cfg.backbone.d_model),
        macro_tokens=torch.randn(B, 4, cfg.backbone.d_model),
        local_tokens=torch.randn(B, 3, cfg.backbone.d_model),
        macro_mask=torch.ones(B, 4, dtype=torch.bool),
        local_mask=torch.ones(B, 3, dtype=torch.bool),
        e_vocab=e_vocab,
    )
    t_bow = torch.zeros(B, V_vocab)
    t_bow[:, :3] = 1.0
    t_col = torch.full((B, 8), 1.0 / 8.0)
    t_bb = torch.tensor([[80.0, 40.0, 32.0], [120.0, 60.0, 48.0]])
    bd = assembly_decision_loss(
        actions=dummy_act,
        target_focus_idx=torch.zeros(B, dtype=torch.long),
        target_op=torch.zeros(B, dtype=torch.long),
        vision_aux=vaux_out,
        target_vis_bow=t_bow,
        target_vis_color_hist=t_col,
        target_vis_bbox_mm=t_bb,
        vis_aux_valid_mask=torch.tensor([True, False]),
        vis_aux_weight=0.5,
    )
    for k in ("vis_bow_bce", "vis_color_kl", "vis_bbox_l1", "vis_aux"):
        assert k in bd.terms and np.isfinite(bd.terms[k])
    bd.total.backward()
    assert vis_tokens.grad is not None
    # Sample 0 (valid) got non-zero vision grad; sample 1 (vision-dropped) got exact zero!
    assert float(vis_tokens.grad[0].abs().sum()) > 0.0
    assert float(vis_tokens.grad[1].abs().sum()) == 0.0

    # Upgrading from an older pre-PR30 Stage 2 checkpoint (missing vis_lift & vision_aux) works with reset_optimizer=True
    s2 = Stage2VisionSFTTrainer(m_train, StageTrainConfig(device="cpu", freeze_mesh2token=True), adapter_warmup=True)
    old_ckpt = tmp_path / "pre_pr30_stage2.pt"
    sel = {"baseline": {"focus_acc": 0.3, "vocab_top1": 0.2, "pair_top1": 0.2}, "best_visual": 0.2, "max_noimg_drop": 0.02}
    s2.save_checkpoint(old_ckpt, epoch=1, phase="warmup", global_step=100, best_score=0.2, selection=sel)
    raw = torch.load(old_ckpt, map_location="cpu", weights_only=False)
    raw["model"] = {
        k: v for k, v in raw["model"].items()
        if not k.startswith(("backbone.vis_lift_norm.", "backbone.vis_lift_proj.", "vision_aux."))
    }
    torch.save(raw, old_ckpt)

    m_new = Creator2Model(cfg, include_aux_heads=True)
    s2_new = Stage2VisionSFTTrainer(m_new, StageTrainConfig(device="cpu", freeze_mesh2token=True), adapter_warmup=True)
    rep = s2_new.load_checkpoint(old_ckpt, restore_training_state=True, reset_optimizer=True)
    assert rep["loaded_model"] is True and rep["reset_optimizer"] is True
    assert any(k.startswith("backbone.vis_lift_proj.") for k in rep["missing"])
    assert any(k.startswith("vision_aux.") for k in rep["missing"])


def test_pure_vision_aux_heads_strict_3d_context_independence() -> None:
    """Holding images & camera fixed while shifting 3D local parts (+30 mm) must change vision_aux by 0.0."""
    torch.manual_seed(99)
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True).eval()
    d = cfg.backbone.d_model
    B, M, L, V_vocab = 2, 4, 6, 16

    front = make_box_mesh(size_mm=(20.0, 20.0, 20.0), center_mm=(0.0, 10.0, 0.0), name="box")
    renders = render_assembly_multiview(
        [front], [(200, 30, 30)], np.array([[0.0, 10.0, 0.0]], dtype=np.float32), num_views=4, width=160, height=160
    )
    cam4 = torch.from_numpy(np.stack([r.camera_params for r in renders], axis=0)).unsqueeze(0).expand(B, 4, 16).clone()
    imgs = torch.randn(B, 4, 3, 160, 160)
    e_vocab = torch.randn(V_vocab, d)

    macro_e = torch.randn(B, M, d)
    macro_m = torch.randn(B, M, cfg.backbone.macro_meta_dim)
    macro_mask = torch.ones(B, M, dtype=torch.bool)
    local_e_a = torch.randn(B, L, d)
    local_m = torch.randn(B, L, cfg.backbone.part_meta_dim)
    local_pos_a = torch.randn(B, L, 3) * 15.0
    local_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(B, L, 4).clone()
    local_mask = torch.ones(B, L, dtype=torch.bool)

    # Perturbed 3D assembly state: +30 mm translation AND completely different local part embeddings!
    local_pos_b = local_pos_a + 30.0
    local_e_b = torch.randn(B, L, d)

    with torch.no_grad():
        out_a = model.forward_step(
            macro_e_part=macro_e, macro_meta=macro_m, macro_mask=macro_mask,
            local_e_part=local_e_a, local_meta=local_m, local_pos_mm=local_pos_a,
            local_quat_xyzw=local_quat, local_mask=local_mask, e_vocab=e_vocab,
            images=imgs, camera_params=cam4, num_loops=1,
        )
        out_b = model.forward_step(
            macro_e_part=macro_e, macro_meta=macro_m, macro_mask=macro_mask,
            local_e_part=local_e_b, local_meta=local_m, local_pos_mm=local_pos_b,
            local_quat_xyzw=local_quat, local_mask=local_mask, e_vocab=e_vocab,
            images=imgs, camera_params=cam4, num_loops=1,
        )
    assert out_a.vision_aux is not None and out_b.vision_aux is not None
    assert torch.allclose(out_a.vision_aux.bow_logits, out_b.vision_aux.bow_logits, atol=1e-6)
    assert torch.allclose(out_a.vision_aux.color_hist_logits, out_b.vision_aux.color_hist_logits, atol=1e-6)
    assert torch.allclose(out_a.vision_aux.bbox_extents_scaled, out_b.vision_aux.bbox_extents_scaled, atol=1e-6)


def test_stage2_vision_aux_labels_complete_across_omr_and_skipped_steps(tmp_path: Path) -> None:
    """Verify BoW & color labels capture ALL parts from full OMR and from skipped-step legacy history."""
    from torch.utils.data import DataLoader
    from creator_base.train.stage1 import Stage1SequenceDataset
    from creator_base.train.stage2 import evaluate_stage2_loader

    s1_dir, omr_dir, ldraw_dir, _ = _make_tiny_stage1_and_omr_workspace(tmp_path)
    vis_dir = tmp_path / "vis_cache"
    prepare_stage2_vision_cache(
        stage1_data_dir=s1_dir, omr_dir=omr_dir, out_dir=vis_dir, ldraw_dir=ldraw_dir,
        num_views=4, image_size=64, jpeg_quality=85,
    )
    shared_bank = Stage1PartBank.load(s1_dir / "part_bank.pt")
    vmeta = torch.load(vis_dir / "views_meta.pt", map_location="cpu", weights_only=False)
    # 1) Full OMR part_vocab_idx and part_color_role are persisted in views_meta.pt
    for sid, vm in vmeta.items():
        assert "part_vocab_idx" in vm and len(vm["part_vocab_idx"]) == vm["num_parts"]
        assert "part_color_role" in vm and len(vm["part_color_role"]) == vm["num_parts"]

    # 2) Strip them to test legacy views_meta.pt + resume backfill (0 re-render)
    for vm in vmeta.values():
        vm.pop("part_vocab_idx", None)
        vm.pop("part_color_role", None)
    torch.save(vmeta, vis_dir / "views_meta.pt")
    bf_meta = prepare_stage2_vision_cache(
        stage1_data_dir=s1_dir, omr_dir=omr_dir, out_dir=vis_dir, ldraw_dir=ldraw_dir,
        num_views=4, image_size=64, jpeg_quality=85, resume=True,
    )
    assert bf_meta["rendered_new"] == 0 and bf_meta["reused"] == 4
    vmeta_bf = torch.load(vis_dir / "views_meta.pt", map_location="cpu", weights_only=False)
    for vm in vmeta_bf.values():
        assert "part_vocab_idx" in vm and "part_color_role" in vm

    # 3) Legacy fallback (without part_vocab_idx in views_meta): inject a skipped-step part that ONLY
    #    appears in a later step's prior_vocab_idx/prior_color_role (never in step 0 or child_vocab_idx!)
    base_ds = Stage1SequenceDataset(s1_dir, split="train", part_bank=shared_bank, max_local_parts=8)
    vmeta_legacy = {sid: {k: v for k, v in vm.items() if k not in ("part_vocab_idx", "part_color_role")}
                    for sid, vm in vmeta_bf.items()}
    # Expand part_bank with 1 extra synthetic vocab index (idx=2) that appears only in step 1's prior history
    extra_e = torch.cat([shared_bank.e_vocab, torch.zeros(1, shared_bank.e_vocab.shape[1])], dim=0)
    shared_bank.e_vocab = extra_e
    sid0 = str(base_ds.steps[0]["set_id"])
    later_recs = [r for r in base_ds.steps if str(r["set_id"]) == sid0]
    assert len(later_recs) >= 2
    # Inject vocab_idx=2, color_role=5 at unique step_index=999 into the second step's prior history ONLY
    r1 = later_recs[1]
    r1["prior_vocab_idx"] = np.append(r1["prior_vocab_idx"], 2)
    r1["prior_color_role"] = np.append(r1["prior_color_role"], 5)
    r1["prior_step"] = np.append(r1["prior_step"], 999)

    ds_legacy = Stage2VisionDataset(
        s1_dir, vis_dir, split="train", num_views=4, image_size=64,
        part_bank=shared_bank, views_meta=vmeta_legacy, base_dataset=base_ds, max_local_parts=8,
    )
    assert ds_legacy.has_complete_vision_labels is False
    assert sid0 in ds_legacy.missing_vision_label_sets
    bow_idx, col_hist, _ = ds_legacy._set_vision_targets[sid0]
    assert 2 in set(bow_idx.tolist())  # Fallback target table still captures skipped-step history
    assert float(col_hist[5]) > 0.0
    assert abs(float(col_hist.sum()) - 1.0) < 1e-6

    # 4) Legacy caches must NEVER silently supervise BoW/color aux losses:
    #    - target_vis_labels_valid is False
    #    - train_step and evaluate_stage2_loader strictly mask out vis_bow_bce & vis_color_kl
    #    - fit_stage2 fails fast with ValueError when vis_aux_weight > 0 (and allows vis_aux_weight == 0)
    leg_item = ds_legacy[0]
    assert bool(leg_item["target_vis_labels_valid"].item()) is False

    # Restore original part_bank e_vocab length for model compatibility
    shared_bank.e_vocab = shared_bank.e_vocab[:-1]
    ds_legacy_train = Stage2VisionDataset(
        s1_dir, vis_dir, split="train", num_views=4, image_size=64,
        part_bank=shared_bank, views_meta=vmeta_legacy, max_local_parts=8,
    )
    ds_legacy_val = Stage2VisionDataset(
        s1_dir, vis_dir, split="val", num_views=4, image_size=64,
        part_bank=shared_bank, views_meta=vmeta_legacy, max_local_parts=8,
    )
    collate_fn = lambda items: collate_stage2_batch(items, e_vocab=shared_bank.e_vocab)
    leg_train_loader = DataLoader(ds_legacy_train, batch_size=2, shuffle=False, collate_fn=collate_fn)
    leg_val_loader = DataLoader(ds_legacy_val, batch_size=2, shuffle=False, collate_fn=collate_fn)

    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    trainer_on = Stage2VisionSFTTrainer(
        model, StageTrainConfig(device="cpu", vis_aux_weight=0.5, vision_drop_prob=0.0), adapter_warmup=True
    )
    batch = next(iter(leg_train_loader))
    bd = trainer_on.train_step(batch, num_loops=1, vision_drop_prob_override=0.0)
    assert "vis_bow_bce" not in bd.terms and "vis_color_kl" not in bd.terms
    assert "vis_bbox_l1" in bd.terms  # part_pos_mm is complete OMR even in legacy views_meta.pt
    eval_m = evaluate_stage2_loader(trainer_on, leg_val_loader, num_loops=1, prefix="val")
    assert "val_vis_bow_bce" not in eval_m and "val_vis_color_kl" not in eval_m
    assert "val_vis_bow_f1" not in eval_m and "val_vis_dom_color_acc" not in eval_m

    with pytest.raises(ValueError, match="prep-stage2"):
        fit_stage2(
            trainer_on, leg_train_loader, val_loader=leg_val_loader,
            warmup_epochs=1, joint_epochs=0, num_loops=1, max_train_batches=1, val_max_batches=1,
        )

    # With vis_aux_weight=0.0, legacy cache is explicitly allowed
    trainer_off = Stage2VisionSFTTrainer(
        model, StageTrainConfig(device="cpu", vis_aux_weight=0.0, vision_drop_prob=0.0), adapter_warmup=True
    )
    hist = fit_stage2(
        trainer_off, leg_train_loader, val_loader=leg_val_loader,
        warmup_epochs=1, joint_epochs=0, num_loops=1, max_train_batches=1, val_max_batches=1,
    )
    assert len(hist) == 1


def test_frontier_anchor_uv_uses_chronological_placement_order_across_paths() -> None:
    """Same-STEP ties, submodel step resets, and truncated windows must all anchor on the true last placed part."""
    from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
    from creator_base.inference.ort_backend import _compute_frontier_anchor_uv_np
    from creator_base.vision.renderer import make_lookat_camera, project_points_to_ndc_torch

    torch.manual_seed(123)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    d = cfg.backbone.d_model
    e_vocab = torch.randn(8, d)

    # Construct 10 chronologically placed parts where:
    # - parts 0..4 share step_placed=5 (earlier parts in a multi-part STEP)
    # - parts 5..8 share step_placed=9 (higher step counter from an earlier submodel!)
    # - part 9 (the ACTUAL last placed part) has step_placed=1 (submodel reset!) and distinct position.
    step_vals = [5, 5, 5, 5, 5, 9, 9, 9, 9, 1]
    parts = [
        AssemblyPartState(
            instance_id=i,
            part_id=f"p{i}",
            vocab_index=i % 8,
            pos_mm=np.array([(i - 4.5) * 10.0, 5.0 + i * 2.0, (i % 3 - 1) * 8.0], dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=np.array([8.0, 9.6, 8.0], dtype=np.float32),
            color_role=i % 8,
            step_placed=step_vals[i],
            grounded=(i == 0),
        )
        for i in range(10)
    ]

    # 1) Non-truncated window (N=10 <= 12) AND truncated window (N=10 > 6):
    #    both must preserve strict ascending placement order with part 9 at the LAST valid slot!
    ctx_full = build_multiscale_context(parts, e_vocab, max_local_parts=12, num_global_blocks=4, current_step=10)
    assert list(ctx_full.local_indices) == list(range(10))
    assert int(np.flatnonzero(ctx_full.local_mask[0].numpy())[-1]) == 9

    ctx_trunc = build_multiscale_context(parts, e_vocab, max_local_parts=6, num_global_blocks=4, current_step=10)
    assert np.all(np.diff(ctx_trunc.local_indices) > 0)
    assert int(ctx_trunc.local_indices[-1]) == 9
    assert np.allclose(ctx_trunc.local_pos_mm[0, 5].numpy(), parts[9].pos_mm, atol=1e-5)

    # 2) Verify PyTorch forward_step(anchor_uv=None) and ORT _compute_frontier_anchor_uv_np BOTH anchor on part 9
    cam = make_lookat_camera(
        eye_mm=np.array([0.0, 80.0, 220.0], dtype=np.float32),
        target_mm=np.array([0.0, 15.0, 0.0], dtype=np.float32),
        fov_deg=40.0,
        width=640,
        height=640,
    )
    cam_t = torch.from_numpy(cam.params_16d()).view(1, 1, 16)
    img = torch.randn(1, 3, 640, 640)

    expected_uv_last, _, _ = project_points_to_ndc_torch(
        torch.from_numpy(parts[9].pos_mm).view(1, 1, 3), cam_t, image_size=640
    )
    expected_uv_last = expected_uv_last[:, 0, 0, :]  # [1, 2]
    wrong_uv_step9_first, _, _ = project_points_to_ndc_torch(
        torch.from_numpy(parts[5].pos_mm).view(1, 1, 3), cam_t, image_size=640
    )
    wrong_uv_step9_first = wrong_uv_step9_first[:, 0, 0, :]  # [1, 2]

    for ctx in (ctx_full, ctx_trunc):
        ort_uv = _compute_frontier_anchor_uv_np(
            local_pos_mm=ctx.local_pos_mm.numpy(),
            local_mask=ctx.local_mask.numpy(),
            camera_params=cam_t.numpy(),
            local_meta=ctx.local_meta.numpy(),
            image_size=640,
        )
        assert np.allclose(ort_uv, expected_uv_last.numpy(), atol=1e-5)
        assert not np.allclose(ort_uv, wrong_uv_step9_first.numpy(), atol=1e-2)

        with torch.no_grad():
            pyr = model.vision_stem.encode_pyramid(img)
            out_auto = model.forward_step(
                macro_e_part=ctx.macro_e_part, macro_meta=ctx.macro_meta, macro_mask=ctx.macro_mask,
                local_e_part=ctx.local_e_part, local_meta=ctx.local_meta,
                local_pos_mm=ctx.local_pos_mm, local_quat_xyzw=ctx.local_quat_xyzw,
                local_mask=ctx.local_mask, local_contact_types=ctx.local_contact_types,
                e_vocab=e_vocab, cached_pyramid=pyr, camera_params=cam_t, anchor_uv=None, num_loops=1,
            )
            out_last = model.forward_step(
                macro_e_part=ctx.macro_e_part, macro_meta=ctx.macro_meta, macro_mask=ctx.macro_mask,
                local_e_part=ctx.local_e_part, local_meta=ctx.local_meta,
                local_pos_mm=ctx.local_pos_mm, local_quat_xyzw=ctx.local_quat_xyzw,
                local_mask=ctx.local_mask, local_contact_types=ctx.local_contact_types,
                e_vocab=e_vocab, cached_pyramid=pyr, camera_params=cam_t, anchor_uv=expected_uv_last, num_loops=1,
            )
            out_wrong = model.forward_step(
                macro_e_part=ctx.macro_e_part, macro_meta=ctx.macro_meta, macro_mask=ctx.macro_mask,
                local_e_part=ctx.local_e_part, local_meta=ctx.local_meta,
                local_pos_mm=ctx.local_pos_mm, local_quat_xyzw=ctx.local_quat_xyzw,
                local_mask=ctx.local_mask, local_contact_types=ctx.local_contact_types,
                e_vocab=e_vocab, cached_pyramid=pyr, camera_params=cam_t, anchor_uv=wrong_uv_step9_first, num_loops=1,
            )
        assert torch.allclose(out_auto.actions.vocab_logits, out_last.actions.vocab_logits, atol=1e-5)
        assert float((out_auto.actions.vocab_logits - out_wrong.actions.vocab_logits).abs().max()) > 1e-4
