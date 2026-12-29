"""Tests for PR #31: 6D Plücker rays, Cross-View Attention, H/8 Edge Fusion, and 3D Visual Hull Blueprint."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.mesh_io import make_box_mesh
from creator_base.inference.ort_backend import ORTCreator2Backend
from creator_base.models.creator2 import Creator2Model
from creator_base.models.vision_stem import VisionStem
from creator_base.train.stages import Stage2VisionSFTTrainer, StageTrainConfig
from creator_base.vision.blueprint import (
    carve_visual_hull_from_views,
    compute_residual_blueprint,
)
from creator_base.vision.renderer import (
    CAMERA_TRANS_SCALE_MM,
    build_canonical_cameras,
    compute_plucker_rays_torch,
    render_assembly_multiview,
    transform_camera_params_se3,
)


def _canonical_cam_batch(num_views: int = 4) -> torch.Tensor:
    cams = build_canonical_cameras(
        bbox_min_mm=np.array([-20.0, 0.0, -20.0], dtype=np.float32),
        bbox_max_mm=np.array([20.0, 20.0, 20.0], dtype=np.float32),
        num_views=num_views,
        width=640,
        height=640,
    )
    return torch.from_numpy(np.stack([c.params_16d() for c in cams], axis=0)).unsqueeze(0)


def test_plucker_rays_geometry_wild_and_se3_equivariance() -> None:
    cam_b = _canonical_cam_batch(num_views=4)  # [1, 4, 16]
    rays = compute_plucker_rays_torch(cam_b, grid_h=5, grid_w=5)
    assert rays.shape == (1, 4, 25, 6)

    d_w = rays[..., :3]
    m_w = rays[..., 3:]
    # Unit direction vectors and Plücker Klein quadric orthogonality (d . m == 0)
    norms = torch.linalg.norm(d_w, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    dots = (d_w * m_w).sum(dim=-1)
    assert torch.allclose(dots, torch.zeros_like(dots), atol=1e-5)

    # Wild (all-zero) camera must yield exact zeros and finite gradients
    wild = torch.zeros(1, 2, 16, requires_grad=True)
    wild_rays = compute_plucker_rays_torch(wild, grid_h=5, grid_w=5)
    assert torch.all(wild_rays == 0.0)
    wild_rays.sum().backward()
    assert torch.isfinite(wild.grad).all()

    # SE(3) equivariance under world rotation R_w and translation t_w
    theta = np.deg2rad(90.0)
    Rw = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float32,
    )
    tw = np.array([40.0, -15.0, 25.0], dtype=np.float32)
    cam_np = cam_b[0].numpy()
    cam_rot_np = transform_camera_params_se3(cam_np, Rw, tw)
    rays_rot = compute_plucker_rays_torch(torch.from_numpy(cam_rot_np).unsqueeze(0), 5, 5)

    Rw_t = torch.from_numpy(Rw)
    tw_scaled = torch.from_numpy(tw / float(CAMERA_TRANS_SCALE_MM))
    d_expected = torch.matmul(d_w, Rw_t.T)
    assert torch.allclose(rays_rot[..., :3], d_expected, atol=1e-5)

    # Reconstruct world origin from camera params and verify m' = (Rw o + tw/500) x (Rw d)
    R_cam = cam_b[0, :, :9].reshape(4, 3, 3)
    t_n = cam_b[0, :, 9:12]
    o_w = -torch.matmul(t_n.unsqueeze(-2), R_cam)  # [4, 1, 3]
    o_rot = torch.matmul(o_w, Rw_t.T) + tw_scaled.view(1, 1, 3)
    m_expected = torch.linalg.cross(o_rot.expand_as(d_expected[0]), d_expected[0], dim=-1)
    assert torch.allclose(rays_rot[0, :, :, 3:], m_expected, atol=1e-5)


def test_vision_stem_param_budget_zero_init_and_cross_view_flow() -> None:
    model = Creator2Model(Creator2Config())
    summary = model.parameter_summary()
    assert summary["mesh2token"] == 4_483_924
    assert summary["vision_stem"] == 9_953_353
    assert summary["total_inference"] == 39_500_693
    assert summary["total_inference"] <= 40_000_000

    vs = model.vision_stem.eval()
    imgs = torch.randn(1, 4, 3, 640, 640)
    cams = _canonical_cam_batch(num_views=4)
    fq = torch.randn(1, vs.cfg.d_model)

    # Step-0 zero-init identity: outputs match legacy proj_40x40 + cam_tokens without new residuals
    with torch.no_grad():
        pyr = vs.encode_pyramid(imgs)
        f40_legacy, f20_legacy = vs.backbone(imgs.reshape(4, 3, 640, 640))
        p40_legacy = vs.proj_40x40(f40_legacy).view(1, 4, vs.cfg.d_model, 40, 40)
        assert torch.allclose(pyr.feat_40x40, p40_legacy, atol=1e-6)

        g_out = vs.inject_camera_into_global(pyr.global_tokens, num_views=4, camera_params=cams)
        cam_toks = vs.foveation.encode_camera(1, 4, imgs.device, cams, dtype=pyr.global_tokens.dtype)
        g_legacy = pyr.global_tokens + cam_toks.unsqueeze(2).expand(1, 4, 25, vs.cfg.d_model).reshape(
            1, 100, vs.cfg.d_model
        )
        assert torch.allclose(g_out, g_legacy, atol=1e-6)

        # Micro-chunk parity with non-zero edge_80_to_40
        torch.nn.init.normal_(vs.edge_80_to_40[2].weight, std=0.02)
        pyr_full = vs.encode_pyramid(imgs, chunk_size=None)
        pyr_chunk = vs.encode_pyramid(imgs, chunk_size=2)
        assert torch.allclose(pyr_full.feat_40x40, pyr_chunk.feat_40x40, atol=1e-5)

        # Activate Plücker + CrossViewTokenAttention and verify View 1 causally affects View 0
        torch.nn.init.normal_(vs.plucker_proj.weight, std=0.05)
        torch.nn.init.normal_(vs.cross_view_attn.out_proj.weight, std=0.05)

        g_base = pyr_full.global_tokens.clone()
        g_mod = g_base.clone()
        g_mod[:, 25:50, :] += 3.0  # perturb View 1 tokens only

        out_base = vs.inject_camera_into_global(g_base, num_views=4, camera_params=cams)
        out_mod = vs.inject_camera_into_global(g_mod, num_views=4, camera_params=cams)
        diff_view0 = (out_base[:, :25, :] - out_mod[:, :25, :]).abs().max().item()
        assert diff_view0 > 1e-3, "CrossViewTokenAttention must propagate View 1 context into View 0"

        # Dual-stream (N=50) and V=1 also run cleanly
        vis_v1, _ = vs.forward_from_pyramid(
            vs.encode_pyramid(imgs[:, :1]), focus_query=fq, camera_params=cams[:, :1]
        )
        assert vis_v1.shape == (1, 136, vs.cfg.d_model)
        vis_dual = vs.forward_dual_stream(
            pyr_full, pyr_full, focus_query=fq, target_cam=cams, current_cam=cams
        )
        assert vis_dual.shape == (1, 136, vs.cfg.d_model)


def test_legacy_checkpoint_compat_and_phase1_gradients(tmp_path: Path) -> None:
    model = Creator2Model(Creator2Config())
    # Strip the 3 new PR #31 VisionStem modules to simulate a legacy Stage 1 & Stage 2A checkpoint
    new_prefixes = (
        "vision_stem.edge_80_to_40.",
        "vision_stem.plucker_proj.",
        "vision_stem.cross_view_attn.",
    )
    legacy_sd = {k: v for k, v in model.state_dict().items() if not k.startswith(new_prefixes)}

    s1_path = tmp_path / "legacy_stage1.pt"
    torch.save({"model": legacy_sd, "epoch": 6}, s1_path)
    trainer = Stage2VisionSFTTrainer(
        Creator2Model(Creator2Config()),
        cfg=StageTrainConfig(device="cpu", fp16=False),
        adapter_warmup=True,
    )
    info1 = trainer.load_stage1_checkpoint(s1_path, preserve_vision_backbone=True)
    assert info1["loaded_stage1"] is True
    assert any(k.startswith("vision_stem.plucker_proj.") for k in info1["missing"])

    # Legacy Stage 2A checkpoint loads cleanly when reset_optimizer=True
    s2_path = tmp_path / "legacy_stage2.pt"
    torch.save(
        {
            "model": legacy_sd,
            "epoch": 2,
            "phase": "joint",
            "optimizer": {"dummy": True},
            "selection": {"baseline": 0.5},
        },
        s2_path,
    )
    trainer.load_checkpoint(s2_path, restore_training_state=True, reset_optimizer=True)

    # Phase 1 warmup must keep all 3 new VisionStem modules trainable and receive non-zero grads
    trainer_w = Stage2VisionSFTTrainer(
        Creator2Model(Creator2Config()),
        cfg=StageTrainConfig(device="cpu", fp16=False),
        adapter_warmup=True,
    )
    vs = trainer_w.model.vision_stem
    assert vs.edge_80_to_40[2].weight.requires_grad
    assert vs.plucker_proj.weight.requires_grad
    assert vs.cross_view_attn.out_proj.weight.requires_grad

    imgs = torch.randn(1, 2, 3, 640, 640)
    cams = _canonical_cam_batch(num_views=2)
    vis = vs(imgs, camera_params=cams)
    loss = vis.pow(2).mean()
    loss.backward()
    assert vs.edge_80_to_40[2].weight.grad is not None
    assert vs.edge_80_to_40[2].weight.grad.abs().sum().item() > 0.0
    assert vs.plucker_proj.weight.grad is not None
    assert vs.plucker_proj.weight.grad.abs().sum().item() > 0.0
    assert vs.cross_view_attn.out_proj.weight.grad is not None
    assert vs.cross_view_attn.out_proj.weight.grad.abs().sum().item() > 0.0


def test_onnx_ort_parity_with_active_plucker_crossview_and_h8(tmp_path: Path) -> None:
    torch.manual_seed(13)
    model = Creator2Model(Creator2Config()).eval()
    # Populate non-zero trained-like weights in all 3 new PR #31 modules to verify real parity
    with torch.no_grad():
        torch.nn.init.normal_(model.vision_stem.edge_80_to_40[2].weight, std=0.05)
        torch.nn.init.normal_(model.vision_stem.plucker_proj.weight, std=0.05)
        torch.nn.init.normal_(model.vision_stem.cross_view_attn.out_proj.weight, std=0.05)

    ort_fp32 = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_pr31", precision="fp32", provider="cpu", reuse_existing=False
    )

    img = torch.randn(1, 3, 640, 640)
    cam = _canonical_cam_batch(num_views=1)[:, 0]  # [1, 16]
    fq = torch.randn(1, model.cfg.backbone.d_model)
    anc_uv = torch.tensor([[0.15, -0.25]], dtype=torch.float32)

    with torch.no_grad():
        pyr_pt = model.vision_stem.encode_pyramid(img)
        vis_pt, uv_pt = model.vision_stem.forward_from_pyramid(
            pyr_pt, focus_query=fq, camera_params=cam.unsqueeze(1), anchor_uv=anc_uv
        )
        # Also verify wild (all-zero) camera parity
        vis_wild_pt, _ = model.vision_stem.forward_from_pyramid(
            pyr_pt, focus_query=fq, camera_params=torch.zeros_like(cam).unsqueeze(1), anchor_uv=None
        )

    f40_ort, f20_ort, gtoks_ort = ort_fp32.encode_vision_pyramid(img.numpy())
    assert np.max(np.abs(pyr_pt.feat_40x40.squeeze(1).numpy() - f40_ort)) < 1e-4
    assert np.max(np.abs(pyr_pt.feat_20x20.squeeze(1).numpy() - f20_ort)) < 1e-4
    assert np.max(np.abs(pyr_pt.global_tokens.numpy() - gtoks_ort)) < 1e-4

    vis_ort, uv_ort = ort_fp32.foveate_vision(
        f40_ort, gtoks_ort, fq.numpy(), cam.numpy(), anchor_uv=anc_uv.numpy()
    )
    assert np.max(np.abs(vis_pt.numpy() - vis_ort)) < 1e-4
    assert np.max(np.abs(uv_pt.numpy() - uv_ort)) < 1e-5

    vis_wild_ort, _ = ort_fp32.foveate_vision(
        f40_ort, gtoks_ort, fq.numpy(), np.zeros_like(cam.numpy()), anchor_uv=None
    )
    assert np.max(np.abs(vis_wild_pt.numpy() - vis_wild_ort)) < 1e-4

    # INT8 quantization also loads and executes cleanly
    ort_int8 = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_pr31", precision="int8", provider="cpu", reuse_existing=True
    )
    f40_q, _, g_q = ort_int8.encode_vision_pyramid(img.numpy())
    vis_q, _ = ort_int8.foveate_vision(f40_q, g_q, fq.numpy(), cam.numpy(), anchor_uv=anc_uv.numpy())
    assert np.isfinite(vis_q).all() and vis_q.shape == (1, 136, model.cfg.backbone.d_model)


def test_visual_hull_carving_and_residual_blueprint_3d() -> None:
    # Build a 3-brick L-shaped assembly in canonical mm coordinates
    brick_size = np.array([16.0, 9.6, 16.0], dtype=np.float32)
    centers = [
        np.array([0.0, 4.8, 0.0], dtype=np.float32),
        np.array([16.0, 4.8, 0.0], dtype=np.float32),
        np.array([0.0, 14.4, 0.0], dtype=np.float32),
    ]
    colors = [(210, 35, 30), (210, 35, 30), (210, 35, 30)]
    meshes = [make_box_mesh(size_mm=brick_size.tolist(), center_mm=c.tolist()) for c in centers]

    renders = render_assembly_multiview(
        meshes,
        colors,
        np.stack(centers, axis=0),
        num_views=6,
        width=160,
        height=160,
    )
    from creator_base.vision.renderer import camera_from_params_16d

    rgbs = [r.rgb for r in renders]
    cams = [camera_from_params_16d(r.camera_params, width=160, height=160) for r in renders]

    # Carve visual hull with automatic camera-only bounds estimation (no GT bbox!)
    hull = carve_visual_hull_from_views(rgbs, cams, grid_res=24)
    assert hull.occupied_count > 50
    assert hull.volume_mm3 > 0.0
    assert hull.num_views == 6
    # Mean back-projected color should clearly be red-dominant
    mean_rgb = hull.voxel_rgb[hull.voxel_occ].mean(axis=0)
    assert mean_rgb[0] > mean_rgb[1] + 50.0 and mean_rgb[0] > mean_rgb[2] + 50.0

    def _make_part(idx: int, pos: np.ndarray) -> AssemblyPartState:
        return AssemblyPartState(
            instance_id=idx,
            part_id="3003.dat",
            vocab_index=0,
            pos_mm=pos.copy(),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=brick_size.copy(),
            color_role=0,
        )

    p0 = _make_part(0, centers[0])
    p1 = _make_part(1, centers[1])
    p2 = _make_part(2, centers[2])

    rep0 = compute_residual_blueprint(hull, [])
    assert rep0.hull_recall == 0.0
    assert rep0.remaining_voxels == rep0.target_voxels
    assert rep0.outside_hull_voxels == 0
    assert len(rep0.cluster_counts) > 0
    assert int(rep0.cluster_counts.sum()) == rep0.remaining_voxels

    rep1 = compute_residual_blueprint(hull, [p0])
    rep2 = compute_residual_blueprint(hull, [p0, p1])
    rep3 = compute_residual_blueprint(hull, [p0, p1, p2])

    # Monotonic 3D recall & IoU as true bricks are progressively assembled
    assert 0.0 < rep1.hull_recall < rep2.hull_recall < rep3.hull_recall
    assert rep1.hull_iou < rep2.hull_iou < rep3.hull_iou
    assert rep3.hull_recall > 0.70
    assert rep3.hull_precision > 0.70

    # Missing brick at +X (p1) while p0 and p2 are built -> frontier_dir_scores[0] (+X) dominates!
    rep_need_x = compute_residual_blueprint(hull, [p0, p2], frontier_pos_mm=centers[0])
    assert int(np.argmax(rep_need_x.frontier_dir_scores)) == 0  # +X

    # Misplaced brick far outside target hull triggers outside_hull_voxels > 0 & drops precision
    p_bad = _make_part(9, np.array([-20.0, 14.4, 20.0], dtype=np.float32))
    rep_bad = compute_residual_blueprint(hull, [p0, p1, p2, p_bad])
    assert rep_bad.outside_hull_voxels > rep3.outside_hull_voxels
    assert rep_bad.hull_precision < rep3.hull_precision


def test_plucker_and_vision_stem_fp16_wild_camera_zero_nan() -> None:
    """FP16/BF16 AMP with all-zero (wild) cameras must produce exact zeros and 0 NaNs."""
    vs = VisionStem().eval()
    with torch.no_grad():
        torch.nn.init.normal_(vs.plucker_proj.weight, std=0.05)
        torch.nn.init.normal_(vs.cross_view_attn.out_proj.weight, std=0.05)

    wild_cam = torch.zeros(2, 4, 16)
    valid_cam = _canonical_cam_batch(num_views=4)
    mixed_cam = torch.cat([valid_cam, torch.zeros_like(valid_cam)], dim=0)  # [2, 4, 16]
    imgs = torch.randn(2, 4, 3, 640, 640)

    for amp_dtype in (torch.float16, torch.bfloat16):
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=amp_dtype):
            r_wild = compute_plucker_rays_torch(wild_cam, 5, 5)
            assert torch.isfinite(r_wild).all()
            assert torch.all(r_wild == 0.0)

            r_mixed = compute_plucker_rays_torch(mixed_cam, 5, 5)
            assert torch.isfinite(r_mixed).all()
            assert torch.all(r_mixed[1] == 0.0)
            assert r_mixed[0].abs().sum().item() > 0.0

            vis_out = vs(imgs, camera_params=mixed_cam)
            assert torch.isfinite(vis_out).all()


def test_legacy_stage2_ckpt_loads_in_visual_and_ort_benchmark_loaders(tmp_path: Path) -> None:
    """Pre-PR31 Stage 2A checkpoints (missing the 10 new VisionStem keys) must load cleanly in eval scripts."""
    from benchmarks.bench_ort_edge import _load_model as load_ort_bench_model
    from benchmarks.inference_scaling import load_checkpoint_model

    model = Creator2Model(Creator2Config()).eval()
    new_prefixes = (
        "vision_stem.edge_80_to_40.",
        "vision_stem.plucker_proj.",
        "vision_stem.cross_view_attn.",
    )
    legacy_sd = {k: v for k, v in model.state_dict().items() if not k.startswith(new_prefixes)}
    assert len(model.state_dict()) - len(legacy_sd) == 10

    ckpt = tmp_path / "legacy_stage2_pre_pr31.pt"
    torch.save({"model": legacy_sd, "epoch": 2}, ckpt)

    loaded_vis, meta = load_checkpoint_model(ckpt, device="cpu", require_vision=True)
    assert meta["parameter_summary"]["total_inference"] == 39_500_693
    assert torch.all(loaded_vis.vision_stem.plucker_proj.weight == 0.0)
    assert torch.all(loaded_vis.vision_stem.cross_view_attn.out_proj.weight == 0.0)
    assert torch.all(loaded_vis.vision_stem.edge_80_to_40[2].weight == 0.0)

    loaded_ort = load_ort_bench_model(ckpt)
    assert loaded_ort.parameter_summary()["total_inference"] == 39_500_693


def test_visual_hull_penalizes_far_out_of_bounds_parts_consistently() -> None:
    """A misplaced part far outside hull.bbox_max_mm must penalize Hull IoU just like an adjacent misplaced part."""
    from creator_base.vision.blueprint import VisualHullBlueprint, voxelize_assembly_parts

    brick_size = np.array([16.0, 9.6, 16.0], dtype=np.float32)
    bmin = np.array([-32.0, 0.0, -32.0], dtype=np.float32)
    bmax = np.array([32.0, 32.0, 32.0], dtype=np.float32)
    R = 16
    vsz = (bmax - bmin) / float(R)

    dummy_hull = VisualHullBlueprint(
        voxel_occ=np.zeros((R, R, R), dtype=bool),
        voxel_rgb=np.zeros((R, R, R, 3), dtype=np.uint8),
        bbox_min_mm=bmin,
        bbox_max_mm=bmax,
        voxel_size_mm=vsz,
        grid_res=R,
        num_views=4,
        occupied_count=0,
        volume_mm3=0.0,
    )

    def _part(idx: int, pos_xyz: tuple[float, float, float]) -> AssemblyPartState:
        return AssemblyPartState(
            instance_id=idx,
            part_id="3003.dat",
            vocab_index=0,
            pos_mm=np.array(pos_xyz, dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=brick_size.copy(),
            color_role=0,
        )

    p_true = _part(0, (0.0, 6.0, 0.0))
    target_occ = voxelize_assembly_parts([p_true], dummy_hull)
    hull = VisualHullBlueprint(
        voxel_occ=target_occ,
        voxel_rgb=np.zeros((R, R, R, 3), dtype=np.uint8),
        bbox_min_mm=bmin,
        bbox_max_mm=bmax,
        voxel_size_mm=vsz,
        grid_res=R,
        num_views=4,
        occupied_count=int(target_occ.sum()),
        volume_mm3=float(target_occ.sum() * np.prod(vsz)),
    )

    rep_exact = compute_residual_blueprint(hull, [p_true])
    rep_near_extra = compute_residual_blueprint(hull, [p_true, _part(1, (16.0, 6.0, 0.0))])
    rep_far_extra = compute_residual_blueprint(hull, [p_true, _part(2, (500.0, 6.0, 500.0))])

    assert rep_exact.hull_iou == pytest.approx(1.0)
    assert rep_exact.outside_hull_voxels == 0
    assert rep_near_extra.hull_iou == pytest.approx(0.5, abs=0.05)
    assert rep_far_extra.hull_iou == pytest.approx(rep_near_extra.hull_iou, abs=0.05)
    assert rep_far_extra.hull_precision == pytest.approx(rep_near_extra.hull_precision, abs=0.05)
    assert rep_far_extra.outside_hull_voxels == rep_near_extra.outside_hull_voxels

