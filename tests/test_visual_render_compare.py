"""Tests for renderer acceleration, Render-and-Compare visual verifier, and closed-loop visual scaling."""

from __future__ import annotations

from pathlib import Path

import pytest
import numpy as np
import benchmarks.visual_assembly_eval as visual
import torch

from benchmarks.visual_assembly_eval import (
    VisualTargetSpec,
    load_targets_from_stage2_cache,
    render_visual_eval_markdown,
    run_visual_control_ablation,
    sweep_multiview_scaling,
    sweep_visual_best_of_n,
)
from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.mesh_io import make_box_mesh, make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.vision.metrics import (
    compare_multiview_renders,
    extract_foreground_mask,
    make_current_render_fn,
    render_assembly_states,
)
from creator_base.vision.renderer import (
    build_canonical_cameras,
    camera_from_params_16d,
    pack_scene_geometry,
    rasterize_assembly_view,
    render_assembly_multiview,
    save_rgb_jpeg,
)
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def _build_two_brick_scene():
    b0 = make_brick_mesh(2, 4, name="brick_2x4")
    b1 = make_brick_mesh(2, 2, name="brick_2x2").transformed(
        np.eye(3, dtype=np.float32), np.array([0.0, 9.6, 0.0], dtype=np.float32)
    )
    meshes = [b0, b1]
    colors = [(201, 26, 9), (0, 85, 191)]
    centers = np.array([[0.0, 4.8, 0.0], [0.0, 14.4, 0.0]], dtype=np.float32)
    return meshes, colors, centers


def test_camera_from_params_16d_exact_roundtrip() -> None:
    cams = build_canonical_cameras(
        np.array([-20.0, 0.0, -20.0]),
        np.array([20.0, 30.0, 20.0]),
        num_views=4,
        width=256,
        height=256,
    )
    for cam in cams:
        p16 = cam.params_16d()
        cam_rt = camera_from_params_16d(p16, width=256, height=256)
        assert np.allclose(cam_rt.R_cam, cam.R_cam, atol=1e-6)
        assert np.allclose(cam_rt.t_cam_mm, cam.t_cam_mm, atol=1e-4)
        assert np.isclose(cam_rt.fx, cam.fx, atol=1e-4)
        assert np.isclose(cam_rt.fy, cam.fy, atol=1e-4)
        assert np.isclose(cam_rt.cx, cam.cx, atol=1e-4)
        assert np.isclose(cam_rt.cy, cam.cy, atol=1e-4)
        assert np.allclose(cam_rt.params_16d(), p16, atol=1e-6)


def test_packed_scene_geometry_exact_parity_with_single_view_render() -> None:
    meshes, colors, centers = _build_two_brick_scene()
    packed = pack_scene_geometry(meshes, colors)
    cams = build_canonical_cameras(
        packed.vertices.min(axis=0),
        packed.vertices.max(axis=0),
        num_views=4,
        width=160,
        height=160,
    )
    for cam in cams:
        r_direct = rasterize_assembly_view(meshes, colors, centers, cam)
        r_packed = rasterize_assembly_view(meshes, colors, centers, cam, packed_scene=packed)
        assert np.array_equal(r_direct.rgb, r_packed.rgb)
        assert np.array_equal(r_direct.part_id_buf, r_packed.part_id_buf)
        assert np.allclose(
            np.where(np.isfinite(r_direct.depth_mm), r_direct.depth_mm, -1.0),
            np.where(np.isfinite(r_packed.depth_mm), r_packed.depth_mm, -1.0),
            atol=1e-6,
        )
        assert np.array_equal(r_direct.part_visible_px, r_packed.part_visible_px)
        assert (r_packed.part_id_buf >= 0).sum() > 200


def test_render_and_compare_metrics_exact_shifted_and_rgb_only() -> None:
    meshes_a, colors_a, centers_a = _build_two_brick_scene()
    renders_a = render_assembly_multiview(
        meshes_a, colors_a, centers_a, num_views=4, width=128, height=128
    )

    # 1. Exact self-comparison -> perfect 1.0 scores and 0.0 depth MAE
    same = compare_multiview_renders(renders_a, renders_a)
    assert same.num_views == 4
    assert np.isclose(same.silhouette_iou, 1.0, atol=1e-6)
    assert np.isclose(same.silhouette_dice, 1.0, atol=1e-6)
    assert np.isclose(same.masked_rgb_similarity, 1.0, atol=1e-6)
    assert same.depth_mae_mm is not None and same.depth_mae_mm < 1e-5
    assert same.depth_within_tol_rate is not None and np.isclose(same.depth_within_tol_rate, 1.0)
    assert np.isclose(same.composite_visual_score, 1.0, atol=1e-6)

    # 2. Shifted / different-color assembly rendered from the SAME cameras -> strictly lower score
    cams = [camera_from_params_16d(r.camera_params, width=128, height=128) for r in renders_a]
    meshes_b = [
        m.transformed(np.eye(3, dtype=np.float32), np.array([18.0, 0.0, 0.0], dtype=np.float32))
        for m in meshes_a
    ]
    colors_b = [(35, 120, 65), (242, 205, 55)]
    renders_b = [
        rasterize_assembly_view(meshes_b, colors_b, centers_a + np.array([18.0, 0.0, 0.0]), c)
        for c in cams
    ]
    diff = compare_multiview_renders(renders_b, renders_a)
    assert 0.0 <= diff.silhouette_iou < 0.7
    assert diff.composite_visual_score < 0.7

    # 3. Raw RGB-only comparison (simulating JPEG cache targets without depth/part_id_buf)
    raw_rgbs_a = [r.rgb for r in renders_a]
    fg_mask = extract_foreground_mask(raw_rgbs_a[0])
    exact_mask = renders_a[0].part_id_buf >= 0
    mask_iou = float((fg_mask & exact_mask).sum()) / float((fg_mask | exact_mask).sum())
    assert mask_iou > 0.95

    rgb_only = compare_multiview_renders(renders_a, raw_rgbs_a)
    assert rgb_only.depth_mae_mm is None
    assert rgb_only.depth_within_tol_rate is None
    assert rgb_only.silhouette_iou > 0.95
    assert rgb_only.composite_visual_score > 0.95

    # 4. Empty prediction vs non-empty target -> safe 0.0 (no NaN)
    empty_renders = [
        rasterize_assembly_view([], [], np.zeros((0, 3), dtype=np.float32), c) for c in cams
    ]
    empty_cmp = compare_multiview_renders(empty_renders, renders_a)
    assert empty_cmp.silhouette_iou == 0.0
    assert empty_cmp.composite_visual_score == 0.0


def test_stage2_cache_loader_and_closed_loop_visual_eval_suite(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    assert model.parameter_summary()["total_inference"] == 39_616_309

    vocab = DynamicPartVocab(model.mesh2token, device="cpu")
    vocab.register_mesh("brick_2x4", make_brick_mesh(2, 4, name="brick_2x4"))
    vocab.register_mesh("brick_2x2", make_brick_mesh(2, 2, name="brick_2x2"))
    vocab.register_mesh("box_16", make_box_mesh(size_mm=(16.0, 9.6, 16.0), name="box_16"))
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, device="cpu")

    # Test render_assembly_states & make_current_render_fn on live AssemblyPartStates
    parts = [
        AssemblyPartState(
            instance_id=0,
            part_id="brick_2x4",
            vocab_index=0,
            pos_mm=np.array([0.0, 4.8, 0.0], dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=vocab.get_by_index(0).bbox_size_mm,
            color_role=0,
        ),
        AssemblyPartState(
            instance_id=1,
            part_id="brick_2x2",
            vocab_index=1,
            pos_mm=np.array([0.0, 14.4, 0.0], dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=vocab.get_by_index(1).bbox_size_mm,
            color_role=2,
        ),
    ]
    cams = build_canonical_cameras(
        np.array([-20.0, 0.0, -20.0]),
        np.array([20.0, 24.0, 20.0]),
        num_views=2,
        width=96,
        height=96,
    )
    live_renders = render_assembly_states(parts, vocab, cams)
    assert len(live_renders) == 2
    assert (live_renders[0].part_id_buf >= 0).sum() > 100

    dual_fn = make_current_render_fn(vocab, cams)
    cur_img, cur_cam = dual_fn(parts)
    assert cur_img.shape == (1, 2, 3, 96, 96)
    assert cur_cam.shape == (1, 2, 16)

    # Create a miniature Stage 2A views_meta.pt cache with 2 distinct targets and verify loader
    cache_dir = tmp_path / "vision_cache"
    views_meta = {}
    for sid, shift_x in (("set_A", 0.0), ("set_B", 12.0)):
        shifted_parts = [
            AssemblyPartState(
                instance_id=p.instance_id,
                part_id=p.part_id,
                vocab_index=p.vocab_index,
                pos_mm=p.pos_mm + np.array([shift_x, 0.0, 0.0], dtype=np.float32),
                quat_xyzw=p.quat_xyzw.copy(),
                bbox_size_mm=p.bbox_size_mm.copy(),
                color_role=p.color_role,
            )
            for p in parts
        ]
        rr_list = render_assembly_states(shifted_parts, vocab, cams)
        rels = []
        cam_p = []
        for vi, rr in enumerate(rr_list):
            rel = f"images/{sid}/view_{vi}.jpg"
            save_rgb_jpeg(rr.rgb, cache_dir / rel, quality=95)
            rels.append(rel)
            cam_p.append(rr.camera_params)
        views_meta[sid] = {
            "split": "test",
            "image_relpaths": rels,
            "camera_params": np.stack(cam_p, axis=0).astype(np.float32),
            "num_parts": len(shifted_parts),
        }
    torch.save(views_meta, cache_dir / "views_meta.pt")

    targets = load_targets_from_stage2_cache(
        cache_dir, split="test", max_sets=2, image_size=160, eval_render_size=96
    )
    assert len(targets) == 2
    assert targets[0].num_views() == 2

    # 1. Multi-view scaling sweep + resume cache check
    cells_dir = tmp_path / "cells"
    v_rows, original = sweep_multiview_scaling(
        engine,
        targets,
        view_counts=(0, 1, 2),
        num_steps=2,
        cache_dir=cells_dir,
        resume=False,
    )
    assert [r.num_views_input for r in v_rows] == [0, 1, 2]
    assert (cells_dir / "views_V2.json").is_file()
    v_rows_resumed, _ = sweep_multiview_scaling(
        engine,
        targets,
        view_counts=(0, 1, 2),
        num_steps=2,
        cache_dir=cells_dir,
        resume=True,
    )
    assert [r.mean_silhouette_iou for r in v_rows_resumed] == [r.mean_silhouette_iou for r in v_rows]

    # A matching cell returns the original timings. Changed experiments must rerun.
    _, cached = sweep_multiview_scaling(
        engine, targets, view_counts=(2,), num_steps=2, cache_dir=cells_dir, resume=True,
    )
    assert [e.wall_seconds for e in cached] == [e.wall_seconds for e in original[-2:]]
    _, fresh = sweep_multiview_scaling(
        engine, targets[:1], view_counts=(2,), num_steps=3, seed=999, cache_dir=cells_dir, resume=True,
    )
    assert [(r.set_id, r.steps_requested, r.seed) for r in fresh] == [("set_A", 3, 999)]
    before = visual._visual_signature(engine, targets, ())
    with torch.no_grad():
        next(model.backbone.parameters()).add_(0.001)
    assert before != visual._visual_signature(engine, targets, ())

    # 2. Causal visual control ablation
    ctrl, ctrl_eps = run_visual_control_ablation(
        engine, targets, num_views_input=2, num_steps=2, enable_dual_stream=False
    )
    assert ctrl.num_targets == 2
    assert len(ctrl_eps) == 6
    assert np.isfinite(ctrl.iou_lift_vs_wrong_set)

    # 3. Render-and-Compare Best-of-N scaling (N=2 score >= N=1 score)
    bon_rows, bon_eps = sweep_visual_best_of_n(
        engine,
        targets,
        n_samples_list=(1, 2),
        num_views_input=1,
        num_steps=2,
        vocab_temperature=0.5,
    )
    assert [r.n_samples for r in bon_rows] == [1, 2]
    assert len(bon_eps) == 4
    if bon_rows[0].physical_valid_rate == bon_rows[1].physical_valid_rate:
        assert bon_rows[1].mean_composite_visual_score >= bon_rows[0].mean_composite_visual_score - 1e-9

    md = render_visual_eval_markdown(
        meta={"checkpoint": "synthetic", "parameter_summary": model.parameter_summary()},
        view_rows=v_rows,
        control_report=ctrl,
        bon_rows=bon_rows,
    )
    assert "Multi-View Conditioning Scaling" in md
    assert "Closed-Loop Causal Visual Control Ablation" in md
    assert "Render-and-Compare Visual Best-of-N" in md

def test_visual_cli_guards(tmp_path, monkeypatch):
    ckpt = tmp_path / "model.pt"
    argv = ["--ckpt", str(ckpt), "--data-dir", str(tmp_path), "--device", "cpu",
            "--vision-cache-dir", str(tmp_path), "--out-dir", str(tmp_path),
            "--connector-dir", str(tmp_path / "absent")]
    torch.save({"model": {"bogus": torch.ones(1)}}, ckpt)
    with pytest.raises(ValueError, match="unexpected"):
        visual.main(argv)
    model = Creator2Model(Creator2Config())
    sd = model.state_dict()
    del sd[next(k for k in sd if k.startswith("vision_stem."))]
    torch.save({"model": sd}, ckpt)
    with pytest.raises(ValueError, match="incomplete"):
        visual.main(argv)
    monkeypatch.setattr(visual, "load_checkpoint_model", lambda *a, **kw: (model, {}))
    monkeypatch.setattr(visual.Stage1PartBank, "load", lambda path: type("Bank", (), {"part_ids": []})())
    with pytest.raises(FileNotFoundError, match="connector_dir"):
        visual.main(argv)
    model.cfg.verifier.penetration_tolerance_mm = 0.1
    with pytest.raises(RuntimeError, match="penetration_tolerance"):
        visual.main(argv)
