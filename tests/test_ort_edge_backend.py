"""Tests for pluggable ONNX Runtime FP32/INT8 edge backend, latency breakdown, and consistency."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from creator_base.config import Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.inference.ort_backend import (
    ORTCreator2Backend,
    compare_fp32_vs_int8,
    make_benchmark_step_inputs,
    profile_ort_step_latency,
    profile_pytorch_step_latency,
    resolve_ort_providers,
)
from creator_base.models.creator2 import Creator2Model
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def test_resolve_ort_providers_aliases():
    pytest.importorskip("onnxruntime")
    assert resolve_ort_providers("cpu") == ["CPUExecutionProvider"]
    for alias in ("cuda", "dml", "directml", "auto"):
        provs = resolve_ort_providers(alias)
        assert "CPUExecutionProvider" in provs
    with pytest.raises(ValueError, match="Unsupported ORT provider"):
        resolve_ort_providers("nonexistent_ep_xyz")


def test_ort_fp32_int8_end_to_end_parity_and_latency_breakdown(tmp_path):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(42)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    assert model.parameter_summary()["total_inference"] == 39_500_693

    fp32_be = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_bundle", precision="fp32", provider="cpu", local_parts_export_len=8
    )
    int8_be = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_bundle", precision="int8", provider="cpu", local_parts_export_len=8
    )

    # Reload from disk via from_dir
    fp32_reloaded = ORTCreator2Backend.from_dir(tmp_path / "ort_bundle" / "fp32", precision="fp32")
    assert fp32_reloaded.provider_info()["precision"] == "fp32"
    assert int8_be.bundle.total_size_bytes() < fp32_be.bundle.total_size_bytes()

    # Exact PyTorch vs ORT FP32 parity across R=1..4 loops (dynamic loop count)
    inp = make_benchmark_step_inputs(cfg, local_parts_len=8, vocab_size=32, seed=7)
    for r_loops in (1, 2, 4):
        out_ort = fp32_be.forward_step(
            macro_e_part=torch.from_numpy(inp["macro_e_part"]),
            macro_meta=torch.from_numpy(inp["macro_meta"]),
            macro_mask=torch.from_numpy(inp["macro_mask"]),
            local_e_part=torch.from_numpy(inp["local_e_part"]),
            local_meta=torch.from_numpy(inp["local_meta"]),
            local_pos_mm=torch.from_numpy(inp["local_pos_mm"]),
            local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
            local_mask=torch.from_numpy(inp["local_mask"]),
            local_contact_types=torch.from_numpy(inp["local_contact_types"]),
            e_vocab=torch.from_numpy(inp["e_vocab"]),
            mode_id=torch.from_numpy(inp["mode_id"]),
            num_loops=r_loops,
        )
        with torch.no_grad():
            out_pt = model.forward_step(
                macro_e_part=torch.from_numpy(inp["macro_e_part"]),
                macro_meta=torch.from_numpy(inp["macro_meta"]),
                macro_mask=torch.from_numpy(inp["macro_mask"]),
                local_e_part=torch.from_numpy(inp["local_e_part"]),
                local_meta=torch.from_numpy(inp["local_meta"]),
                local_pos_mm=torch.from_numpy(inp["local_pos_mm"]),
                local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
                local_mask=torch.from_numpy(inp["local_mask"]),
                local_contact_types=torch.from_numpy(inp["local_contact_types"]),
                e_vocab=torch.from_numpy(inp["e_vocab"]),
                mode_id=torch.from_numpy(inp["mode_id"]),
                num_loops=r_loops,
            )
        assert out_ort.backbone.num_loops == r_loops
        assert np.allclose(out_ort.actions.focus_logits.numpy(), out_pt.actions.focus_logits.numpy(), atol=1e-4)
        assert np.allclose(out_ort.actions.op_logits.numpy(), out_pt.actions.op_logits.numpy(), atol=1e-4)
        assert np.allclose(out_ort.actions.vocab_logits.numpy(), out_pt.actions.vocab_logits.numpy(), atol=1e-3)
        assert np.allclose(out_ort.actions.critic_scores.numpy(), out_pt.actions.critic_scores.numpy(), atol=1e-4)

    # Latency breakdown across all components
    pt_lat = profile_pytorch_step_latency(model, num_loops=2, local_parts_len=8, vocab_size=32, warmup=1, num_runs=2)
    fp32_lat = profile_ort_step_latency(fp32_be, num_loops=2, local_parts_len=8, vocab_size=32, warmup=1, num_runs=2)
    int8_lat = profile_ort_step_latency(int8_be, num_loops=2, local_parts_len=8, vocab_size=32, warmup=1, num_runs=2)
    for lat in (pt_lat, fp32_lat, int8_lat):
        assert lat.mesh2token_ms > 0.0
        assert lat.vision_encoder_ms > 0.0
        assert lat.vision_foveation_ms > 0.0
        assert lat.backbone_prelude_ms > 0.0
        assert len(lat.backbone_core_per_loop_ms) == 2
        assert lat.action_heads_coda_ms > 0.0
        assert lat.contact_head_ms > 0.0
        assert lat.physics_verifier_ms >= 0.0
        assert lat.online_step_p95_ms >= lat.online_step_p50_ms > 0.0

    # FP32 vs INT8 numerical & action consistency report
    report = compare_fp32_vs_int8(
        fp32_be, int8_be, pytorch_model=model, num_samples=3, num_loops=2, local_parts_len=8, vocab_size=32
    )
    assert report.compression_ratio > 2.5
    assert report.pytorch_vs_ort_fp32_max_abs_err["focus_logits"] < 1e-3
    assert report.numerical_metrics["e_part"]["cosine_sim"] > 0.95
    assert report.numerical_metrics["vocab_query"]["cosine_sim"] > 0.90
    assert 0.0 <= report.action_consistency["op_top1_match_rate"] <= 1.0


def test_pluggable_ort_backend_inside_assembly_engine(tmp_path):
    """Verify ORTCreator2Backend plugs cleanly into Creator2AssemblyEngine for closed-loop assembly."""
    pytest.importorskip("onnxruntime")
    torch.manual_seed(11)
    model = Creator2Model(Creator2Config()).eval()
    vocab = DynamicPartVocab(model.mesh2token, device="cpu")
    vocab.register_mesh("brick_2x4", make_brick_mesh(2, 4, 3, name="brick_2x4"))
    vocab.register_mesh("brick_2x2", make_brick_mesh(2, 2, 3, name="brick_2x2"))

    ort_be = ORTCreator2Backend.from_model(
        model, tmp_path / "engine_ort", precision="fp32", provider="cpu", local_parts_export_len=8
    )
    engine = Creator2AssemblyEngine(model, vocab, device="cpu", inference_backend=ort_be)
    res = engine.assemble(num_steps=3, force_op="ADD", allow_fallback=True, require_compatible_contact=False)
    assert len(res.parts) == 3
    assert len(res.actions) == 3
    assert "backend_timings_ms" in engine.last_step_diagnostics
    metrics = engine.verifier.evaluate_assembly(res.parts)
    assert metrics.zero_penetration
    assert metrics.single_connected


def test_ort_visual_unanchored_full_coverage_parity_and_multiview_guard(tmp_path):
    """When anchor_uv=None, ORT must use full-coverage sentinel (>1.5) matching PyTorch to <1e-4."""
    pytest.importorskip("onnxruntime")
    torch.manual_seed(123)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    ort_be = ORTCreator2Backend.from_model(
        model, tmp_path / "vis_parity", precision="fp32", provider="cpu", local_parts_export_len=8
    )
    inp = make_benchmark_step_inputs(cfg, local_parts_len=8, vocab_size=32, seed=99)
    with torch.no_grad():
        img = torch.from_numpy(inp["image_640"])
        pyr = model.vision_stem.encode_pyramid(img)
        cam = torch.from_numpy(inp["camera_params"]).unsqueeze(1)
        out_pt = model.forward_step(
            macro_e_part=torch.from_numpy(inp["macro_e_part"]),
            macro_meta=torch.from_numpy(inp["macro_meta"]),
            macro_mask=torch.from_numpy(inp["macro_mask"]),
            local_e_part=torch.from_numpy(inp["local_e_part"]),
            local_meta=torch.from_numpy(inp["local_meta"]),
            local_pos_mm=torch.from_numpy(inp["local_pos_mm"]),
            local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
            local_mask=torch.from_numpy(inp["local_mask"]),
            local_contact_types=torch.from_numpy(inp["local_contact_types"]),
            e_vocab=torch.from_numpy(inp["e_vocab"]),
            cached_pyramid=pyr,
            camera_params=cam,
            anchor_uv=None,
            mode_id=torch.from_numpy(inp["mode_id"]),
            num_loops=2,
        )
        out_ort = ort_be.forward_step(
            macro_e_part=torch.from_numpy(inp["macro_e_part"]),
            macro_meta=torch.from_numpy(inp["macro_meta"]),
            macro_mask=torch.from_numpy(inp["macro_mask"]),
            local_e_part=torch.from_numpy(inp["local_e_part"]),
            local_meta=torch.from_numpy(inp["local_meta"]),
            local_pos_mm=torch.from_numpy(inp["local_pos_mm"]),
            local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
            local_mask=torch.from_numpy(inp["local_mask"]),
            local_contact_types=torch.from_numpy(inp["local_contact_types"]),
            e_vocab=torch.from_numpy(inp["e_vocab"]),
            cached_pyramid=pyr,
            camera_params=cam,
            anchor_uv=None,
            mode_id=torch.from_numpy(inp["mode_id"]),
            num_loops=2,
        )
    assert np.max(np.abs(out_ort.actions.focus_logits.numpy() - out_pt.actions.focus_logits.numpy())) < 1e-4
    assert np.max(np.abs(out_ort.actions.vocab_logits.numpy() - out_pt.actions.vocab_logits.numpy())) < 1e-4

    # Multi-view (V=4) must fail explicitly rather than silently truncating to view 0
    mv_f40 = np.repeat(pyr.feat_40x40.numpy(), 4, axis=1)
    with pytest.raises(NotImplementedError, match="V=1"):
        ort_be.foveate_vision(
            mv_f40,
            pyr.global_tokens.numpy(),
            np.zeros((1, cfg.backbone.d_model), dtype=np.float32),
            inp["camera_params"],
            None,
        )


def test_ort_reuse_existing_invalidates_on_weight_change(tmp_path):
    """reuse_existing=True must check weight fingerprint and re-export when weights change."""
    pytest.importorskip("onnxruntime")
    cfg = Creator2Config()
    torch.manual_seed(1)
    model_a = Creator2Model(cfg).eval()
    torch.manual_seed(2)
    model_b = Creator2Model(cfg).eval()

    export_dir = tmp_path / "shared_cache"
    ORTCreator2Backend.from_model(
        model_a, export_dir, precision="fp32", reuse_existing=True, local_parts_export_len=8
    )
    be_b = ORTCreator2Backend.from_model(
        model_b, export_dir, precision="fp32", reuse_existing=True, local_parts_export_len=8
    )

    inp = make_benchmark_step_inputs(cfg, local_parts_len=8, vocab_size=16, seed=5)
    with torch.no_grad():
        out_b_pt = model_b.forward_step(
            macro_e_part=torch.from_numpy(inp["macro_e_part"]),
            macro_meta=torch.from_numpy(inp["macro_meta"]),
            macro_mask=torch.from_numpy(inp["macro_mask"]),
            local_e_part=torch.from_numpy(inp["local_e_part"]),
            local_meta=torch.from_numpy(inp["local_meta"]),
            local_pos_mm=torch.from_numpy(inp["local_pos_mm"]),
            local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
            local_mask=torch.from_numpy(inp["local_mask"]),
            local_contact_types=torch.from_numpy(inp["local_contact_types"]),
            e_vocab=torch.from_numpy(inp["e_vocab"]),
            mode_id=torch.from_numpy(inp["mode_id"]),
            num_loops=1,
        )
        out_b_ort = be_b.forward_step(
            macro_e_part=torch.from_numpy(inp["macro_e_part"]),
            macro_meta=torch.from_numpy(inp["macro_meta"]),
            macro_mask=torch.from_numpy(inp["macro_mask"]),
            local_e_part=torch.from_numpy(inp["local_e_part"]),
            local_meta=torch.from_numpy(inp["local_meta"]),
            local_pos_mm=torch.from_numpy(inp["local_pos_mm"]),
            local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
            local_mask=torch.from_numpy(inp["local_mask"]),
            local_contact_types=torch.from_numpy(inp["local_contact_types"]),
            e_vocab=torch.from_numpy(inp["e_vocab"]),
            mode_id=torch.from_numpy(inp["mode_id"]),
            num_loops=1,
        )
    assert np.allclose(out_b_ort.actions.focus_logits.numpy(), out_b_pt.actions.focus_logits.numpy(), atol=1e-4)
    assert np.allclose(out_b_ort.actions.vocab_logits.numpy(), out_b_pt.actions.vocab_logits.numpy(), atol=1e-3)


def test_ort_3d2d_lifting_and_auto_anchor_parity_all_four_conditions(tmp_path):
    """Verify PyTorch <-> ORT FP32 parity (<1e-4) across valid camera, auto/manual anchor, and trained vis_lift."""
    pytest.importorskip("onnxruntime")
    from creator_base.vision.renderer import make_lookat_camera

    torch.manual_seed(77)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()

    # Build a real valid pinhole camera viewing placed 3D parts inside [-1, 1] NDC
    cam_view = make_lookat_camera(
        eye_mm=np.array([0.0, 60.0, 180.0], dtype=np.float32),
        target_mm=np.array([0.0, 10.0, 0.0], dtype=np.float32),
        fov_deg=40.0,
        width=640,
        height=640,
    )
    cam_16 = torch.from_numpy(cam_view.params_16d()).unsqueeze(0)  # [1, 16]
    inp = make_benchmark_step_inputs(cfg, local_parts_len=8, vocab_size=32, seed=55)
    # Place parts near the scene center so projection lands cleanly inside frame
    local_pos = torch.from_numpy(inp["local_pos_mm"]) * 0.25
    local_pos[..., 1] = local_pos[..., 1].abs() + 5.0
    img = torch.from_numpy(inp["image_640"])
    manual_anc = torch.tensor([[0.15, -0.10]], dtype=torch.float32)

    def _run_pair(ort_be: ORTCreator2Backend, anc: torch.Tensor | None):
        with torch.no_grad():
            pyr = model.vision_stem.encode_pyramid(img)
            out_pt = model.forward_step(
                macro_e_part=torch.from_numpy(inp["macro_e_part"]),
                macro_meta=torch.from_numpy(inp["macro_meta"]),
                macro_mask=torch.from_numpy(inp["macro_mask"]),
                local_e_part=torch.from_numpy(inp["local_e_part"]),
                local_meta=torch.from_numpy(inp["local_meta"]),
                local_pos_mm=local_pos,
                local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
                local_mask=torch.from_numpy(inp["local_mask"]),
                local_contact_types=torch.from_numpy(inp["local_contact_types"]),
                e_vocab=torch.from_numpy(inp["e_vocab"]),
                cached_pyramid=pyr,
                camera_params=cam_16.unsqueeze(1),
                anchor_uv=anc,
                mode_id=torch.from_numpy(inp["mode_id"]),
                num_loops=2,
            )
            out_ort = ort_be.forward_step(
                macro_e_part=torch.from_numpy(inp["macro_e_part"]),
                macro_meta=torch.from_numpy(inp["macro_meta"]),
                macro_mask=torch.from_numpy(inp["macro_mask"]),
                local_e_part=torch.from_numpy(inp["local_e_part"]),
                local_meta=torch.from_numpy(inp["local_meta"]),
                local_pos_mm=local_pos,
                local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
                local_mask=torch.from_numpy(inp["local_mask"]),
                local_contact_types=torch.from_numpy(inp["local_contact_types"]),
                e_vocab=torch.from_numpy(inp["e_vocab"]),
                cached_pyramid=pyr,
                camera_params=cam_16.unsqueeze(1),
                anchor_uv=anc,
                mode_id=torch.from_numpy(inp["mode_id"]),
                num_loops=2,
            )
        return out_pt, out_ort

    # Conditions 1 & 2: zero-init vis_lift_proj with manual anchor and auto frontier anchor
    ort_zero = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_zero", precision="fp32", provider="cpu", local_parts_export_len=8
    )
    pt_z_man, ort_z_man = _run_pair(ort_zero, manual_anc)
    pt_z_auto, ort_z_auto = _run_pair(ort_zero, None)
    assert float(np.max(np.abs(ort_z_man.actions.vocab_logits.numpy() - pt_z_man.actions.vocab_logits.numpy()))) < 1e-4
    assert float(np.max(np.abs(ort_z_auto.actions.vocab_logits.numpy() - pt_z_auto.actions.vocab_logits.numpy()))) < 1e-4

    # Conditions 3 & 4: simulate trained non-zero vis_lift_proj weights (manual & auto anchor)
    with torch.no_grad():
        torch.manual_seed(321)
        model.backbone.vis_lift_proj.weight.normal_(0.0, 0.05)
        model.backbone.vis_lift_proj.bias.normal_(0.0, 0.01)
    ort_trained = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_trained", precision="fp32", provider="cpu", local_parts_export_len=8
    )
    pt_t_man, ort_t_man = _run_pair(ort_trained, manual_anc)
    pt_t_auto, ort_t_auto = _run_pair(ort_trained, None)
    # Confirm non-zero vis_lift_proj actually changes vocab_logits significantly
    assert float(np.max(np.abs(pt_t_auto.actions.vocab_logits.numpy() - pt_z_auto.actions.vocab_logits.numpy()))) > 1e-2
    # And ORT matches PyTorch strictly to < 1e-4 across BOTH manual and auto anchor!
    assert float(np.max(np.abs(ort_t_man.actions.vocab_logits.numpy() - pt_t_man.actions.vocab_logits.numpy()))) < 1e-4
    assert float(np.max(np.abs(ort_t_auto.actions.vocab_logits.numpy() - pt_t_auto.actions.vocab_logits.numpy()))) < 1e-4
    assert float(np.max(np.abs(ort_t_auto.actions.focus_logits.numpy() - pt_t_auto.actions.focus_logits.numpy()))) < 1e-4
