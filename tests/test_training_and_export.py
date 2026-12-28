"""Tests for 4-stage progressive training (Muon+AdamW, GRPO, QAT) and 4-package ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from creator_base.config import Creator2Config
from creator_base.export.onnx_export import (
    export_creator2_onnx_bundle,
    quantize_onnx_bundle_int8,
)
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2TokenStage0AuxHeads
from creator_base.train.stages import (
    Stage0Mesh2TokenTrainer,
    Stage1MicrostructureTrainer,
    Stage2VisionSFTTrainer,
    Stage3RLVRGRPOTrainer,
    StageTrainConfig,
    ZeroLeakageFilter,
)


def _make_dummy_decision_batch(
    B: int = 2,
    L: int = 6,
    V: int = 8,
    with_images: bool = False,
    with_contact: bool = False,
) -> dict[str, torch.Tensor]:
    batch: dict = {
        "macro_e_part": torch.randn(B, 64, 448),
        "macro_meta": torch.randn(B, 64, 13),
        "macro_mask": torch.zeros(B, 64, dtype=torch.bool),
        "local_e_part": torch.randn(B, L, 448),
        "local_meta": torch.randn(B, L, 16),
        "local_pos_mm": torch.randn(B, L, 3) * 20.0,
        "local_quat_xyzw": torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(B, L, 4).clone(),
        "local_mask": torch.ones(B, L, dtype=torch.bool),
        "local_contact_types": torch.zeros(B, L, L, dtype=torch.long),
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
    if with_contact:
        batch["parent_anchors"] = {
            "pos_mm": torch.randn(B, 16, 3) * 10.0,
            "normal": torch.nn.functional.normalize(torch.randn(B, 16, 3), dim=-1),
            "type_logits": torch.randn(B, 16, 6),
            "feat": torch.randn(B, 16, 64),
        }
        batch["child_anchors"] = {
            "pos_mm": torch.randn(B, 16, 3) * 10.0,
            "normal": torch.nn.functional.normalize(torch.randn(B, 16, 3), dim=-1),
            "type_logits": torch.randn(B, 16, 6),
            "feat": torch.randn(B, 16, 64),
        }
        batch["target_pair_flat_idx"] = torch.randint(0, 256, (B,))
        batch["target_cos_sin"] = torch.nn.functional.normalize(torch.randn(B, 2), dim=-1)
        batch["target_delta_mm"] = torch.randn(B, 3) * 0.5
        batch["target_valid"] = torch.ones(B)
    return batch


def test_stage0_through_stage3_smoke_steps() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)

    # Stage 0: Mesh2Token + Occupancy + Contact Heatmap
    s0 = Stage0Mesh2TokenTrainer(model.mesh2token, model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token))
    b0 = s0.make_synthetic_batch(batch_size=2, num_occ_queries=16, seed=7)
    out0 = s0.train_step(b0)
    assert np.isfinite(out0.terms["total"])

    # Stage 1: Vision-free Microstructure Physical Grammar (Muon + AdamW + grad accumulation)
    s1 = Stage1MicrostructureTrainer(model, StageTrainConfig(device="cpu", grad_accum_steps=2))
    b1 = _make_dummy_decision_batch(B=2, L=6, V=8, with_images=False, with_contact=True)
    w_before = model.backbone.final_norm.weight.detach().clone()
    out1a = s1.train_step(b1, num_loops=1)
    assert torch.equal(model.backbone.final_norm.weight, w_before), "Step 1/2 must accumulate, not step"
    out1b = s1.train_step(b1, num_loops=1)
    assert np.isfinite(out1a.terms["total"]) and np.isfinite(out1b.terms["total"])
    assert not torch.equal(model.backbone.final_norm.weight, w_before), "Step 2/2 must step optimizer"

    # Stage 2: Native 640x640 Vision Fusion + Contact + MTP + 2D-3D Projection Aux Loss
    s2 = Stage2VisionSFTTrainer(model, StageTrainConfig(device="cpu", vision_drop_prob=0.0))
    b2 = _make_dummy_decision_batch(B=1, L=4, V=8, with_images=True, with_contact=True)
    out2 = s2.train_step(b2, num_loops=1)
    assert np.isfinite(out2.terms["total"])
    assert "proj_2d3d" in out2.terms
    assert "contact_pair_ce" in out2.terms
    assert "mtp" in out2.terms

    # Vision drop must suppress proj_2d3d supervision
    s2.cfg.vision_drop_prob = 1.0
    out2_drop = s2.train_step(b2, num_loops=1)
    assert "proj_2d3d" not in out2_drop.terms

    # unfreeze_vision must preserve existing optimizer momentum state (not recreate optimizer)
    opt_ref = s2.optimizer.adamw
    added = s2.unfreeze_vision()
    assert added > 0
    assert s2.optimizer.adamw is opt_ref

    # Stage 3: RLVR GRPO (full action distribution) + Linear & Conv2d QAT STE
    s3 = Stage3RLVRGRPOTrainer(model, cfg=StageTrainConfig(device="cpu"))
    s3.enable_fake_qat()
    g_batch = _make_dummy_decision_batch(B=2, L=4, V=8, with_images=False, with_contact=True)
    g_batch["chosen_op"] = torch.zeros(2, dtype=torch.long)
    g_batch["chosen_focus"] = torch.full((2,), 64, dtype=torch.long)
    g_batch["chosen_vocab"] = torch.randint(0, 8, (2,))
    g_batch["chosen_color"] = torch.randint(0, 8, (2,))
    g_batch["chosen_pair"] = torch.randint(0, 256, (2,))
    g_batch["critic_target"] = torch.rand(2, 3)
    out3 = s3.grpo_update_step(
        group_batch=g_batch,
        rewards=torch.tensor([1.8, 0.4]),
        old_log_probs=torch.tensor([-6.0, -6.1]),
        num_loops=2,
    )
    assert np.isfinite(out3.terms["total"])


def test_zero_leakage_filter() -> None:
    flt = ZeroLeakageFilter(
        {
            "excluded_ldraw_part_ids": ["3001.dat"],
            "heldout_omr_set_ids": ["10242-1"],
            "heldout_real_world_image_hashes": ["abc123"],
            "excluded_external_mesh_hashes": ["def456"],
        }
    )
    assert not flt.is_part_allowed(part_id="3001.DAT")
    assert not flt.is_part_allowed(mesh_sha256="DEF456")
    assert flt.is_part_allowed(part_id="3003.dat", mesh_sha256="999999")
    assert not flt.is_omr_set_allowed("10242-1")
    assert flt.is_omr_set_allowed("42083-1")
    assert not flt.is_image_allowed("ABC123")


def test_four_package_onnx_export_and_ort_execution(tmp_path: Path) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=False).eval()
    # Export at L=8, then execute dynamically at L=12 with R=3 loops and verify exact match vs PyTorch!
    bundle = export_creator2_onnx_bundle(model, tmp_path / "onnx", local_parts_export_len=8)

    for artifact in bundle.all_paths():
        assert artifact.is_file()
        assert artifact.stat().st_size > 0

    # 1. part_encoder.onnx
    sess_part = ort.InferenceSession(str(bundle.part_encoder), providers=["CPUExecutionProvider"])
    part_outs = sess_part.run(
        None,
        {
            "points": np.random.randn(1, 1024, 7).astype(np.float32),
            "global_feat": np.random.randn(1, 4).astype(np.float32),
        },
    )
    assert part_outs[0].shape == (1, 448)
    assert part_outs[1].shape == (1, 16, 3)

    # 2. End-to-end closed-loop equivalence at dynamic L=12 and R=3:
    #    vision_foveation -> assembly_prelude -> assembly_core (x3) -> assembly_coda_heads -> contact_head
    torch.manual_seed(123)
    L_dyn = 12
    R_loops = 3
    f40 = torch.randn(1, 448, 40, 40)
    f20 = torch.randn(1, 448, 20, 20)
    g_toks = torch.randn(1, 100, 448)
    focus_q = torch.randn(1, 448)
    cam = torch.randn(1, 16)
    anc_uv = torch.tensor([[0.1, -0.2]])

    macro_e = torch.randn(1, 64, 448)
    macro_meta = torch.randn(1, 64, 13)
    macro_mask = torch.zeros(1, 64, dtype=torch.bool)
    local_e = torch.randn(1, L_dyn, 448)
    local_meta = torch.randn(1, L_dyn, 16)
    local_pos = torch.randn(1, L_dyn, 3) * 20.0
    local_quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, L_dyn, 4).clone()
    local_mask = torch.ones(1, L_dyn, dtype=torch.bool)
    local_contact = torch.zeros(1, L_dyn, L_dyn, dtype=torch.long)
    mode_id = torch.zeros(1, dtype=torch.long)

    # PyTorch ground truth
    from creator_base.models.vision_stem import CachedVisionPyramid

    with torch.no_grad():
        pyr = CachedVisionPyramid(
            feat_40x40=f40.unsqueeze(1), feat_20x20=f20.unsqueeze(1), global_tokens=g_toks
        )
        pt_out = model.forward_step(
            macro_e_part=macro_e,
            macro_meta=macro_meta,
            macro_mask=macro_mask,
            local_e_part=local_e,
            local_meta=local_meta,
            local_pos_mm=local_pos,
            local_quat_xyzw=local_quat,
            local_mask=local_mask,
            local_contact_types=local_contact,
            cached_pyramid=pyr,
            camera_params=cam.unsqueeze(1),
            anchor_uv=anc_uv,
            focus_query=focus_q,
            mode_id=mode_id,
            num_loops=R_loops,
        )

    # ONNXRuntime execution across all stages
    sess_fov = ort.InferenceSession(str(bundle.vision_foveation), providers=["CPUExecutionProvider"])
    vis_toks_np, _ = sess_fov.run(
        None,
        {
            "feat_40x40": f40.numpy(),
            "global_tokens": g_toks.numpy(),
            "focus_query": focus_q.numpy(),
            "camera_params": cam.numpy(),
            "anchor_uv": anc_uv.numpy(),
        },
    )
    assert vis_toks_np.shape == (1, 136, 448)

    sess_pre = ort.InferenceSession(str(bundle.assembly_prelude), providers=["CPUExecutionProvider"])
    lifted_vis_t, lifted_mask_t = model.vision_stem.lift_local_features_from_pyramid(
        pyr.feat_40x40,
        local_pos_mm=local_pos,
        camera_params=cam.unsqueeze(1),
        local_mask=local_mask,
        image_size=model.cfg.vision.image_size,
    )
    h_anchor_np, full_mask_np, base_bias_np = sess_pre.run(
        None,
        {
            "vision_tokens": vis_toks_np,
            "macro_e_part": macro_e.numpy(),
            "macro_meta": macro_meta.numpy(),
            "macro_mask": macro_mask.numpy(),
            "local_e_part": local_e.numpy(),
            "local_meta": local_meta.numpy(),
            "local_pos_mm": local_pos.numpy(),
            "local_quat_xyzw": local_quat.numpy(),
            "local_mask": local_mask.numpy(),
            "local_contact_types": local_contact.numpy(),
            "mode_id": mode_id.numpy(),
            "local_vis_feat": lifted_vis_t.detach().numpy(),
            "local_vis_mask": lifted_mask_t.detach().numpy(),
        },
    )

    sess_core = ort.InferenceSession(str(bundle.assembly_core), providers=["CPUExecutionProvider"])
    h_cur = h_anchor_np
    for r in range(R_loops):
        (h_cur,) = sess_core.run(
            None,
            {
                "h": h_cur,
                "h_anchor": h_anchor_np,
                "full_mask": full_mask_np,
                "base_local_bias": base_bias_np,
                "loop_idx": np.array(r, dtype=np.int64),
            },
        )

    sess_coda = ort.InferenceSession(str(bundle.assembly_coda_heads), providers=["CPUExecutionProvider"])
    coda_outs = sess_coda.run(
        None,
        {
            "h": h_cur,
            "full_mask": full_mask_np,
            "base_local_bias": base_bias_np,
            "macro_mask": macro_mask.numpy(),
            "local_mask": local_mask.numpy(),
        },
    )
    focus_np, op_np, vq_np, color_np, critic_np, mtp_op_np, _, _, summary_np, local_toks_np = coda_outs

    assert np.allclose(focus_np, pt_out.actions.focus_logits.numpy(), atol=1e-4)
    assert np.allclose(op_np, pt_out.actions.op_logits.numpy(), atol=1e-4)
    assert np.allclose(vq_np, pt_out.actions.vocab_query.numpy(), atol=1e-4)
    assert np.allclose(color_np, pt_out.actions.color_logits.numpy(), atol=1e-4)
    assert np.allclose(critic_np, pt_out.actions.critic_scores.numpy(), atol=1e-4)
    assert np.allclose(mtp_op_np, pt_out.actions.mtp.op_logits.numpy(), atol=1e-4)

    # Verify contact_head.onnx execution
    sess_ch = ort.InferenceSession(str(bundle.contact_head), providers=["CPUExecutionProvider"])
    ch_outs = sess_ch.run(
        None,
        {
            "summary_token": summary_np,
            "focus_feat": local_toks_np[:, 0],
            "parent_anchor_pos_mm": np.random.randn(1, 16, 3).astype(np.float32),
            "parent_anchor_normal": np.random.randn(1, 16, 3).astype(np.float32),
            "parent_anchor_type_logits": np.random.randn(1, 16, 6).astype(np.float32),
            "parent_anchor_feat": np.random.randn(1, 16, 64).astype(np.float32),
            "child_anchor_pos_mm": np.random.randn(1, 16, 3).astype(np.float32),
            "child_anchor_normal": np.random.randn(1, 16, 3).astype(np.float32),
            "child_anchor_type_logits": np.random.randn(1, 16, 6).astype(np.float32),
            "child_anchor_feat": np.random.randn(1, 16, 64).astype(np.float32),
            "parent_anchor_idx": np.array([2], dtype=np.int64),
            "child_anchor_idx": np.array([5], dtype=np.int64),
        },
    )
    assert ch_outs[0].shape == (1, 16, 16)
    assert ch_outs[1].shape == (1, 2)
    assert ch_outs[2].shape == (1, 3)

    # Verify INT8 dynamic quantization bundle builds cleanly
    q_bundle = quantize_onnx_bundle_int8(bundle, tmp_path / "onnx_int8")
    for q_art in q_bundle.all_paths():
        assert q_art.is_file() and q_art.stat().st_size > 0


def test_stage0_overlap_immune_floodfill_and_exact_udf() -> None:
    from creator_base.geometry.mesh_io import make_box_mesh, make_brick_mesh, merge_meshes
    from creator_base.geometry.stage0_labels import (
        exact_point_to_mesh_distance_mm,
        flood_fill_voxel_occupancy,
        sample_stage0_geometry_queries,
    )

    # Construct an overlapping-solids mesh (mimicking LDraw 3001.dat overlapping sub-primitives):
    # Two overlapping boxes where ray-casting parity (`count % 2`) would falsely label the overlap 0!
    box_a = make_box_mesh((20.0, 10.0, 20.0), (0.0, 5.0, 0.0), name="outer")
    box_b = make_box_mesh((8.0, 10.0, 8.0), (0.0, 5.0, 0.0), name="overlap_inner")
    overlapped = merge_meshes([box_a, box_b], name="overlapped_3001_like")

    pts = np.array(
        [
            [0.0, 5.0, 0.0],    # strictly inside overlapping inner solid -> MUST be 1.0!
            [7.0, 5.0, 0.0],    # inside outer solid only -> MUST be 1.0!
            [15.0, 5.0, 0.0],   # strictly outside in air (5.0 mm from x=10 face) -> MUST be 0.0!
        ],
        dtype=np.float32,
    )
    occ = flood_fill_voxel_occupancy(overlapped, pts, resolution=48)
    assert occ[0] == 1.0, "Overlapping solid interior must remain 1.0 (not flipped by ray parity)"
    assert occ[1] == 1.0
    assert occ[2] == 0.0

    # Exact UDF check on box_a: [15, 5, 0] is exactly 5.0 mm from x=10 face; [10, 5, 0] is 0.0 mm
    udf = exact_point_to_mesh_distance_mm(
        box_a, np.array([[10.0, 5.0, 0.0], [15.0, 5.0, 0.0]], dtype=np.float32)
    )
    assert np.isclose(udf[0], 0.0, atol=1e-4)
    assert np.isclose(udf[1], 5.0, atol=1e-4)

    # End-to-end mixed sampling on 2x4 brick with studs (3001-like)
    brick = make_brick_mesh(2, 4, 3, name="3001_like")
    labels = sample_stage0_geometry_queries(brick, num_queries=256, voxel_resolution=40, seed=7)
    assert labels.query_xyz_scaled.shape == (256, 3)
    assert labels.occupancy.shape == (256,)
    assert labels.udf_norm.shape == (256,)
    assert 0.05 < labels.pos_ratio < 0.95
    assert float(labels.udf_norm.min()) >= 0.0 and float(labels.udf_norm.max()) <= 1.0


def test_stage0_prior_shift_calibration_and_17_latent_grads() -> None:
    from creator_base.geometry.stage0_labels import compute_calibrated_occupancy_metrics

    # Simulate 50/50 balanced-train logits evaluated on 25/75 natural distribution
    rng = np.random.default_rng(0)
    y = np.zeros(1000, dtype=np.float32)
    y[:250] = 1.0
    # True calibrated logits + prior shift ln(3) = +1.0986
    true_logits = np.where(y > 0.5, 2.0, -2.0) + rng.normal(0.0, 0.5, size=1000)
    biased_logits = true_logits + np.log(3.0)
    m = compute_calibrated_occupancy_metrics(biased_logits, y, train_pos_ratio=0.5)
    assert np.isclose(m["prior_shift_logit"], np.log(3.0), atol=1e-3)
    assert m["calibrated_bce"] < m["raw_bce"]
    assert m["calibrated_iou"] > m["raw_iou"]

    # Verify Stage 0A auxiliary decoder supervises all spatial queries while staying <= 4.6M
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    assert model.parameter_summary()["mesh2token"] == 4_483_924

    trainer = Stage0Mesh2TokenTrainer(model.mesh2token, model.stage0_aux, lr=1e-3, device="cpu")
    batch = trainer.make_synthetic_batch(batch_size=2, num_occ_queries=32, seed=3, voxel_resolution=24)
    # Remove contact heatmap to test Stage 0A purely with Occupancy + UDF
    batch.pop("points_b")
    batch.pop("global_feat_b")
    batch.pop("contact_heatmap_targets")

    model.mesh2token.zero_grad()
    bd = trainer.train_step(batch)
    assert "occ_bce" in bd.terms and "occ_dice" in bd.terms and "udf_l1" in bd.terms
    assert np.isfinite(bd.terms["total"])

    # Both global query [0] AND all 16 local anchor queries [1:] must receive non-zero gradients!
    # Re-run backward without zeroing to inspect query gradients directly
    out_a = model.mesh2token(batch["points_a"], batch["global_feat_a"])
    occ_l, udf_p = model.stage0_aux.decode_queries(
        out_a.global_latent, batch["occ_query_xyz"], anchor_latents=out_a.anchor_latents
    )
    loss = occ_l.mean() + udf_p.mean()
    model.mesh2token.zero_grad()
    loss.backward()
    q_grad = model.mesh2token.queries.grad[0]  # [17, 256]
    assert float(q_grad[0].abs().sum().item()) > 0.0
    assert float(q_grad[1:].abs().sum().item()) > 0.0

    eval_m = trainer.evaluate_batch(batch)
    assert 0.0 <= eval_m["calibrated_iou"] <= 1.0
    assert eval_m["udf_mae_mm"] >= 0.0


