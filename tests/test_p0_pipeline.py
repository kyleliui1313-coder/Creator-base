"""Comprehensive P0 verification tests: pose-free compatibility, 4-tier zero-leakage eval,
validation threshold sweep, exact inverse kinematics, Stage 1 hard-negative masking, and e_part retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from creator_base.config import Creator2Config
from creator_base.geometry.kinematics import (
    contact_manifold_to_world_pose,
    normalize_quat_np,
    world_pose_to_contact_manifold,
)
from creator_base.geometry.mesh_io import make_brick_mesh, sample_part_surface
from creator_base.geometry.stage0b_anchors import ROLE_TO_ID, extract_mesh_geometric_anchors
from creator_base.geometry.stage0b_contacts import build_pose_free_compatibility_targets
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2TokenStage0AuxHeads
from creator_base.train.omr_steps import (
    LocalStep,
    ldraw_color_to_semantic_role,
    make_hard_negative_step_batch,
    step_batch,
)
from creator_base.train.stage0b import (
    Stage0BConfig,
    Stage0BContactTrainer,
    Stage0BDataset,
    prepare_stage0b_dataset,
    sweep_contact_threshold,
)
from creator_base.train.stages import Stage1MicrostructureTrainer, StageTrainConfig
from creator_base.vocab.dynamic_vocab import DynamicPartVocab
from creator_base.context.multiscale_window import AssemblyPartState


def test_pose_free_compatibility_symmetry_and_three_state_mask() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    # Mesh2Token inference budget MUST remain completely unchanged (0 extra inference params)
    summary = model.parameter_summary()
    assert summary["mesh2token"] == 4_241_357
    assert summary["total_inference"] <= 40_000_000

    aux = model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    pts_a = torch.randn(2, 1024, 7)
    pts_b = torch.randn(2, 1024, 7)
    gf_a = torch.randn(2, 4)
    gf_b = torch.randn(2, 4)
    out_a = model.mesh2token(pts_a, gf_a)
    out_b = model.mesh2token(pts_b, gf_b)

    c_ab = aux.predict_compatibility_heatmap(out_a, out_b)
    c_ba = aux.predict_compatibility_heatmap(out_b, out_a)
    assert c_ab.shape == (2, 16, 16)
    assert torch.allclose(c_ab, c_ba.transpose(-2, -1), atol=1e-5)

    # Three-state target check
    ra = np.array([ROLE_TO_ID["stud"], ROLE_TO_ID["smooth_outer"], ROLE_TO_ID["flat_face"]], dtype=np.int64)
    va = np.array([True, True, False], dtype=bool)
    rb = np.array([ROLE_TO_ID["tube_hole"], ROLE_TO_ID["stud"], ROLE_TO_ID["axle_hinge"]], dtype=np.int64)
    vb = np.array([True, True, True], dtype=bool)
    tgt, msk = build_pose_free_compatibility_targets(ra, va, rb, vb)
    # stud <-> tube_hole -> positive (1, mask=1)
    assert tgt[0, 0] == 1.0 and msk[0, 0] == 1.0
    # stud <-> stud -> explicit negative (0, mask=1)
    assert tgt[0, 1] == 0.0 and msk[0, 1] == 1.0
    # smooth_outer <-> anything -> explicit negative (0, mask=1)
    assert tgt[1, 0] == 0.0 and msk[1, 0] == 1.0
    # padded slot (va[2] == False) -> ignored (mask=0)
    assert np.all(msk[2, :] == 0.0)


def test_world_pose_to_contact_manifold_exact_roundtrip() -> None:
    rng = np.random.default_rng(123)
    for _ in range(10):
        p_pos = rng.uniform(-50.0, 50.0, size=3).astype(np.float32)
        p_quat = normalize_quat_np(rng.normal(size=4))
        p_anc_pos = rng.uniform(-12.0, 12.0, size=3).astype(np.float32)
        p_anc_n = rng.normal(size=3)
        p_anc_n = (p_anc_n / np.linalg.norm(p_anc_n)).astype(np.float32)

        c_anc_pos = rng.uniform(-12.0, 12.0, size=3).astype(np.float32)
        c_anc_n = rng.normal(size=3)
        c_anc_n = (c_anc_n / np.linalg.norm(c_anc_n)).astype(np.float32)

        theta = float(rng.uniform(-np.pi, np.pi))
        delta = rng.uniform(-1.5, 1.5, size=3).astype(np.float32)

        c_pos, c_quat, _ = contact_manifold_to_world_pose(
            p_pos, p_quat, p_anc_pos, p_anc_n, c_anc_pos, c_anc_n,
            np.cos(theta), np.sin(theta), delta,
        )
        rec_cs, rec_delta = world_pose_to_contact_manifold(
            p_pos, p_quat, p_anc_pos, p_anc_n, c_pos, c_quat, c_anc_pos, c_anc_n
        )
        assert np.allclose(rec_cs, np.array([np.cos(theta), np.sin(theta)]), atol=1e-4)
        assert np.allclose(rec_delta, delta, atol=1e-4)

        c_pos2, c_quat2, _ = contact_manifold_to_world_pose(
            p_pos, p_quat, p_anc_pos, p_anc_n, c_anc_pos, c_anc_n,
            float(rec_cs[0]), float(rec_cs[1]), rec_delta,
        )
        assert np.allclose(c_pos2, c_pos, atol=1e-4)
        assert abs(float(np.dot(c_quat2, c_quat))) > 0.99999


def test_stage1_full_action_supervision_and_hard_negative_masking() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=False)
    vocab = DynamicPartVocab(model.mesh2token)
    m_base = make_brick_mesh(2, 4, 3, name="3001.dat")
    m_top = make_brick_mesh(2, 2, 3, name="3003.dat")
    e_base = vocab.register_mesh("3001.dat", m_base)
    e_top = vocab.register_mesh("3003.dat", m_top)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab)

    anc_base = extract_mesh_geometric_anchors(m_base)
    anc_top = extract_mesh_geometric_anchors(m_top)
    cache = {
        "3001.dat": {
            "anchor_pos_mm": anc_base.pos_mm,
            "anchor_normal": anc_base.normal,
            "anchor_type": anc_base.role_ids,
            "anchor_valid": anc_base.valid_mask,
        },
        "3003.dat": {
            "anchor_pos_mm": anc_top.pos_mm,
            "anchor_normal": anc_top.normal,
            "anchor_type": anc_top.role_ids,
            "anchor_valid": anc_top.valid_mask,
        },
    }
    stud_idx = int(np.flatnonzero(anc_base.valid_mask & (anc_base.role_ids == ROLE_TO_ID["stud"]))[0])
    hole_idx = int(np.flatnonzero(anc_top.valid_mask & (anc_top.role_ids == ROLE_TO_ID["tube_hole"]))[0])

    parent_st = AssemblyPartState(
        instance_id=0, part_id="3001.dat", vocab_index=e_base.vocab_index,
        pos_mm=np.array([0.0, 4.8, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=e_base.bbox_size_mm, step_placed=0,
    )
    child_st = AssemblyPartState(
        instance_id=1, part_id="3003.dat", vocab_index=e_top.vocab_index,
        pos_mm=np.array([0.0, 14.4, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=e_top.bbox_size_mm,
        color_role=ldraw_color_to_semantic_role(47),  # glass
        step_placed=1,
    )
    step = LocalStep("syn", [parent_st], 0, child_st, (stud_idx, hole_idx), color_id=47, color_role=4)

    pos_batch = step_batch(step, cache, engine)
    for key in (
        "parent_anchor_idx",
        "child_anchor_idx",
        "target_cos_sin",
        "target_delta_mm",
        "target_valid",
        "target_color_role",
    ):
        assert key in pos_batch
    assert float(pos_batch["target_valid"][0].item()) == 1.0
    assert int(pos_batch["target_color_role"][0].item()) == 4

    trainer = Stage1MicrostructureTrainer(model, StageTrainConfig(device="cpu"))
    bd_pos = trainer.train_step(pos_batch, num_loops=1)
    for k in ("focus_ce", "op_ce", "vocab_ce", "color_ce", "contact_pair_ce", "angle_cos", "delta_l1", "p_valid_bce"):
        assert k in bd_pos.terms and np.isfinite(bd_pos.terms[k])

    # Verify valid_head explicitly responds to candidate_cos_sin & candidate_delta_mm
    # (no contradictory identical-input supervision for wrong_angle / wrong_offset!)
    model.eval()
    with torch.no_grad():
        def _run_valid_logit(b: dict) -> float:
            out = model.forward_step(
                macro_e_part=b["macro_e_part"],
                macro_meta=b["macro_meta"],
                macro_mask=b["macro_mask"],
                local_e_part=b["local_e_part"],
                local_meta=b["local_meta"],
                local_pos_mm=b["local_pos_mm"],
                local_quat_xyzw=b["local_quat_xyzw"],
                local_mask=b["local_mask"],
                local_contact_types=b["local_contact_types"],
                e_vocab=b["e_vocab"],
                num_loops=1,
                focus_index=b["target_focus_idx"],
                parent_anchors=b["parent_anchors"],
                child_anchors=b["child_anchors"],
                parent_anchor_idx=b["parent_anchor_idx"],
                child_anchor_idx=b["child_anchor_idx"],
                candidate_cos_sin=b["candidate_cos_sin"],
                candidate_delta_mm=b["candidate_delta_mm"],
            )
            return float(out.actions.contact.p_valid_logit[0].item())

        pos_logit = _run_valid_logit(pos_batch)
        neg_ang = make_hard_negative_step_batch(step, cache, engine, kind="wrong_angle", seed=7, verify=False)
        neg_off = make_hard_negative_step_batch(step, cache, engine, kind="wrong_offset", seed=7, verify=False)
        neg_part = make_hard_negative_step_batch(step, cache, engine, kind="wrong_part", seed=7, verify=False)
        assert neg_ang is not None and neg_off is not None and neg_part is not None
        assert abs(_run_valid_logit(neg_ang) - pos_logit) > 1e-6, "valid_head must depend on candidate_cos_sin"
        assert abs(_run_valid_logit(neg_off) - pos_logit) > 1e-6, "valid_head must depend on candidate_delta_mm"
        # wrong_part MUST swap to a genuinely different child part & child_anchors
        assert int(neg_part["target_vocab_idx"][0].item()) != int(pos_batch["target_vocab_idx"][0].item())
        assert not torch.allclose(neg_part["child_anchors"]["pos_mm"], pos_batch["child_anchors"]["pos_mm"])

    # Hard negative MUST train ONLY p_valid_bce, never pulling pose/action heads toward invalid poses!
    for neg_kind in ("wrong_anchor", "wrong_angle", "wrong_offset", "wrong_part"):
        neg_batch = make_hard_negative_step_batch(step, cache, engine, kind=neg_kind, seed=7, verify=False)
        assert neg_batch is not None
        assert float(neg_batch["target_valid"][0].item()) == 0.0
        bd_neg = trainer.train_step(neg_batch, num_loops=1)
        assert "p_valid_bce" in bd_neg.terms and np.isfinite(bd_neg.terms["p_valid_bce"])
        assert "focus_ce" not in bd_neg.terms
        assert "contact_pair_ce" not in bd_neg.terms
        assert "angle_cos" not in bd_neg.terms

    # PhysicsVerifier-backed wrong_offset (penetrating -2mm) must be verified invalid
    verified_neg_off = make_hard_negative_step_batch(step, cache, engine, kind="wrong_offset", seed=7, verify=True)
    assert verified_neg_off is not None and float(verified_neg_off["target_valid"][0].item()) == 0.0


def _write_multi_part_ldraw_lib(root: Path) -> Path:
    """Create a 4-part LDraw library (3001, 3003, 3004, 3005) to test cross-stage leakage & 4-tier eval."""
    p_dir = root / "p"
    parts_dir = root / "parts"
    p_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    (p_dir / "stud.dat").write_text(
        "\n".join(
            [
                "0 Stud",
                "4 16 -6 -4 -6  6 -4 -6  6 -4 6  -6 -4 6",
                "4 16 -6 0 -6  6 0 -6  6 -4 -6  -6 -4 -6",
                "4 16 6 0 -6  6 0 6  6 -4 6  6 -4 -6",
                "4 16 6 0 6  -6 0 6  -6 -4 6  -6 -4 6",
                "4 16 -6 0 6  -6 0 -6  -6 -4 -6  -6 -4 6",
            ]
        ),
        encoding="utf-8",
    )
    for pid, half_x in (("3001", 20), ("3003", 20), ("3004", 20), ("3005", 10)):
        half_z = 20 if pid != "3005" else 10
        stud_lines = (
            [f"1 16 {sx} 0 {sz}  1 0 0  0 1 0  0 0 1  stud.dat" for sx in (-10, 10) for sz in (-10, 10)]
            if pid != "3005"
            else ["1 16 0 0 0  1 0 0  0 1 0  0 0 1  stud.dat"]
        )
        (parts_dir / f"{pid}.dat").write_text(
            "\n".join(
                [
                    f"0 Brick {pid}",
                    f"4 16 {-half_x} 0 {-half_z}  {half_x} 0 {-half_z}  {half_x} 0 {half_z}  {-half_x} 0 {half_z}",
                    f"4 16 {-half_x} 24 {half_z}  {half_x} 24 {half_z}  {half_x} 24 {-half_z}  {-half_x} 24 {-half_z}",
                    f"4 16 {-half_x} 0 {-half_z}  {-half_x} 24 {-half_z}  {half_x} 24 {-half_z}  {half_x} 0 {-half_z}",
                    f"4 16 {half_x} 0 {-half_z}  {half_x} 24 {-half_z}  {half_x} 24 {half_z}  {half_x} 0 {half_z}",
                    f"4 16 {half_x} 0 {half_z}  {half_x} 24 {half_z}  {-half_x} 24 {half_z}  {-half_x} 0 {half_z}",
                    f"4 16 {-half_x} 0 {half_z}  {-half_x} 24 {half_z}  {-half_x} 24 {-half_z}  {-half_x} 0 {-half_z}",
                    *stud_lines,
                ]
            ),
            encoding="utf-8",
        )
    return root


def test_stage0b_zero_cross_stage_leakage_4tier_eval_and_threshold_sweep(tmp_path: Path) -> None:
    from creator_base.train.stage0b import repartition_stage0b_cache

    # 1) Threshold sweep recovers calibrated optimal F1 on positively shifted logits (pos_weight=64 effect)
    rng = np.random.default_rng(42)
    y = np.zeros(2000, dtype=np.float32)
    y[:40] = 1.0
    logits = np.where(y > 0.5, 5.5, 1.5) + rng.normal(0.0, 0.8, size=2000)
    cal = sweep_contact_threshold(logits, y)
    raw_tp = float(np.sum((logits >= 0.0) & (y > 0.5)))
    raw_fp = float(np.sum((logits >= 0.0) & (y <= 0.5)))
    raw_fn = float(np.sum((logits < 0.0) & (y > 0.5)))
    raw_f1 = 2.0 * raw_tp / max(2.0 * raw_tp + raw_fp + raw_fn, 1.0)
    assert cal["best_threshold"] > 1.5
    assert cal["best_f1"] > raw_f1 + 0.5

    # 2) Strict set-disjointness + cross-stage zero leakage + content dedup + repartition helper
    lib = _write_multi_part_ldraw_lib(tmp_path / "ldraw")
    omr = tmp_path / "omr"
    omr.mkdir()

    set_content_a = "\n".join(
        [
            "1 4 0 0 0    1 0 0 0 1 0 0 0 1 3001.dat",
            "1 4 0 -24 0  1 0 0 0 1 0 0 0 1 3003.dat",
        ]
    )
    (omr / "1001-1.ldr").write_text(set_content_a, encoding="utf-8")
    (omr / "1002-1.ldr").write_text(set_content_a, encoding="utf-8")  # exact content duplicate!
    # Every assembly includes a Stage 0A heldout part (3005) alongside known parts to stress-test
    # strict set disjointness (train sets with 3005 must DROP those pairs, NEVER leak sets into test!)
    for idx in range(3, 10):
        (omr / f"100{idx}-1.ldr").write_text(
            "\n".join(
                [
                    "1 4 0 0 0      1 0 0 0 1 0 0 0 1 3001.dat",
                    "1 4 0 -24 0    1 0 0 0 1 0 0 0 1 3003.dat",
                    f"1 4 {idx*2} 0 80  1 0 0 0 1 0 0 0 1 3005.dat",
                    f"1 4 {idx*2} -24 80 1 0 0 0 1 0 0 0 1 3005.dat",
                    "1 4 0 -48 0    1 0 0 0 1 0 0 0 1 3004.dat",
                ]
            ),
            encoding="utf-8",
        )

    s0a_split = tmp_path / "stage0a_split.json"
    s0a_split.write_text(json.dumps({"test": ["3005.dat"]}), encoding="utf-8")

    cache_dir = tmp_path / "s0b_cache"
    meta = prepare_stage0b_dataset(
        ldraw_dir=lib,
        omr_dir=omr,
        out_dir=cache_dir,
        stage0a_split_path=s0a_split,
        num_replay_queries=32,
        voxel_resolution=24,
        neg_ratio=0.5,
        val_fraction=0.25,
        test_fraction=0.25,
        unseen_part_val_fraction=0.25,
        unseen_part_test_fraction=0.0,
        seed=7,
    )
    assert meta["audit_counts"]["skipped_duplicate_content"] == 1
    assert meta["part_splits"]["stage0a_heldout_overlap_in_train"] == 0
    # Strict zero set overlap across ALL splits!
    assert meta["set_overlap_audit"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert meta["pairs"]["test_both_unseen"]["positive"] >= 1

    # Also verify fast repartition_stage0b_cache maintains exact zero set overlap & zero part leakage
    repart_dir = tmp_path / "s0b_repart"
    re_meta = repartition_stage0b_cache(
        data_dir=cache_dir,
        out_dir=repart_dir,
        stage0a_split_path=s0a_split,
        val_fraction=0.25,
        test_fraction=0.25,
        unseen_part_val_fraction=0.25,
        unseen_part_test_fraction=0.0,
        seed=13,
    )
    assert re_meta["set_overlap_audit"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert re_meta["part_splits"]["stage0a_heldout_overlap_in_train"] == 0

    # 3) Trainer fit with pose-free compat + automatic Val threshold calibration + geo retention + e_part retrieval
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    trainer = Stage0BContactTrainer(
        model.mesh2token,
        model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token),
        Stage0BConfig(device="cpu", lr=1e-3, compat_weight=0.5, contact_pos_weight=16.0),
    )
    train_ds = Stage0BDataset(cache_dir, split="train", num_replay_queries=16)
    test_ds = Stage0BDataset(cache_dir, split="test", num_replay_queries=16, augment_views=False)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(test_ds, batch_size=2, shuffle=False)

    out_dir = tmp_path / "run_p0"
    history = trainer.fit(
        train_loader,
        val_loader=val_loader,
        epochs=1,
        out_dir=out_dir,
        geo_retention_cache=cache_dir / "parts_cache.pt",
        geo_retention_part_ids=["3005.dat"],
    )
    assert "train_compat_bce" in history[0]
    assert "val_cal_threshold" in history[0]
    assert "val_cal_contact_f1" in history[0]
    assert "val_compat_f1" in history[0]
    assert "geo_retention_iou" in history[0]

    epart_m = trainer.evaluate_epart_retrieval(cache_dir / "parts_cache.pt")
    assert epart_m["epart_num_parts"] >= 3
    assert 0.0 <= epart_m["epart_top1_acc"] <= 1.0
    assert 0.0 <= epart_m["epart_mrr"] <= 1.0
