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
    # Mesh2Token inference budget stays well within 4.6M (<= 40M total)
    summary = model.parameter_summary()
    assert summary["mesh2token"] == 4_483_924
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


def test_pose_conditioned_contact_head_3d_interaction_se3_and_symmetry() -> None:
    """Verify predict_contact_heatmap has genuine 3-way (a_i, b_j, T_ab) interaction, SE(3) invariance & symmetry."""
    torch.manual_seed(42)
    cfg = Creator2Config()
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    aux.eval()

    def _make_out(pos: torch.Tensor, norm: torch.Tensor, feat: torch.Tensor):
        from creator_base.models.mesh2token import Mesh2TokenOutput

        B, K = pos.shape[0], pos.shape[1]
        return Mesh2TokenOutput(
            e_part=torch.zeros(B, cfg.mesh2token.d_vocab),
            anchor_pos_mm=pos,
            anchor_normal=torch.nn.functional.normalize(norm, dim=-1),
            anchor_type_logits=torch.zeros(B, K, cfg.mesh2token.num_anchor_types),
            anchor_feat=feat,
            global_latent=torch.zeros(B, cfg.mesh2token.d_mesh),
            spatial=torch.zeros(B, 32, cfg.mesh2token.d_mesh),
            seed_xyz=torch.zeros(B, 32, 3),
            anchor_latents=torch.zeros(B, K, cfg.mesh2token.d_mesh),
        )

    pos_a = torch.randn(1, 16, 3) * 12.0
    norm_a = torch.nn.functional.normalize(torch.randn(1, 16, 3), dim=-1)
    feat_a = torch.randn(1, 16, cfg.mesh2token.anchor_feat_dim)
    pos_b = torch.randn(1, 16, 3) * 12.0
    norm_b = torch.nn.functional.normalize(torch.randn(1, 16, 3), dim=-1)
    feat_b = torch.randn(1, 16, cfg.mesh2token.anchor_feat_dim)

    pos_a.requires_grad_(True)
    norm_a.requires_grad_(True)
    feat_a.requires_grad_(True)

    out_a = _make_out(pos_a, norm_a, feat_a)
    out_b = _make_out(pos_b, norm_b, feat_b)

    # 1) Genuine 3-way (a_i, b_j, rel_pose) interaction: changing rel_pos must change row-relative differences!
    rot_i = torch.eye(3).unsqueeze(0)
    t1 = torch.tensor([[0.0, 9.6, 0.0]])
    t2 = torch.tensor([[16.0, -4.0, 8.0]])
    lg1 = aux.predict_contact_heatmap(out_a, out_b, rel_pos_mm=t1, rel_rot=rot_i)
    lg2 = aux.predict_contact_heatmap(out_a, out_b, rel_pos_mm=t2, rel_rot=rot_i)
    row_diff_1 = lg1[0, 0, :] - lg1[0, 1, :]
    row_diff_2 = lg2[0, 0, :] - lg2[0, 1, :]
    assert float((row_diff_1 - row_diff_2).abs().max().item()) > 1e-3

    # Gradients flow smoothly to anchor_pos_mm, anchor_normal, and anchor_feat
    lg1.sum().backward()
    assert pos_a.grad is not None and torch.isfinite(pos_a.grad).all() and pos_a.grad.abs().sum() > 0
    assert norm_a.grad is not None and torch.isfinite(norm_a.grad).all() and norm_a.grad.abs().sum() > 0
    assert feat_a.grad is not None and torch.isfinite(feat_a.grad).all() and feat_a.grad.abs().sum() > 0

    with torch.no_grad():
        out_a_ng = _make_out(pos_a.detach(), norm_a.detach(), feat_a.detach())
        out_b_ng = _make_out(pos_b.detach(), norm_b.detach(), feat_b.detach())

        # 2) Exact SE(3) frame invariance under independent local frame rotations Q_A, Q_B
        qa, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(qa) < 0:
            qa[:, 0] *= -1
        qb, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(qb) < 0:
            qb[:, 0] *= -1

        rel_rot_0, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(rel_rot_0) < 0:
            rel_rot_0[:, 0] *= -1
        rel_pos_0 = torch.tensor([[8.0, 9.6, -4.0]])
        base_lg = aux.predict_contact_heatmap(
            out_a_ng, out_b_ng, rel_pos_mm=rel_pos_0, rel_rot=rel_rot_0.unsqueeze(0)
        )

        out_a_rot = _make_out(
            pos_a.detach() @ qa.T, norm_a.detach() @ qa.T, feat_a.detach()
        )
        out_b_rot = _make_out(
            pos_b.detach() @ qb.T, norm_b.detach() @ qb.T, feat_b.detach()
        )
        rel_rot_prime = (qa @ rel_rot_0 @ qb.T).unsqueeze(0)
        rel_pos_prime = rel_pos_0 @ qa.T
        rot_lg = aux.predict_contact_heatmap(
            out_a_rot, out_b_rot, rel_pos_mm=rel_pos_prime, rel_rot=rel_rot_prime
        )
        assert torch.allclose(base_lg, rot_lg, atol=1e-4)

        # 3) Exact A<->B physical symmetry: contact(A, B, T_ab) == contact(B, A, T_ba)^T
        rel_rot_ba = rel_rot_0.T.unsqueeze(0)
        rel_pos_ba = -(rel_pos_0 @ rel_rot_0)  # -R^T @ t in row-vector form
        swap_lg = aux.predict_contact_heatmap(
            out_b_ng, out_a_ng, rel_pos_mm=rel_pos_ba, rel_rot=rel_rot_ba
        )
        assert torch.allclose(base_lg, swap_lg.transpose(-1, -2), atol=1e-5)


def test_contact_manifold_head_film_3way_context_interaction() -> None:
    """Verify ContactManifoldHead FiLM modulation produces genuine 3-way (parent_i, child_j, ctx) interaction."""
    torch.manual_seed(7)
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    assert model.parameter_summary()["total_inference"] <= 40_000_000
    head = model.heads.contact_manifold
    head.eval()

    d = cfg.heads.d_model
    p_pos = torch.randn(1, 16, 3) * 10.0
    p_norm = torch.nn.functional.normalize(torch.randn(1, 16, 3), dim=-1)
    p_type = torch.randn(1, 16, 6)
    p_feat = torch.randn(1, 16, 64)
    c_pos = torch.randn(1, 16, 3) * 10.0
    c_norm = torch.nn.functional.normalize(torch.randn(1, 16, 3), dim=-1)
    c_type = torch.randn(1, 16, 6)
    c_feat = torch.randn(1, 16, 64)

    with torch.no_grad():
        out1 = head(
            torch.randn(1, d), torch.randn(1, d),
            p_pos, p_norm, p_type, p_feat,
            c_pos, c_norm, c_type, c_feat,
        )
        out2 = head(
            torch.randn(1, d), torch.randn(1, d),
            p_pos, p_norm, p_type, p_feat,
            c_pos, c_norm, c_type, c_feat,
        )
    diff1 = out1.pair_logits[0, 0, :] - out1.pair_logits[0, 1, :]
    diff2 = out2.pair_logits[0, 0, :] - out2.pair_logits[0, 1, :]
    assert float((diff1 - diff2).abs().max().item()) > 1e-3


def test_stage0b_differential_lr_warmup_freeze_and_dual_replay() -> None:
    """Verify differential LR param split, Stage 0A freeze warmup, unfreeze recovery & A+B replay."""
    torch.manual_seed(11)
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    aux = model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    trainer = Stage0BContactTrainer(
        model.mesh2token,
        aux,
        Stage0BConfig(
            device="cpu",
            lr=1e-3,
            encoder_lr_scale=0.25,
            freeze_encoder_epochs=1.0,
            occ_replay_weight=0.5,
            udf_replay_weight=1.0,
        ),
    )

    # Every parameter in encoder + aux_heads must be accounted for in exactly one param group
    total_params = len(list(model.mesh2token.parameters())) + len(list(aux.parameters()))
    grouped_params = sum(len(pg["params"]) for pg in trainer.optimizer.param_groups)
    assert grouped_params == total_params
    names = {pg["name"]: pg["lr_scale"] for pg in trainer.optimizer.param_groups}
    assert names == {"stage0a_backbone": 0.25, "stage0b_heads": 1.0}

    # Build a tiny 2-batch loader with dual A+B geometry replay queries
    syn = trainer.make_synthetic_stage0b_batch(batch_size=2, num_occ_queries=16, voxel_resolution=16, seed=3)
    syn["occ_query_xyz_b"] = syn["occ_query_xyz"].clone()
    syn["occ_targets_b"] = syn["occ_targets"].clone()
    syn["udf_targets_b"] = syn["udf_targets"].clone()
    loader = [syn, syn]

    bb_before = model.mesh2token.point_mlp[0].weight.detach().clone()
    head_before = model.mesh2token.anchor_pos_head.weight.detach().clone()

    # Epoch 1 only (freeze_encoder_epochs=1.0): Stage 0A backbone stays bit-exact frozen while heads update
    trainer.fit(loader, val_loader=None, epochs=1)
    assert torch.equal(model.mesh2token.point_mlp[0].weight.detach(), bb_before)
    assert not torch.equal(model.mesh2token.anchor_pos_head.weight.detach(), head_before)
    # Cleanly unfrozen on exit from fit()
    assert all(p.requires_grad for p in model.mesh2token.parameters())

    # 2-epoch run with freeze_encoder_epochs=0.5: Stage 0A backbone unfreezes and updates smoothly
    trainer.cfg.freeze_encoder_epochs = 0.5
    trainer.fit(loader, val_loader=None, epochs=2)
    assert not torch.equal(model.mesh2token.point_mlp[0].weight.detach(), bb_before)
    assert all(p.requires_grad for p in model.mesh2token.parameters())


def test_plan_b_spatial_port_query_variable_length_training_and_engine(tmp_path: Path) -> None:
    """Verify Plan B dual-branch SpatialPortQueryHead, port_query_mode Stage 0B, & >16-port engine."""
    torch.manual_seed(19)
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    aux = model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token)

    # 1) Variable-length port queries (M=0, M=7, M=28 > 16) + cross-port compat/contact
    pts = torch.randn(2, 1024, 7)
    gf = torch.randn(2, 4)
    out = model.mesh2token(pts, gf)
    for m_ports in (0, 7, 28):
        p_pos = torch.randn(2, m_ports, 3) * 16.0
        p_nrm = torch.randn(2, m_ports, 3)
        pq = model.mesh2token.query_ports(out, p_pos, p_nrm)
        assert pq.anchor_pos_mm.shape == (2, m_ports, 3)
        assert pq.anchor_normal.shape == (2, m_ports, 3)
        assert pq.anchor_type_logits.shape == (2, m_ports, 6)
        assert pq.anchor_feat.shape == (2, m_ports, 64)
        if m_ports > 0:
            assert torch.isfinite(pq.anchor_type_logits).all()
            assert torch.isfinite(pq.anchor_feat).all()

    # Cross-size M_a=24 x M_b=11 compatibility & 3D pose-conditioned contact heatmaps
    pq_a = model.mesh2token.query_ports(out, torch.randn(2, 24, 3) * 12.0, torch.randn(2, 24, 3))
    pq_b = model.mesh2token.query_ports(out, torch.randn(2, 11, 3) * 12.0, torch.randn(2, 11, 3))
    c_compat = aux.predict_compatibility_heatmap(pq_a, pq_b)
    c_contact = aux.predict_contact_heatmap(
        pq_a,
        pq_b,
        rel_pos_mm=torch.randn(2, 3) * 10.0,
        rel_rot=torch.eye(3).unsqueeze(0).expand(2, -1, -1),
    )
    assert c_compat.shape == (2, 24, 11)
    assert c_contact.shape == (2, 24, 11)

    # 2) Seamless Stage 0A legacy checkpoint loading (missing port_query_head.* keys)
    s0a_ckpt = tmp_path / "legacy_s0a.pt"
    legacy_enc = {
        k: v
        for k, v in model.mesh2token.state_dict().items()
        if not k.startswith("port_query_head.")
    }
    torch.save({"mesh2token": legacy_enc, "aux_heads": aux.state_dict()}, s0a_ckpt)

    trainer = Stage0BContactTrainer(
        model.mesh2token,
        aux,
        Stage0BConfig(
            device="cpu",
            lr=1e-3,
            encoder_lr_scale=0.25,
            freeze_encoder_epochs=0.5,
            port_query_mode=True,
            port_pos_jitter_mm=0.25,
            port_normal_jitter_deg=2.0,
            port_type_weight=1.0,
            compat_weight=1.0,
            occ_replay_weight=0.5,
            udf_replay_weight=1.0,
        ),
    )
    rep = trainer.load_stage0a_checkpoint(s0a_ckpt)
    assert rep["loaded_encoder"] is True
    assert all(k.startswith("port_query_head.") for k in rep["encoder_missing"])
    # port_query_head must live in stage0b_heads (full LR), NOT stage0a_backbone
    head_param_ids = {id(p) for p in trainer._stage0b_head_params}
    for p in model.mesh2token.port_query_head.parameters():
        assert id(p) in head_param_ids

    # 3) Plan B Stage 0B fit() with valid-masked loss, eval metrics & checkpoint save
    syn = trainer.make_synthetic_stage0b_batch(batch_size=2, num_occ_queries=16, voxel_resolution=16, seed=5)
    syn["occ_query_xyz_b"] = syn["occ_query_xyz"].clone()
    syn["occ_targets_b"] = syn["occ_targets"].clone()
    syn["udf_targets_b"] = syn["udf_targets"].clone()
    loader = [syn, syn]
    out_dir = tmp_path / "plan_b_run"
    history = trainer.fit(loader, val_loader=loader, epochs=2, out_dir=out_dir)
    assert len(history) == 2
    assert "train_port_type" in history[0]
    assert "train_compat_bce" in history[0]
    assert "train_contact_heatmap" in history[0]
    assert "val_port_role_acc" in history[0]
    assert "val_compat_f1" in history[0]
    assert "val_cal_contact_f1" in history[0]
    assert "val_anchor_pos_mae_mm" not in history[0]  # no noisy 16-slot regression in Plan B
    assert (out_dir / "best_stage0b.pt").is_file()

    # 4) DynamicPartVocab + Creator2AssemblyEngine end-to-end with >16 variable-length real ports (M=24)
    from creator_base.geometry.mesh_io import make_brick_mesh
    from creator_base.inference.engine import Creator2AssemblyEngine

    class _MockConnector24:
        def ports(self, vertices, faces):
            # Return 24 synthetic exact ports (>16 slots!) on top/bottom faces
            recs = []
            for ix in range(4):
                for iz in range(3):
                    recs.append(
                        {
                            "point": np.array([(ix - 1.5) * 8.0, 9.6, (iz - 1.0) * 8.0], dtype=np.float32),
                            "normal": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                            "tangent": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                            "role": 1,
                            "width": 4.8,
                        }
                    )
                    recs.append(
                        {
                            "point": np.array([(ix - 1.5) * 8.0, 0.0, (iz - 1.0) * 8.0], dtype=np.float32),
                            "normal": np.array([0.0, -1.0, 0.0], dtype=np.float32),
                            "tangent": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                            "role": 2,
                            "width": 4.8,
                        }
                    )
            return recs

        def align_ports(self, base, child):
            return None

    vocab = DynamicPartVocab(model.mesh2token, connector=_MockConnector24())
    e1 = vocab.register_mesh("brick_2x4", make_brick_mesh(2, 4, 3))
    e2 = vocab.register_mesh("brick_2x2", make_brick_mesh(2, 2, 3))
    assert e1.port_pos_mm is not None and e1.port_pos_mm.shape == (24, 3)
    assert e1.port_type_logits is not None and e1.port_type_logits.shape == (24, 6)
    assert e1.port_feat is not None and e1.port_feat.shape == (24, 64)
    assert "role_logits" in e1.ports[0] and "port_feat" in e1.ports[0]

    engine = Creator2AssemblyEngine(model=model, vocab=vocab)
    packed_p = engine._pack_anchors(e1.vocab_index)
    packed_c = engine._pack_anchors(e2.vocab_index)
    assert packed_p["pos_mm"].shape == (1, 24, 3)
    assert packed_c["pos_mm"].shape == (1, 24, 3)
    with torch.no_grad():
        d = cfg.heads.d_model
        cm_var = model.heads.contact_manifold(
            summary_token=torch.zeros(1, d),
            focus_feat=torch.zeros(1, d),
            parent_anchor_pos_mm=packed_p["pos_mm"],
            parent_anchor_normal=packed_p["normal"],
            parent_anchor_type_logits=packed_p["type_logits"],
            parent_anchor_feat=packed_p["feat"],
            child_anchor_pos_mm=packed_c["pos_mm"],
            child_anchor_normal=packed_c["normal"],
            child_anchor_type_logits=packed_c["type_logits"],
            child_anchor_feat=packed_c["feat"],
        )
    assert cm_var.pair_logits.shape == (1, 24, 24)
    assert torch.isfinite(cm_var.pair_logits).all()

    res = engine.assemble(num_steps=3)
    assert len(res.parts) >= 1 and len(res.actions) >= 1


def test_pose_free_compat_balance_and_diagnostics() -> None:
    """Verify tightened compat LUT, 50/50 class-balanced BCE anti-collapse, and compat_neg_acc logging."""
    from creator_base.train.losses import class_balanced_masked_bce

    # 1) Tightened pose-free LUT: ambiguous tube<->tube & flat_face<->* are masked (mask=0)
    roles = np.array(
        [
            ROLE_TO_ID["stud"],
            ROLE_TO_ID["tube_hole"],
            ROLE_TO_ID["flat_face"],
            ROLE_TO_ID["axle_hinge"],
        ],
        dtype=np.int64,
    )
    valid = np.ones(4, dtype=bool)
    tgt, msk = build_pose_free_compatibility_targets(roles, valid, roles, valid)

    # stud <-> tube_hole -> positive (1, 1); stud <-> stud -> explicit negative (0, 1)
    assert tgt[0, 1] == 1.0 and msk[0, 1] == 1.0
    assert tgt[1, 0] == 1.0 and msk[1, 0] == 1.0
    assert tgt[0, 0] == 0.0 and msk[0, 0] == 1.0
    # Ambiguous tube_hole <-> tube_hole and flat_face combinations -> masked out (mask=0)
    assert msk[1, 1] == 0.0
    assert msk[2, 0] == 0.0 and msk[2, 1] == 0.0 and msk[2, 2] == 0.0

    # Strict cross-placement consistency: identical port pairs under different placements /
    # observed contact matrices MUST receive bit-identical pose-free compatibility labels!
    obs_touch = np.zeros((4, 4), dtype=np.float32)
    obs_touch[2, 0] = 1.0
    obs_touch[1, 1] = 1.0
    obs_touch[0, 0] = 1.0
    obs_none = np.zeros((4, 4), dtype=np.float32)
    tgt_p1, msk_p1 = build_pose_free_compatibility_targets(
        roles, valid, roles, valid, observed_contact=obs_touch
    )
    tgt_p2, msk_p2 = build_pose_free_compatibility_targets(
        roles, valid, roles, valid, observed_contact=obs_none
    )
    assert np.array_equal(tgt_p1, tgt_p2) and np.array_equal(msk_p1, msk_p2)
    assert np.array_equal(tgt_p1, tgt) and np.array_equal(msk_p1, msk)

    # Typical brick (8 studs, 3 tubes, 5 flat faces) must have balanced pos ratio (~43% pos, ~57% neg)
    brick_roles = np.array(
        [ROLE_TO_ID["stud"]] * 8 + [ROLE_TO_ID["tube_hole"]] * 3 + [ROLE_TO_ID["flat_face"]] * 5,
        dtype=np.int64,
    )
    brick_valid = np.ones(16, dtype=bool)
    b_tgt, b_msk = build_pose_free_compatibility_targets(
        brick_roles, brick_valid, brick_roles, brick_valid
    )
    pos_ratio = float(b_tgt[b_msk > 0.5].mean())
    assert 0.25 <= pos_ratio <= 0.60

    # 2) Class-balanced masked BCE penalizes all-positive collapse even on a 90%-positive batch
    skewed_tgt = torch.tensor([1.0] * 9 + [0.0])
    skewed_msk = torch.ones(10, dtype=torch.bool)
    loss_all_pos = class_balanced_masked_bce(torch.full((10,), 4.0), skewed_tgt, skewed_msk)
    loss_neutral = class_balanced_masked_bce(torch.zeros(10), skewed_tgt, skewed_msk)
    assert float(loss_all_pos.item()) > float(loss_neutral.item())

    # 3) Plan B eval logs compat_precision, compat_recall, compat_neg_acc, compat_balanced_acc
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    trainer = Stage0BContactTrainer(
        model.mesh2token,
        model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token),
        Stage0BConfig(device="cpu", port_query_mode=True, compat_weight=1.0),
    )
    syn = trainer.make_synthetic_stage0b_batch(batch_size=2, num_occ_queries=16, voxel_resolution=16, seed=11)
    summary = trainer.evaluate_loader([syn], prefix="val", tune_threshold=True)
    for k in (
        "val_compat_f1",
        "val_compat_precision",
        "val_compat_recall",
        "val_compat_neg_acc",
        "val_compat_balanced_acc",
    ):
        assert k in summary and 0.0 <= summary[k] <= 1.0



