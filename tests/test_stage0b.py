"""Comprehensive unit and integration tests for Stage 0B anchors, OMR contacts, and trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from creator_base.config import Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.geometry.stage0b_anchors import (
    ROLE_TO_ID,
    extract_ldraw_part_anchors,
    extract_mesh_geometric_anchors,
)
from creator_base.geometry.stage0b_contacts import (
    compute_pairwise_contact_matrix,
    extract_omr_contact_pairs,
    ldraw_matrix_to_creator_pose,
    parse_ldraw_assembly,
)
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2TokenStage0AuxHeads
from creator_base.train.losses import (
    align_contact_heatmap_targets,
    match_anchors_hungarian,
)
from creator_base.train.stage0b import (
    Stage0BConfig,
    Stage0BContactTrainer,
    Stage0BDataset,
    prepare_stage0b_dataset,
)
from creator_base.train.stages import ZeroLeakageFilter


def _write_mini_ldraw_library(root: Path) -> Path:
    """Create a minimal LDraw library with stud.dat, stud4.dat, and a 2x2 brick 3003.dat."""
    p_dir = root / "p"
    parts_dir = root / "parts"
    p_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    # Simple 4-sided stud primitive protruding along -Y (0 to -4 LDU)
    (p_dir / "stud.dat").write_text(
        "\n".join(
            [
                "0 Stud Primitive",
                "4 16 -6 -4 -6  6 -4 -6  6 -4 6  -6 -4 6",
                "4 16 -6 0 -6  6 0 -6  6 -4 -6  -6 -4 -6",
                "4 16 6 0 -6  6 0 6  6 -4 6  6 -4 -6",
                "4 16 6 0 6  -6 0 6  -6 -4 6  6 -4 6",
                "4 16 -6 0 6  -6 0 -6  -6 -4 -6  -6 -4 6",
            ]
        ),
        encoding="utf-8",
    )

    # Simple underside tube primitive extending from y=0 to y=1 LDU
    (p_dir / "stud4.dat").write_text(
        "\n".join(
            [
                "0 Underside Tube Primitive",
                "4 16 -8 0 -8  8 0 -8  8 1 -8  -8 1 -8",
                "4 16 8 0 -8  8 0 8  8 1 8  8 1 -8",
                "4 16 8 0 8  -8 0 8  -8 1 8  8 1 8",
                "4 16 -8 0 8  -8 0 -8  -8 1 -8  -8 1 8",
            ]
        ),
        encoding="utf-8",
    )

    # 2x2 brick (3003.dat): body from x,z in [-20, 20] LDU, y in [0, 24] LDU (9.6 mm tall)
    (parts_dir / "3003.dat").write_text(
        "\n".join(
            [
                "0 Brick 2 x 2",
                # Top face (y=0)
                "4 16 -20 0 -20  20 0 -20  20 0 20  -20 0 20",
                # Bottom rim (y=24)
                "4 16 -20 24 20  20 24 20  20 24 -20  -20 24 -20",
                # 4 outer walls
                "4 16 -20 0 -20  -20 24 -20  20 24 -20  20 0 -20",
                "4 16 20 0 -20  20 24 -20  20 24 20  20 0 20",
                "4 16 20 0 20  20 24 20  -20 24 20  -20 0 20",
                "4 16 -20 0 20  -20 24 20  -20 24 -20  -20 0 -20",
                # 4 top studs at (+/-10, 0, +/-10) LDU
                "1 16 -10 0 -10  1 0 0  0 1 0  0 0 1  stud.dat",
                "1 16 10 0 -10   1 0 0  0 1 0  0 0 1  stud.dat",
                "1 16 -10 0 10   1 0 0  0 1 0  0 0 1  stud.dat",
                "1 16 10 0 10    1 0 0  0 1 0  0 0 1  stud.dat",
                # 1 central underside tube from y=4 to y=24 LDU
                "1 16 0 4 0  1 0 0  0 20 0  0 0 1  stud4.dat",
            ]
        ),
        encoding="utf-8",
    )
    return root


def test_ldraw_and_geometric_anchor_extraction(tmp_path: Path) -> None:
    lib = _write_mini_ldraw_library(tmp_path / "ldraw")
    anc = extract_ldraw_part_anchors(lib / "parts" / "3003.dat", ldraw_search_dirs=[lib])
    assert anc.source == "ldraw_hybrid"
    assert anc.pos_mm.shape == (16, 3)
    assert anc.normal.shape == (16, 3)
    assert anc.num_valid >= 8

    valid_roles = set(int(r) for r in anc.role_ids[anc.valid_mask])
    assert ROLE_TO_ID["stud"] in valid_roles
    assert ROLE_TO_ID["tube_hole"] in valid_roles

    # Studs must point along +Y (Creator 2 right-handed Y-up) and tubes along -Y
    stud_normals = anc.normal[anc.valid_mask & (anc.role_ids == ROLE_TO_ID["stud"])]
    tube_normals = anc.normal[anc.valid_mask & (anc.role_ids == ROLE_TO_ID["tube_hole"])]
    assert np.all(stud_normals[:, 1] > 0.95)
    assert np.all(tube_normals[:, 1] < -0.95)

    # Pure geometry fallback on procedural brick (format-agnostic .glb/.stl path)
    brick = make_brick_mesh(2, 4, 3, name="3001_proc")
    geo_anc = extract_mesh_geometric_anchors(brick)
    assert geo_anc.num_valid >= 8
    geo_roles = set(int(r) for r in geo_anc.role_ids[geo_anc.valid_mask])
    assert ROLE_TO_ID["stud"] in geo_roles
    assert ROLE_TO_ID["tube_hole"] in geo_roles


def test_omr_mpd_parsing_contacts_and_zero_leakage(tmp_path: Path) -> None:
    lib = _write_mini_ldraw_library(tmp_path / "ldraw")
    anc_3003 = extract_ldraw_part_anchors(lib / "parts" / "3003.dat", ldraw_search_dirs=[lib])

    # Verify LDraw similarity transform: y_ldraw = -24 LDU (up 1 brick) -> y_world_mm = +9.6 mm
    m_up = np.eye(4, dtype=np.float64)
    m_up[1, 3] = -24.0
    R_w, t_w = ldraw_matrix_to_creator_pose(m_up)
    assert np.allclose(R_w, np.eye(3), atol=1e-6)
    assert np.allclose(t_w, np.array([0.0, 9.6, 0.0]), atol=1e-5)

    # Multi-part .mpd with nested submodel: 2 stacked bricks + 1 distant brick
    mpd_path = tmp_path / "10001-1.mpd"
    mpd_path.write_text(
        "\n".join(
            [
                "0 FILE main.ldr",
                "1 4  0 0 0    1 0 0  0 1 0  0 0 1  stack_sub.ldr",
                "1 1  200 0 0  1 0 0  0 1 0  0 0 1  3003.dat",
                "0 FILE stack_sub.ldr",
                "1 16 0 0 0    1 0 0  0 1 0  0 0 1  3003.dat",
                "1 16 0 -24 0  1 0 0  0 1 0  0 0 1  3003.dat",
            ]
        ),
        encoding="utf-8",
    )

    insts = parse_ldraw_assembly(mpd_path)
    assert len(insts) == 3
    assert np.allclose(insts[1].translation_mm, np.array([0.0, 9.6, 0.0]), atol=1e-4)

    # Direct stacked pair must produce exact stud <-> tube_hole contacts; distant brick has 0
    hm_stack, n_stack = compute_pairwise_contact_matrix(
        anc_3003, insts[0].rotation, insts[0].translation_mm,
        anc_3003, insts[1].rotation, insts[1].translation_mm,
    )
    hm_far, n_far = compute_pairwise_contact_matrix(
        anc_3003, insts[0].rotation, insts[0].translation_mm,
        anc_3003, insts[2].rotation, insts[2].translation_mm,
    )
    assert hm_stack.shape == (16, 16)
    assert n_stack >= 4
    assert n_far == 0

    # Zero-leakage enforcement on heldout OMR set ID
    zl = ZeroLeakageFilter({"heldout_omr_set_ids": ["10001-1"], "excluded_ldraw_part_ids": []})
    blocked = extract_omr_contact_pairs(
        mpd_path,
        {"3003.dat": anc_3003},
        is_omr_set_allowed=zl.is_omr_set_allowed,
        is_part_allowed=lambda pid: zl.is_part_allowed(part_id=pid),
    )
    assert len(blocked) == 0

    allowed = extract_omr_contact_pairs(mpd_path, {"3003.dat": anc_3003}, neg_ratio=1.0)
    assert any(r.is_positive and r.num_contacts >= 4 for r in allowed)


def test_hungarian_matching_and_contact_heatmap_alignment() -> None:
    # Construct 6 valid GT anchors and place them at permuted predicted slots
    gt_pos = torch.zeros(1, 16, 3)
    gt_norm = torch.zeros(1, 16, 3)
    gt_norm[:, :, 1] = 1.0
    gt_type = torch.zeros(1, 16, dtype=torch.long)
    gt_valid = torch.zeros(1, 16, dtype=torch.bool)

    coords = torch.tensor(
        [
            [-4.0, 4.8, -4.0],
            [4.0, 4.8, -4.0],
            [-4.0, 4.8, 4.0],
            [4.0, 4.8, 4.0],
            [-4.0, -4.8, 0.0],
            [4.0, -4.8, 0.0],
        ]
    )
    gt_pos[0, :6] = coords
    gt_norm[0, 4:6, 1] = -1.0
    gt_type[0, 4:6] = 1
    gt_valid[0, :6] = True

    perm_slots = [11, 2, 14, 5, 9, 0]
    pred_pos = torch.full((1, 16, 3), 100.0)
    pred_norm = torch.zeros(1, 16, 3)
    pred_norm[:, :, 1] = 1.0
    pred_logits = torch.zeros(1, 16, 6)
    for g, p in enumerate(perm_slots):
        pred_pos[0, p] = gt_pos[0, g]
        pred_norm[0, p] = gt_norm[0, g]
        pred_logits[0, p, gt_type[0, g]] = 5.0

    matches = match_anchors_hungarian(
        pred_pos, pred_norm, pred_logits, gt_pos, gt_norm, gt_type, gt_valid
    )
    p_idx, g_idx = matches[0]
    mapping = {int(g): int(p) for p, g in zip(p_idx.tolist(), g_idx.tolist())}
    for g, expected_p in enumerate(perm_slots):
        assert mapping[g] == expected_p

    # Verify GT contact (gt_a=1, gt_b=4) remaps cleanly to (pred_a=2, pred_b=9)
    gt_hm = torch.zeros(1, 16, 16)
    gt_hm[0, 1, 4] = 1.0
    aligned = align_contact_heatmap_targets(gt_hm, matches, matches)
    assert float(aligned[0, perm_slots[1], perm_slots[4]].item()) == 1.0
    assert float(aligned.sum().item()) == 1.0


def test_stage0b_prep_dataset_trainer_and_stage0a_ckpt_loading(tmp_path: Path) -> None:
    lib = _write_mini_ldraw_library(tmp_path / "ldraw")
    omr_dir = tmp_path / "omr"
    omr_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(4):
        (omr_dir / f"set_{idx}.ldr").write_text(
            "\n".join(
                [
                    "1 4 0 0 0    1 0 0  0 1 0  0 0 1  3003.dat",
                    "1 4 0 -24 0  1 0 0  0 1 0  0 0 1  3003.dat",
                    "1 1 80 0 0   1 0 0  0 1 0  0 0 1  3003.dat",
                ]
            ),
            encoding="utf-8",
        )
    lock_path = tmp_path / "splits_lock.json"
    lock_path.write_text(
        json.dumps({"heldout_omr_set_ids": ["set_3"], "excluded_ldraw_part_ids": []}),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "stage0b_cache"
    meta = prepare_stage0b_dataset(
        ldraw_dir=lib,
        omr_dir=omr_dir,
        out_dir=cache_dir,
        splits_lock_path=lock_path,
        num_replay_queries=64,
        voxel_resolution=24,
        neg_ratio=1.0,
        seed=7,
    )
    assert meta["num_assemblies_skipped_leakage"] == 1
    assert meta["num_parts_cached"] == 1
    assert meta["pairs"]["train"]["positive"] >= 1

    # Verify parameter count invariant: Mesh2Token stays 4,483,924 (<= 4.6M, <= 40M total)
    cfg = Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    assert model.parameter_summary()["mesh2token"] == 4_483_924
    assert model.parameter_summary()["total_inference"] <= 40_000_000

    # Save a simulated Stage 0A checkpoint (without Stage 0B aux heads) and verify seamless load
    s0a_ckpt = tmp_path / "stage0a_best.pt"
    s0a_aux_sd = {
        k: v
        for k, v in model.stage0_aux.state_dict().items()
        if not k.startswith(("contact_gate_", "contact_pair_mlp.", "compat_", "e_part_geo_head."))
    }
    torch.save({"mesh2token": model.mesh2token.state_dict(), "aux_heads": s0a_aux_sd}, s0a_ckpt)

    trainer = Stage0BContactTrainer(
        model.mesh2token,
        model.stage0_aux or Mesh2TokenStage0AuxHeads(cfg.mesh2token),
        Stage0BConfig(device="cpu", lr=1e-3),
    )
    load_rep = trainer.load_stage0a_checkpoint(s0a_ckpt)
    assert load_rep["loaded_encoder"] is True
    assert load_rep["encoder_missing"] == []
    assert load_rep["loaded_aux"] is True

    train_ds = Stage0BDataset(cache_dir, split="train", num_replay_queries=32)
    val_ds = Stage0BDataset(cache_dir, split="val", num_replay_queries=32)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False) if len(val_ds) > 0 else None

    out_dir = tmp_path / "runs_stage0b"
    history = trainer.fit(train_loader, val_loader=val_loader, epochs=2, out_dir=out_dir)
    assert len(history) == 2
    assert (out_dir / "best_stage0b.pt").is_file()
    assert (out_dir / "last_stage0b.pt").is_file()
    assert (out_dir / "history.jsonl").is_file()

    # Verify synthetic batch & full Stage 0B evaluation metrics + gradients into all Mesh2Token heads
    syn_batch = trainer.make_synthetic_stage0b_batch(batch_size=2, num_occ_queries=32, voxel_resolution=24, seed=9)
    bd = trainer.train_step(syn_batch)
    for key in ("anchor_pos", "anchor_normal", "anchor_type", "contact_heatmap", "e_part_geo", "e_part_inv", "occ_bce"):
        assert key in bd.terms and np.isfinite(bd.terms[key])

    # Confirm part_proj (448D e_part) and all 4 anchor heads received non-zero gradients
    assert model.mesh2token.part_proj[0].weight.grad is not None
    assert float(model.mesh2token.part_proj[0].weight.grad.abs().sum().item()) > 0.0
    assert float(model.mesh2token.anchor_pos_head.weight.grad.abs().sum().item()) > 0.0
    assert float(model.mesh2token.anchor_normal_head.weight.grad.abs().sum().item()) > 0.0
    assert float(model.mesh2token.anchor_type_head.weight.grad.abs().sum().item()) > 0.0
    assert float(model.mesh2token.anchor_feat_head.weight.grad.abs().sum().item()) > 0.0

    eval_m = trainer.evaluate_batch(syn_batch)
    assert eval_m["anchor_pos_mae_mm"] >= 0.0
    assert 0.0 <= eval_m["anchor_normal_deg"] <= 180.0
    assert 0.0 <= eval_m["anchor_role_acc"] <= 1.0
    assert 0.0 <= eval_m["contact_f1"] <= 1.0
    assert 0.0 <= eval_m["replay_iou"] <= 1.0
