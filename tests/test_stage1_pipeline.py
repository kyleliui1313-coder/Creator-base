"""End-to-end tests for Stage 1 pre-encoded part bank, OMR sequence training, frozen Mesh2Token, & rollout."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from creator_base.config import Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.models.creator2 import Creator2Model
from creator_base.train.losses import assembly_decision_loss
from creator_base.train.stage0b import prepare_stage0b_dataset
from creator_base.train.stage1 import (
    Stage1PartBank,
    Stage1SequenceDataset,
    collate_stage1_batch,
    evaluate_stage1_rollout,
    fit_stage1,
    prepare_stage1_dataset,
)
from creator_base.train.stages import Stage1MicrostructureTrainer, StageTrainConfig


def _write_ldraw_primitives(lib: Path) -> None:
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


def _write_ldraw_brick(path: Path, studs_x: int, studs_z: int, plates_y: int = 3) -> None:
    """Write a minimal right-handed LDraw .dat brick with stud/tube primitives."""
    mesh = make_brick_mesh(studs_x, studs_z, plates_y)
    lines = ["0 Synthetic Stage 1 Test Brick"]
    for f in mesh.faces:
        v0, v1, v2 = mesh.vertices[f[0]], mesh.vertices[f[1]], mesh.vertices[f[2]]
        # Convert Creator Y-up mm back to LDraw LDU: x/0.4, -y/0.4, -z/0.4
        coords = []
        for v in (v0, v1, v2):
            coords.extend([v[0] / 0.4, -v[1] / 0.4, -v[2] / 0.4])
        lines.append("3 16 " + " ".join(f"{c:.4f}" for c in coords))
    # Explicit stud & bottom tube primitives so anchor extraction yields exact multi-port counts
    for ix in range(studs_x):
        for iz in range(studs_z):
            x_ldu = (ix - (studs_x - 1) * 0.5) * 20.0
            z_ldu = (iz - (studs_z - 1) * 0.5) * 20.0
            y_top_ldu = -plates_y * 8.0
            lines.append(f"1 16 {x_ldu:.2f} {y_top_ldu:.2f} {z_ldu:.2f} 1 0 0 0 1 0 0 0 1 stud.dat")
            lines.append(f"1 16 {x_ldu:.2f} -1.00 {z_ldu:.2f} 1 0 0 0 1 0 0 0 1 stud4a.dat")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_stage1_padded_variable_length_port_masking_in_loss() -> None:
    """Verify padded port cells in variable-length batches have strictly zero effect on contact_pair_ce."""
    torch.manual_seed(0)
    from creator_base.models.action_heads import ActionHeadsOutput, ContactManifoldOutput

    B, max_p, max_c = 2, 7, 5
    pair_logits_1 = torch.randn(B, max_p, max_c)
    pair_logits_2 = pair_logits_1.clone()
    # Corrupt ONLY invalid padded cells on sample 0 (valid is 3x2) and sample 1 (valid is 5x4)
    pa_mask = torch.zeros(B, max_p, dtype=torch.bool)
    ca_mask = torch.zeros(B, max_c, dtype=torch.bool)
    pa_mask[0, :3] = True
    ca_mask[0, :2] = True
    pa_mask[1, :5] = True
    ca_mask[1, :4] = True
    invalid = ~(pa_mask.unsqueeze(2) & ca_mask.unsqueeze(1))
    pair_logits_2[invalid] = 50.0  # extreme logit spike in padded slots!

    def _run(pl: torch.Tensor) -> float:
        cm = ContactManifoldOutput(
            pair_logits=pl,
            cos_sin=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            delta_mm=torch.zeros(B, 3),
            p_valid_logit=torch.zeros(B),
            p_valid=torch.full((B,), 0.5),
        )
        act = ActionHeadsOutput(
            focus_logits=torch.zeros(B, 72),
            op_logits=torch.zeros(B, 5),
            vocab_query=torch.zeros(B, 448),
            vocab_logits=torch.zeros(B, 4),
            color_logits=torch.zeros(B, 8),
            contact=cm,
            mtp=None,
            critic_scores=torch.full((B, 3), 0.5),
        )
        bd = assembly_decision_loss(
            actions=act,
            target_focus_idx=torch.tensor([64, 65]),
            target_op=torch.tensor([0, 0]),
            target_vocab_idx=torch.tensor([0, 1]),
            target_pair_flat_idx=torch.tensor([1 * max_c + 1, 2 * max_c + 3]),
            target_valid=torch.tensor([1.0, 1.0]),
            parent_anchor_mask=pa_mask,
            child_anchor_mask=ca_mask,
        )
        return bd.terms["contact_pair_ce"]

    loss_1 = _run(pair_logits_1)
    loss_2 = _run(pair_logits_2)
    assert np.isclose(loss_1, loss_2, atol=1e-6)


def test_stage1_prep_frozen_mesh2token_training_and_rollout(tmp_path: Path) -> None:
    """End-to-end test of Stage 1 prep, frozen Mesh2Token lock, padded batch training & rollout."""
    torch.manual_seed(17)
    lib = tmp_path / "ldraw"
    _write_ldraw_primitives(lib)
    _write_ldraw_brick(lib / "parts" / "3001.dat", 2, 4, 3)  # 16 anchors
    _write_ldraw_brick(lib / "parts" / "3003.dat", 2, 2, 3)  # 8 anchors
    _write_ldraw_brick(lib / "parts" / "3005.dat", 1, 1, 3)  # 2 anchors

    omr = tmp_path / "omr"
    omr.mkdir()
    # Clean multi-step assemblies + 1 exact duplicate + 1 benchmark-heldout set
    base_asm = "\n".join(
        [
            "1 4 0 0 0     1 0 0 0 1 0 0 0 1 3001.dat",
            "0 STEP",
            "1 1 0 -24 0   1 0 0 0 1 0 0 0 1 3003.dat",
            "0 STEP",
            "1 14 0 -48 0  1 0 0 0 1 0 0 0 1 3005.dat",
            "0 STEP",
            "1 4 0 -72 0   1 0 0 0 1 0 0 0 1 3003.dat",
        ]
    )
    (omr / "1001-1.ldr").write_text(base_asm, encoding="utf-8")
    (omr / "1002-1.ldr").write_text(base_asm, encoding="utf-8")  # duplicate content
    (omr / "9999-1.ldr").write_text(base_asm, encoding="utf-8")  # heldout benchmark set
    for idx in range(3, 8):
        (omr / f"100{idx}-1.ldr").write_text(
            "\n".join(
                [
                    "1 4 0 0 0               1 0 0 0 1 0 0 0 1 3001.dat",
                    "0 STEP",
                    f"1 1 {idx*20} -24 0     1 0 0 0 1 0 0 0 1 3001.dat",
                    "0 STEP",
                    "1 15 0 -24 0            1 0 0 0 1 0 0 0 1 3003.dat",
                    "0 STEP",
                    "1 14 0 -48 0            1 0 0 0 1 0 0 0 1 3005.dat",
                    "0 STEP",
                    f"1 4 0 -72 {idx*2}      1 0 0 0 1 0 0 0 1 3003.dat",
                ]
            ),
            encoding="utf-8",
        )

    lock_path = tmp_path / "splits_lock.json"
    lock_path.write_text(
        json.dumps({"heldout_omr_set_ids": ["9999-1"], "excluded_ldraw_part_ids": []}),
        encoding="utf-8",
    )

    # 1) Build Stage 0B cache first (writes metadata.json with set_ids!)
    s0b_dir = tmp_path / "s0b_cache"
    s0b_meta = prepare_stage0b_dataset(
        ldraw_dir=lib,
        omr_dir=omr,
        out_dir=s0b_dir,
        splits_lock_path=lock_path,
        num_replay_queries=16,
        voxel_resolution=16,
        neg_ratio=0.5,
        val_fraction=0.25,
        test_fraction=0.25,
        seed=7,
    )
    assert (s0b_dir / "metadata.json").is_file()

    # Also drop a brand-new OMR set that was NOT in Stage 0B metadata.json
    (omr / "2099-1.ldr").write_text(
        "\n".join(
            [
                "1 4 0 0 0      1 0 0 0 1 0 0 0 1 3001.dat",
                "0 STEP",
                "1 1 20 -24 20  1 0 0 0 1 0 0 0 1 3003.dat",
            ]
        ),
        encoding="utf-8",
    )

    cfg = Creator2Config()
    model = Creator2Model(cfg)
    s0b_ckpt = tmp_path / "best_stage0b.pt"
    torch.save({"mesh2token": model.mesh2token.state_dict()}, s0b_ckpt)

    # 2) Prepare Stage 1 pre-encoded part bank & chronological OMR step splits
    #    - Auto-discovers s0b_dir/metadata.json (`set_ids`) with ZERO silent re-splitting
    #    - Extracts unbounded variable-length ports (>16 on 3001.dat!) via ldraw_dir=lib
    s1_dir = tmp_path / "s1_cache"
    meta = prepare_stage1_dataset(
        omr_dir=omr,
        parts_cache_path=s0b_dir / "parts_cache.pt",
        stage0b_ckpt=s0b_ckpt,
        out_dir=s1_dir,
        encoder=model.mesh2token,
        splits_lock_path=lock_path,
        stage0b_meta_path=None,  # auto-discover metadata.json!
        ldraw_dir=lib,
        allow_unassigned_sets=False,
        device="cpu",
        max_steps_per_set=32,
        seed=7,
    )
    assert meta["audit_counts"]["skipped_leakage"] == 1
    assert meta["audit_counts"]["skipped_duplicate"] == 1
    assert meta["audit_counts"]["skipped_unassigned"] == 1  # 2099-1 skipped under strict inheritance
    assert meta["set_overlap_audit"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    inh = meta["stage0b_inheritance_audit"]
    assert inh["source_meta_path"].endswith("metadata.json")
    assert inh["leaked_stage0b_val_or_test_into_train"] == 0
    # Every Stage 0B split set present in Stage 1 MUST keep its exact Stage 0B split
    for sp in ("train", "val", "test"):
        assert set(meta["set_ids"][sp]).issubset(set(s0b_meta["set_ids"][sp]))
    assert meta["num_parts_in_bank"] == 3
    assert meta["max_ports_per_part"] > 16  # 3001.dat unbounded LDraw ports exceed 16!
    assert meta["step_counts"]["train"] >= 3
    for split, n in meta["step_counts"].items():
        assert meta["normal_alignment_audit"][split]["count"] == n

    # 3) Variable-length padded batching + Stage 1 training with frozen Mesh2Token
    train_ds = Stage1SequenceDataset(s1_dir, split="train", max_local_parts=8, hard_neg_prob=0.5)
    val_ds = Stage1SequenceDataset(
        s1_dir, split="val" if meta["step_counts"]["val"] > 0 else "train", max_local_parts=8, hard_neg_prob=0.5
    )
    collate_fn = partial(collate_stage1_batch, e_vocab=train_ds.part_bank.e_vocab)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=collate_fn)

    first_batch = next(iter(train_loader))
    assert "parent_anchor_mask" in first_batch and "child_anchor_mask" in first_batch
    assert first_batch["parent_anchor_mask"].dtype == torch.bool
    assert first_batch["target_mtp_vocab"].shape[-1] == 2

    trainer = Stage1MicrostructureTrainer(
        model,
        StageTrainConfig(device="cpu", grad_accum_steps=1, freeze_mesh2token=True, adamw_lr=5e-4, muon_lr=2e-3),
    )
    load_rep = trainer.load_stage0b_checkpoint(s0b_ckpt)
    assert load_rep["loaded_mesh2token"] is True and load_rep["mesh2token_frozen"] is True

    m2t_before = model.mesh2token.point_mlp[0].weight.detach().clone()
    port_q_before = model.mesh2token.port_query_head.type_head.weight.detach().clone()
    bb_before = model.backbone.final_norm.weight.detach().clone()

    run_dir = tmp_path / "run_s1"
    history = fit_stage1(
        trainer,
        train_loader,
        val_loader=val_loader,
        epochs=2,
        num_loops=1,
        out_dir=run_dir,
    )
    assert len(history) == 2
    # Mesh2Token MUST stay bit-exact frozen (0.00% geometry IoU / port drift!)
    assert torch.equal(model.mesh2token.point_mlp[0].weight.detach(), m2t_before)
    assert torch.equal(model.mesh2token.port_query_head.type_head.weight.detach(), port_q_before)
    # Backbone MUST actively train!
    assert not torch.equal(model.backbone.final_norm.weight.detach(), bb_before)
    assert (run_dir / "best_stage1.pt").is_file()
    assert (run_dir / "last_stage1.pt").is_file()
    assert (run_dir / "history.jsonl").is_file()

    for key in ("val_total", "val_valid_acc"):
        assert key in history[-1] and np.isfinite(history[-1][key])

    # 4) Zero-cheat closed-loop rollout evaluation WITH restored real meshes & unbounded ports
    bank = Stage1PartBank.load(s1_dir / "part_bank.pt")
    vocab = bank.to_dynamic_vocab(model.mesh2token, device="cpu", ldraw_dir=lib)
    assert len(vocab) == 3
    assert all(vocab.get_by_index(i).mesh is not None for i in range(len(vocab)))
    assert vocab.get("3001.dat").active_anchors()[0].shape[0] > 16

    strict_m = evaluate_stage1_rollout(
        model=model,
        vocab=vocab,
        num_episodes=2,
        num_steps=4,
        num_loops=1,
        allow_fallback=False,
        device="cpu",
    )
    assert strict_m["fallback_rate"] == 0.0
    assert strict_m["fine_mesh_ratio"] == 1.0
    assert strict_m["max_ports_per_part"] > 16.0
    assert 0.0 <= strict_m["model_direct_accept_rate"] <= 1.0

    exp_dir = tmp_path / "rollouts"
    assisted_m = evaluate_stage1_rollout(
        model=model,
        vocab=vocab,
        num_episodes=2,
        num_steps=4,
        num_loops=1,
        allow_fallback=True,
        device="cpu",
        export_dir=exp_dir,
    )
    assert assisted_m["fine_mesh_ratio"] == 1.0
    assert assisted_m["mean_parts_placed"] >= 2.0
    assert (exp_dir / "rollout_ep00.jsonl").is_file()
    assert (exp_dir / "rollout_ep01.jsonl").is_file()


def test_stage1_split_inheritance_refuses_empty_or_missing_metadata(tmp_path: Path) -> None:
    """P0 regression: never silently fall back to random re-splitting on bad/missing Stage 0B meta."""
    import pytest

    from creator_base.train.stage1 import _load_stage0b_set_splits

    bad_empty = tmp_path / "bad_meta.json"
    bad_empty.write_text(json.dumps({"set_ids": {"train": [], "val": [], "test": []}}), encoding="utf-8")
    with pytest.raises(ValueError):
        _load_stage0b_set_splits(bad_empty)

    bad_schema = tmp_path / "wrong_schema.json"
    bad_schema.write_text(json.dumps({"other_key": 123}), encoding="utf-8")
    with pytest.raises(ValueError):
        _load_stage0b_set_splits(bad_schema)


def test_stage1_hard_negative_physics_verification_and_ignore_mask(tmp_path: Path) -> None:
    """P1 regression: legal rotations of symmetric 1x1 bricks are NOT mislabeled invalid; -1.0 is masked."""
    from creator_base.context.multiscale_window import AssemblyPartState
    from creator_base.geometry.stage0b_anchors import ROLE_TO_ID
    from creator_base.models.action_heads import ActionHeadsOutput, ContactManifoldOutput

    # 1) Verify assembly_decision_loss cleanly ignores target_valid == -1.0
    B = 2
    cm = ContactManifoldOutput(
        pair_logits=torch.zeros(B, 2, 2, requires_grad=True),
        cos_sin=torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True),
        delta_mm=torch.zeros(B, 3, requires_grad=True),
        p_valid_logit=torch.tensor([5.0, -5.0], requires_grad=True),
        p_valid=torch.tensor([0.99, 0.01]),
    )
    act = ActionHeadsOutput(
        focus_logits=torch.zeros(B, 72, requires_grad=True),
        op_logits=torch.zeros(B, 5, requires_grad=True),
        vocab_query=torch.zeros(B, 448),
        vocab_logits=torch.zeros(B, 2, requires_grad=True),
        color_logits=torch.zeros(B, 8, requires_grad=True),
        contact=cm,
        mtp=None,
        critic_scores=torch.full((B, 3), 0.5),
    )
    bd = assembly_decision_loss(
        actions=act,
        target_focus_idx=torch.tensor([64, 65]),
        target_op=torch.tensor([0, 0]),
        target_vocab_idx=torch.tensor([0, 1]),
        target_pair_flat_idx=torch.tensor([0, 1]),
        target_valid=torch.tensor([-1.0, -1.0]),
    )
    assert "p_valid_bce" not in bd.terms
    assert float(bd.total.item()) == 0.0

    # 2) Verify symmetric 1x1 brick rotated by 45 deg on top of a stud is NOT falsely flagged invalid
    bank = Stage1PartBank(
        part_ids=["3005.dat"],
        e_vocab=torch.zeros(1, 448),
        entries=[
            {
                "part_id": "3005.dat",
                "port_pos_mm": torch.tensor([[0.0, 4.8, 0.0], [0.0, -4.8, 0.0]], dtype=torch.float32),
                "port_normal": torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float32),
                "port_type_logits": torch.zeros(2, 6),
                "port_feat": torch.zeros(2, 64),
                "port_roles": np.array([ROLE_TO_ID["stud"], ROLE_TO_ID["tube_hole"]], dtype=np.int64),
                "centroid_mm": np.zeros(3, dtype=np.float32),
                "bbox_size_mm": np.array([7.8, 9.6, 7.8], dtype=np.float32),
                "obb_center_offset_mm": np.zeros(3, dtype=np.float32),
            }
        ],
    )
    bank.save(tmp_path / "part_bank.pt")
    torch.save([], tmp_path / "steps_train.pt")
    ds = Stage1SequenceDataset(tmp_path, split="train", hard_neg_prob=1.0)

    parent_state = AssemblyPartState(
        instance_id=0,
        part_id="3005.dat",
        vocab_index=0,
        pos_mm=np.array([0.0, 4.8, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=np.array([7.8, 9.6, 7.8], dtype=np.float32),
        color_role=0,
        step_placed=0,
        obb_center_offset_mm=np.zeros(3, dtype=np.float32),
        collision_boxes_local=[
            (np.zeros(3, dtype=np.float32), np.array([7.8, 9.6, 7.8], dtype=np.float32), np.eye(3, dtype=np.float32))
        ],
    )
    base_cs = np.array([1.0, 0.0], dtype=np.float32)
    base_delta = np.zeros(3, dtype=np.float32)
    base_state = ds._make_candidate_state(parent_state, 0, 0, 0, 1, base_cs, base_delta, 1)
    base_chk = ds._verifier.check_placement(base_state, [parent_state])
    assert base_chk.valid

    # Legal 45-deg swivel on open single stud -> MUST NOT be marked invalid!
    rot45 = np.array([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0)], dtype=np.float32)
    assert ds._verify_candidate_invalid(parent_state, [parent_state], 0, 0, 0, 1, rot45, base_delta, base_chk) is False
    # Incompatible stud-to-stud -> MUST be marked invalid!
    assert ds._verify_candidate_invalid(parent_state, [parent_state], 0, 0, 0, 0, base_cs, base_delta, base_chk) is True
    # Penetrating -2.0 mm shift into parent body -> MUST be marked invalid!
    pen_delta = np.array([0.0, 0.0, -2.0], dtype=np.float32)
    assert ds._verify_candidate_invalid(parent_state, [parent_state], 0, 0, 0, 1, base_cs, pen_delta, base_chk) is True


def test_contact_manifold_decode_topk_equivalence_and_pure_model_escape() -> None:
    """PR #12 regression: vectorized decode_topk_pairs matches forward() and escapes occupied-stud dead-loops."""
    torch.manual_seed(123)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    cm_head = model.heads.contact_manifold

    summary = torch.randn(1, cfg.backbone.d_model)
    focus = torch.randn(1, cfg.backbone.d_model)
    m_p, m_c = 6, 5
    p_pos = torch.randn(1, m_p, 3) * 10.0
    p_nrm = torch.nn.functional.normalize(torch.randn(1, m_p, 3), dim=-1)
    p_tl = torch.randn(1, m_p, 6)
    p_ft = torch.randn(1, m_p, 64)
    c_pos = torch.randn(1, m_c, 3) * 10.0
    c_nrm = torch.nn.functional.normalize(torch.randn(1, m_c, 3), dim=-1)
    c_tl = torch.randn(1, m_c, 6)
    c_ft = torch.randn(1, m_c, 64)

    p_idx, c_idx, _scores, cs_all, delta_all, pv_all = cm_head.decode_topk_pairs(
        summary, focus, p_pos, p_nrm, p_tl, p_ft, c_pos, c_nrm, c_tl, c_ft, top_p=4
    )
    assert p_idx.shape == (4,) and c_idx.shape == (4,)
    for r in range(4):
        ref = cm_head(
            summary, focus, p_pos, p_nrm, p_tl, p_ft, c_pos, c_nrm, c_tl, c_ft,
            parent_anchor_idx=p_idx[r : r + 1],
            child_anchor_idx=c_idx[r : r + 1],
        )
        assert torch.allclose(cs_all[r], ref.cos_sin[0], atol=1e-5)
        assert torch.allclose(delta_all[r], ref.delta_mm[0], atol=1e-5)
        assert torch.allclose(pv_all[r], ref.p_valid[0], atol=1e-5)

    # Verify rollout diagnostics report all required rejection & rank telemetry fields
    from creator_base.vocab.dynamic_vocab import DynamicPartVocab

    vocab = DynamicPartVocab(model.mesh2token, device="cpu")
    vocab.register_mesh("3001.dat", make_brick_mesh(2, 4, 3, name="3001.dat"))
    vocab.register_mesh("3003.dat", make_brick_mesh(2, 2, 3, name="3003.dat"))
    m = evaluate_stage1_rollout(
        model=model,
        vocab=vocab,
        num_episodes=1,
        num_steps=4,
        num_loops=1,
        top_k_candidates=2,
        top_f_focus=2,
        top_p_pairs=4,
        max_consecutive_stalls=2,
        allow_fallback=False,
        device="cpu",
    )
    for k in (
        "top_f_focus",
        "top_p_pairs",
        "first_stall_step_mean",
        "total_model_candidates_tried",
        "mean_model_delta_mm",
        "reject_penetration_count",
        "reject_penetration_delta_gt_0p1mm_count",
        "reject_floating_count",
        "reject_below_ground_count",
        "mean_accepted_focus_rank",
        "mean_accepted_vocab_rank",
        "mean_accepted_pair_rank",
    ):
        assert k in m and np.isfinite(m[k])
    assert m["fallback_rate"] == 0.0
    assert m["total_model_candidates_tried"] >= 1.0


def test_pilot_contact_profiles():
    import pytest

    pytest.importorskip("trimesh.ray.ray_pyembree")
    from creator_base.geometry.stage0b_anchors import ROLE_TO_ID
    from creator_base.train.stage1 import _connector_role_to_anchor_role, _match_bank_contact_pair

    def entry(role, kind, width=4.8):
        return {
            "port_pos_mm": torch.zeros(1, 3),
            "port_normal": torch.tensor([[0., 1., 0.]]),
            "port_roles": [_connector_role_to_anchor_role(role)],
            "pilot_ports": [dict(role=role, kind=kind, width=width, section_width=width)],
        }

    pin, axle = entry(4, "pin"), entry(5, "axle")
    hole, cross = entry(3, "round_bore"), entry(3, "cross_bore")
    assert pin["port_roles"] == axle["port_roles"] == [ROLE_TO_ID["axle_hinge"]]
    assert hole["port_roles"] == cross["port_roles"] == [ROLE_TO_ID["tube_hole"]]
    q = np.array([0., 0., 0., 1.])
    origin = np.zeros(3)
    for a, b, expected in [
        (pin, hole, True), (axle, cross, True), (pin, cross, False), (axle, hole, False),
        (pin, entry(3, "round_bore", 6.), False), (axle, entry(3, "unknown_bore"), False),
        (hole, cross, False), (pin, axle, False),
    ]:
        for parent, child in ((a, b), (b, a)):
            result = _match_bank_contact_pair(origin, q, parent, origin, q, child)
            assert (result is not None) == expected


def test_pilot_bank_roundtrip_keeps_training_embeddings(tmp_path, monkeypatch):
    from creator_base.models.mesh2token import Mesh2Token
    from creator_base.train.stage1 import build_stage1_part_bank

    lib = tmp_path / "ldraw"
    _write_ldraw_primitives(lib)
    _write_ldraw_brick(lib / "parts" / "3001.dat", 2, 2)
    enc = Mesh2Token().eval()

    class Detector:
        def ports(self, vertices, faces):
            return [dict(role=3, kind="round_bore", section_width=4.8,
                         point=np.ones(3), normal=np.array([0., 1., 0.]), feature=torch.ones(24))]

    raw = dict(
        points_v1=np.zeros((64, enc.cfg.point_feat_dim), dtype=np.float32),
        global_feat=np.zeros(enc.cfg.global_feat_dim, dtype=np.float32),
        anchor_pos_mm=np.zeros((16, 3)), anchor_normal=np.zeros((16, 3)),
        anchor_valid=np.ones(16, dtype=bool), anchor_type=np.zeros(16, dtype=np.int64),
        centroid_mm=np.array([1., 2., 3.]), bbox_size_mm=np.ones(3),
    )
    cache = tmp_path / "parts.pt"
    torch.save({"3001.dat": raw}, cache)
    kwargs = dict(ldraw_dir=lib, connector=Detector())
    bank = build_stage1_part_bank(cache, enc, **kwargs)
    path = tmp_path / "bank.pt"
    bank.save(path)
    bank = Stage1PartBank.load(path)
    rec = bank.entries[0]
    assert rec["pilot_ports"][0]["kind"] == "round_bore"
    assert rec["pilot_ports"][0]["section_width"] == 4.8
    assert len(rec["pilot_ports"]) == 2
    np.testing.assert_allclose(rec["pilot_ports"][0]["normal"], [0., 1., 0.])
    np.testing.assert_allclose(rec["pilot_ports"][1]["normal"], [0., -1., 0.])
    bank.e_vocab.fill_(0.125)

    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected re-encoding or detection")

    with monkeypatch.context() as m:
        m.setattr(enc, "forward", unexpected)
        m.setattr(Detector, "ports", unexpected)
        row = bank.to_dynamic_vocab(enc, **kwargs).get_by_index(0)
        assert torch.equal(row.e_part, bank.e_vocab[0])
        assert torch.equal(row.anchor_feat, rec["port_feat"])
        assert len(row.ports) == 2
        np.testing.assert_array_equal(row.ports[0]["point"], [0., -1., -2.])
        np.testing.assert_allclose(row.ports[1]["normal"], [0., -1., 0.])
    del rec["pilot_ports"]
    legacy = bank.to_dynamic_vocab(enc, **kwargs).get_by_index(0)
    assert torch.equal(legacy.e_part, bank.e_vocab[0])
    assert len(legacy.ports) == 2
    np.testing.assert_allclose(legacy.ports[0]["normal"], [0., 1., 0.])
    np.testing.assert_allclose(legacy.ports[1]["normal"], [0., -1., 0.])


def test_stage1_failed_action_memory_and_pose_diagnostics(tmp_path: Path) -> None:
    """Verify failed_actions avoids retrying rejected tuples and diagnose_stage1_pose returns all 4 levels."""
    from creator_base.inference.engine import Creator2AssemblyEngine
    from creator_base.train.stage1 import diagnose_stage1_pose

    torch.manual_seed(99)
    lib = tmp_path / "ldraw"
    _write_ldraw_primitives(lib)
    _write_ldraw_brick(lib / "parts" / "3001.dat", 2, 4, 3)
    _write_ldraw_brick(lib / "parts" / "3003.dat", 2, 2, 3)

    omr = tmp_path / "omr"
    omr.mkdir()
    (omr / "1001-1.ldr").write_text(
        "\n".join(
            [
                "1 4 0 0 0    1 0 0 0 1 0 0 0 1 3001.dat",
                "0 STEP",
                "1 1 0 -24 0  1 0 0 0 1 0 0 0 1 3003.dat",
            ]
        ),
        encoding="utf-8",
    )

    s0b_dir = tmp_path / "s0b"
    prepare_stage0b_dataset(
        ldraw_dir=lib, omr_dir=omr, out_dir=s0b_dir, num_replay_queries=8, voxel_resolution=16, seed=3
    )
    model = Creator2Model(Creator2Config()).eval()
    s1_dir = tmp_path / "s1"
    prepare_stage1_dataset(
        omr_dir=omr,
        parts_cache_path=s0b_dir / "parts_cache.pt",
        stage0b_ckpt=None,
        out_dir=s1_dir,
        encoder=model.mesh2token,
        ldraw_dir=lib,
        device="cpu",
        seed=3,
    )

    bank = Stage1PartBank.load(s1_dir / "part_bank.pt")
    vocab = bank.to_dynamic_vocab(model.mesh2token, device="cpu", ldraw_dir=lib)
    steps = torch.load(s1_dir / "steps_train.pt", map_location="cpu", weights_only=False)
    assert len(steps) >= 1

    # 1) 5-level controlled pose diagnostic (including L0 raw OMR pose) runs cleanly
    assert "child_pos_mm" in steps[0] and "child_quat_xyzw" in steps[0]
    rep = diagnose_stage1_pose(
        model=model,
        vocab=vocab,
        steps=steps,
        part_bank=bank,
        max_steps=4,
        num_loops=1,
        top_f_focus=2,
        top_k_candidates=2,
        top_p_pairs=2,
        device="cpu",
    )
    assert rep["steps_evaluated"] == len(steps)
    assert rep["steps_with_l0"] == len(steps)
    assert rep["L0_raw_omr"] is not None
    assert rep["L0_vs_L1_audit"]["max_l0_l1_pos_err_mm"] < 1e-2
    assert rep["L0_vs_L1_audit"]["max_l0_l1_rot_err_deg"] < 0.1
    assert rep["L0_vs_L1_audit"]["parallel_coaxial_count"] == 0
    assert rep["L0_vs_L1_audit"]["has_stud_socket_fine_check"] is True
    assert rep["L0_vs_L1_audit"]["has_axial_fine_check"] is False
    assert isinstance(rep["L0_vs_L1_audit"]["l0_collision_skip_reasons"], dict)
    for lvl in (
        "L0_raw_omr",
        "L1_gt_all",
        "L2_gt_ports_model_pose",
        "L2b_gt_ports_model_angle_zero_delta",
        "L2c_gt_ports_model_snap90_zero_delta",
        "L3_gt_part_model_pair_top1",
        "L3_gt_part_model_pair_topp",
        "L4_full_model",
    ):
        assert lvl in rep and 0.0 <= rep[lvl]["pass_rate"] <= 1.0

    # 1b) Legacy steps_*.pt without child_pos_mm/child_quat_xyzw can backfill L0 via omr_dir
    legacy_steps = [
        {k: v for k, v in r.items() if k not in ("child_pos_mm", "child_quat_xyzw")}
        for r in steps
    ]
    rep_legacy = diagnose_stage1_pose(
        model=model,
        vocab=vocab,
        steps=legacy_steps,
        part_bank=bank,
        omr_dir=omr,
        max_steps=4,
        num_loops=1,
        top_f_focus=2,
        top_k_candidates=2,
        top_p_pairs=2,
        device="cpu",
    )
    assert rep_legacy["steps_with_l0"] == len(steps)
    assert rep_legacy["L0_vs_L1_audit"]["max_l0_l1_pos_err_mm"] < 1e-2
    assert rep_legacy["L0_vs_L1_audit"]["max_l0_l1_rot_err_deg"] < 0.1

    # 1c) require_opposing prevents parallel coaxial (dot=+1) 180-deg flip
    from creator_base.geometry.stage0b_anchors import ROLE_TO_ID
    from creator_base.train.stage1 import _match_bank_contact_pair

    p_ent = {
        "port_pos_mm": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        "port_normal": torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),
        "port_roles": np.array([ROLE_TO_ID["tube_hole"], ROLE_TO_ID["tube_hole"]], dtype=np.int64),
    }
    c_ent = {
        "port_pos_mm": torch.tensor([[0.0, 0.0, 0.0]]),
        "port_normal": torch.tensor([[0.0, 1.0, 0.0]]),
        "port_roles": np.array([ROLE_TO_ID["tube_hole"]], dtype=np.int64),
    }
    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    z0 = np.zeros(3, dtype=np.float32)
    # Must pick opposing index 1 (normal -Y vs +Y, dot=-1) over parallel index 0 (dot=+1)!
    m_opp = _match_bank_contact_pair(z0, q_id, p_ent, z0, q_id, c_ent, require_opposing=True)
    assert m_opp is not None and m_opp[0] == 1 and m_opp[1] == 0
    # Parallel-only entry must be rejected when require_opposing=True
    p_par_only = {
        "port_pos_mm": torch.tensor([[0.0, 0.0, 0.0]]),
        "port_normal": torch.tensor([[0.0, 1.0, 0.0]]),
        "port_roles": np.array([ROLE_TO_ID["tube_hole"]], dtype=np.int64),
    }
    assert _match_bank_contact_pair(z0, q_id, p_par_only, z0, q_id, c_ent, require_opposing=True) is None

    # 2) Pose-quantized failed-action memory prevents retrying identical rejected actions on unchanged state
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, device="cpu")
    seed_entry = vocab.get_by_index(0)
    _, bottom_to_c = engine._collision_body_height_and_y_offset(seed_entry)
    parts = [
        engine._make_part_state(
            entry=seed_entry,
            instance_id=0,
            pos_mm=np.array([0.0, bottom_to_c, 0.0], dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            color_role=0,
            color_hex="#e85d19",
            step_placed=0,
            grounded=True,
            subassembly_id="root",
        )
    ]
    failed: set[tuple] = set()
    ir1, _ = engine.step_build(
        parts=parts, step_id=1, num_loops=1, top_k_candidates=2, top_f_focus=1, top_p_pairs=2,
        force_op="ADD", allow_fallback=False, prefer_model_pose=True, failed_actions=failed,
    )
    if ir1 is None and failed:
        tried_before = int(engine.last_step_diagnostics["model_candidates_tried"])
        assert tried_before > 0
        assert all(len(k) == 5 for k in failed)
        ir2, _ = engine.step_build(
            parts=parts, step_id=1, num_loops=1, top_k_candidates=2, top_f_focus=1, top_p_pairs=2,
            force_op="ADD", allow_fallback=False, prefer_model_pose=True, failed_actions=failed,
        )
        assert ir2 is None
        assert int(engine.last_step_diagnostics["skipped_failed_memory"]) == tried_before
        assert int(engine.last_step_diagnostics["model_candidates_tried"]) == 0


def test_bidirectional_axial_ports_preserve_technic_without_flip() -> None:
    """Bidirectional axial twins preserve parallel pin/axle/hole matings under require_opposing with ~0 deg error."""
    import math

    from creator_base.geometry.stage0b_anchors import ROLE_TO_ID
    from creator_base.train.stage1 import (
        _connector_role_to_anchor_role,
        _expand_bidirectional_axial_ports,
        _expand_ldraw_axial_anchors,
        _match_bank_contact_pair,
        _roundtrip_pose_error,
    )

    def _entry_from_pilot(raw_ports: list[dict], *, include_pilot: bool) -> dict:
        ports = _expand_bidirectional_axial_ports(raw_ports)
        entry = {
            "port_pos_mm": torch.tensor(np.stack([p["point"] for p in ports]), dtype=torch.float32),
            "port_normal": torch.tensor(np.stack([p["normal"] for p in ports]), dtype=torch.float32),
            "port_roles": np.array(
                [_connector_role_to_anchor_role(p["role"]) for p in ports], dtype=np.int64
            ),
        }
        if include_pilot:
            entry["pilot_ports"] = ports
        return entry

    # Stud/socket (role 1/2) must NOT be duplicated
    stud_ports = _expand_bidirectional_axial_ports(
        [dict(role=1, point=np.zeros(3, dtype=np.float32), normal=np.array([0., 1., 0.], dtype=np.float32))]
    )
    assert len(stud_ports) == 1

    raw_pin = [dict(role=4, kind="pin", width=4.8, section_width=4.8,
                    point=np.array([0., 0., 0.], dtype=np.float32),
                    normal=np.array([1., 0., 0.], dtype=np.float32))]
    raw_hole = [dict(role=3, kind="round_bore", width=4.8, section_width=4.8,
                     point=np.array([0., 0., 0.], dtype=np.float32),
                     normal=np.array([1., 0., 0.], dtype=np.float32))]
    raw_axle = [dict(role=5, kind="axle", width=4.8, section_width=4.8,
                     point=np.array([0., 0., 0.], dtype=np.float32),
                     normal=np.array([0., 0., 1.], dtype=np.float32))]
    raw_cross = [dict(role=3, kind="cross_bore", width=4.8, section_width=4.8,
                      point=np.array([0., 0., 0.], dtype=np.float32),
                      normal=np.array([0., 0., 1.], dtype=np.float32))]

    q_id = np.array([0., 0., 0., 1.], dtype=np.float32)
    # Non-trivial 90-deg roll around mating axis X for pin->hole
    q_roll_x = np.array([math.sin(math.pi / 4), 0., 0., math.cos(math.pi / 4)], dtype=np.float32)
    z0 = np.zeros(3, dtype=np.float32)

    # Always test role-level bidirectional axial matching (works without embreex)
    modes = [False]
    try:
        import trimesh.ray.ray_pyembree  # noqa: F401
        modes.append(True)
    except ImportError:
        pass

    for include_pilot in modes:
        pin_entry = _entry_from_pilot(raw_pin, include_pilot=include_pilot)
        hole_entry = _entry_from_pilot(raw_hole, include_pilot=include_pilot)
        axle_entry = _entry_from_pilot(raw_axle, include_pilot=include_pilot)
        cross_entry = _entry_from_pilot(raw_cross, include_pilot=include_pilot)
        assert len(pin_entry["port_roles"]) == 2
        assert len(hole_entry["port_roles"]) == 2

        for parent, child, q_c in ((pin_entry, hole_entry, q_roll_x), (axle_entry, cross_entry, q_id)):
            m = _match_bank_contact_pair(
                z0, q_id, parent, z0, q_c, child, require_opposing=True, select_min_pose_error=True
            )
            assert m is not None
            ia, ib, d = m
            assert d < 1e-4
            rot_err, pos_err = _roundtrip_pose_error(
                z0, q_id,
                parent["port_pos_mm"][ia].numpy(), parent["port_normal"][ia].numpy(),
                z0, q_c,
                child["port_pos_mm"][ib].numpy(), child["port_normal"][ib].numpy(),
            )
            assert rot_err < 1e-2
            assert pos_err < 1e-3

    # LDraw-only axial anchor expansion duplicates horizontal holes & axles, leaves vertical studs untouched
    p_in = np.array([[0., 0., 0.], [4., 0., 0.], [8., 0., 0.]], dtype=np.float32)
    n_in = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=np.float32)
    r_in = np.array([ROLE_TO_ID["stud"], ROLE_TO_ID["tube_hole"], ROLE_TO_ID["axle_hinge"]], dtype=np.int64)
    p_out, n_out, r_out = _expand_ldraw_axial_anchors(p_in, n_in, r_in)
    assert len(r_out) == 5
    np.testing.assert_allclose(n_out[3], [-1., 0., 0.])
    np.testing.assert_allclose(n_out[4], [0., 0., -1.])


def test_l0_collision_forensics_reports_collider_and_skip_reason(tmp_path: Path) -> None:
    """L0 collision forensics reports exact colliding part_id, OBB penetration, skip_reason, and axial capability."""
    from creator_base.train.stage1 import diagnose_stage1_pose

    torch.manual_seed(7)
    lib = tmp_path / "ldraw"
    _write_ldraw_primitives(lib)
    _write_ldraw_brick(lib / "parts" / "3001.dat", 2, 4, 3)
    _write_ldraw_brick(lib / "parts" / "3003.dat", 2, 2, 3)

    omr = tmp_path / "omr"
    omr.mkdir()
    (omr / "1001-1.ldr").write_text(
        "\n".join(
            [
                "1 4 0 0 0    1 0 0 0 1 0 0 0 1 3001.dat",
                "0 STEP",
                "1 1 0 -24 0  1 0 0 0 1 0 0 0 1 3003.dat",
            ]
        ),
        encoding="utf-8",
    )

    s0b_dir = tmp_path / "s0b"
    prepare_stage0b_dataset(
        ldraw_dir=lib, omr_dir=omr, out_dir=s0b_dir, num_replay_queries=8, voxel_resolution=16, seed=7
    )
    model = Creator2Model(Creator2Config()).eval()
    s1_dir = tmp_path / "s1"
    prepare_stage1_dataset(
        omr_dir=omr,
        parts_cache_path=s0b_dir / "parts_cache.pt",
        stage0b_ckpt=None,
        out_dir=s1_dir,
        encoder=model.mesh2token,
        ldraw_dir=lib,
        device="cpu",
        seed=7,
    )
    bank = Stage1PartBank.load(s1_dir / "part_bank.pt")
    vocab = bank.to_dynamic_vocab(model.mesh2token, device="cpu", ldraw_dir=lib)
    steps = torch.load(s1_dir / "steps_train.pt", map_location="cpu", weights_only=False)

    # Shift L0 child 2.0 mm downward into parent brick to force deterministic L0 penetration
    bad_step = dict(steps[0])
    bad_step["child_pos_mm"] = np.asarray(bad_step["child_pos_mm"], dtype=np.float32).copy()
    bad_step["child_pos_mm"][1] -= 2.0

    rep = diagnose_stage1_pose(
        model=model, vocab=vocab, steps=[bad_step], part_bank=bank, max_steps=1, device="cpu"
    )
    assert rep["L0_raw_omr"]["penetration"] == 1
    assert rep["L0_vs_L1_audit"]["has_axial_fine_check"] is False
    assert rep["L0_vs_L1_audit"]["l0_collision_skip_reasons"].get("missing_mesh_or_connector", 0) >= 1
    assert len(rep["failure_cases"]) == 1
    fc = rep["failure_cases"][0]
    assert fc["l0_valid"] is False
    assert len(fc["l0_colliders"]) >= 1
    col = fc["l0_colliders"][0]
    assert col["part_id"] == "3001.dat"
    assert col["is_focus_parent"] is True
    assert col["obb_penetration_mm"] > 1.5
    assert col["mating_gap_triggered"] is False
    assert col["skip_reason"] == "missing_mesh_or_connector"
    assert col["has_axial_fine_check"] is False


def test_inspect_mating_gap_forensics_with_connector(monkeypatch) -> None:
    """Invalid profiles stay blocked. A failed nearest stud must not hide another candidate."""
    import pytest

    pytest.importorskip("trimesh.ray.ray_pyembree")
    from creator_base.connectors.contact import inspect_mating_gap
    from creator_base.context.multiscale_window import AssemblyPartState
    from creator_base.vocab.dynamic_vocab import DynamicPartVocab, VocabPartEntry

    class _FakeModel:
        def affinity(self, a, b):
            return torch.tensor(1.0)

    class _FakeConnector:
        model = _FakeModel()

        def metric(self, a, b):
            return torch.tensor(1.0)

    from creator_base.geometry.mesh_io import make_box_mesh

    model = Creator2Model(Creator2Config()).eval()
    v_mock = DynamicPartVocab(
        encoder=model.mesh2token, device="cpu", connector=_FakeConnector()
    )
    e_zeros = torch.zeros(model.cfg.mesh2token.d_vocab)
    a0 = torch.zeros(1, 3)
    f0 = torch.zeros(1, model.cfg.mesh2token.anchor_feat_dim)
    l0 = torch.zeros(1, 6)
    v_mock._entries.append(
        VocabPartEntry(
            part_id="pin.dat",
            vocab_index=0,
            e_part=e_zeros,
            anchor_pos_mm=a0,
            anchor_normal=a0,
            anchor_type_logits=l0,
            anchor_feat=f0,
            bbox_size_mm=np.ones(3, dtype=np.float32),
            mesh=make_box_mesh((1, 1, 1)),
            ports=[
                dict(
                    role=4,
                    point=np.zeros(3),
                    normal=np.array([1.0, 0.0, 0.0]),
                    width=4.8,
                    feature=torch.ones(4),
                )
            ],
        )
    )
    v_mock._entries.append(
        VocabPartEntry(
            part_id="beam.dat",
            vocab_index=1,
            e_part=e_zeros,
            anchor_pos_mm=a0,
            anchor_normal=a0,
            anchor_type_logits=l0,
            anchor_feat=f0,
            bbox_size_mm=np.ones(3, dtype=np.float32),
            mesh=make_box_mesh((1, 1, 1)),
            ports=[
                dict(
                    role=3,
                    point=np.zeros(3),
                    normal=np.array([-1.0, 0.0, 0.0]),
                    width=4.8,
                    feature=torch.ones(4),
                )
            ],
        )
    )
    st_a = AssemblyPartState(
        instance_id=0,
        part_id="pin.dat",
        vocab_index=0,
        pos_mm=np.zeros(3, dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=np.ones(3, dtype=np.float32),
    )
    st_b = AssemblyPartState(
        instance_id=1,
        part_id="beam.dat",
        vocab_index=1,
        pos_mm=np.zeros(3, dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=np.ones(3, dtype=np.float32),
    )
    fg_ax = inspect_mating_gap(v_mock, st_a, st_b, 0.05)
    assert fg_ax["skip_reason"] == "incompatible_profile"
    assert fg_ax["has_axial_fine_check"] is True
    assert fg_ax["closest_axial_dist_mm"] == 0.0
    assert fg_ax["closest_axial_angle_deg"] == 0.0

    # The old 0.1 mm gate would never have examined either pair.
    v_mock._entries[0].ports = [
        dict(
            role=1,
            point=np.zeros(3),
            normal=np.array([0.0, 1.0, 0.0]),
            width=4.8,
            feature=torch.ones(4),
        )
    ]
    v_mock._entries[1].ports = [
        dict(
            role=2,
            point=np.array([0.25, 0.0, 0.0]),
            normal=np.array([0.0, -1.0, 0.0]),
            width=4.8,
            feature=torch.ones(4),
        )
    ]
    attempts = []

    def fake_gap(base, child, rotation, offset, site, tolerance):
        attempts.append(site["point"][0])
        return None if len(attempts) == 1 else -0.1

    monkeypatch.setattr("creator_base.connectors.contact._mesh_gap", fake_gap)
    ports = v_mock._entries[0].ports
    ports.insert(0, dict(ports[0], point=np.array([-0.06, 0.0, 0.0])))
    fg_ss = inspect_mating_gap(v_mock, st_a, st_b, 0.05)
    assert attempts == [0.0, -0.06]
    assert fg_ss["skip_reason"] == "stud_penetration"
    assert fg_ss["selected_dist_mm"] == pytest.approx(0.31)
    assert fg_ss["closest_stud_socket_dist_mm"] == 0.25
    assert fg_ss["closest_stud_socket_angle_deg"] == 0.0


def test_normal_alignment_audit_handles_empty_and_parallel_axes():
    import pytest

    from creator_base.train.stage1 import _normal_alignment_audit

    assert _normal_alignment_audit([])["max_deg"] is None
    rows = [{"world_normal_dot": dot} for dot in (-1.0000001, -0.99, 0, 1)]
    result = _normal_alignment_audit(rows)
    assert result["count"] == 4 and result["max_deg"] == 180
    assert result["over_5_deg"] == 3 and result["over_90_deg"] == 1
    with pytest.raises(ValueError):
        _normal_alignment_audit([{"world_normal_dot": np.nan}])
