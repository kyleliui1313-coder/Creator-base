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

    # 1) Build Stage 0B cache first (reused by Stage 1 prep!)
    s0b_dir = tmp_path / "s0b_cache"
    prepare_stage0b_dataset(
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

    cfg = Creator2Config()
    model = Creator2Model(cfg)
    s0b_ckpt = tmp_path / "best_stage0b.pt"
    torch.save({"mesh2token": model.mesh2token.state_dict()}, s0b_ckpt)

    # 2) Prepare Stage 1 pre-encoded part bank & chronological OMR step splits
    s1_dir = tmp_path / "s1_cache"
    meta = prepare_stage1_dataset(
        omr_dir=omr,
        parts_cache_path=s0b_dir / "parts_cache.pt",
        stage0b_ckpt=s0b_ckpt,
        out_dir=s1_dir,
        encoder=model.mesh2token,
        splits_lock_path=lock_path,
        stage0b_meta_path=s0b_dir / "stage0b_meta.json",
        device="cpu",
        max_steps_per_set=32,
        seed=7,
    )
    assert meta["audit_counts"]["skipped_leakage"] == 1
    assert meta["audit_counts"]["skipped_duplicate"] == 1
    assert meta["set_overlap_audit"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert meta["num_parts_in_bank"] == 3
    assert meta["step_counts"]["train"] >= 3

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

    # 4) Zero-cheat closed-loop rollout evaluation (strict model-only + assisted + JSONL export)
    bank = Stage1PartBank.load(s1_dir / "part_bank.pt")
    vocab = bank.to_dynamic_vocab(model.mesh2token, device="cpu")
    assert len(vocab) == 3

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
    assert assisted_m["mean_parts_placed"] >= 2.0
    assert (exp_dir / "rollout_ep00.jsonl").is_file()
    assert (exp_dir / "rollout_ep01.jsonl").is_file()
