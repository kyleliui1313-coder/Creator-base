"""Tests for standardized Inference-Time Scaling benchmark suite (PR C / #26)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from benchmarks.inference_scaling import (
    DEFAULT_LOOPS,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_ROLLOUT_STEPS,
    DEFAULT_TOP_A_VALUES,
    build_arg_parser,
    build_rollout_vocab,
    compute_pareto_frontier,
    load_checkpoint_model,
    render_markdown_report,
    sweep_num_loops,
    sweep_search_pareto,
)
from creator_base.config import Creator2Config
from creator_base.models.creator2 import Creator2Model
from creator_base.train.stage1 import Stage1PartBank


def test_default_scaling_grids_match_spec():
    assert DEFAULT_LOOPS == (1, 2, 3, 4)
    assert DEFAULT_MAX_CANDIDATES == (8, 16, 32, 64, 128)
    assert DEFAULT_TOP_A_VALUES == (1, 2, 4)
    assert DEFAULT_ROLLOUT_STEPS == (20, 50)
    args = build_arg_parser().parse_args(
        ["--ckpt", "dummy.pt", "--data-dir", "data", "--out-dir", "out"]
    )
    assert tuple(args.loops) == (1, 2, 3, 4)
    assert tuple(args.max_candidates) == (8, 16, 32, 64, 128)
    assert tuple(args.top_a_values) == (1, 2, 4)
    assert tuple(args.rollout_steps) == (20, 50)


def test_compute_pareto_frontier_dominance_and_ties():
    rows = [
        {"name": "fast_low", "acc": 0.50, "ms": 10.0, "tb": 0.6},
        {"name": "dominated", "acc": 0.50, "ms": 20.0, "tb": 0.5},
        {"name": "mid", "acc": 0.75, "ms": 18.0, "tb": 0.8},
        {"name": "best_slow", "acc": 0.90, "ms": 40.0, "tb": 0.9},
        {"name": "dominated_tie", "acc": 0.75, "ms": 18.0, "tb": 0.7},
    ]
    flags = compute_pareto_frontier(
        rows, maximize_key="acc", minimize_key="ms", tie_break_maximize_key="tb"
    )
    assert flags == [True, False, True, True, False]


def _make_tiny_bank_and_steps(model: Creator2Model):
    def _entry(pid: str, w: float):
        return {
            "part_id": pid,
            "port_pos_mm": torch.tensor([[0.0, 4.8, 0.0], [0.0, -4.8, 0.0]], dtype=torch.float32),
            "port_normal": torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float32),
            "port_type_logits": torch.zeros(2, 6),
            "port_feat": torch.zeros(2, 64),
            "port_roles": np.array([1, 2], dtype=np.int64),
            "centroid_mm": np.zeros(3, dtype=np.float32),
            "bbox_size_mm": np.array([w, 9.6, 7.8], dtype=np.float32),
            "obb_center_offset_mm": np.zeros(3, dtype=np.float32),
        }

    bank = Stage1PartBank(
        part_ids=["brick_a", "brick_b"],
        e_vocab=torch.randn(2, model.cfg.mesh2token.d_vocab),
        entries=[_entry("brick_a", 15.8), _entry("brick_b", 7.8)],
    )
    vocab = bank.to_dynamic_vocab(model.mesh2token, device="cpu")
    e0 = vocab.get("brick_a")
    e1 = vocab.get("brick_b")
    steps = [
        {
            "set_id": f"set_{i}",
            "prior_vocab_idx": [0],
            "prior_pos_mm": np.array([[0.0, float(e0.bbox_size_mm[1] * 0.5), 0.0]], dtype=np.float32),
            "prior_quat_xyzw": np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            "prior_color_role": [0],
            "prior_step": [0],
            "focus_idx_in_prior": 0,
            "child_vocab_idx": 1,
            "child_color_role": 0,
            "child_step": 1,
            "parent_port_idx": 0,
            "child_port_idx": 1,
            "target_cos_sin": np.array([1.0, 0.0], dtype=np.float32),
            "target_delta_mm": np.zeros(3, dtype=np.float32),
            "child_pos_mm": np.array(
                [0.0, float(e0.bbox_size_mm[1] + e1.bbox_size_mm[1] * 0.5), 0.0], dtype=np.float32
            ),
            "child_quat_xyzw": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
        for i in range(4)
    ]
    return bank, vocab, steps


def test_checkpoint_integrity_rejects_dummy_and_partial_weights(tmp_path):
    """Fake/partial checkpoints must raise ValueError instead of evaluating random weights."""
    fake_ckpt = tmp_path / "fake.pt"
    torch.save({"model": {"unrelated.weight": torch.zeros(1)}, "epoch": 0}, fake_ckpt)
    with pytest.raises(ValueError, match="unexpected"):
        load_checkpoint_model(fake_ckpt)

    partial_ckpt = tmp_path / "partial.pt"
    m = Creator2Model(Creator2Config()).eval()
    sd = m.state_dict()
    only_one = {next(iter(sd.keys())): next(iter(sd.values()))}
    torch.save({"model": only_one, "epoch": 1}, partial_ckpt)
    with pytest.raises(ValueError, match="incomplete"):
        load_checkpoint_model(partial_ckpt)

    # Valid complete checkpoint loads cleanly
    good_ckpt = tmp_path / "good.pt"
    torch.save({"model": sd, "epoch": 6}, good_ckpt)
    loaded, meta = load_checkpoint_model(good_ckpt)
    assert loaded.parameter_summary()["total_inference"] == 39_500_693
    assert meta["load_report"]["epoch"] == 6
    assert meta["checkpoint_sha256"]


def test_strict_physical_audit_refuses_degraded_assets_or_relaxed_tolerance(tmp_path):
    """Official strict benchmark must fail fast if connector_dir, meshes, or 0.05 mm tolerance degrade."""
    model = Creator2Model(Creator2Config()).eval()
    bank, vocab_no_mesh, _ = _make_tiny_bank_and_steps(model)

    with pytest.raises(FileNotFoundError, match="connector_dir"):
        build_rollout_vocab(
            model, bank, connector_dir=tmp_path / "missing_pilot", strict_physical_audit=True
        )

    with pytest.raises(RuntimeError, match="fine_mesh_ratio"):
        sweep_search_pareto(
            model=model,
            vocab=vocab_no_mesh,
            rollout_steps_list=(2,),
            max_candidates_list=(8,),
            top_a_list=(1,),
            episodes=1,
            strict_physical_audit=True,
        )

    bad_cfg = Creator2Config()
    bad_cfg.verifier.penetration_tolerance_mm = 0.10
    bad_model = Creator2Model(bad_cfg).eval()
    with pytest.raises(RuntimeError, match="penetration_tolerance_mm"):
        sweep_search_pareto(
            model=bad_model,
            vocab=vocab_no_mesh,
            rollout_steps_list=(2,),
            max_candidates_list=(8,),
            top_a_list=(1,),
            episodes=1,
            strict_physical_audit=False,
        )


def test_resume_cache_isolation_and_exact_executed_step_denominator(tmp_path):
    """Changing num_loops/seed/config with --resume must never reuse stale cache cells."""
    torch.manual_seed(42)
    model = Creator2Model(Creator2Config()).eval()
    assert model.parameter_summary()["total_inference"] == 39_500_693
    bank, vocab, steps = _make_tiny_bank_and_steps(model)

    cells_dir = tmp_path / "cells"
    loop_rows = sweep_num_loops(
        model=model,
        vocab=vocab,
        steps=steps,
        part_bank=bank,
        loops=(1, 2, 3, 4),
        max_steps=4,
        stratified=True,
        steps_per_set=1,
        seed=42,
        latency_local_parts=8,
        latency_warmup=1,
        latency_runs=2,
        device="cpu",
        cache_dir=cells_dir,
        resume=False,
    )
    assert [r.num_loops for r in loop_rows] == [1, 2, 3, 4]
    assert len({r.sample_indices_sha256 for r in loop_rows}) == 1
    assert all(r.evaluated_steps == 4 for r in loop_rows)
    assert any(r.is_pareto_optimal for r in loop_rows)

    # Identical parameters with resume=True hit cache
    loop_rows_resumed = sweep_num_loops(
        model=model,
        vocab=vocab,
        steps=steps,
        part_bank=bank,
        loops=(1, 2, 3, 4),
        max_steps=4,
        stratified=True,
        steps_per_set=1,
        seed=42,
        latency_local_parts=8,
        latency_warmup=1,
        latency_runs=2,
        device="cpu",
        cache_dir=cells_dir,
        resume=True,
    )
    assert [r.to_dict() for r in loop_rows_resumed] == [r.to_dict() for r in loop_rows]

    # Exact reproduction of reviewer bug: run num_loops=1, then change to num_loops=4 with resume=True
    r1_rows = sweep_search_pareto(
        model=model,
        vocab=vocab,
        rollout_steps_list=(2,),
        max_candidates_list=(8,),
        top_a_list=(1,),
        episodes=2,
        num_loops=1,
        seed=42,
        device="cpu",
        cache_dir=cells_dir,
        resume=True,
        strict_physical_audit=False,
    )
    assert r1_rows[0].num_loops == 1
    assert r1_rows[0].total_steps_executed >= 2  # counts stalled/failed steps too!
    assert r1_rows[0].mean_candidates_per_step == pytest.approx(
        r1_rows[0].total_candidates_tried / max(r1_rows[0].total_steps_executed, 1)
    )

    r4_rows = sweep_search_pareto(
        model=model,
        vocab=vocab,
        rollout_steps_list=(2,),
        max_candidates_list=(8,),
        top_a_list=(1,),
        episodes=2,
        num_loops=4,
        seed=42,
        device="cpu",
        cache_dir=cells_dir,
        resume=True,
        strict_physical_audit=False,
    )
    assert r4_rows[0].num_loops == 4
    assert r4_rows[0].cache_signature != r1_rows[0].cache_signature

    md = render_markdown_report(
        meta={"checkpoint": "synthetic", "parameter_summary": model.parameter_summary()},
        loop_rows=loop_rows,
        pareto_rows=r1_rows + r4_rows,
    )
    assert "Backbone Recurrence Depth" in md
    assert "Strict Closed-Loop Search Budget" in md
