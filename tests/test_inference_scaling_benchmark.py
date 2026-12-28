"""Tests for standardized Inference-Time Scaling benchmark suite (PR C)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.inference_scaling import (
    DEFAULT_LOOPS,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_ROLLOUT_STEPS,
    DEFAULT_TOP_A_VALUES,
    build_arg_parser,
    compute_pareto_frontier,
    render_markdown_report,
    sweep_num_loops,
    sweep_search_pareto,
)
from creator_base.config import Creator2Config
from creator_base.geometry.mesh_io import make_brick_mesh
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


def test_sweep_num_loops_and_search_pareto_end_to_end_with_resume(tmp_path):
    torch.manual_seed(42)
    model = Creator2Model(Creator2Config()).eval()
    assert model.parameter_summary()["total_inference"] == 39_007_765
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
    # All 4 loop counts must evaluate the exact same cohort
    assert len({r.sample_indices_sha256 for r in loop_rows}) == 1
    assert all(r.evaluated_steps == 4 for r in loop_rows)
    assert all(r.step_latency_p50_ms > 0.0 and r.step_latency_p95_ms >= r.step_latency_p50_ms for r in loop_rows)
    assert any(r.is_pareto_optimal for r in loop_rows)

    # Resume must load cached JSON files cleanly with identical values
    loop_rows_resumed = sweep_num_loops(
        model=model,
        vocab=vocab,
        steps=steps,
        part_bank=bank,
        loops=(1, 2, 3, 4),
        max_steps=4,
        cache_dir=cells_dir,
        resume=True,
    )
    assert [r.step_latency_p50_ms for r in loop_rows_resumed] == [r.step_latency_p50_ms for r in loop_rows]

    pareto_rows = sweep_search_pareto(
        model=model,
        vocab=vocab,
        rollout_steps_list=(2,),
        max_candidates_list=(8, 16),
        top_a_list=(1, 2),
        episodes=2,
        num_loops=1,
        seed=42,
        device="cpu",
        cache_dir=cells_dir,
        resume=False,
    )
    assert len(pareto_rows) == 4
    assert any(r.is_pareto_optimal for r in pareto_rows)
    for r in pareto_rows:
        assert r.steps_requested == 2
        assert r.max_candidates in (8, 16)
        assert r.top_a in (1, 2)
        assert 0.0 <= r.full_episode_success_rate <= 1.0
        assert r.step_p50_ms >= 0.0 and r.step_p95_ms >= r.step_p50_ms
        assert r.total_candidates_tried >= 0

    # Resume search Pareto cells cleanly
    pareto_resumed = sweep_search_pareto(
        model=model,
        vocab=vocab,
        rollout_steps_list=(2,),
        max_candidates_list=(8, 16),
        top_a_list=(1, 2),
        episodes=2,
        num_loops=1,
        cache_dir=cells_dir,
        resume=True,
    )
    assert [r.to_dict() for r in pareto_resumed] == [r.to_dict() for r in pareto_rows]

    md = render_markdown_report(
        meta={"checkpoint": "synthetic", "parameter_summary": model.parameter_summary()},
        loop_rows=loop_rows,
        pareto_rows=pareto_rows,
    )
    assert "Backbone Recurrence Depth" in md
    assert "Strict Closed-Loop Search Budget" in md
    assert "| 1 |" in md and "| 4 |" in md
