"""Standardized, reproducible Inference-Time Scaling benchmark suite for Creator-Base.

Supports zero-retraining inference-time scaling sweeps on any trained Creator 2 checkpoint:
  1. Backbone Recurrence Depth Curve: `num_loops in {1, 2, 3, 4}` accuracy vs latency (ms).
  2. Closed-Loop Search Pareto Frontier: `max_candidates in {8, 16, 32, 64, 128}` x
     `top_a in {1, 2, 4}` across 20-step / 50-step strict physical closed-loop rollouts,
     recording success rate, distinct part diversity, P50/P95 step latency (ms), and
     candidate evaluations.

Hard invariants:
  - Never modifies model architecture or parameter counts (39,007,765 <= 40M).
  - Never relaxes PhysicsVerifier 0.05 mm rigid tolerance or adds part-ID whitelists.
  - Strict closed-loop defaults: `allow_fallback=False`, `enable_compliance_settling=False`,
    `require_compatible_contact=True`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from creator_base.config import Creator2Config
from creator_base.models.creator2 import Creator2Model
from creator_base.train.stage1 import (
    Stage1MicrostructureTrainer,
    Stage1PartBank,
    diagnose_stage1_pose,
    evaluate_stage1_rollout,
    rank_part_ids_by_frequency,
    select_stratified_steps,
)
from creator_base.train.stages import StageTrainConfig
from creator_base.vocab.dynamic_vocab import DynamicPartVocab

DEFAULT_LOOPS: tuple[int, ...] = (1, 2, 3, 4)
DEFAULT_MAX_CANDIDATES: tuple[int, ...] = (8, 16, 32, 64, 128)
DEFAULT_TOP_A_VALUES: tuple[int, ...] = (1, 2, 4)
DEFAULT_ROLLOUT_STEPS: tuple[int, ...] = (20, 50)


@dataclass
class LoopScalingRow:
    """One point on the Backbone recurrence depth `num_loops` accuracy-latency curve."""

    num_loops: int
    evaluated_steps: int
    sample_indices_sha256: str
    l2_pass_rate: float
    l2_angle_top2_rate: float
    l2_angle_top4_rate: float
    l3_top1_rate: float
    l3_topp_rate: float
    l3_topp_multi_angle_rate: float
    l4_full_model_rate: float
    mean_l2_angle_err_deg: float
    mean_l2_delta_err_mm: float
    step_latency_p50_ms: float
    step_latency_p95_ms: float
    step_latency_mean_ms: float
    diag_wall_seconds: float
    is_pareto_optimal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchParetoRow:
    """One `(steps, max_candidates, top_a)` cell on the strict closed-loop Pareto frontier."""

    steps_requested: int
    max_candidates: int
    top_a: int
    adaptive_max_angles: int
    num_loops: int
    episodes: int
    completed_episodes: int
    full_episode_success_rate: float
    completion_rate: float
    mean_steps_succeeded: float
    buildable_seed_episodes: int
    buildable_seed_completed_episodes: int
    buildable_seed_full_episode_success_rate: float
    buildable_seed_completion_rate: float
    global_unique_parts_used: int
    mean_unique_parts_placed: float
    top4_part_share: float
    step_p50_ms: float
    step_p95_ms: float
    step_p99_ms: float
    total_candidates_tried: int
    mean_candidates_per_step: float
    budget_exhausted_steps: int
    wall_seconds: float
    is_pareto_optimal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_pareto_frontier(
    rows: Sequence[dict[str, Any]],
    *,
    maximize_key: str,
    minimize_key: str,
    tie_break_maximize_key: str | None = None,
) -> list[bool]:
    """Identify non-dominated Pareto-optimal points (higher `maximize_key`, lower `minimize_key`).

    Row `j` dominates row `i` iff:
      `val_max(j) >= val_max(i)` AND `val_min(j) <= val_min(i)`
      AND (strictly better on at least one of those two axes, OR equal on both and
           strictly better on `tie_break_maximize_key`).
    """
    n = len(rows)
    flags = [True] * n
    for i in range(n):
        xi_max = float(rows[i][maximize_key])
        xi_min = float(rows[i][minimize_key])
        xi_tb = float(rows[i][tie_break_maximize_key]) if tie_break_maximize_key else 0.0
        for j in range(n):
            if i == j:
                continue
            xj_max = float(rows[j][maximize_key])
            xj_min = float(rows[j][minimize_key])
            xj_tb = float(rows[j][tie_break_maximize_key]) if tie_break_maximize_key else 0.0
            if xj_max >= xi_max - 1e-12 and xj_min <= xi_min + 1e-12:
                strictly_better = (xj_max > xi_max + 1e-12) or (xj_min < xi_min - 1e-12)
                if strictly_better or (
                    tie_break_maximize_key is not None and xj_tb > xi_tb + 1e-12
                ):
                    flags[i] = False
                    break
    return flags


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_ints(vals: Sequence[int]) -> str:
    payload = ",".join(str(int(x)) for x in vals).encode("utf8")
    return hashlib.sha256(payload).hexdigest()[:16]


@torch.no_grad()
def _profile_forward_latency_ms(
    model: Creator2Model,
    *,
    num_loops: int,
    local_parts_len: int = 32,
    vocab_size: int = 512,
    warmup: int = 2,
    runs: int = 10,
    device: str = "cpu",
    seed: int = 42,
) -> tuple[float, float, float]:
    """Measure isolated single-step backbone+heads forward latency `(p50_ms, p95_ms, mean_ms)`."""
    dev = torch.device(device)
    m = model.eval().to(dev)
    cfg = m.cfg
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = cfg.backbone.d_model
    n_macro = cfg.backbone.num_global_blocks
    L = int(local_parts_len)

    macro_e = torch.randn((1, n_macro, d), generator=g).to(dev)
    macro_meta = torch.randn((1, n_macro, cfg.backbone.macro_meta_dim), generator=g).to(dev)
    macro_mask = torch.ones((1, n_macro), dtype=torch.bool, device=dev)
    local_e = torch.randn((1, L, d), generator=g).to(dev)
    local_meta = torch.randn((1, L, cfg.backbone.part_meta_dim), generator=g).to(dev)
    local_pos = (torch.randn((1, L, 3), generator=g) * 20.0).to(dev)
    local_quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device=dev).expand(1, L, 4).clone()
    local_mask = torch.ones((1, L), dtype=torch.bool, device=dev)
    local_ct = torch.zeros((1, L, L), dtype=torch.long, device=dev)
    mode_id = torch.zeros((1,), dtype=torch.long, device=dev)
    e_vocab = torch.randn((vocab_size, cfg.mesh2token.d_vocab), generator=g).to(dev)

    def _call():
        m.forward_step(
            macro_e_part=macro_e,
            macro_meta=macro_meta,
            macro_mask=macro_mask,
            local_e_part=local_e,
            local_meta=local_meta,
            local_pos_mm=local_pos,
            local_quat_xyzw=local_quat,
            local_mask=local_mask,
            local_contact_types=local_ct,
            e_vocab=e_vocab,
            mode_id=mode_id,
            num_loops=num_loops,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    for _ in range(max(0, warmup)):
        _call()
    times_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = perf_counter()
        _call()
        times_ms.append((perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(np.mean(arr))


def load_checkpoint_model(
    ckpt_path: str | Path | None,
    *,
    config_path: str | Path | None = None,
    device: str = "cpu",
) -> tuple[Creator2Model, dict[str, Any]]:
    """Load any trained Creator 2 checkpoint and verify hard inference parameter bounds."""
    cfg = Creator2Config.from_yaml(config_path) if config_path else Creator2Config()
    model = Creator2Model(cfg)
    ckpt_meta: dict[str, Any] = {"checkpoint": str(ckpt_path) if ckpt_path else None}
    if ckpt_path is not None:
        cp = Path(ckpt_path)
        trainer = Stage1MicrostructureTrainer(
            model, StageTrainConfig(device=device, freeze_mesh2token=True)
        )
        load_rep = trainer.load_checkpoint(cp)
        ckpt_meta["checkpoint_sha256"] = _sha256_file(cp)
        ckpt_meta["load_report"] = {
            k: v for k, v in load_rep.items() if isinstance(v, (int, float, str, bool))
        }
    model = model.to(device).eval()
    params = model.parameter_summary()
    if params["total_inference"] > 40_000_000:
        raise RuntimeError(
            f"Hard red-line violated: total_inference={params['total_inference']} > 40,000,000"
        )
    ckpt_meta["parameter_summary"] = params
    return model, ckpt_meta


def build_rollout_vocab(
    model: Creator2Model,
    part_bank: Stage1PartBank,
    *,
    freq_steps_path: str | Path | None = None,
    vocab_order: str = "freq",
    max_vocab_parts: int | None = 512,
    ldraw_dir: str | Path | None = None,
    connector_dir: str | Path | None = None,
    device: str = "cpu",
) -> tuple[DynamicPartVocab, str]:
    """Build deterministic frequency-ordered DynamicPartVocab matching docs/STAGE1_EVALUATION.md."""
    ordered_pids = list(part_bank.part_ids)
    vocab_order_used = "alpha"
    if vocab_order == "freq" and freq_steps_path is not None and Path(freq_steps_path).exists():
        freq_steps = torch.load(freq_steps_path, map_location="cpu", weights_only=False)
        ordered_pids = rank_part_ids_by_frequency(part_bank, freq_steps)
        vocab_order_used = "freq"
    if max_vocab_parts is not None and int(max_vocab_parts) > 0:
        part_ids: list[str] | None = ordered_pids[: int(max_vocab_parts)]
    else:
        part_ids = ordered_pids
    connector = None
    if connector_dir is not None and Path(connector_dir).exists():
        from creator_base.connectors import Pilot

        connector = Pilot(connector_dir)
    vocab = part_bank.to_dynamic_vocab(
        model.mesh2token,
        device=device,
        part_ids=part_ids,
        ldraw_dir=ldraw_dir,
        connector=connector,
    )
    return vocab, vocab_order_used


def sweep_num_loops(
    model: Creator2Model,
    vocab: DynamicPartVocab,
    steps: Sequence[dict[str, Any]],
    part_bank: Stage1PartBank,
    *,
    loops: Sequence[int] = DEFAULT_LOOPS,
    max_steps: int = 776,
    stratified: bool = True,
    steps_per_set: int | None = 4,
    seed: int = 42,
    top_f_focus: int = 3,
    top_k_candidates: int = 4,
    top_p_pairs: int = 4,
    top_a_angles: int = 4,
    latency_local_parts: int = 32,
    latency_warmup: int = 2,
    latency_runs: int = 10,
    omr_dir: str | Path | None = None,
    device: str = "cpu",
    cache_dir: str | Path | None = None,
    resume: bool = False,
) -> list[LoopScalingRow]:
    """Sweep Backbone recurrence depth `num_loops in {1, 2, 3, 4}` for accuracy vs latency."""
    cdir = Path(cache_dir) if cache_dir is not None else None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)

    rows: list[LoopScalingRow] = []
    for r in loops:
        r_int = int(r)
        cell_file = (cdir / f"loops_R{r_int}.json") if cdir is not None else None
        if resume and cell_file is not None and cell_file.is_file():
            data = json.loads(cell_file.read_text(encoding="utf8"))
            rows.append(LoopScalingRow(**data))
            continue

        p50_ms, p95_ms, mean_ms = _profile_forward_latency_ms(
            model,
            num_loops=r_int,
            local_parts_len=latency_local_parts,
            vocab_size=max(len(vocab), 1),
            warmup=latency_warmup,
            runs=latency_runs,
            device=device,
            seed=seed,
        )
        t0 = perf_counter()
        diag = diagnose_stage1_pose(
            model=model,
            vocab=vocab,
            steps=steps,
            part_bank=part_bank,
            omr_dir=omr_dir,
            max_steps=max_steps,
            num_loops=r_int,
            top_f_focus=top_f_focus,
            top_k_candidates=top_k_candidates,
            top_p_pairs=top_p_pairs,
            top_a_angles=top_a_angles,
            stratified=stratified,
            steps_per_set=steps_per_set,
            seed=seed,
            device=device,
        )
        wall_s = perf_counter() - t0
        sample_idxs = sorted(int(x) for x in diag.get("sample_indices", []))

        def _rate(key: str) -> float:
            val = diag.get(key)
            if isinstance(val, dict):
                return float(val.get("pass_rate", 0.0))
            return float(val or 0.0)

        row = LoopScalingRow(
            num_loops=r_int,
            evaluated_steps=int(diag.get("steps_evaluated", 0)),
            sample_indices_sha256=_sha256_ints(sample_idxs),
            l2_pass_rate=_rate("L2_gt_ports_model_pose"),
            l2_angle_top2_rate=_rate("L2_angle_top2"),
            l2_angle_top4_rate=_rate("L2_angle_top4"),
            l3_top1_rate=_rate("L3_gt_part_model_pair_top1"),
            l3_topp_rate=_rate("L3_gt_part_model_pair_topp"),
            l3_topp_multi_angle_rate=_rate("L3_gt_part_model_pair_topp_multi_angle"),
            l4_full_model_rate=_rate("L4_full_model"),
            mean_l2_angle_err_deg=float(diag.get("L2_mean_angle_err_deg", 0.0)),
            mean_l2_delta_err_mm=float(diag.get("L2_mean_delta_err_mm", 0.0)),
            step_latency_p50_ms=p50_ms,
            step_latency_p95_ms=p95_ms,
            step_latency_mean_ms=mean_ms,
            diag_wall_seconds=wall_s,
        )
        if cell_file is not None:
            cell_file.write_text(json.dumps(row.to_dict(), indent=2), encoding="utf8")
        print(
            f"[loops] R={r_int}: steps={row.evaluated_steps} L2={row.l2_pass_rate*100:.1f}% "
            f"L3_top1={row.l3_top1_rate*100:.1f}% P50={row.step_latency_p50_ms:.2f}ms "
            f"(wall={row.diag_wall_seconds:.1f}s)",
            flush=True,
        )
        rows.append(row)

    pareto_flags = compute_pareto_frontier(
        [r.to_dict() for r in rows],
        maximize_key="l2_pass_rate",
        minimize_key="step_latency_p50_ms",
        tie_break_maximize_key="l3_top1_rate",
    )
    for row, is_p in zip(rows, pareto_flags):
        row.is_pareto_optimal = bool(is_p)
    return rows


def sweep_search_pareto(
    model: Creator2Model,
    vocab: DynamicPartVocab,
    *,
    rollout_steps_list: Sequence[int] = DEFAULT_ROLLOUT_STEPS,
    max_candidates_list: Sequence[int] = DEFAULT_MAX_CANDIDATES,
    top_a_list: Sequence[int] = DEFAULT_TOP_A_VALUES,
    episodes: int = 20,
    episode_start: int = 0,
    num_loops: int = 2,
    top_f_focus: int = 3,
    top_k_candidates: int = 4,
    top_p_pairs: int = 4,
    adaptive_search: bool = True,
    adaptive_max_focus: int = 6,
    adaptive_max_vocab: int = 8,
    adaptive_max_pairs: int = 16,
    vocab_repeat_penalty: float = 0.5,
    vocab_repeat_window: int = 8,
    vocab_temperature: float = 0.0,
    buildable_seeds_only: bool = False,
    seed: int = 42,
    device: str = "cpu",
    export_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    resume: bool = False,
) -> list[SearchParetoRow]:
    """Sweep `max_candidates x top_a x steps` strict closed-loop rollouts and compute Pareto frontier.

    Strictly enforces zero-cheat verification:
      - `allow_fallback=False`
      - `enable_compliance_settling=False`
      - `require_compatible_contact=True`
      - `PhysicsVerifier` 0.05 mm tolerance untouched
    """
    cdir = Path(cache_dir) if cache_dir is not None else None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)

    all_rows: list[SearchParetoRow] = []
    for n_steps in rollout_steps_list:
        step_rows: list[SearchParetoRow] = []
        for top_a in top_a_list:
            for max_cand in max_candidates_list:
                n_s = int(n_steps)
                a_val = int(top_a)
                mc_val = int(max_cand)
                tag = f"steps{n_s}_cand{mc_val}_topa{a_val}"
                cell_file = (cdir / f"pareto_{tag}.json") if cdir is not None else None
                if resume and cell_file is not None and cell_file.is_file():
                    data = json.loads(cell_file.read_text(encoding="utf8"))
                    step_rows.append(SearchParetoRow(**data))
                    continue

                cell_export = (Path(export_root) / tag) if export_root is not None else None
                t0 = perf_counter()
                res = evaluate_stage1_rollout(
                    model=model,
                    vocab=vocab,
                    num_episodes=episodes,
                    episode_start=episode_start,
                    max_model_candidates=mc_val,
                    num_steps=n_s,
                    num_loops=num_loops,
                    top_k_candidates=top_k_candidates,
                    top_f_focus=top_f_focus,
                    top_p_pairs=top_p_pairs,
                    top_a_angles=a_val,
                    allow_fallback=False,
                    adaptive_search=adaptive_search,
                    adaptive_max_focus=adaptive_max_focus,
                    adaptive_max_vocab=adaptive_max_vocab,
                    adaptive_max_pairs=adaptive_max_pairs,
                    adaptive_max_angles=a_val,
                    vocab_repeat_penalty=vocab_repeat_penalty,
                    vocab_repeat_window=vocab_repeat_window,
                    vocab_temperature=vocab_temperature,
                    buildable_seeds_only=buildable_seeds_only,
                    seed=seed,
                    require_compatible_contact=True,
                    enable_compliance_settling=False,
                    device=device,
                    export_dir=cell_export,
                )
                wall_s = perf_counter() - t0
                step_sec = res.get("step_seconds", {})
                ep_count = int(res.get("episodes", 0))
                total_steps_exec = max(
                    sum(int(e.get("steps_succeeded", 0)) for e in res.get("episode_summaries", []))
                    + len(res.get("budget_exhausted_steps", [])),
                    1,
                )
                total_cands = int(round(float(res.get("total_model_candidates_tried", 0.0))))
                row = SearchParetoRow(
                    steps_requested=n_s,
                    max_candidates=mc_val,
                    top_a=a_val,
                    adaptive_max_angles=a_val,
                    num_loops=int(num_loops),
                    episodes=ep_count,
                    completed_episodes=int(res.get("completed_episodes", 0)),
                    full_episode_success_rate=float(res.get("full_episode_success_rate", 0.0)),
                    completion_rate=float(res.get("completion_rate", 0.0)),
                    mean_steps_succeeded=float(res.get("mean_steps_succeeded", 0.0)),
                    buildable_seed_episodes=int(res.get("buildable_seed_episodes", 0)),
                    buildable_seed_completed_episodes=int(res.get("buildable_seed_completed_episodes", 0)),
                    buildable_seed_full_episode_success_rate=float(
                        res.get("buildable_seed_full_episode_success_rate", 0.0)
                    ),
                    buildable_seed_completion_rate=float(res.get("buildable_seed_completion_rate", 0.0)),
                    global_unique_parts_used=int(res.get("global_unique_parts_used", 0)),
                    mean_unique_parts_placed=float(res.get("mean_unique_parts_placed", 0.0)),
                    top4_part_share=float(res.get("top4_part_share", 0.0)),
                    step_p50_ms=float(step_sec.get("p50", 0.0)) * 1000.0,
                    step_p95_ms=float(step_sec.get("p95", 0.0)) * 1000.0,
                    step_p99_ms=float(step_sec.get("p99", 0.0)) * 1000.0,
                    total_candidates_tried=total_cands,
                    mean_candidates_per_step=float(total_cands) / float(total_steps_exec),
                    budget_exhausted_steps=int(len(res.get("budget_exhausted_steps", []))),
                    wall_seconds=wall_s,
                )
                if cell_file is not None:
                    cell_file.write_text(json.dumps(row.to_dict(), indent=2), encoding="utf8")
                print(
                    f"[pareto] steps={n_s} max_cand={mc_val} top_a={a_val}: "
                    f"succ={row.completed_episodes}/{row.episodes} "
                    f"comp={row.completion_rate*100:.1f}% parts={row.global_unique_parts_used} "
                    f"P50={row.step_p50_ms:.1f}ms cands={row.total_candidates_tried} "
                    f"(wall={row.wall_seconds:.1f}s)",
                    flush=True,
                )
                step_rows.append(row)

        pareto_flags = compute_pareto_frontier(
            [r.to_dict() for r in step_rows],
            maximize_key="full_episode_success_rate",
            minimize_key="step_p50_ms",
            tie_break_maximize_key="completion_rate",
        )
        for row, is_p in zip(step_rows, pareto_flags):
            row.is_pareto_optimal = bool(is_p)
        all_rows.extend(step_rows)
    return all_rows


def render_markdown_report(
    *,
    meta: dict[str, Any],
    loop_rows: Sequence[LoopScalingRow],
    pareto_rows: Sequence[SearchParetoRow],
) -> str:
    """Format reproducible Markdown summary tables for loop scaling and search Pareto frontiers."""
    lines: list[str] = [
        "# Creator-Base Inference-Time Scaling Report",
        "",
        f"- Checkpoint: `{meta.get('checkpoint')}`",
        f"- Parameters: `total_inference={meta.get('parameter_summary', {}).get('total_inference')}`, "
        f"`mesh2token={meta.get('parameter_summary', {}).get('mesh2token')}`",
        "",
    ]
    if loop_rows:
        lines.extend(
            [
                "## 1. Backbone Recurrence Depth (`num_loops`) Accuracy–Latency Curve",
                "",
                "| `num_loops` | Steps | L2 Pass | L2 Ang Top-4 | L3 Top-1 | L4 Full | P50 (ms) | P95 (ms) | Pareto |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for r in loop_rows:
            lines.append(
                f"| {r.num_loops} | {r.evaluated_steps} | {r.l2_pass_rate*100:.1f}% | "
                f"{r.l2_angle_top4_rate*100:.1f}% | {r.l3_top1_rate*100:.1f}% | "
                f"{r.l4_full_model_rate*100:.1f}% | {r.step_latency_p50_ms:.2f} | "
                f"{r.step_latency_p95_ms:.2f} | {'YES' if r.is_pareto_optimal else ''} |"
            )
        lines.append("")

    if pareto_rows:
        lines.append("## 2. Strict Closed-Loop Search Budget × Top-A Pareto Frontier")
        lines.append("")
        by_steps: dict[int, list[SearchParetoRow]] = {}
        for r in pareto_rows:
            by_steps.setdefault(r.steps_requested, []).append(r)
        for n_steps, group in sorted(by_steps.items()):
            lines.extend(
                [
                    f"### {n_steps}-Step Strict Rollout",
                    "",
                    "| `max_cand` | `Top-A` | Full Success | Buildable Success | Completion | Distinct Parts | P50 (ms) | P95 (ms) | Candidates | Budget Hits | Pareto |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
                ]
            )
            for r in group:
                lines.append(
                    f"| {r.max_candidates} | {r.top_a} | "
                    f"{r.completed_episodes}/{r.episodes} ({r.full_episode_success_rate*100:.1f}%) | "
                    f"{r.buildable_seed_completed_episodes}/{r.buildable_seed_episodes} "
                    f"({r.buildable_seed_full_episode_success_rate*100:.1f}%) | "
                    f"{r.completion_rate*100:.1f}% | {r.global_unique_parts_used} | "
                    f"{r.step_p50_ms:.1f} | {r.step_p95_ms:.1f} | {r.total_candidates_tried} | "
                    f"{r.budget_exhausted_steps} | {'YES' if r.is_pareto_optimal else ''} |"
                )
            lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Creator-Base Standardized Inference-Time Scaling Suite")
    p.add_argument("--ckpt", type=Path, required=True, help="Trained Creator 2 checkpoint (.pt)")
    p.add_argument("--config", type=Path, default=None, help="Optional YAML config override")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory with part_bank.pt and steps_{train,test}.pt")
    p.add_argument("--ldraw-dir", type=Path, default=Path("data/raw/ldraw"))
    p.add_argument("--connector-dir", type=Path, default=Path("checkpoints/connectors_v2"))
    p.add_argument("--omr-dir", type=Path, default=None, help="Optional OMR directory for L0 diagnostics")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--mode", choices=("all", "loops", "pareto"), default="all")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for reports & cell cache")
    p.add_argument("--resume", action="store_true", help="Reuse cached per-cell JSONs under out-dir/cells")
    p.add_argument("--seed", type=int, default=42)

    # Sweep 1: num_loops
    p.add_argument("--loops", type=int, nargs="+", default=list(DEFAULT_LOOPS))
    p.add_argument("--pose-split", type=str, default="test")
    p.add_argument("--pose-max-steps", type=int, default=776)
    p.add_argument("--pose-steps-per-set", type=int, default=4)
    p.add_argument("--latency-runs", type=int, default=10)

    # Sweep 2: search Pareto
    p.add_argument("--rollout-steps", type=int, nargs="+", default=list(DEFAULT_ROLLOUT_STEPS))
    p.add_argument("--max-candidates", type=int, nargs="+", default=list(DEFAULT_MAX_CANDIDATES))
    p.add_argument("--top-a-values", type=int, nargs="+", default=list(DEFAULT_TOP_A_VALUES))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--episode-start", type=int, default=0)
    p.add_argument("--pareto-num-loops", type=int, default=2)
    p.add_argument("--vocab-order", choices=("freq", "alpha"), default="freq")
    p.add_argument("--max-vocab-parts", type=int, default=512)
    p.add_argument("--vocab-repeat-penalty", type=float, default=0.5)
    p.add_argument("--vocab-temperature", type=float, default=0.0)
    p.add_argument("--buildable-seeds-only", action="store_true")
    p.add_argument("--export-rollouts", action="store_true", help="Save per-cell rollout JSONLs")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = args.out_dir / "cells"

    model, meta = load_checkpoint_model(args.ckpt, config_path=args.config, device=args.device)
    bank = Stage1PartBank.load(args.data_dir / "part_bank.pt")

    loop_rows: list[LoopScalingRow] = []
    if args.mode in ("all", "loops"):
        pose_steps = torch.load(
            args.data_dir / f"steps_{args.pose_split}.pt", map_location="cpu", weights_only=False
        )
        step_limit = None if args.pose_max_steps <= 0 else int(args.pose_max_steps)
        target_slice = select_stratified_steps(
            pose_steps, max_steps=step_limit, steps_per_set=args.pose_steps_per_set, seed=args.seed
        )
        used_pids: list[str] = []
        seen: set[str] = set()
        for rec in target_slice:
            for v in list(rec["prior_vocab_idx"]) + [int(rec["child_vocab_idx"])]:
                pid = bank.part_ids[int(v)]
                if pid not in seen:
                    seen.add(pid)
                    used_pids.append(pid)
        connector = None
        if args.connector_dir and Path(args.connector_dir).exists():
            from creator_base.connectors import Pilot

            connector = Pilot(args.connector_dir)
        pose_vocab = bank.to_dynamic_vocab(
            model.mesh2token,
            device=args.device,
            part_ids=used_pids,
            ldraw_dir=args.ldraw_dir,
            connector=connector,
        )
        loop_rows = sweep_num_loops(
            model=model,
            vocab=pose_vocab,
            steps=pose_steps,
            part_bank=bank,
            loops=args.loops,
            max_steps=args.pose_max_steps,
            stratified=True,
            steps_per_set=args.pose_steps_per_set,
            seed=args.seed,
            latency_runs=args.latency_runs,
            omr_dir=args.omr_dir,
            device=args.device,
            cache_dir=cells_dir,
            resume=args.resume,
        )

    pareto_rows: list[SearchParetoRow] = []
    vocab_order_used = None
    if args.mode in ("all", "pareto"):
        rollout_vocab, vocab_order_used = build_rollout_vocab(
            model,
            bank,
            freq_steps_path=args.data_dir / "steps_train.pt",
            vocab_order=args.vocab_order,
            max_vocab_parts=args.max_vocab_parts,
            ldraw_dir=args.ldraw_dir,
            connector_dir=args.connector_dir,
            device=args.device,
        )
        pareto_rows = sweep_search_pareto(
            model=model,
            vocab=rollout_vocab,
            rollout_steps_list=args.rollout_steps,
            max_candidates_list=args.max_candidates,
            top_a_list=args.top_a_values,
            episodes=args.episodes,
            episode_start=args.episode_start,
            num_loops=args.pareto_num_loops,
            vocab_repeat_penalty=args.vocab_repeat_penalty,
            vocab_temperature=args.vocab_temperature,
            buildable_seeds_only=args.buildable_seeds_only,
            seed=args.seed,
            device=args.device,
            export_root=(args.out_dir / "rollouts") if args.export_rollouts else None,
            cache_dir=cells_dir,
            resume=args.resume,
        )

    meta["vocab_order_used"] = vocab_order_used
    meta["seed"] = int(args.seed)
    meta["device"] = args.device
    report = {
        "meta": meta,
        "loop_scaling": [r.to_dict() for r in loop_rows],
        "search_pareto": [r.to_dict() for r in pareto_rows],
    }
    json_path = args.out_dir / "scaling_report.json"
    md_path = args.out_dir / "scaling_summary.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    md_text = render_markdown_report(meta=meta, loop_rows=loop_rows, pareto_rows=pareto_rows)
    md_path.write_text(md_text, encoding="utf8")
    print(md_text)


if __name__ == "__main__":
    main()
