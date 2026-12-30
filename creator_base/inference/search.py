"""Verifier-Guided Test-Time Compute Scaling: Best-of-N Rollouts & Multi-Step Beam Search.

All trajectories obey the strict 0.05 mm PhysicsVerifier safety net (`allow_fallback=False`,
`enable_compliance_settling=False`, `require_compatible_contact=True`). Scoring uses only
deterministic physical & structural metrics (`PhysicsVerifier.evaluate_assembly`, completion,
multi-support stability, parsimony, and part diversity) — zero heuristics or part whitelists.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch

from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.ir.action_ir import AsyncAssemblyQueue
from creator_base.verifier.physics_verifier import AssemblyMetrics, PhysicsVerifier


def _repopulate_action_queue(queue_obj: Any, actions: Sequence[Any]) -> None:
    """Replace an engine's action_queue contents with ONLY the winning trajectory's actions."""
    if queue_obj is None:
        return
    if hasattr(queue_obj, "clear"):
        queue_obj.clear()
    if hasattr(queue_obj, "push"):
        for act in actions:
            queue_obj.push(act)


@dataclass
class VerifiedTrajectoryResult:
    """One complete verified rollout trajectory with deterministic structural score."""

    parts: list[AssemblyPartState]
    steps_succeeded: int
    steps_requested: int
    metrics: AssemblyMetrics
    unique_parts_placed: int
    bbox_span_mm: float
    mean_n_support: float
    total_candidates_tried: int
    wall_seconds: float
    composite_score: float
    rollout_seed: int
    r1_accepts: int = 0
    r2_escalations: int = 0
    actions: list[Any] = field(default_factory=list)

    @property
    def is_physically_valid(self) -> bool:
        """Hard physical gate: 0.05 mm zero penetration AND single connected component."""
        return bool(self.metrics.zero_penetration and self.metrics.single_connected)

    @property
    def strict_success(self) -> bool:
        """Strict episode success requiring full step completion AND physical validity."""
        return bool(self.steps_succeeded == self.steps_requested and self.is_physically_valid)


def compute_trajectory_score(
    parts: Sequence[AssemblyPartState],
    steps_succeeded: int,
    steps_requested: int,
    metrics: AssemblyMetrics,
    mean_n_support: float = 1.0,
) -> tuple[float, int, float]:
    """Deterministic structural & diversity composite score for Verifier-Guided Scaling.

    Prioritizes:
      1. Full physical completion (`steps_succeeded / steps_requested`) & single connectivity
      2. Physical stability (`metrics.stability_score` & multi-support ratio)
      3. Structural parsimony (`metrics.parsimony_score`) & part diversity (anti-collapse)
      4. 3D geometric span (`bbox_span_mm`)
    """
    completion = float(steps_succeeded) / float(max(steps_requested, 1))
    placed = parts[1:] if len(parts) > 1 else parts
    unique_placed = len({p.part_id for p in placed}) if placed else 0
    if len(parts) >= 2:
        pts = np.stack([p.pos_mm for p in parts], axis=0)
        bbox_span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    else:
        bbox_span = 0.0

    # Hard physical penalty if penetration or disconnected (ensures valid trajectories always win)
    if metrics.zero_penetration and metrics.single_connected:
        valid_bonus = 1.0
    else:
        valid_bonus = (-100.0 if not metrics.zero_penetration else 0.0) + (
            -50.0 if not metrics.single_connected else 0.0
        )
    diversity_term = min(float(unique_placed) / max(min(float(steps_requested) * 0.5, 12.0), 1.0), 1.0)
    span_term = min(bbox_span / 160.0, 1.0)
    support_term = min(max(float(mean_n_support) - 1.0, 0.0) / 1.5, 1.0)

    score = (
        2.5 * completion
        + valid_bonus
        + 0.6 * float(metrics.stability_score)
        + 0.3 * float(metrics.parsimony_score)
        + 0.5 * diversity_term
        + 0.25 * span_term
        + 0.25 * support_term
    )
    return float(score), int(unique_placed), float(bbox_span)


def run_single_verified_rollout(
    engine: Creator2AssemblyEngine,
    seed_part: AssemblyPartState,
    *,
    num_steps: int = 20,
    num_loops: int = 2,
    top_f_focus: int = 3,
    vocab_temperature: float = 0.35,
    vocab_repeat_penalty: float = 0.5,
    vocab_repeat_window: int = 8,
    top_a_angles: int = 1,
    adaptive_max_angles: int = 4,
    max_model_candidates: int | None = 64,
    max_consecutive_stalls: int = 3,
    rollout_seed: int = 42,
) -> VerifiedTrajectoryResult:
    """Execute one strict physical closed-loop rollout from a given grounded seed part."""
    t0 = perf_counter()
    parts: list[AssemblyPartState] = [copy.deepcopy(seed_part)]
    engine.verifier._cg_adj = None
    engine.verifier._cg_sigs = None
    occupied_ports: set[tuple[int, int]] = set()
    failed_actions: set[tuple] = set()
    rng = torch.Generator(device=engine.device).manual_seed(int(rollout_seed))

    steps_ok = 0
    stalls = 0
    total_cands = 0
    n_supports: list[int] = []
    actions: list[Any] = []

    orig_queue = getattr(engine, "action_queue", None)
    try:
        for step_id in range(1, int(num_steps) + 1):
            scratch_queue = AsyncAssemblyQueue() if orig_queue is not None else None
            if scratch_queue is not None:
                engine.action_queue = scratch_queue
            ir, _ = engine.step_build(
                parts=parts,
                step_id=step_id,
                num_loops=num_loops,
                top_f_focus=top_f_focus,
                allow_fallback=False,
                prefer_model_pose=True,
                force_op="ADD",
                occupied_ports=occupied_ports,
                failed_actions=failed_actions,
                adaptive_search=True,
                require_compatible_contact=True,
                enable_compliance_settling=False,
                top_a_angles=top_a_angles,
                adaptive_max_angles=adaptive_max_angles,
                vocab_repeat_penalty=vocab_repeat_penalty,
                vocab_repeat_window=vocab_repeat_window,
                vocab_temperature=vocab_temperature,
                rng=rng,
                max_model_candidates=max_model_candidates,
            )
            diag = engine.last_step_diagnostics
            total_cands += int(diag.get("model_candidates_tried", 0))
            if ir is not None:
                steps_ok += 1
                stalls = 0
                n_supports.append(int(ir.n_support))
                if scratch_queue is not None and scratch_queue.history:
                    actions.extend(scratch_queue.history)
                else:
                    actions.append(ir)
            else:
                stalls += 1
                if bool(diag.get("budget_exhausted", False)) or stalls >= max_consecutive_stalls:
                    break
    finally:
        if orig_queue is not None:
            engine.action_queue = orig_queue

    _repopulate_action_queue(orig_queue, actions)
    metrics = engine.verifier.evaluate_assembly(parts)
    mean_sup = float(np.mean(n_supports)) if n_supports else 0.0
    score, uniq, span = compute_trajectory_score(
        parts, steps_ok, int(num_steps), metrics, mean_n_support=mean_sup
    )
    return VerifiedTrajectoryResult(
        parts=parts,
        steps_succeeded=steps_ok,
        steps_requested=int(num_steps),
        metrics=metrics,
        unique_parts_placed=uniq,
        bbox_span_mm=span,
        mean_n_support=mean_sup,
        total_candidates_tried=total_cands,
        wall_seconds=float(perf_counter() - t0),
        composite_score=score,
        rollout_seed=int(rollout_seed),
        actions=actions,
    )


def run_best_of_n_verified_rollout(
    engine: Creator2AssemblyEngine,
    seed_part: AssemblyPartState,
    *,
    num_rollouts: int = 4,
    num_steps: int = 20,
    num_loops: int = 1,
    top_f_focus: int = 3,
    vocab_temperature: float = 0.35,
    vocab_repeat_penalty: float = 0.5,
    vocab_repeat_window: int = 8,
    top_a_angles: int = 1,
    adaptive_max_angles: int = 4,
    max_model_candidates: int | None = 64,
    base_seed: int = 42,
    include_greedy_anchor: bool = True,
) -> tuple[VerifiedTrajectoryResult, list[VerifiedTrajectoryResult]]:
    """Verifier-Guided Best-of-N Test-Time Scaling.

    When `include_greedy_anchor=True` and `num_rollouts >= 2`, rollout 0 runs deterministically
    at `T=0.0` (guaranteeing Best-of-N is strictly >= greedy baseline on completion/score!) while
    rollouts `1..N-1` explore diverse structural hypotheses at `vocab_temperature`.
    """
    n_runs = max(1, int(num_rollouts))
    candidates: list[VerifiedTrajectoryResult] = []
    orig_queue = getattr(engine, "action_queue", None)
    try:
        for k in range(n_runs):
            if orig_queue is not None:
                engine.action_queue = AsyncAssemblyQueue()
            use_temp = 0.0 if (include_greedy_anchor and k == 0 and n_runs >= 2) else float(vocab_temperature)
            res = run_single_verified_rollout(
                engine,
                seed_part,
                num_steps=num_steps,
                num_loops=num_loops,
                top_f_focus=top_f_focus,
                vocab_temperature=use_temp,
                vocab_repeat_penalty=vocab_repeat_penalty,
                vocab_repeat_window=vocab_repeat_window,
                top_a_angles=top_a_angles,
                adaptive_max_angles=adaptive_max_angles,
                max_model_candidates=max_model_candidates,
                rollout_seed=int(base_seed) + k * 997,
            )
            candidates.append(res)
    finally:
        if orig_queue is not None:
            engine.action_queue = orig_queue

    best = max(
        candidates,
        key=lambda r: (r.is_physically_valid, r.strict_success, r.steps_succeeded, r.composite_score),
    )
    _repopulate_action_queue(orig_queue, best.actions)
    return best, candidates


@dataclass
class _BeamBranch:
    parts: list[AssemblyPartState]
    occupied_ports: set[tuple[int, int]]
    failed_actions: set[tuple]
    steps_succeeded: int
    n_supports: list[int]
    total_candidates_tried: int
    cum_score: float
    actions: list[Any] = field(default_factory=list)


def _canonical_part_pose_key(part: AssemblyPartState) -> tuple:
    """Order- and double-cover-canonical 3D pose key (part_id, rounded pos, sign-canonical quat)."""
    q = np.asarray(part.quat_xyzw, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm > 1e-8:
        q = q / norm
    for c in q:
        if abs(c) > 1e-4:
            if c < 0.0:
                q = -q
            break
    return (
        part.part_id,
        tuple(np.rint(np.asarray(part.pos_mm, dtype=np.float64) * 2.0).astype(int).tolist()),
        tuple(np.rint(q * 100.0).astype(int).tolist()),
    )


def run_verifier_beam_search(
    engine: Creator2AssemblyEngine,
    seed_part: AssemblyPartState,
    *,
    beam_width: int = 2,
    branch_factor: int = 2,
    num_steps: int = 20,
    num_loops: int = 1,
    top_f_focus: int = 3,
    vocab_temperature: float = 0.35,
    vocab_repeat_penalty: float = 0.5,
    vocab_repeat_window: int = 8,
    max_model_candidates: int | None = 64,
    base_seed: int = 42,
) -> VerifiedTrajectoryResult:
    """Step-level Verifier-Guided Beam Search retaining Top-W physically verified partial assemblies.

    At each step, expands each active beam branch into `branch_factor` distinct verified next states
    (greedy anchor + stochastic temperature branches), deduplicates by placed `(part_id, rounded_pos)`,
    and prunes to Top-`beam_width` using deterministic structural stability + diversity + progress.
    """
    t0 = perf_counter()
    W = max(1, int(beam_width))
    B_fac = max(1, int(branch_factor))
    beam: list[_BeamBranch] = [
        _BeamBranch(
            parts=[copy.deepcopy(seed_part)],
            occupied_ports=set(),
            failed_actions=set(),
            steps_succeeded=0,
            n_supports=[],
            total_candidates_tried=0,
            cum_score=0.0,
            actions=[],
        )
    ]
    total_cands_all = 0
    orig_queue = getattr(engine, "action_queue", None)

    try:
        for step_id in range(1, int(num_steps) + 1):
            next_pool: list[_BeamBranch] = []
            seen_signatures: set[tuple] = set()

            for b_idx, br in enumerate(beam):
                for k in range(B_fac):
                    parts_c = copy.deepcopy(br.parts)
                    occ_c = set(br.occupied_ports)
                    fail_c = set(br.failed_actions)
                    engine.verifier._cg_adj = None
                    engine.verifier._cg_sigs = None
                    use_temp = 0.0 if k == 0 else float(vocab_temperature)
                    rng = torch.Generator(device=engine.device).manual_seed(
                        int(base_seed) + step_id * 1009 + b_idx * 97 + k * 17
                    )
                    scratch_queue = AsyncAssemblyQueue() if orig_queue is not None else None
                    if scratch_queue is not None:
                        engine.action_queue = scratch_queue
                    ir, _ = engine.step_build(
                        parts=parts_c,
                        step_id=step_id,
                        num_loops=num_loops,
                        top_f_focus=top_f_focus,
                        allow_fallback=False,
                        prefer_model_pose=True,
                        force_op="ADD",
                        occupied_ports=occ_c,
                        failed_actions=fail_c,
                        adaptive_search=True,
                        require_compatible_contact=True,
                        enable_compliance_settling=False,
                        top_a_angles=1,
                        adaptive_max_angles=4,
                        vocab_repeat_penalty=vocab_repeat_penalty,
                        vocab_repeat_window=vocab_repeat_window,
                        vocab_temperature=use_temp,
                        rng=rng,
                        max_model_candidates=max_model_candidates,
                    )
                    cands = int(engine.last_step_diagnostics.get("model_candidates_tried", 0))
                    total_cands_all += cands
                    if ir is None:
                        continue
                    # Deduplicate on the full placed assembly geometry (part_id, pos, sign-canonical quat)
                    # so distinct orientations or distinct parent histories are never collapsed.
                    sig = tuple(sorted(_canonical_part_pose_key(p) for p in parts_c[1:]))
                    if sig in seen_signatures:
                        continue
                    seen_signatures.add(sig)

                    step_actions = (
                        list(scratch_queue.history)
                        if (scratch_queue is not None and scratch_queue.history)
                        else [ir]
                    )
                    sups = br.n_supports + [int(ir.n_support)]
                    uniq = len({p.part_id for p in parts_c[1:]})
                    pts = np.stack([p.pos_mm for p in parts_c], axis=0)
                    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
                    # Fast incremental branch score (multi-support + diversity + 3D extent)
                    br_score = (
                        float(br.steps_succeeded + 1)
                        + 0.35 * float(np.mean(sups))
                        + 0.25 * float(uniq)
                        + 0.004 * span
                    )
                    next_pool.append(
                        _BeamBranch(
                            parts=parts_c,
                            occupied_ports=occ_c,
                            failed_actions=fail_c,
                            steps_succeeded=br.steps_succeeded + 1,
                            n_supports=sups,
                            total_candidates_tried=br.total_candidates_tried + cands,
                            cum_score=br_score,
                            actions=br.actions + step_actions,
                        )
                    )
            if not next_pool:
                break
            next_pool.sort(key=lambda b: b.cum_score, reverse=True)
            beam = next_pool[:W]
    finally:
        if orig_queue is not None:
            engine.action_queue = orig_queue

    # Final exact PhysicsVerifier evaluation across surviving beam branches
    best_res: VerifiedTrajectoryResult | None = None
    for idx, br in enumerate(beam):
        m = engine.verifier.evaluate_assembly(br.parts)
        mean_sup = float(np.mean(br.n_supports)) if br.n_supports else 0.0
        sc, uniq, span = compute_trajectory_score(
            br.parts, br.steps_succeeded, int(num_steps), m, mean_n_support=mean_sup
        )
        res = VerifiedTrajectoryResult(
            parts=br.parts,
            steps_succeeded=br.steps_succeeded,
            steps_requested=int(num_steps),
            metrics=m,
            unique_parts_placed=uniq,
            bbox_span_mm=span,
            mean_n_support=mean_sup,
            total_candidates_tried=total_cands_all,
            wall_seconds=0.0,
            composite_score=sc,
            rollout_seed=int(base_seed) + idx,
            actions=list(br.actions),
        )
        if best_res is None or (
            res.is_physically_valid,
            res.strict_success,
            res.steps_succeeded,
            res.composite_score,
        ) > (
            best_res.is_physically_valid,
            best_res.strict_success,
            best_res.steps_succeeded,
            best_res.composite_score,
        ):
            best_res = res

    assert best_res is not None
    # Measure wall_seconds AFTER final evaluate_assembly across surviving beam branches.
    best_res.wall_seconds = float(perf_counter() - t0)
    _repopulate_action_queue(orig_queue, best_res.actions)
    return best_res


def run_adaptive_recurrence_rollout(
    engine: Creator2AssemblyEngine,
    seed_part: AssemblyPartState,
    *,
    num_steps: int = 80,
    fast_loops: int = 1,
    deep_loops: int = 2,
    fast_cand_budget: int = 4,
    max_model_candidates: int = 64,
    kickstart_steps: int | None = None,
    top_f_focus: int = 3,
    vocab_temperature: float = 0.0,
    vocab_repeat_penalty: float = 0.5,
    vocab_repeat_window: int = 8,
    top_a_angles: int = 1,
    adaptive_max_angles: int = 4,
    max_consecutive_stalls: int = 1,
    rollout_seed: int = 42,
) -> VerifiedTrajectoryResult:
    """Matched-budget Adaptive / Kickstart Recurrence Rollout (System-1 fast -> System-2 deep).

    Strictly enforces total per-step candidate budget `<= max_model_candidates`:
      - When `kickstart_steps is None` (full adaptive): every step tries `fast_loops` with
        `fast_b` candidates first; on failure (and only if remaining budget `deep_b > 0`),
        escalates to `deep_loops` with `max_model_candidates - fast_b` candidates.
      - When `kickstart_steps = K` (e.g. `Kickstart_K4`): runs adaptive `R=1 -> R=2` only on
        steps `1..K` to diversify the initial scaffold, then pure `deep_loops` (`max_model_candidates`)
        on steps `K+1..num_steps` with zero extra forward passes.
    """
    t0 = perf_counter()
    parts: list[AssemblyPartState] = [copy.deepcopy(seed_part)]
    engine.verifier._cg_adj = None
    engine.verifier._cg_sigs = None
    occupied_ports: set[tuple[int, int]] = set()
    failed_actions: set[tuple] = set()
    rng = torch.Generator(device=engine.device).manual_seed(int(rollout_seed))

    total_budget = max(1, int(max_model_candidates))
    if total_budget >= 2:
        fast_b = max(1, min(int(fast_cand_budget), total_budget - 1))
        deep_b = total_budget - fast_b
    else:
        fast_b = 1
        deep_b = 0

    steps_ok = 0
    r1_accepts = 0
    r2_escalations = 0
    stalls = 0
    total_cands = 0
    n_supports: list[int] = []
    actions: list[Any] = []

    orig_queue = getattr(engine, "action_queue", None)
    try:
        for step_id in range(1, int(num_steps) + 1):
            use_fast = kickstart_steps is None or step_id <= int(kickstart_steps)
            if use_fast:
                schedule = [(int(fast_loops), fast_b)]
                if deep_b > 0:
                    schedule.append((int(deep_loops), deep_b))
            else:
                schedule = [(int(deep_loops), total_budget)]

            ir = None
            accepted_actions: list[Any] = []
            for pass_idx, (r_loops, cand_b) in enumerate(schedule):
                if use_fast and pass_idx > 0:
                    r2_escalations += 1
                scratch_queue = AsyncAssemblyQueue() if orig_queue is not None else None
                if scratch_queue is not None:
                    engine.action_queue = scratch_queue
                ir, _ = engine.step_build(
                    parts=parts,
                    step_id=step_id,
                    num_loops=r_loops,
                    top_f_focus=top_f_focus,
                    allow_fallback=False,
                    prefer_model_pose=True,
                    force_op="ADD",
                    occupied_ports=occupied_ports,
                    failed_actions=failed_actions,
                    adaptive_search=True,
                    require_compatible_contact=True,
                    enable_compliance_settling=False,
                    top_a_angles=top_a_angles,
                    adaptive_max_angles=adaptive_max_angles,
                    vocab_repeat_penalty=vocab_repeat_penalty,
                    vocab_repeat_window=vocab_repeat_window,
                    vocab_temperature=vocab_temperature,
                    rng=rng,
                    max_model_candidates=cand_b,
                )
                total_cands += int(engine.last_step_diagnostics.get("model_candidates_tried", 0))
                if ir is not None:
                    if use_fast and pass_idx == 0:
                        r1_accepts += 1
                    accepted_actions = (
                        list(scratch_queue.history)
                        if (scratch_queue is not None and scratch_queue.history)
                        else [ir]
                    )
                    break
            if ir is not None:
                steps_ok += 1
                stalls = 0
                n_supports.append(int(ir.n_support))
                actions.extend(accepted_actions)
            else:
                stalls += 1
                if stalls >= max(1, int(max_consecutive_stalls)):
                    break
    finally:
        if orig_queue is not None:
            engine.action_queue = orig_queue

    _repopulate_action_queue(orig_queue, actions)
    metrics = engine.verifier.evaluate_assembly(parts)
    mean_sup = float(np.mean(n_supports)) if n_supports else 0.0
    score, uniq, span = compute_trajectory_score(
        parts, steps_ok, int(num_steps), metrics, mean_n_support=mean_sup
    )
    return VerifiedTrajectoryResult(
        parts=parts,
        steps_succeeded=steps_ok,
        steps_requested=int(num_steps),
        metrics=metrics,
        unique_parts_placed=uniq,
        bbox_span_mm=span,
        mean_n_support=mean_sup,
        total_candidates_tried=total_cands,
        wall_seconds=float(perf_counter() - t0),
        composite_score=score,
        rollout_seed=int(rollout_seed),
        r1_accepts=r1_accepts,
        r2_escalations=r2_escalations,
        actions=actions,
    )
