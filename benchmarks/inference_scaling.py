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
    `require_compatible_contact=True`, `fine_mesh_ratio == 1.0`, `connector_physics_enabled == 1.0`.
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
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.train.stage1 import (
    Stage1PartBank,
    diagnose_stage1_pose,
    evaluate_stage1_rollout,
    rank_part_ids_by_frequency,
    select_stratified_steps,
)
from creator_base.vocab.dynamic_vocab import DynamicPartVocab

DEFAULT_LOOPS: tuple[int, ...] = (1, 2, 3, 4)
DEFAULT_MAX_CANDIDATES: tuple[int, ...] = (8, 16, 32, 64, 128)
DEFAULT_TOP_A_VALUES: tuple[int, ...] = (1, 2, 4)
DEFAULT_ROLLOUT_STEPS: tuple[int, ...] = (20, 50)
_CACHE_SCHEMA_VERSION = 2

# Known optional keys that may be omitted in earlier Stage 1 checkpoints (zero/default-initialized).
_OPTIONAL_LEGACY_SUFFIXES = (
    "backbone.world_pose_proj.",
    "backbone.vis_lift_norm.",
    "backbone.vis_lift_proj.",
    "vision_stem.edge_80_to_40.",
    "vision_stem.plucker_proj.",
    "vision_stem.cross_view_attn.",
    "heads.vocab_color.vis_xattn.",
    "heads.contact_manifold.angle_mode_head.",
    "heads.contact_manifold.zero_delta_head.",
)
_AUX_HEAD_PREFIXES = ("stage0_aux.", "proj_2d3d_aux.", "vision_aux.")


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
    cache_signature: str = ""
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
    total_steps_executed: int
    mean_candidates_per_step: float
    budget_exhausted_steps: int
    wall_seconds: float
    cache_signature: str = ""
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
    """Identify non-dominated Pareto-optimal points (higher `maximize_key`, lower `minimize_key`)."""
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


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(raw).hexdigest()[:16]


def compute_model_fingerprint(model: Creator2Model) -> str:
    """Deterministic SHA-256 fingerprint of model inference weights + config."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith(_AUX_HEAD_PREFIXES):
            continue
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf8"))
        h.update(str(arr.shape).encode("utf8"))
        h.update(arr.dtype.str.encode("utf8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def _vocab_fingerprint(vocab: DynamicPartVocab) -> str:
    pids = [vocab.get_by_index(i).part_id for i in range(len(vocab))]
    n_mesh = sum(1 for i in range(len(vocab)) if vocab.get_by_index(i).mesh is not None)
    return _sha256_json(
        {
            "part_ids": pids,
            "n_mesh": n_mesh,
            "has_connector": vocab.connector is not None,
        }
    )


def _steps_fingerprint(steps: Sequence[dict[str, Any]], part_bank: Stage1PartBank) -> str:
    sample_keys = [
        (
            str(r.get("set_id", "")),
            int(r.get("child_vocab_idx", -1)),
            int(r.get("child_step", -1)),
        )
        for r in steps[:64]
    ]
    return _sha256_json(
        {
            "num_steps": len(steps),
            "bank_part_ids": list(part_bank.part_ids),
            "head_keys": sample_keys,
        }
    )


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
    require_vision: bool = False,
) -> tuple[Creator2Model, dict[str, Any]]:
    """Load any trained Creator 2 checkpoint with strict core-weight integrity verification.

    Refuses corrupt, empty, or partial/dummy checkpoints that fail to populate the core
    `backbone.*` and `heads.*` (or `mesh2token.*`) tensors, preventing silent evaluation
    on randomly initialized weights.
    """
    cfg = Creator2Config.from_yaml(config_path) if config_path else Creator2Config()
    model = Creator2Model(cfg)
    ckpt_meta: dict[str, Any] = {"checkpoint": str(ckpt_path) if ckpt_path else None}
    if ckpt_path is not None:
        cp = Path(ckpt_path)
        if not cp.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {cp}")
        raw = torch.load(cp, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise ValueError(f"Checkpoint must be a state dict or dict with 'model', got {type(raw).__name__}")
        if "model" in raw and isinstance(raw["model"], dict):
            state_in = dict(raw["model"])
            epoch = int(raw.get("epoch", 0))
        elif "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
            state_in = dict(raw["model_state_dict"])
            epoch = int(raw.get("epoch", 0))
        else:
            state_in = {k: v for k, v in raw.items() if isinstance(v, torch.Tensor)}
            epoch = 0

        if not state_in:
            raise ValueError(f"Checkpoint {cp} contains no model parameter tensors.")

        model_sd = model.state_dict()
        # Filter out training-only auxiliary head weights cleanly
        filtered: dict[str, torch.Tensor] = {}
        unexpected: list[str] = []
        shape_mismatches: list[str] = []
        for k, v in state_in.items():
            if k.startswith(_AUX_HEAD_PREFIXES):
                continue
            if k not in model_sd:
                unexpected.append(k)
                continue
            if tuple(v.shape) != tuple(model_sd[k].shape):
                shape_mismatches.append(f"{k}: ckpt {tuple(v.shape)} != model {tuple(model_sd[k].shape)}")
                continue
            if not torch.isfinite(v.float()).all():
                raise ValueError(f"Checkpoint tensor {k} contains NaN/Inf values.")
            filtered[k] = v

        if unexpected:
            raise ValueError(
                f"Checkpoint {cp} has {len(unexpected)} unexpected non-aux key(s), e.g. {unexpected[:5]}"
            )
        if shape_mismatches:
            raise ValueError(
                f"Checkpoint {cp} has shape mismatch(es), e.g. {shape_mismatches[:5]}"
            )

        # Require complete coverage of core inference submodules (allowing only documented legacy optional keys
        # and vision_stem when loading a Stage 1 geometry-only checkpoint).
        missing = [k for k in model_sd.keys() if k not in filtered]
        required_missing = [
            k
            for k in missing
            if not k.startswith(_OPTIONAL_LEGACY_SUFFIXES) and (require_vision or not k.startswith("vision_stem."))
        ]
        if required_missing:
            raise ValueError(
                f"Checkpoint {cp} is incomplete: missing {len(required_missing)} required core weight(s), "
                f"e.g. {required_missing[:8]}"
            )

        # Populate documented zero-initialized legacy optional keys explicitly before load
        for k in list(missing):
            if k.startswith(
                (
                    "backbone.world_pose_proj.",
                    "backbone.vis_lift_norm.",
                    "backbone.vis_lift_proj.",
                    "vision_stem.edge_80_to_40.",
                    "vision_stem.plucker_proj.",
                    "vision_stem.cross_view_attn.",
                    "heads.vocab_color.vis_xattn.",
                )
            ):
                filtered[k] = model_sd[k].clone()

        load_res = model.load_state_dict(filtered, strict=False)
        ckpt_meta["checkpoint_sha256"] = _sha256_file(cp)
        ckpt_meta["load_report"] = {
            "loaded_keys": len(filtered),
            "missing_optional_keys": len(load_res.missing_keys),
            "unexpected_keys": len(load_res.unexpected_keys),
            "epoch": epoch,
        }

    model = model.to(device).eval()
    params = model.parameter_summary()
    if params["total_inference"] > 40_000_000:
        raise RuntimeError(
            f"Hard red-line violated: total_inference={params['total_inference']} > 40,000,000"
        )
    ckpt_meta["parameter_summary"] = params
    ckpt_meta["model_fingerprint"] = compute_model_fingerprint(model)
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
    strict_physical_audit: bool = True,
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
    if connector_dir is not None:
        cpath = Path(connector_dir)
        if not cpath.exists():
            if strict_physical_audit:
                raise FileNotFoundError(
                    f"Strict physical audit failed: connector_dir does not exist: {cpath}"
                )
        else:
            from creator_base.connectors import Pilot

            connector = Pilot(cpath)
    elif strict_physical_audit:
        raise ValueError("Strict physical audit requires a valid --connector-dir (Pilot detector).")

    if ldraw_dir is not None and not Path(ldraw_dir).exists() and strict_physical_audit:
        raise FileNotFoundError(f"Strict physical audit failed: ldraw_dir does not exist: {ldraw_dir}")

    vocab = part_bank.to_dynamic_vocab(
        model.mesh2token,
        device=device,
        part_ids=part_ids,
        ldraw_dir=ldraw_dir,
        connector=connector,
    )
    if strict_physical_audit:
        n_mesh = sum(1 for i in range(len(vocab)) if vocab.get_by_index(i).mesh is not None)
        if len(vocab) == 0 or n_mesh != len(vocab):
            raise RuntimeError(
                f"Strict physical audit failed: fine_mesh_ratio={n_mesh}/{len(vocab)} != 1.0"
            )
        if vocab.connector is None:
            raise RuntimeError("Strict physical audit failed: connector_physics_enabled != 1.0")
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
    model_fingerprint: str | None = None,
) -> list[LoopScalingRow]:
    """Sweep Backbone recurrence depth `num_loops in {1, 2, 3, 4}` for accuracy vs latency."""
    cdir = Path(cache_dir) if cache_dir is not None else None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)

    m_fp = model_fingerprint or compute_model_fingerprint(model)
    v_fp = _vocab_fingerprint(vocab)
    s_fp = _steps_fingerprint(steps, part_bank)

    rows: list[LoopScalingRow] = []
    for r in loops:
        r_int = int(r)
        sig = _sha256_json(
            {
                "v": _CACHE_SCHEMA_VERSION,
                "kind": "loops",
                "model_fp": m_fp,
                "vocab_fp": v_fp,
                "steps_fp": s_fp,
                "num_loops": r_int,
                "max_steps": int(max_steps),
                "stratified": bool(stratified),
                "steps_per_set": steps_per_set,
                "seed": int(seed),
                "top_f": int(top_f_focus),
                "top_k": int(top_k_candidates),
                "top_p": int(top_p_pairs),
                "top_a": int(top_a_angles),
                "lat_L": int(latency_local_parts),
                "lat_runs": int(latency_runs),
                "omr_dir": str(omr_dir) if omr_dir is not None else None,
                "device": str(device),
                "tol_mm": float(model.cfg.verifier.penetration_tolerance_mm),
            }
        )
        cell_file = (cdir / f"loops_R{r_int}_{sig}.json") if cdir is not None else None
        if resume and cell_file is not None and cell_file.is_file():
            data = json.loads(cell_file.read_text(encoding="utf8"))
            if data.get("cache_signature") == sig:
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
            cache_signature=sig,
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
    strict_physical_audit: bool = True,
    model_fingerprint: str | None = None,
) -> list[SearchParetoRow]:
    """Sweep `max_candidates x top_a x steps` strict closed-loop rollouts and compute Pareto frontier.

    Strictly enforces zero-cheat verification:
      - `allow_fallback=False`
      - `enable_compliance_settling=False`
      - `require_compatible_contact=True`
      - `PhysicsVerifier` tolerance == `0.05 mm`
      - When `strict_physical_audit=True`: requires `fine_mesh_ratio == 1.0` and
        `connector_physics_enabled == 1.0` (never silently degrades).
    """
    tol = float(model.cfg.verifier.penetration_tolerance_mm)
    if abs(tol - 0.05) > 1e-9:
        raise RuntimeError(
            f"Hard red-line violated: penetration_tolerance_mm={tol} != 0.05 mm"
        )
    if strict_physical_audit:
        n_mesh = sum(1 for i in range(len(vocab)) if vocab.get_by_index(i).mesh is not None)
        if len(vocab) == 0 or n_mesh != len(vocab):
            raise RuntimeError(
                f"Strict physical audit failed: fine_mesh_ratio={n_mesh}/{len(vocab)} != 1.0"
            )
        if vocab.connector is None:
            raise RuntimeError("Strict physical audit failed: connector_physics_enabled != 1.0")

    cdir = Path(cache_dir) if cache_dir is not None else None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)

    m_fp = model_fingerprint or compute_model_fingerprint(model)
    v_fp = _vocab_fingerprint(vocab)

    all_rows: list[SearchParetoRow] = []
    for n_steps in rollout_steps_list:
        step_rows: list[SearchParetoRow] = []
        for top_a in top_a_list:
            for max_cand in max_candidates_list:
                n_s = int(n_steps)
                a_val = int(top_a)
                mc_val = int(max_cand)
                sig = _sha256_json(
                    {
                        "v": _CACHE_SCHEMA_VERSION,
                        "kind": "pareto",
                        "model_fp": m_fp,
                        "vocab_fp": v_fp,
                        "steps": n_s,
                        "max_candidates": mc_val,
                        "top_a": a_val,
                        "num_loops": int(num_loops),
                        "episodes": int(episodes),
                        "episode_start": int(episode_start),
                        "top_f": int(top_f_focus),
                        "top_k": int(top_k_candidates),
                        "top_p": int(top_p_pairs),
                        "adaptive_search": bool(adaptive_search),
                        "adaptive_max_focus": int(adaptive_max_focus),
                        "adaptive_max_vocab": int(adaptive_max_vocab),
                        "adaptive_max_pairs": int(adaptive_max_pairs),
                        "vocab_repeat_penalty": float(vocab_repeat_penalty),
                        "vocab_repeat_window": int(vocab_repeat_window),
                        "vocab_temperature": float(vocab_temperature),
                        "buildable_seeds_only": bool(buildable_seeds_only),
                        "seed": int(seed),
                        "device": str(device),
                        "strict_physical_audit": bool(strict_physical_audit),
                        "tol_mm": tol,
                    }
                )
                tag = f"steps{n_s}_cand{mc_val}_topa{a_val}_R{int(num_loops)}_{sig}"
                cell_file = (cdir / f"pareto_{tag}.json") if cdir is not None else None
                if resume and cell_file is not None and cell_file.is_file():
                    data = json.loads(cell_file.read_text(encoding="utf8"))
                    if data.get("cache_signature") == sig:
                        step_rows.append(SearchParetoRow(**data))
                        continue

                cell_export = (Path(export_root) / tag) if export_root is not None else None

                # Count EVERY executed step (succeeded, stalled/failed, and budget-exhausted)
                # directly via step_build invocation count without mutating stage1.py.
                executed_steps = 0
                orig_step_build = Creator2AssemblyEngine.step_build

                def _counting_step_build(self_eng, *sb_args, **sb_kwargs):
                    nonlocal executed_steps
                    executed_steps += 1
                    return orig_step_build(self_eng, *sb_args, **sb_kwargs)

                t0 = perf_counter()
                Creator2AssemblyEngine.step_build = _counting_step_build  # type: ignore[method-assign]
                try:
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
                finally:
                    Creator2AssemblyEngine.step_build = orig_step_build  # type: ignore[method-assign]
                wall_s = perf_counter() - t0

                # Post-run strict audit invariants
                if res.get("allow_fallback", 1.0) != 0.0 or res.get("enable_compliance_settling", 1.0) != 0.0:
                    raise RuntimeError("Strict closed-loop invariant violated in rollout report.")
                if strict_physical_audit:
                    if float(res.get("fine_mesh_ratio", 0.0)) < 1.0 - 1e-9:
                        raise RuntimeError(
                            f"Strict physical audit failed: fine_mesh_ratio={res.get('fine_mesh_ratio')}"
                        )
                    if float(res.get("connector_physics_enabled", 0.0)) < 1.0 - 1e-9:
                        raise RuntimeError("Strict physical audit failed: connector_physics_enabled != 1.0")

                step_sec = res.get("step_seconds", {})
                ep_count = int(res.get("episodes", 0))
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
                    total_steps_executed=int(executed_steps),
                    mean_candidates_per_step=float(total_cands) / float(max(executed_steps, 1)),
                    budget_exhausted_steps=int(len(res.get("budget_exhausted_steps", []))),
                    wall_seconds=wall_s,
                    cache_signature=sig,
                )
                if cell_file is not None:
                    cell_file.write_text(json.dumps(row.to_dict(), indent=2), encoding="utf8")
                print(
                    f"[pareto] steps={n_s} max_cand={mc_val} top_a={a_val} R={num_loops}: "
                    f"succ={row.completed_episodes}/{row.episodes} "
                    f"comp={row.completion_rate*100:.1f}% parts={row.global_unique_parts_used} "
                    f"P50={row.step_p50_ms:.1f}ms cands={row.total_candidates_tried}/{row.total_steps_executed}steps "
                    f"({row.mean_candidates_per_step:.1f}/step, wall={row.wall_seconds:.1f}s)",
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
                    "| `max_cand` | `Top-A` | Full Success | Buildable Success | Completion | Distinct Parts | P50 (ms) | P95 (ms) | Cands (avg/step) | Budget Hits | Pareto |",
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
                    f"{r.step_p50_ms:.1f} | {r.step_p95_ms:.1f} | "
                    f"{r.total_candidates_tried} ({r.mean_candidates_per_step:.1f}) | "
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
    p.add_argument("--resume", action="store_true", help="Reuse signature-verified cached per-cell JSONs under out-dir/cells")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--allow-unverified-assets",
        action="store_true",
        help="Disable strict fine_mesh_ratio==1.0 and Pilot connector checks (for synthetic smoke tests only)",
    )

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
    strict_audit = not bool(args.allow_unverified_assets)

    model, meta = load_checkpoint_model(args.ckpt, config_path=args.config, device=args.device)
    bank = Stage1PartBank.load(args.data_dir / "part_bank.pt")
    m_fp = str(meta["model_fingerprint"])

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
        if args.connector_dir is not None:
            cpath = Path(args.connector_dir)
            if not cpath.exists():
                if strict_audit:
                    raise FileNotFoundError(
                        f"Strict physical audit failed: connector_dir does not exist: {cpath}"
                    )
            else:
                from creator_base.connectors import Pilot

                connector = Pilot(cpath)
        elif strict_audit:
            raise ValueError("Strict physical audit requires --connector-dir.")
        pose_vocab = bank.to_dynamic_vocab(
            model.mesh2token,
            device=args.device,
            part_ids=used_pids,
            ldraw_dir=args.ldraw_dir,
            connector=connector,
        )
        if strict_audit:
            n_mesh = sum(1 for i in range(len(pose_vocab)) if pose_vocab.get_by_index(i).mesh is not None)
            if len(pose_vocab) == 0 or n_mesh != len(pose_vocab) or pose_vocab.connector is None:
                raise RuntimeError(
                    f"Strict physical audit failed on pose vocab: fine_mesh_ratio={n_mesh}/{len(pose_vocab)}, "
                    f"connector={pose_vocab.connector is not None}"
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
            model_fingerprint=m_fp,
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
            strict_physical_audit=strict_audit,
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
            strict_physical_audit=strict_audit,
            model_fingerprint=m_fp,
        )

    meta["vocab_order_used"] = vocab_order_used
    meta["seed"] = int(args.seed)
    meta["device"] = args.device
    meta["strict_physical_audit"] = strict_audit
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
