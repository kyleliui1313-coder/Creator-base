"""Standardized Stage 2A Closed-Loop Visual Assembly & Multi-View Scaling Benchmark Suite.

Evaluates any Creator 2 checkpoint (`total_inference <= 40M`, strict `0.05 mm` `PhysicsVerifier`,
zero fallbacks, zero compliance settling, zero part-ID whitelists) on three orthogonal axes:
  1. Multi-View Conditioning Scaling (`V in {0, 1, 2, 4, 6}`): measures how closed-loop
     Render-and-Compare Silhouette IoU, Dice, RGB similarity, physical validity, and step
     latency scale as more target views are provided.
  2. Closed-Loop Causal Visual Control Ablation (`target_views` vs `wrong_set_same_cam` vs
     `no_image`): proves causally in closed-loop assembly that visual content—not camera
     parameter leakage—drives 3D spatial generation.
  3. Zero-Retrain Render-and-Compare Visual Best-of-N Scaling (`N in {1, 2, 4}`): runs `N`
     physics-verified rollouts with diverse sampling seeds and selects the winner using the
     pure-NumPy multi-view Render-and-Compare verifier (`creator_base.vision.metrics`).
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from PIL import Image
import torch

from benchmarks.inference_scaling import build_rollout_vocab, compute_model_fingerprint, load_checkpoint_model
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.train.stage1 import Stage1PartBank
from creator_base.vision.blueprint import (
    carve_visual_hull_from_views,
    compute_residual_blueprint,
)
from creator_base.vision.metrics import (
    RenderAndCompareMetrics,
    compare_multiview_renders,
    make_current_render_fn,
    render_assembly_states,
)
from creator_base.vision.renderer import (
    CameraView,
    camera_from_params_16d,
    normalize_rgb_tensor,
)

DEFAULT_VIEW_COUNTS: tuple[int, ...] = (0, 1, 2, 4, 6)
DEFAULT_BEST_OF_N: tuple[int, ...] = (1, 2, 4)


@dataclass
class VisualTargetSpec:
    """One multi-view visual assembly target with aligned cameras and RGB/mask/depth buffers."""

    set_id: str
    cameras: list[CameraView]
    target_rgbs: list[np.ndarray]  # each [H_eval, W_eval, 3] uint8
    model_input_rgbs: list[np.ndarray] | None = None  # optional [H_in, W_in, 3] uint8 for VisionStem
    target_masks: list[np.ndarray | None] = field(default_factory=list)
    target_depths: list[np.ndarray | None] = field(default_factory=list)
    image_size: int = 640

    def num_views(self) -> int:
        return min(len(self.cameras), len(self.target_rgbs))

    def build_model_inputs(
        self,
        num_views: int,
        *,
        override_rgbs: Sequence[np.ndarray] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Build `(reference_image [1, V, 3, H, W], camera_params [1, V, 16])` for `num_views`."""
        v = min(int(num_views), self.num_views())
        if v <= 0:
            return None, None
        src_rgbs = (
            list(override_rgbs[:v])
            if override_rgbs is not None
            else (
                list(self.model_input_rgbs[:v])
                if self.model_input_rgbs is not None
                else list(self.target_rgbs[:v])
            )
        )
        imgs: list[torch.Tensor] = []
        for arr in src_rgbs:
            im_u8 = np.asarray(arr, dtype=np.uint8)
            if im_u8.shape[0] != self.image_size or im_u8.shape[1] != self.image_size:
                im = Image.fromarray(im_u8, mode="RGB").resize(
                    (self.image_size, self.image_size), resample=Image.BILINEAR
                )
                im_u8 = np.asarray(im, dtype=np.uint8)
            t = torch.from_numpy(im_u8).permute(2, 0, 1).contiguous()
            imgs.append(normalize_rgb_tensor(t))
        img_batch = torch.stack(imgs, dim=0).unsqueeze(0)  # [1, V, 3, H, W]
        cam_batch = torch.from_numpy(
            np.stack([self.cameras[i].params_16d() for i in range(v)], axis=0).astype(np.float32)
        ).unsqueeze(0)  # [1, V, 16]
        return img_batch, cam_batch


@dataclass
class VisualRolloutEpisodeResult:
    """Closed-loop physical & Render-and-Compare outcome for one target and one rollout."""

    set_id: str
    condition: str
    num_views_input: int
    steps_requested: int
    steps_succeeded: int
    full_success: bool
    single_connected: bool
    zero_penetration: bool
    max_penetration_mm: float
    distinct_parts_used: int
    silhouette_iou: float
    silhouette_dice: float
    silhouette_precision: float
    silhouette_recall: float
    masked_rgb_similarity: float
    union_rgb_similarity: float
    depth_mae_mm: float | None
    depth_within_tol_rate: float | None
    composite_visual_score: float
    wall_seconds: float
    render_compare_ms: float
    seed: int
    hull_iou: float | None = None
    hull_recall: float | None = None
    hull_precision: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MultiViewScalingRow:
    """Aggregated closed-loop visual assembly metrics at one input view count `V`."""

    num_views_input: int
    num_targets: int
    steps_requested: int
    full_success_rate: float
    mean_steps_succeeded: float
    physical_valid_rate: float
    mean_distinct_parts: float
    mean_silhouette_iou: float
    mean_silhouette_dice: float
    mean_masked_rgb_similarity: float
    mean_composite_visual_score: float
    mean_wall_seconds: float
    mean_render_compare_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VisualControlReport:
    """Closed-loop causal control ablation (`target_views` vs `wrong_set_same_cam` vs `no_image`)."""

    num_views_input: int
    num_targets: int
    target_views: MultiViewScalingRow
    wrong_set_same_cam: MultiViewScalingRow
    no_image: MultiViewScalingRow
    iou_lift_vs_no_image: float
    iou_lift_vs_wrong_set: float
    composite_lift_vs_no_image: float
    composite_lift_vs_wrong_set: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_views_input": self.num_views_input,
            "num_targets": self.num_targets,
            "target_views": self.target_views.to_dict(),
            "wrong_set_same_cam": self.wrong_set_same_cam.to_dict(),
            "no_image": self.no_image.to_dict(),
            "iou_lift_vs_no_image": self.iou_lift_vs_no_image,
            "iou_lift_vs_wrong_set": self.iou_lift_vs_wrong_set,
            "composite_lift_vs_no_image": self.composite_lift_vs_no_image,
            "composite_lift_vs_wrong_set": self.composite_lift_vs_wrong_set,
        }


@dataclass
class VisualBestOfNRow:
    """Aggregated Render-and-Compare Visual Best-of-N scaling row."""

    n_samples: int
    num_views_input: int
    num_targets: int
    physical_valid_rate: float
    mean_silhouette_iou: float
    mean_silhouette_dice: float
    mean_masked_rgb_similarity: float
    mean_composite_visual_score: float
    mean_total_wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_targets_from_stage2_cache(
    vision_cache_dir: str | Path,
    *,
    split: str = "test",
    max_sets: int = 16,
    image_size: int = 640,
    eval_render_size: int = 256,
    seed: int = 42,
) -> list[VisualTargetSpec]:
    """Load target multi-view images and cameras from a Stage 2A `views_meta.pt` cache."""
    root = Path(vision_cache_dir)
    meta_path = root / "views_meta.pt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Stage 2A views_meta.pt not found at {meta_path}")
    views_meta: dict[str, dict[str, Any]] = torch.load(meta_path, map_location="cpu", weights_only=False)

    set_ids = sorted(
        sid for sid, rec in views_meta.items() if str(rec.get("split", "")) == str(split)
    )
    if not set_ids:
        raise ValueError(f"No sets found for split={split!r} in {meta_path}")
    if max_sets > 0 and len(set_ids) > int(max_sets):
        rng = np.random.default_rng(int(seed))
        pick = np.sort(rng.choice(len(set_ids), size=int(max_sets), replace=False))
        set_ids = [set_ids[int(i)] for i in pick]

    targets: list[VisualTargetSpec] = []
    for sid in set_ids:
        rec = views_meta[sid]
        relpaths: list[str] = list(rec["image_relpaths"])
        cam_arr = np.asarray(rec["camera_params"], dtype=np.float32)  # [V, 16]
        cameras: list[CameraView] = []
        eval_rgbs: list[np.ndarray] = []
        model_rgbs: list[np.ndarray] = []
        for vi, rel in enumerate(relpaths):
            img_path = root / rel
            if not img_path.is_file():
                continue
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                if im_rgb.size != (int(image_size), int(image_size)):
                    im_in = im_rgb.resize((int(image_size), int(image_size)), resample=Image.BILINEAR)
                else:
                    im_in = im_rgb
                if im_rgb.size != (int(eval_render_size), int(eval_render_size)):
                    im_ev = im_rgb.resize(
                        (int(eval_render_size), int(eval_render_size)), resample=Image.BILINEAR
                    )
                else:
                    im_ev = im_rgb
                model_rgbs.append(np.asarray(im_in, dtype=np.uint8).copy())
                eval_rgbs.append(np.asarray(im_ev, dtype=np.uint8).copy())
            cameras.append(
                camera_from_params_16d(
                    cam_arr[vi],
                    width=int(eval_render_size),
                    height=int(eval_render_size),
                )
            )
        if cameras:
            targets.append(
                VisualTargetSpec(
                    set_id=str(sid),
                    cameras=cameras,
                    target_rgbs=eval_rgbs,
                    model_input_rgbs=model_rgbs,
                    image_size=int(image_size),
                )
            )
    return targets


def _aggregate_episodes(
    rows: Sequence[VisualRolloutEpisodeResult],
    *,
    num_views_input: int,
    steps_requested: int,
) -> MultiViewScalingRow:
    n = max(len(rows), 1)
    return MultiViewScalingRow(
        num_views_input=int(num_views_input),
        num_targets=len(rows),
        steps_requested=int(steps_requested),
        full_success_rate=float(sum(1 for r in rows if r.full_success)) / float(n),
        mean_steps_succeeded=float(np.mean([r.steps_succeeded for r in rows])) if rows else 0.0,
        physical_valid_rate=float(
            sum(1 for r in rows if r.zero_penetration and (r.steps_succeeded <= 1 or r.single_connected))
        )
        / float(n),
        mean_distinct_parts=float(np.mean([r.distinct_parts_used for r in rows])) if rows else 0.0,
        mean_silhouette_iou=float(np.mean([r.silhouette_iou for r in rows])) if rows else 0.0,
        mean_silhouette_dice=float(np.mean([r.silhouette_dice for r in rows])) if rows else 0.0,
        mean_masked_rgb_similarity=float(np.mean([r.masked_rgb_similarity for r in rows]))
        if rows
        else 0.0,
        mean_composite_visual_score=float(np.mean([r.composite_visual_score for r in rows]))
        if rows
        else 0.0,
        mean_wall_seconds=float(np.mean([r.wall_seconds for r in rows])) if rows else 0.0,
        mean_render_compare_ms=float(np.mean([r.render_compare_ms for r in rows])) if rows else 0.0,
    )


def evaluate_single_visual_rollout(
    engine: Creator2AssemblyEngine,
    target: VisualTargetSpec,
    *,
    num_views_input: int,
    num_steps: int = 20,
    condition: str = "target_views",
    override_input_rgbs: Sequence[np.ndarray] | None = None,
    enable_dual_stream: bool = False,
    top_f_focus: int = 3,
    top_k_candidates: int = 4,
    top_p_pairs: int = 4,
    top_a_angles: int = 1,
    adaptive_search: bool = True,
    adaptive_max_focus: int = 6,
    adaptive_max_vocab: int = 8,
    adaptive_max_pairs: int = 16,
    adaptive_max_angles: int = 4,
    vocab_repeat_penalty: float = 0.5,
    vocab_repeat_window: int = 8,
    vocab_temperature: float = 0.0,
    seed: int = 42,
    depth_tol_mm: float = 8.0,
) -> tuple[VisualRolloutEpisodeResult, RenderAndCompareMetrics]:
    """Run one strict 0.05 mm closed-loop visual rollout and score via Render-and-Compare."""
    ref_img, cam_params = target.build_model_inputs(
        num_views_input, override_rgbs=override_input_rgbs
    )
    current_render_fn = None
    if enable_dual_stream and ref_img is not None and num_views_input > 0:
        v_in = min(int(num_views_input), target.num_views())
        dual_cams = [
            camera_from_params_16d(
                target.cameras[i].params_16d(),
                width=target.image_size,
                height=target.image_size,
            )
            for i in range(v_in)
        ]
        current_render_fn = make_current_render_fn(engine.vocab, dual_cams)

    t0 = perf_counter()
    session = engine.assemble(
        num_steps=int(num_steps),
        reference_image=ref_img,
        camera_params=cam_params,
        current_render_fn=current_render_fn,
        top_f_focus=top_f_focus,
        top_k_candidates=top_k_candidates,
        top_p_pairs=top_p_pairs,
        top_a_angles=top_a_angles,
        allow_fallback=False,
        prefer_model_pose=True,
        adaptive_search=adaptive_search,
        adaptive_max_focus=adaptive_max_focus,
        adaptive_max_vocab=adaptive_max_vocab,
        adaptive_max_pairs=adaptive_max_pairs,
        adaptive_max_angles=adaptive_max_angles,
        require_compatible_contact=True,
        enable_compliance_settling=False,
        vocab_repeat_penalty=vocab_repeat_penalty,
        vocab_repeat_window=vocab_repeat_window,
        vocab_temperature=vocab_temperature,
        seed=int(seed),
    )
    wall_s = perf_counter() - t0

    t_rc = perf_counter()
    pred_renders = render_assembly_states(session.parts, engine.vocab, target.cameras)
    rc_metrics = compare_multiview_renders(
        pred_renders,
        target.target_rgbs,
        target_masks=target.target_masks if target.target_masks else None,
        target_depths=target.target_depths if target.target_depths else None,
        depth_tol_mm=depth_tol_mm,
    )
    rc_ms = (perf_counter() - t_rc) * 1000.0

    hull_iou: float | None = None
    hull_recall: float | None = None
    hull_precision: float | None = None
    if target.num_views() >= 2:
        hull = carve_visual_hull_from_views(
            target.target_rgbs[: target.num_views()],
            target.cameras[: target.num_views()],
            target_masks=target.target_masks[: target.num_views()] if target.target_masks else None,
            grid_res=24,
        )
        rep = compute_residual_blueprint(hull, session.parts, max_clusters=0)
        hull_iou = float(rep.hull_iou)
        hull_recall = float(rep.hull_recall)
        hull_precision = float(rep.hull_precision)

    phys_metrics = engine.verifier.evaluate_assembly(session.parts)
    steps_ok = len(session.parts)
    distinct_parts = len({p.part_id for p in session.parts})
    ep = VisualRolloutEpisodeResult(
        set_id=target.set_id,
        condition=condition,
        num_views_input=int(min(num_views_input, target.num_views())) if num_views_input > 0 else 0,
        steps_requested=int(num_steps),
        steps_succeeded=steps_ok,
        full_success=(steps_ok >= int(num_steps)),
        single_connected=bool(phys_metrics.single_connected),
        zero_penetration=bool(phys_metrics.zero_penetration),
        max_penetration_mm=float(phys_metrics.max_penetration_mm),
        distinct_parts_used=distinct_parts,
        silhouette_iou=rc_metrics.silhouette_iou,
        silhouette_dice=rc_metrics.silhouette_dice,
        silhouette_precision=rc_metrics.silhouette_precision,
        silhouette_recall=rc_metrics.silhouette_recall,
        masked_rgb_similarity=rc_metrics.masked_rgb_similarity,
        union_rgb_similarity=rc_metrics.union_rgb_similarity,
        depth_mae_mm=rc_metrics.depth_mae_mm,
        depth_within_tol_rate=rc_metrics.depth_within_tol_rate,
        composite_visual_score=rc_metrics.composite_visual_score,
        wall_seconds=wall_s,
        render_compare_ms=rc_ms,
        seed=int(seed),
        hull_iou=hull_iou,
        hull_recall=hull_recall,
        hull_precision=hull_precision,
    )
    return ep, rc_metrics


def _visual_signature(engine, targets, settings):
    """Hash actual inputs once per sweep, including geometry and camera pixels."""
    h = hashlib.sha256()

    def add(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            add((value.dtype.str, value.shape))
            h.update(value.tobytes())
        elif isinstance(value, (list, tuple)):
            h.update(f"list:{len(value)}:".encode())
            for item in value:
                add(item)
        elif isinstance(value, dict):
            h.update(f"dict:{len(value)}:".encode())
            for key in sorted(value):
                add(key)
                add(value[key])
        else:
            data = repr(value).encode()
            h.update(f"scalar:{len(data)}:".encode() + data)

    add(("visual-v1", compute_model_fingerprint(engine.model), asdict(engine.model.cfg),
         str(engine.device), settings, engine.vocab.connector is not None))
    for i in range(len(engine.vocab)):
        entry = engine.vocab.get_by_index(i)
        add({k: v for k, v in vars(entry).items() if k != "mesh"})
        add(None if entry.mesh is None else (entry.mesh.vertices, entry.mesh.faces))
    for target in targets:
        add((target.set_id, target.image_size, [vars(c) for c in target.cameras],
             target.model_input_rgbs, target.target_rgbs, target.target_masks, target.target_depths))
    return h.hexdigest()


def sweep_multiview_scaling(
    engine: Creator2AssemblyEngine,
    targets: Sequence[VisualTargetSpec],
    *,
    view_counts: Sequence[int] = DEFAULT_VIEW_COUNTS,
    num_steps: int = 20,
    enable_dual_stream: bool = False,
    vocab_repeat_penalty: float = 0.5,
    vocab_temperature: float = 0.0,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    resume: bool = False,
) -> tuple[list[MultiViewScalingRow], list[VisualRolloutEpisodeResult]]:
    """Sweep input view counts `V` (e.g. `0, 1, 2, 4, 6`) in strict closed-loop visual assembly."""
    cdir = Path(cache_dir) if cache_dir is not None else None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)

    signature = None
    if cdir is not None:
        signature = _visual_signature(engine, targets, (
            num_steps, enable_dual_stream, vocab_repeat_penalty, vocab_temperature, seed,
        ))
    summary_rows: list[MultiViewScalingRow] = []
    all_episodes: list[VisualRolloutEpisodeResult] = []
    for v_req in view_counts:
        v_int = int(v_req)
        cell_file = (cdir / f"views_V{v_int}.json") if cdir is not None else None
        if resume and cell_file is not None and cell_file.is_file():
            try:
                payload = json.loads(cell_file.read_text(encoding="utf8"))
                if payload.get("signature") == [signature, v_int]:
                    eps = [VisualRolloutEpisodeResult(**e) for e in payload["episodes"]]
                    if len(eps) == len(targets):
                        summary_rows.append(_aggregate_episodes(eps, num_views_input=v_int, steps_requested=num_steps))
                        all_episodes.extend(eps)
                        continue
            except (ValueError, KeyError, TypeError, AttributeError):
                pass  # Partial or obsolete cells are recomputed.

        eps: list[VisualRolloutEpisodeResult] = []
        for t_idx, tgt in enumerate(targets):
            ep, _ = evaluate_single_visual_rollout(
                engine,
                tgt,
                num_views_input=v_int,
                num_steps=num_steps,
                condition=f"views_{v_int}",
                enable_dual_stream=enable_dual_stream,
                vocab_repeat_penalty=vocab_repeat_penalty,
                vocab_temperature=vocab_temperature,
                seed=int(seed) + t_idx,
            )
            eps.append(ep)
        row = _aggregate_episodes(eps, num_views_input=v_int, steps_requested=num_steps)
        if cell_file is not None:
            cell_file.write_text(
                json.dumps(
                    {"signature": [signature, v_int], "summary": row.to_dict(), "episodes": [e.to_dict() for e in eps]},
                    indent=2,
                ),
                encoding="utf8",
            )
        summary_rows.append(row)
        all_episodes.extend(eps)
    return summary_rows, all_episodes


def run_visual_control_ablation(
    engine: Creator2AssemblyEngine,
    targets: Sequence[VisualTargetSpec],
    *,
    num_views_input: int = 4,
    num_steps: int = 20,
    enable_dual_stream: bool = False,
    vocab_repeat_penalty: float = 0.5,
    vocab_temperature: float = 0.0,
    seed: int = 42,
) -> tuple[VisualControlReport, list[VisualRolloutEpisodeResult]]:
    """Run closed-loop causal visual ablation: `target_views` vs `wrong_set_same_cam` vs `no_image`."""
    if len(targets) < 2:
        raise ValueError("Causal visual control ablation requires at least 2 distinct targets.")

    target_eps: list[VisualRolloutEpisodeResult] = []
    wrong_eps: list[VisualRolloutEpisodeResult] = []
    noimg_eps: list[VisualRolloutEpisodeResult] = []
    n_t = len(targets)

    for idx, tgt in enumerate(targets):
        donor = targets[(idx + 1) % n_t]
        donor_rgbs = donor.model_input_rgbs if donor.model_input_rgbs is not None else donor.target_rgbs
        ep_seed = int(seed) + idx

        ep_t, _ = evaluate_single_visual_rollout(
            engine,
            tgt,
            num_views_input=num_views_input,
            num_steps=num_steps,
            condition="target_views",
            enable_dual_stream=enable_dual_stream,
            vocab_repeat_penalty=vocab_repeat_penalty,
            vocab_temperature=vocab_temperature,
            seed=ep_seed,
        )
        ep_w, _ = evaluate_single_visual_rollout(
            engine,
            tgt,
            num_views_input=num_views_input,
            num_steps=num_steps,
            condition="wrong_set_same_cam",
            override_input_rgbs=donor_rgbs,
            enable_dual_stream=enable_dual_stream,
            vocab_repeat_penalty=vocab_repeat_penalty,
            vocab_temperature=vocab_temperature,
            seed=ep_seed,
        )
        ep_n, _ = evaluate_single_visual_rollout(
            engine,
            tgt,
            num_views_input=0,
            num_steps=num_steps,
            condition="no_image",
            enable_dual_stream=False,
            vocab_repeat_penalty=vocab_repeat_penalty,
            vocab_temperature=vocab_temperature,
            seed=ep_seed,
        )
        target_eps.append(ep_t)
        wrong_eps.append(ep_w)
        noimg_eps.append(ep_n)

    row_t = _aggregate_episodes(target_eps, num_views_input=num_views_input, steps_requested=num_steps)
    row_w = _aggregate_episodes(wrong_eps, num_views_input=num_views_input, steps_requested=num_steps)
    row_n = _aggregate_episodes(noimg_eps, num_views_input=0, steps_requested=num_steps)

    report = VisualControlReport(
        num_views_input=int(num_views_input),
        num_targets=n_t,
        target_views=row_t,
        wrong_set_same_cam=row_w,
        no_image=row_n,
        iou_lift_vs_no_image=row_t.mean_silhouette_iou - row_n.mean_silhouette_iou,
        iou_lift_vs_wrong_set=row_t.mean_silhouette_iou - row_w.mean_silhouette_iou,
        composite_lift_vs_no_image=row_t.mean_composite_visual_score - row_n.mean_composite_visual_score,
        composite_lift_vs_wrong_set=row_t.mean_composite_visual_score - row_w.mean_composite_visual_score,
    )
    return report, target_eps + wrong_eps + noimg_eps


def sweep_visual_best_of_n(
    engine: Creator2AssemblyEngine,
    targets: Sequence[VisualTargetSpec],
    *,
    n_samples_list: Sequence[int] = DEFAULT_BEST_OF_N,
    num_views_input: int = 4,
    num_steps: int = 20,
    enable_dual_stream: bool = False,
    vocab_repeat_penalty: float = 0.5,
    vocab_temperature: float = 0.35,
    seed: int = 42,
) -> tuple[list[VisualBestOfNRow], list[VisualRolloutEpisodeResult]]:
    """Zero-retrain Render-and-Compare Visual Best-of-N scaling sweep (`N in {1, 2, 4}`).

    Generates `max(n_samples_list)` rollouts per target (candidate 0 deterministic at temp=0,
    candidates 1..N-1 sampled at `vocab_temperature` with distinct seeds) and selects the
    physically valid candidate maximizing `composite_visual_score` over the first `N` samples.
    """
    ns = sorted({max(1, int(n)) for n in n_samples_list})
    max_n = ns[-1]
    per_target_cands: list[list[VisualRolloutEpisodeResult]] = []
    flat_cands: list[VisualRolloutEpisodeResult] = []

    for t_idx, tgt in enumerate(targets):
        cands: list[VisualRolloutEpisodeResult] = []
        for s_idx in range(max_n):
            temp = 0.0 if s_idx == 0 else float(vocab_temperature)
            ep, _ = evaluate_single_visual_rollout(
                engine,
                tgt,
                num_views_input=num_views_input,
                num_steps=num_steps,
                condition=f"best_of_n_cand{s_idx}",
                enable_dual_stream=enable_dual_stream,
                vocab_repeat_penalty=vocab_repeat_penalty,
                vocab_temperature=temp,
                seed=int(seed) + t_idx * 1009 + s_idx * 37,
            )
            cands.append(ep)
            flat_cands.append(ep)
        per_target_cands.append(cands)

    def _cand_rank_key(ep: VisualRolloutEpisodeResult) -> tuple[int, float, float]:
        phys_ok = 1 if (ep.zero_penetration and (ep.steps_succeeded <= 1 or ep.single_connected)) else 0
        return (phys_ok, ep.composite_visual_score, ep.silhouette_iou)

    rows: list[VisualBestOfNRow] = []
    for n_val in ns:
        winners: list[VisualRolloutEpisodeResult] = []
        total_walls: list[float] = []
        for cands in per_target_cands:
            subset = cands[:n_val]
            winners.append(max(subset, key=_cand_rank_key))
            total_walls.append(float(sum(c.wall_seconds for c in subset)))
        denom = max(len(winners), 1)
        rows.append(
            VisualBestOfNRow(
                n_samples=n_val,
                num_views_input=int(num_views_input),
                num_targets=len(winners),
                physical_valid_rate=float(
                    sum(
                        1
                        for w in winners
                        if w.zero_penetration and (w.steps_succeeded <= 1 or w.single_connected)
                    )
                )
                / float(denom),
                mean_silhouette_iou=float(np.mean([w.silhouette_iou for w in winners]))
                if winners
                else 0.0,
                mean_silhouette_dice=float(np.mean([w.silhouette_dice for w in winners]))
                if winners
                else 0.0,
                mean_masked_rgb_similarity=float(np.mean([w.masked_rgb_similarity for w in winners]))
                if winners
                else 0.0,
                mean_composite_visual_score=float(np.mean([w.composite_visual_score for w in winners]))
                if winners
                else 0.0,
                mean_total_wall_seconds=float(np.mean(total_walls)) if total_walls else 0.0,
            )
        )
    return rows, flat_cands


def render_visual_eval_markdown(
    *,
    meta: dict[str, Any],
    view_rows: Sequence[MultiViewScalingRow],
    control_report: VisualControlReport | None,
    bon_rows: Sequence[VisualBestOfNRow],
) -> str:
    """Format reproducible Markdown summary tables for Stage 2A closed-loop visual evaluation."""
    lines: list[str] = [
        "# Creator-Base Closed-Loop Visual Assembly & Multi-View Scaling Report",
        "",
        f"- Checkpoint: `{meta.get('checkpoint')}`",
        f"- Parameters: `total_inference={meta.get('parameter_summary', {}).get('total_inference')}`, "
        f"`mesh2token={meta.get('parameter_summary', {}).get('mesh2token')}`",
        "",
    ]
    if view_rows:
        lines.extend(
            [
                "## 1. Multi-View Conditioning Scaling (`V` Target Views)",
                "",
                "| Views `V` | Targets | Full Success | Phys Valid | Sil IoU | Sil Dice | RGB Sim | Composite | Wall (s) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in view_rows:
            lines.append(
                f"| {r.num_views_input} | {r.num_targets} | {r.full_success_rate*100:.1f}% | "
                f"{r.physical_valid_rate*100:.1f}% | {r.mean_silhouette_iou:.4f} | "
                f"{r.mean_silhouette_dice:.4f} | {r.mean_masked_rgb_similarity:.4f} | "
                f"{r.mean_composite_visual_score:.4f} | {r.mean_wall_seconds:.2f} |"
            )
        lines.append("")

    if control_report is not None:
        lines.extend(
            [
                f"## 2. Closed-Loop Causal Visual Control Ablation (`V={control_report.num_views_input}`)",
                "",
                "| Arm | Sil IoU | Sil Dice | RGB Sim | Composite | Phys Valid |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, r in (
            ("Target Views (True)", control_report.target_views),
            ("Wrong Set (Same Cam)", control_report.wrong_set_same_cam),
            ("No Image (Blind)", control_report.no_image),
        ):
            lines.append(
                f"| {name} | {r.mean_silhouette_iou:.4f} | {r.mean_silhouette_dice:.4f} | "
                f"{r.mean_masked_rgb_similarity:.4f} | {r.mean_composite_visual_score:.4f} | "
                f"{r.physical_valid_rate*100:.1f}% |"
            )
        lines.extend(
            [
                "",
                f"- Causal IoU Lift vs Wrong Set (Same Cam): `{control_report.iou_lift_vs_wrong_set:+.4f}`",
                f"- Causal IoU Lift vs No Image: `{control_report.iou_lift_vs_no_image:+.4f}`",
                f"- Causal Composite Lift vs Wrong Set: `{control_report.composite_lift_vs_wrong_set:+.4f}`",
                "",
            ]
        )

    if bon_rows:
        lines.extend(
            [
                "## 3. Zero-Retrain Render-and-Compare Visual Best-of-N Scaling",
                "",
                "| Best-of-`N` | Views `V` | Phys Valid | Sil IoU | Sil Dice | RGB Sim | Composite | Total Wall (s) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in bon_rows:
            lines.append(
                f"| {r.n_samples} | {r.num_views_input} | {r.physical_valid_rate*100:.1f}% | "
                f"{r.mean_silhouette_iou:.4f} | {r.mean_silhouette_dice:.4f} | "
                f"{r.mean_masked_rgb_similarity:.4f} | {r.mean_composite_visual_score:.4f} | "
                f"{r.mean_total_wall_seconds:.2f} |"
            )
        lines.append("")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Creator-Base Stage 2A Closed-Loop Visual Assembly & Multi-View Scaling Suite"
    )
    p.add_argument("--ckpt", type=Path, required=True, help="Trained Stage 2A (or Stage 1 with complete vision weights) checkpoint (.pt)")
    p.add_argument("--config", type=Path, default=None, help="Optional YAML config override")
    p.add_argument("--data-dir", type=Path, required=True, help="Stage 1 data dir with part_bank.pt & steps_train.pt")
    p.add_argument("--vision-cache-dir", type=Path, required=True, help="Stage 2A vision cache dir with views_meta.pt")
    p.add_argument("--ldraw-dir", type=Path, default=Path("data/raw/ldraw"))
    p.add_argument("--connector-dir", type=Path, default=Path("checkpoints/connectors_v2"))
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--max-sets", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=20)
    p.add_argument("--mode", choices=("all", "views", "control", "best-of-n"), default="all")
    p.add_argument("--view-counts", type=int, nargs="+", default=list(DEFAULT_VIEW_COUNTS))
    p.add_argument("--control-views", type=int, default=4)
    p.add_argument("--best-of-n", type=int, nargs="+", default=list(DEFAULT_BEST_OF_N))
    p.add_argument("--best-of-n-temp", type=float, default=0.35)
    p.add_argument("--max-vocab-parts", type=int, default=512)
    p.add_argument("--vocab-repeat-penalty", type=float, default=0.5)
    p.add_argument("--dual-stream", action="store_true", help="Enable live dual-stream current-render feedback")
    p.add_argument("--eval-render-size", type=int, default=256)
    p.add_argument("--image-size", type=int, default=640)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint_meta = load_checkpoint_model(
        args.ckpt, config_path=args.config, device=args.device, require_vision=True,
    )
    tol = float(model.cfg.verifier.penetration_tolerance_mm)
    if not np.isfinite(tol) or abs(tol - 0.05) > 1e-9:
        raise RuntimeError(f"Strict visual evaluation requires penetration_tolerance_mm=0.05, got {tol}")
    bank = Stage1PartBank.load(args.data_dir / "part_bank.pt")
    vocab, vocab_order = build_rollout_vocab(
        model, bank, freq_steps_path=args.data_dir / "steps_train.pt",
        max_vocab_parts=args.max_vocab_parts, ldraw_dir=args.ldraw_dir,
        connector_dir=args.connector_dir, strict_physical_audit=True, device=args.device,
    )
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, device=args.device)
    targets = load_targets_from_stage2_cache(
        args.vision_cache_dir,
        split=args.split,
        max_sets=args.max_sets,
        image_size=args.image_size,
        eval_render_size=args.eval_render_size,
        seed=args.seed,
    )

    view_rows: list[MultiViewScalingRow] = []
    control_report: VisualControlReport | None = None
    bon_rows: list[VisualBestOfNRow] = []
    all_episodes: list[VisualRolloutEpisodeResult] = []

    if args.mode in ("all", "views"):
        view_rows, eps_v = sweep_multiview_scaling(
            engine,
            targets,
            view_counts=args.view_counts,
            num_steps=args.num_steps,
            enable_dual_stream=args.dual_stream,
            vocab_repeat_penalty=args.vocab_repeat_penalty,
            seed=args.seed,
            cache_dir=args.out_dir / "cells",
            resume=args.resume,
        )
        all_episodes.extend(eps_v)

    if args.mode in ("all", "control"):
        control_report, eps_c = run_visual_control_ablation(
            engine,
            targets,
            num_views_input=args.control_views,
            num_steps=args.num_steps,
            enable_dual_stream=args.dual_stream,
            vocab_repeat_penalty=args.vocab_repeat_penalty,
            seed=args.seed,
        )
        all_episodes.extend(eps_c)

    if args.mode in ("all", "best-of-n"):
        bon_rows, eps_b = sweep_visual_best_of_n(
            engine,
            targets,
            n_samples_list=args.best_of_n,
            num_views_input=args.control_views,
            num_steps=args.num_steps,
            enable_dual_stream=args.dual_stream,
            vocab_repeat_penalty=args.vocab_repeat_penalty,
            vocab_temperature=args.best_of_n_temp,
            seed=args.seed,
        )
        all_episodes.extend(eps_b)

    meta = {
        **checkpoint_meta,
        "vocab_order": vocab_order,
        "penetration_tolerance_mm": tol,
        "fine_mesh_ratio": sum(vocab.get_by_index(i).mesh is not None for i in range(len(vocab))) / len(vocab),
        "connector_physics_enabled": vocab.connector is not None,
        "seed": args.seed,
        "split": args.split,
        "num_targets": len(targets),
        "num_steps": int(args.num_steps),
        "dual_stream": bool(args.dual_stream),
    }
    report_payload = {
        "meta": meta,
        "multiview_scaling": [r.to_dict() for r in view_rows],
        "visual_control_ablation": control_report.to_dict() if control_report is not None else None,
        "visual_best_of_n": [r.to_dict() for r in bon_rows],
        "episodes": [e.to_dict() for e in all_episodes],
    }
    (args.out_dir / "visual_eval_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf8"
    )
    md = render_visual_eval_markdown(
        meta=meta, view_rows=view_rows, control_report=control_report, bon_rows=bon_rows
    )
    (args.out_dir / "visual_eval_summary.md").write_text(md, encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
