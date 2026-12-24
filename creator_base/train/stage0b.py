"""Stage 0B: Local Contact Anchor, Pose-Free Compatibility & Pairwise 16x16 Contact Pretraining.

Bridges Stage 0A (spatial Occupancy + Truncated UDF) to Stage 1–3 (`DynamicPartVocab` +
`ContactManifoldHead`) with direct loading of spatial Stage 0A checkpoints.

P0 capabilities:
  1. `prepare_stage0b_dataset`: zero cross-stage leakage (excludes T4 lock + Stage 0A
     heldout test parts from Stage 0B train), exact OMR set/content deduplication, and
     4-tier evaluation splits (`unseen_sets`, `one_unseen`, `both_unseen`, plus external
     Stage 0A geometry retention).
  2. Dedicated SE(3) pose-free compatibility supervision (`compat_proj_a/b`) alongside the
     pose-conditioned contact heatmap, using three-state targets (compatible / incompatible
     / masked-ignore) so multi-placement part pairs never produce contradictory gradients.
  3. Validation-only automatic F1 threshold calibration (`sweep_contact_threshold`), full
     4-tier evaluation, independent Stage 0A geometry retention check, and 448D `e_part`
     cross-view retrieval diagnostics (`evaluate_epart_retrieval`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from creator_base.config import ANCHOR_ROLES
from creator_base.geometry.mesh_io import load_mesh, sample_part_surface
from creator_base.geometry.stage0_labels import (
    compute_calibrated_occupancy_metrics,
    sample_stage0_geometry_queries,
)
from creator_base.geometry.stage0b_anchors import PartAnchors, extract_ldraw_part_anchors
from creator_base.geometry.stage0b_contacts import (
    ContactPairRecord,
    build_pose_free_compatibility_targets,
    extract_omr_contact_pairs,
    generate_synthetic_contact_pair,
    parse_ldraw_assembly,
)
from creator_base.models.mesh2token import Mesh2Token, Mesh2TokenStage0AuxHeads
from creator_base.train.losses import (
    LossBreakdown,
    align_contact_heatmap_targets,
    class_balanced_masked_bce,
    match_anchors_hungarian,
    stage0_mesh2token_loss,
)
from creator_base.train.stages import ZeroLeakageFilter, _make_autocast, _to_device


@dataclass
class Stage0BConfig:
    """Hyperparameters for Stage 0B anchor, pose-free compatibility & contact training."""

    device: str = "cpu"
    fp16: bool = False
    lr: float = 3e-4
    min_lr: float = 3e-5
    encoder_lr_scale: float = 0.25
    freeze_encoder_epochs: float = 0.0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    # Anti-forgetting Stage 0A geometry replay weights & retention gate
    occ_replay_weight: float = 0.5
    dice_weight: float = 0.5
    udf_replay_weight: float = 1.0
    min_geo_retention_iou: float = 0.80
    # Plan B dual-branch spatial port query mode (exact ports + Mesh2Token 33-token query)
    port_query_mode: bool = False
    port_pos_jitter_mm: float = 0.25
    port_normal_jitter_deg: float = 2.0
    port_type_weight: float = 1.0
    # Primary Stage 0B anchor, pose-conditioned contact & pose-free compatibility weights
    anchor_pos_weight: float = 2.0
    anchor_normal_weight: float = 0.5
    anchor_type_weight: float = 0.5
    contact_weight: float = 1.5
    contact_pos_weight: float = 16.0
    contact_distance_scale_mm: float = 0.0
    compat_weight: float = 0.5
    unmatched_chamfer_weight: float = 0.15
    # Global 448D e_part prototype supervision (for E_vocab retrieval)
    e_part_geo_weight: float = 0.5
    e_part_inv_weight: float = 0.25
    use_rel_pose_for_contact: bool = True


def _find_ldraw_part_file(part_id: str, ldraw_dir: Path) -> Path | None:
    """Locate an LDraw `.dat` file inside standard `parts/`, `p/`, or root folders."""
    norm = part_id.replace("\\", "/").strip()
    base = Path(norm).name
    candidates = [
        ldraw_dir / "parts" / norm,
        ldraw_dir / "parts" / base,
        ldraw_dir / "parts" / base.lower(),
        ldraw_dir / "p" / base,
        ldraw_dir / "p" / base.lower(),
        ldraw_dir / base,
        ldraw_dir / base.lower(),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _part_family_key(part_id: str) -> str:
    """Group LDraw part variants (e.g. `3001a.dat`, `3001p01.dat`) into a shared family key."""
    stem = Path(part_id.replace("\\", "/")).stem.lower()
    m = re.match(r"^(\d+)", stem)
    return m.group(1) if m else stem


def load_stage0a_heldout_parts(path: str | Path) -> set[str]:
    """Load Stage 0A heldout test (and optional reserved) part IDs from JSON to prevent cross-stage leakage."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    items: list[str] = []
    if isinstance(raw, list):
        items.extend(str(x) for x in raw)
    elif isinstance(raw, dict):
        for key in ("test", "test_parts", "heldout_parts", "excluded_parts"):
            val = raw.get(key)
            if isinstance(val, list):
                items.extend(str(x) for x in val)
        # Also support nested {"splits": {"test": [...]}}
        if isinstance(raw.get("splits"), dict):
            for key in ("test", "test_parts"):
                val = raw["splits"].get(key)
                if isinstance(val, list):
                    items.extend(str(x) for x in val)
    return {ZeroLeakageFilter._part_key(x) for x in items}


def _assembly_content_hash(insts: Sequence[Any]) -> str:
    """Order-invariant 3D placement fingerprint to deduplicate truly identical OMR assemblies."""
    entries = sorted(
        (
            inst.part_id.lower(),
            round(float(inst.translation_mm[0]), 1),
            round(float(inst.translation_mm[1]), 1),
            round(float(inst.translation_mm[2]), 1),
        )
        for inst in insts
    )
    payload = "|".join(f"{pid}:{x}:{y}:{z}" for pid, x, y, z in entries)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def sweep_contact_threshold(
    logits: np.ndarray,
    targets: np.ndarray,
    num_grid: int = 81,
) -> dict[str, float]:
    """Find optimal logit threshold maximizing micro-F1 on a validation split (never call on test!)."""
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    yt = np.asarray(targets, dtype=np.float64).reshape(-1) > 0.5
    if lg.size == 0:
        return {
            "best_threshold": 0.0,
            "best_f1": 0.0,
            "best_precision": 0.0,
            "best_recall": 0.0,
            "best_tp": 0.0,
            "best_fp": 0.0,
            "best_fn": 0.0,
        }

    # Combine uniform grid + quantile candidates around positive/high logits for sharp resolution
    lo = float(np.percentile(lg, 50))
    hi = float(np.max(lg))
    grid = np.linspace(min(-1.0, lo), max(6.0, hi + 0.1), num_grid)
    pos_lg = lg[yt]
    extra = (
        np.quantile(pos_lg, np.linspace(0.05, 0.95, 19))
        if pos_lg.size > 0
        else np.array([], dtype=np.float64)
    )
    candidates = np.unique(np.concatenate([grid, extra, np.array([0.0])]))

    best = {
        "best_threshold": 0.0,
        "best_f1": -1.0,
        "best_precision": 0.0,
        "best_recall": 0.0,
        "best_tp": 0.0,
        "best_fp": 0.0,
        "best_fn": float(yt.sum()),
    }
    total_pos = float(yt.sum())
    for thr in candidates:
        pred = lg >= thr
        tp = float(np.sum(pred & yt))
        fp = float(np.sum(pred & (~yt)))
        fn = total_pos - tp
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        if f1 > best["best_f1"] or (f1 == best["best_f1"] and fp < best["best_fp"]):
            best = {
                "best_threshold": float(thr),
                "best_f1": float(f1),
                "best_precision": float(tp / max(tp + fp, 1.0)),
                "best_recall": float(tp / max(total_pos, 1.0)),
                "best_tp": tp,
                "best_fp": fp,
                "best_fn": fn,
            }
    return best


def _eval_contact_at_threshold(
    logits: np.ndarray,
    targets: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    yt = np.asarray(targets, dtype=np.float64).reshape(-1) > 0.5
    pred = lg >= float(threshold)
    tp = float(np.sum(pred & yt))
    fp = float(np.sum(pred & (~yt)))
    fn = float(np.sum((~pred) & yt))
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(tp / max(tp + fp, 1.0)),
        "recall": float(tp / max(tp + fn, 1.0)),
        "f1": float((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)),
    }


def prepare_stage0b_dataset(
    ldraw_dir: str | Path,
    omr_dir: str | Path,
    out_dir: str | Path,
    splits_lock_path: str | Path | None = None,
    stage0a_split_path: str | Path | None = None,
    extra_heldout_parts: Sequence[str] = (),
    num_replay_queries: int = 512,
    voxel_resolution: int = 64,
    neg_ratio: float = 0.5,
    max_pairs_per_set: int = 512,
    max_sets: int | None = None,
    val_fraction: float = 0.10,
    test_fraction: float = 0.05,
    unseen_part_val_fraction: float = 0.0,
    unseen_part_test_fraction: float = 0.0,
    drop_sets_with_excluded_parts: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Build cached Stage 0B parts + OMR pairwise contact datasets with 4-tier evaluation & zero leakage.

    Guarantees:
      - Zero benchmark leakage: skips heldout OMR sets & T4 excluded LDraw parts from `splits_lock.json`.
      - Zero cross-stage leakage: parts from `stage0a_split_path` (`test` split) and reserved
        unseen-part families NEVER enter `pairs_train.pt`.
      - Assembly deduplication: removes duplicate `set_key` and duplicate content hashes with full audit counts.
      - 4-tier evaluation splits: writes `pairs_{val,test}_{unseen_sets,one_unseen,both_unseen}.pt`
        alongside standard `pairs_{train,val,test}.pt`.
    """
    ldraw_root = Path(ldraw_dir)
    omr_root = Path(omr_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    zl_filter = ZeroLeakageFilter.from_lock_file(splits_lock_path) if splits_lock_path else None
    stage0a_heldout: set[str] = (
        load_stage0a_heldout_parts(stage0a_split_path) if stage0a_split_path else set()
    )
    for pid in extra_heldout_parts:
        stage0a_heldout.add(ZeroLeakageFilter._part_key(pid))

    omr_files = sorted(
        [
            p
            for p in omr_root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".ldr", ".mpd"}
        ]
    )
    if max_sets is not None:
        omr_files = omr_files[: int(max_sets)]

    # Phase 1: Filter & deduplicate assemblies with explicit step-by-step accounting
    allowed_assemblies: list[tuple[str, Path]] = []
    referenced_parts: set[str] = set()
    seen_set_keys: set[str] = set()
    seen_content_hashes: set[str] = set()
    audit_counts = {
        "scanned": len(omr_files),
        "skipped_heldout_lock": 0,
        "skipped_duplicate_set_id": 0,
        "skipped_empty_or_single": 0,
        "skipped_contains_excluded_part": 0,
        "skipped_duplicate_content": 0,
    }

    for omr_path in omr_files:
        set_id = ZeroLeakageFilter.set_key(omr_path.stem)
        if zl_filter is not None and not zl_filter.is_omr_set_allowed(set_id):
            audit_counts["skipped_heldout_lock"] += 1
            continue
        if set_id in seen_set_keys:
            audit_counts["skipped_duplicate_set_id"] += 1
            continue
        insts = parse_ldraw_assembly(omr_path)
        if len(insts) < 2:
            audit_counts["skipped_empty_or_single"] += 1
            continue
        if drop_sets_with_excluded_parts and zl_filter is not None:
            if any(not zl_filter.is_part_allowed(part_id=inst.part_id) for inst in insts):
                audit_counts["skipped_contains_excluded_part"] += 1
                continue
        c_hash = _assembly_content_hash(insts)
        if c_hash in seen_content_hashes:
            audit_counts["skipped_duplicate_content"] += 1
            continue

        seen_set_keys.add(set_id)
        seen_content_hashes.add(c_hash)
        allowed_assemblies.append((set_id, omr_path))
        for inst in insts:
            pid = inst.part_id.lower()
            if zl_filter is not None and not zl_filter.is_part_allowed(part_id=pid):
                continue
            referenced_parts.add(pid)

    # Phase 2: Extract surface clouds, canonical 16 anchors, and Stage 0A replay queries per part
    skipped_reasons: dict[str, str] = {}
    parts_cache: dict[str, dict[str, np.ndarray]] = {}
    anchors_map: dict[str, PartAnchors] = {}
    extents_map: dict[str, np.ndarray] = {}
    role_counts = np.zeros(len(ANCHOR_ROLES), dtype=np.int64)
    skipped_parts = 0

    for idx, pid in enumerate(sorted(referenced_parts)):
        dat_path = _find_ldraw_part_file(pid, ldraw_root)
        if dat_path is None:
            skipped_parts += 1
            continue
        try:
            mesh = load_mesh(dat_path, ldraw_search_dirs=[ldraw_root], strict=True)
            if len(mesh.faces) < 4:
                skipped_parts += 1
                continue
            s1 = sample_part_surface(mesh, seed=seed + idx * 2)
            s2 = sample_part_surface(mesh, seed=seed + idx * 2 + 1)
            anc = extract_ldraw_part_anchors(dat_path, ldraw_search_dirs=[ldraw_root], mesh=mesh)
            if anc.num_valid == 0:
                skipped_parts += 1
                continue
            geo = sample_stage0_geometry_queries(
                mesh,
                num_queries=num_replay_queries,
                voxel_resolution=voxel_resolution,
                seed=seed + idx,
            )
        except (ValueError, OSError) as exc:
            skipped_reasons[pid] = str(exc)
            skipped_parts += 1
            continue

        anchors_map[pid] = anc
        extents_map[pid] = s1.bbox_size_mm
        for r in anc.role_ids[anc.valid_mask]:
            role_counts[int(r)] += 1

        e_part_geo = np.concatenate([s1.global_feat, anc.role_histogram()], axis=0).astype(np.float32)
        parts_cache[pid] = {
            "centroid_mm": s1.centroid_mm,
            "bbox_size_mm": s1.bbox_size_mm,
            "points_v1": s1.points.astype(np.float32),
            "points_v2": s2.points.astype(np.float32),
            "global_feat": s1.global_feat.astype(np.float32),
            "anchor_pos_mm": anc.pos_mm.astype(np.float32),
            "anchor_normal": anc.normal.astype(np.float32),
            "anchor_type": anc.role_ids.astype(np.int64),
            "anchor_valid": anc.valid_mask.astype(bool),
            "e_part_geo": e_part_geo,
            "occ_query_xyz": geo.query_xyz_scaled.astype(np.float32),
            "occ_targets": geo.occupancy.astype(np.float32),
            "udf_targets": geo.udf_norm.astype(np.float32),
        }

    all_raw_pairs: list[dict[str, Any]] = []
    for i, (set_id, omr_path) in enumerate(allowed_assemblies):
        records = extract_omr_contact_pairs(
            assembly_path=omr_path,
            part_anchors_map=anchors_map,
            part_extents_map=extents_map,
            set_id=set_id,
            is_omr_set_allowed=zl_filter.is_omr_set_allowed if zl_filter else None,
            is_part_allowed=(lambda pid: zl_filter.is_part_allowed(part_id=pid)) if zl_filter else None,
            neg_ratio=neg_ratio,
            max_pos_pairs=max_pairs_per_set,
            seed=seed + i,
        )
        for rec in records:
            all_raw_pairs.append(
                {
                    "set_id": rec.set_id,
                    "part_a_id": rec.part_a_id,
                    "part_b_id": rec.part_b_id,
                    "contact_matrix": rec.contact_matrix.astype(np.float32),
                    "is_positive": bool(rec.is_positive),
                    "num_contacts": int(rec.num_contacts),
                    "rel_pos_mm": rec.rel_pos_mm.astype(np.float32),
                    "rel_rot": rec.rel_rot.astype(np.float32),
                }
            )

    part_res = _partition_pairs_strict_disjoint(
        all_pairs=all_raw_pairs,
        cached_part_ids=set(parts_cache.keys()),
        all_set_ids=sorted({sid for sid, _ in allowed_assemblies}),
        stage0a_heldout=stage0a_heldout,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        unseen_part_val_fraction=unseen_part_val_fraction,
        unseen_part_test_fraction=unseen_part_test_fraction,
        seed=seed,
    )

    torch.save(parts_cache, out_root / "parts_cache.pt")
    for split, items in part_res["split_pairs"].items():
        torch.save(items, out_root / f"pairs_{split}.pt")
    for tier_name, items in part_res["tier_splits"].items():
        torch.save(items, out_root / f"pairs_{tier_name}.pt")

    meta = {
        "audit_counts": audit_counts,
        "set_ids": part_res["set_ids"],
        "set_overlap_audit": part_res["set_overlap_audit"],
        "part_splits": part_res["part_splits"],
        "skipped_reasons": skipped_reasons,
        "num_assemblies_scanned": len(omr_files),
        "num_assemblies_allowed": len(allowed_assemblies),
        "num_assemblies_skipped_leakage": audit_counts["skipped_heldout_lock"],
        "num_parts_cached": len(parts_cache),
        "num_parts_skipped": skipped_parts,
        "anchor_role_counts": {ANCHOR_ROLES[i]: int(role_counts[i]) for i in range(len(ANCHOR_ROLES))},
        "pairs": part_res["pair_stats"],
    }
    with open(out_root / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def _partition_pairs_strict_disjoint(
    all_pairs: Sequence[dict[str, Any]],
    cached_part_ids: set[str],
    all_set_ids: Sequence[str],
    stage0a_heldout: set[str],
    val_fraction: float = 0.10,
    test_fraction: float = 0.05,
    unseen_part_val_fraction: float = 0.0,
    unseen_part_test_fraction: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Strictly set-disjoint train/val/test partitioning + within-split 4-tier stratification.

    Invariants (verified by assertions):
      1. Every `set_id` belongs to at most ONE split (`train` XOR `val` XOR `test`).
         Pairs touching reserved unseen parts inside `train` or `val` sets are DROPPED,
         never migrated into another split!
      2. Zero cross-stage leakage: NO part from `stage0a_heldout` (or its family) or
         reserved unseen-val/test families ever enters `train`.
    """
    rng = np.random.default_rng(seed)

    # 1) Partition part families into Stage 0B train vs reserved unseen-val/test parts
    s0a_test_families = {_part_family_key(p) for p in stage0a_heldout}
    unseen_test_parts: set[str] = {
        pid
        for pid in cached_part_ids
        if ZeroLeakageFilter._part_key(pid) in stage0a_heldout
        or _part_family_key(pid) in s0a_test_families
    }
    unseen_val_parts: set[str] = set()

    remaining_families = sorted(
        {_part_family_key(pid) for pid in cached_part_ids if pid not in unseen_test_parts}
    )
    if remaining_families and (unseen_part_val_fraction > 0.0 or unseen_part_test_fraction > 0.0):
        fam_perm = list(rng.permutation(remaining_families))
        n_fam = len(fam_perm)
        n_ut = int(round(n_fam * float(unseen_part_test_fraction)))
        n_uv = int(round(n_fam * float(unseen_part_val_fraction)))
        ut_fams = set(fam_perm[:n_ut])
        uv_fams = set(fam_perm[n_ut : n_ut + n_uv])
        for pid in cached_part_ids:
            fk = _part_family_key(pid)
            if fk in ut_fams:
                unseen_test_parts.add(pid)
            elif fk in uv_fams:
                unseen_val_parts.add(pid)

    # 2) Strictly disjoint set-level split (sets NEVER move across splits)
    set_ids = sorted(set(all_set_ids) | {str(p["set_id"]) for p in all_pairs})
    perm = list(rng.permutation(set_ids))
    n_total = len(set_ids)
    n_test = int(round(n_total * float(test_fraction))) if n_total >= 5 else 0
    n_val = int(round(n_total * float(val_fraction))) if n_total >= 3 else 0
    if n_total >= 3 and n_val == 0 and val_fraction > 0:
        n_val = 1

    test_ids = set(perm[:n_test])
    val_ids = set(perm[n_test : n_test + n_val])
    train_ids = set(set_ids) - test_ids - val_ids

    split_pairs: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    train_seen_parts: set[str] = set()
    dropped_cross_stage_train_pairs = 0
    dropped_test_leak_val_pairs = 0

    for raw in all_pairs:
        sid = str(raw["set_id"])
        pa_id = str(raw["part_a_id"])
        pb_id = str(raw["part_b_id"])
        if pa_id not in cached_part_ids or pb_id not in cached_part_ids:
            continue
        touches_test_part = (pa_id in unseen_test_parts) or (pb_id in unseen_test_parts)
        touches_val_part = (pa_id in unseen_val_parts) or (pb_id in unseen_val_parts)

        item = dict(raw)
        if sid in train_ids:
            if touches_test_part or touches_val_part:
                # Strictly DROP from train — never migrate to val/test!
                dropped_cross_stage_train_pairs += 1
                continue
            item["eval_tier"] = "train"
            split_pairs["train"].append(item)
            train_seen_parts.add(pa_id)
            train_seen_parts.add(pb_id)
        elif sid in val_ids:
            if touches_test_part:
                # Strictly DROP Stage 0A / unseen-test part pairs from val — never migrate to test!
                dropped_test_leak_val_pairs += 1
                continue
            split_pairs["val"].append(item)
        else:
            split_pairs["test"].append(item)

    # 3) Stratify val & test pairs into generalization tiers WITHIN their fixed set splits
    tier_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("val", "test"):
        tier_buckets: dict[str, list[dict[str, Any]]] = {
            "unseen_sets": [],
            "one_unseen": [],
            "both_unseen": [],
        }
        for item in split_pairs[split_name]:
            a_seen = item["part_a_id"] in train_seen_parts
            b_seen = item["part_b_id"] in train_seen_parts
            if a_seen and b_seen:
                tier = "unseen_sets"
            elif a_seen or b_seen:
                tier = "one_unseen"
            else:
                tier = "both_unseen"
            item["eval_tier"] = tier
            tier_buckets[tier].append(item)
        for tier, rows in tier_buckets.items():
            tier_splits[f"{split_name}_{tier}"] = rows

    # 4) Explicit zero-overlap verification across actual emitted pairs
    emitted_sets = {
        s: {str(x["set_id"]) for x in items} for s, items in split_pairs.items()
    }
    set_overlap_audit = {
        "train_val": len(emitted_sets["train"] & emitted_sets["val"]),
        "train_test": len(emitted_sets["train"] & emitted_sets["test"]),
        "val_test": len(emitted_sets["val"] & emitted_sets["test"]),
    }
    if any(v > 0 for v in set_overlap_audit.values()):
        raise AssertionError(f"Set-split cross-leakage detected: {set_overlap_audit}")

    def _pair_stats(items: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "total": len(items),
            "positive": sum(1 for x in items if x["is_positive"]),
            "negative": sum(1 for x in items if not x["is_positive"]),
        }

    return {
        "split_pairs": split_pairs,
        "tier_splits": tier_splits,
        "set_ids": {
            "train": sorted(train_ids),
            "val": sorted(val_ids),
            "test": sorted(test_ids),
        },
        "set_overlap_audit": set_overlap_audit,
        "part_splits": {
            "train_seen_count": len(train_seen_parts),
            "unseen_val_reserved_count": len(unseen_val_parts),
            "unseen_test_reserved_count": len(unseen_test_parts),
            "stage0a_heldout_overlap_in_train": len(
                {ZeroLeakageFilter._part_key(p) for p in train_seen_parts} & stage0a_heldout
            ),
            "dropped_cross_stage_train_pairs": dropped_cross_stage_train_pairs,
            "dropped_test_leak_val_pairs": dropped_test_leak_val_pairs,
        },
        "pair_stats": {
            **{split: _pair_stats(items) for split, items in split_pairs.items()},
            **{tier_name: _pair_stats(items) for tier_name, items in tier_splits.items()},
        },
    }


def repartition_stage0b_cache(
    data_dir: str | Path,
    out_dir: str | Path | None = None,
    splits_lock_path: str | Path | None = None,
    stage0a_split_path: str | Path | None = None,
    extra_heldout_parts: Sequence[str] = (),
    val_fraction: float = 0.10,
    test_fraction: float = 0.05,
    unseen_part_val_fraction: float = 0.08,
    unseen_part_test_fraction: float = 0.08,
    seed: int = 42,
) -> dict[str, Any]:
    """Re-partition an existing `parts_cache.pt` + `pairs_*.pt` cache with strict set disjointness.

    Reuses already-extracted meshes/anchors/pairs (takes seconds instead of hours) while
    enforcing zero benchmark leakage, zero cross-stage part leakage, and zero set overlap.
    """
    src = Path(data_dir)
    dst = Path(out_dir) if out_dir is not None else src
    dst.mkdir(parents=True, exist_ok=True)

    parts_cache: dict[str, dict[str, np.ndarray]] = torch.load(
        src / "parts_cache.pt", map_location="cpu", weights_only=False
    )
    zl_filter = ZeroLeakageFilter.from_lock_file(splits_lock_path) if splits_lock_path else None
    stage0a_heldout: set[str] = (
        load_stage0a_heldout_parts(stage0a_split_path) if stage0a_split_path else set()
    )
    for pid in extra_heldout_parts:
        stage0a_heldout.add(ZeroLeakageFilter._part_key(pid))

    all_pairs: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        p_file = src / f"pairs_{split}.pt"
        if p_file.is_file():
            rows = torch.load(p_file, map_location="cpu", weights_only=False)
            for row in rows:
                sid = ZeroLeakageFilter.set_key(str(row["set_id"]))
                pa = str(row["part_a_id"]).lower()
                pb = str(row["part_b_id"]).lower()
                if zl_filter is not None:
                    if not zl_filter.is_omr_set_allowed(sid):
                        continue
                    if not zl_filter.is_part_allowed(part_id=pa) or not zl_filter.is_part_allowed(part_id=pb):
                        continue
                row_copy = dict(row)
                row_copy["set_id"] = sid
                row_copy["part_a_id"] = pa
                row_copy["part_b_id"] = pb
                all_pairs.append(row_copy)

    part_res = _partition_pairs_strict_disjoint(
        all_pairs=all_pairs,
        cached_part_ids=set(parts_cache.keys()),
        all_set_ids=sorted({str(x["set_id"]) for x in all_pairs}),
        stage0a_heldout=stage0a_heldout,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        unseen_part_val_fraction=unseen_part_val_fraction,
        unseen_part_test_fraction=unseen_part_test_fraction,
        seed=seed,
    )

    if dst.resolve() != src.resolve():
        torch.save(parts_cache, dst / "parts_cache.pt")
    for split, items in part_res["split_pairs"].items():
        torch.save(items, dst / f"pairs_{split}.pt")
    for tier_name, items in part_res["tier_splits"].items():
        torch.save(items, dst / f"pairs_{tier_name}.pt")

    meta = {
        "repartitioned_from": str(src),
        "set_ids": part_res["set_ids"],
        "set_overlap_audit": part_res["set_overlap_audit"],
        "part_splits": part_res["part_splits"],
        "num_parts_cached": len(parts_cache),
        "pairs": part_res["pair_stats"],
    }
    with open(dst / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


class Stage0BDataset(Dataset):
    """PyTorch Dataset yielding paired parts, canonical 16 anchors, contact & pose-free compat maps."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        num_replay_queries: int = 256,
        augment_views: bool = True,
    ) -> None:
        root = Path(data_dir)
        self.parts: dict[str, dict[str, np.ndarray]] = torch.load(
            root / "parts_cache.pt", map_location="cpu", weights_only=False
        )
        self.pairs: list[dict[str, Any]] = torch.load(
            root / f"pairs_{split}.pt", map_location="cpu", weights_only=False
        )
        self.num_replay_queries = int(num_replay_queries)
        self.augment_views = bool(augment_views and split == "train")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        pair = self.pairs[idx]
        pa = self.parts[pair["part_a_id"]]
        pb = self.parts[pair["part_b_id"]]

        if self.augment_views and np.random.random() < 0.5:
            pts_a, pts_a_v2 = pa["points_v2"], pa["points_v1"]
            pts_b = pb["points_v2"]
        else:
            pts_a, pts_a_v2 = pa["points_v1"], pa["points_v2"]
            pts_b = pb["points_v1"]

        def _sample_replay(part_rec: dict[str, np.ndarray]):
            q_total = len(part_rec["occ_query_xyz"])
            if q_total > self.num_replay_queries:
                sel = (
                    np.random.choice(q_total, size=self.num_replay_queries, replace=False)
                    if self.augment_views
                    else np.arange(self.num_replay_queries)
                )
                return (
                    part_rec["occ_query_xyz"][sel],
                    part_rec["occ_targets"][sel],
                    part_rec["udf_targets"][sel],
                )
            return part_rec["occ_query_xyz"], part_rec["occ_targets"], part_rec["udf_targets"]

        occ_xyz, occ_y, udf_y = _sample_replay(pa)
        occ_xyz_b, occ_y_b, udf_y_b = _sample_replay(pb)

        compat_tgt, compat_msk = build_pose_free_compatibility_targets(
            pa["anchor_type"],
            pa["anchor_valid"],
            pb["anchor_type"],
            pb["anchor_valid"],
            observed_contact=pair["contact_matrix"],
        )

        return {
            "points_a": torch.from_numpy(pts_a.copy()),
            "points_a_view2": torch.from_numpy(pts_a_v2.copy()),
            "global_feat_a": torch.from_numpy(pa["global_feat"].copy()),
            "anchor_pos_mm": torch.from_numpy(pa["anchor_pos_mm"].copy()),
            "anchor_normal": torch.from_numpy(pa["anchor_normal"].copy()),
            "anchor_type": torch.from_numpy(pa["anchor_type"].copy()),
            "anchor_valid": torch.from_numpy(pa["anchor_valid"].copy()),
            "e_part_geo": torch.from_numpy(pa["e_part_geo"].copy()),
            "points_b": torch.from_numpy(pts_b.copy()),
            "global_feat_b": torch.from_numpy(pb["global_feat"].copy()),
            "anchor_pos_mm_b": torch.from_numpy(pb["anchor_pos_mm"].copy()),
            "anchor_normal_b": torch.from_numpy(pb["anchor_normal"].copy()),
            "anchor_type_b": torch.from_numpy(pb["anchor_type"].copy()),
            "anchor_valid_b": torch.from_numpy(pb["anchor_valid"].copy()),
            "contact_heatmap_targets": torch.from_numpy(pair["contact_matrix"].copy()),
            "compat_targets": torch.from_numpy(compat_tgt),
            "compat_mask": torch.from_numpy(compat_msk),
            "rel_pos_mm": torch.from_numpy(pair["rel_pos_mm"].copy()),
            "rel_rot": torch.from_numpy(pair["rel_rot"].copy()),
            "occ_query_xyz": torch.from_numpy(occ_xyz.copy()),
            "occ_targets": torch.from_numpy(occ_y.copy()),
            "udf_targets": torch.from_numpy(udf_y.copy()),
            "occ_query_xyz_b": torch.from_numpy(occ_xyz_b.copy()),
            "occ_targets_b": torch.from_numpy(occ_y_b.copy()),
            "udf_targets_b": torch.from_numpy(udf_y_b.copy()),
        }


def summarize_validation(metrics: dict[str, list[float]]) -> dict[str, float]:
    """Micro-average contact cells, pose-free compatibility, and top-1 hits across the split."""
    summary = {f"val_{k}": float(np.mean(vs)) for k, vs in metrics.items()}
    if "contact_tp" in metrics:
        for key in ("contact_tp", "contact_fp", "contact_fn", "positive_pairs", "top1_hits"):
            summary["val_" + key] = float(sum(metrics.get(key, [])))
        tp = summary["val_contact_tp"]
        fp = summary["val_contact_fp"]
        fn = summary["val_contact_fn"]
        summary["val_contact_f1"] = 2.0 * tp / max(1.0, 2.0 * tp + fp + fn)
        summary["val_contact_precision"] = tp / max(1.0, tp + fp)
        summary["val_contact_recall"] = tp / max(1.0, tp + fn)
        summary["val_contact_top1_acc"] = summary["val_top1_hits"] / max(
            1.0, summary["val_positive_pairs"]
        )
    if "compat_tp" in metrics:
        ctp = float(sum(metrics.get("compat_tp", [])))
        cfp = float(sum(metrics.get("compat_fp", [])))
        cfn = float(sum(metrics.get("compat_fn", [])))
        ctn = float(sum(metrics.get("compat_tn", [])))
        c_prec = ctp / max(1.0, ctp + cfp)
        c_rec = ctp / max(1.0, ctp + cfn)
        c_neg_acc = ctn / max(1.0, ctn + cfp)
        summary["val_compat_f1"] = 2.0 * ctp / max(1.0, 2.0 * ctp + cfp + cfn)
        summary["val_compat_acc"] = (ctp + ctn) / max(1.0, ctp + ctn + cfp + cfn)
        summary["val_compat_precision"] = c_prec
        summary["val_compat_recall"] = c_rec
        summary["val_compat_neg_acc"] = c_neg_acc
        summary["val_compat_balanced_acc"] = 0.5 * (c_rec + c_neg_acc)
    return summary


_STAGE0B_ENCODER_HEAD_PREFIXES = (
    "anchor_trunk.",
    "anchor_pos_head.",
    "anchor_normal_head.",
    "anchor_type_head.",
    "anchor_feat_head.",
    "port_query_head.",
)
_STAGE0B_AUX_HEAD_PREFIXES = (
    "contact_",
    "compat_",
    "e_part_geo_head.",
    "rel_pose_proj.",
)


class Stage0BContactTrainer:
    """Stage 0B Trainer: Hungarian Anchors + Pose-Free Compat + 3D Contact + Stage 0A Replay."""

    def __init__(
        self,
        encoder: Mesh2Token,
        aux_heads: Mesh2TokenStage0AuxHeads,
        cfg: Stage0BConfig | None = None,
    ) -> None:
        self.cfg = cfg or Stage0BConfig()
        self.device = torch.device(self.cfg.device)
        self.encoder = encoder.to(self.device)
        self.aux_heads = aux_heads.to(self.device)
        self.best_contact_threshold: float = 0.0

        self._stage0a_params: list[torch.nn.Parameter] = []
        self._stage0b_head_params: list[torch.nn.Parameter] = []
        for name, param in self.encoder.named_parameters():
            if name.startswith(_STAGE0B_ENCODER_HEAD_PREFIXES):
                self._stage0b_head_params.append(param)
            else:
                self._stage0a_params.append(param)
        for name, param in self.aux_heads.named_parameters():
            if name.startswith(_STAGE0B_AUX_HEAD_PREFIXES):
                self._stage0b_head_params.append(param)
            else:
                self._stage0a_params.append(param)

        enc_scale = max(0.0, float(self.cfg.encoder_lr_scale))
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "name": "stage0a_backbone",
                    "params": self._stage0a_params,
                    "lr": self.cfg.lr * enc_scale,
                    "lr_scale": enc_scale,
                },
                {
                    "name": "stage0b_heads",
                    "params": self._stage0b_head_params,
                    "lr": self.cfg.lr,
                    "lr_scale": 1.0,
                },
            ],
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        use_scaler = bool(self.cfg.fp16 and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    def _set_stage0a_frozen(self, frozen: bool) -> None:
        req = not frozen
        for p in self._stage0a_params:
            p.requires_grad = req

    def load_stage0a_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Load Stage 0A (or Stage 0B) weights cleanly with graceful `strict=False` on aux_heads."""
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc_state = None
        aux_state = None

        if isinstance(raw, dict):
            if "best_contact_threshold" in raw:
                self.best_contact_threshold = float(raw["best_contact_threshold"])
            for k in ("mesh2token", "encoder", "enc", "model_state_dict"):
                if k in raw and isinstance(raw[k], dict):
                    enc_state = raw[k]
                    break
            for k in ("aux_heads", "aux", "stage0_aux", "decoder"):
                if k in raw and isinstance(raw[k], dict):
                    aux_state = raw[k]
                    break
            if enc_state is None and "model" in raw and isinstance(raw["model"], dict):
                sd = raw["model"]
                if any(key.startswith("mesh2token.") for key in sd):
                    enc_state = {
                        key[len("mesh2token.") :]: val
                        for key, val in sd.items()
                        if key.startswith("mesh2token.")
                    }
                    aux_state = {
                        key[len("stage0_aux.") :]: val
                        for key, val in sd.items()
                        if key.startswith("stage0_aux.")
                    } or aux_state
                else:
                    enc_state = sd
            elif enc_state is None and any(k.startswith("point_mlp.") for k in raw):
                enc_state = raw

        report: dict[str, Any] = {"loaded_encoder": False, "loaded_aux": False}
        if enc_state is not None:
            res_enc = self.encoder.load_state_dict(enc_state, strict=False)
            report["loaded_encoder"] = True
            report["encoder_missing"] = list(res_enc.missing_keys)
            report["encoder_unexpected"] = list(res_enc.unexpected_keys)
        if aux_state is not None:
            res_aux = self.aux_heads.load_state_dict(aux_state, strict=False)
            report["loaded_aux"] = True
            report["aux_missing"] = list(res_aux.missing_keys)
            report["aux_unexpected"] = list(res_aux.unexpected_keys)
        return report

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int = 0,
        metrics: dict[str, float] | None = None,
    ) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": int(epoch),
                "mesh2token": self.encoder.state_dict(),
                "aux_heads": self.aux_heads.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "stage0b_cfg": asdict(self.cfg),
                "best_contact_threshold": float(self.best_contact_threshold),
                "metrics": metrics or {},
            },
            p,
        )

    def _contact_logits(self, out_a, out_b, rel_pos, rel_rot):
        logits = self.aux_heads.predict_contact_heatmap(
            out_a, out_b, rel_pos_mm=rel_pos, rel_rot=rel_rot
        )
        scale = self.cfg.contact_distance_scale_mm
        if scale > 0 and rel_pos is not None and rel_rot is not None:
            with torch.no_grad():
                b_in_a = out_b.anchor_pos_mm @ rel_rot.transpose(-1, -2) + rel_pos[:, None]
                d2 = (out_a.anchor_pos_mm[:, :, None] - b_in_a[:, None]).square().sum(-1)
                bias = (1.5 - 0.5 * d2 / scale**2).clamp_min(-8.0)
            logits = logits + bias
        return logits

    def _resolve_compat_targets(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if "compat_targets" in batch:
            return (
                _to_device(batch["compat_targets"], self.device),
                _to_device(batch.get("compat_mask"), self.device),
            )
        if "anchor_type" in batch and "anchor_type_b" in batch:
            va = batch.get("anchor_valid")
            vb = batch.get("anchor_valid_b")
            va_np = va.cpu().numpy() if va is not None else np.ones_like(batch["anchor_type"].cpu().numpy(), dtype=bool)
            vb_np = vb.cpu().numpy() if vb is not None else np.ones_like(batch["anchor_type_b"].cpu().numpy(), dtype=bool)
            obs_np = (
                batch["contact_heatmap_targets"].cpu().numpy()
                if "contact_heatmap_targets" in batch
                else None
            )
            tgt_np, msk_np = build_pose_free_compatibility_targets(
                batch["anchor_type"].cpu().numpy(),
                va_np,
                batch["anchor_type_b"].cpu().numpy(),
                vb_np,
                observed_contact=obs_np,
            )
            return (
                torch.from_numpy(tgt_np).to(self.device),
                torch.from_numpy(msk_np).to(self.device),
            )
        return None, None

    def _query_ports_with_jitter(
        self,
        out,
        pos_mm: torch.Tensor,
        normal: torch.Tensor,
        *,
        apply_jitter: bool,
    ):
        q_pos = pos_mm.to(device=self.device, dtype=out.global_latent.dtype)
        q_norm = F.normalize(
            normal.to(device=self.device, dtype=out.global_latent.dtype), p=2, dim=-1, eps=1e-6
        )
        if apply_jitter:
            pos_std = float(self.cfg.port_pos_jitter_mm) / math.sqrt(3.0)
            if pos_std > 0.0:
                q_pos = q_pos + torch.randn_like(q_pos) * pos_std
            ang_rad = math.radians(max(0.0, float(self.cfg.port_normal_jitter_deg)))
            if ang_rad > 0.0:
                q_norm = F.normalize(
                    q_norm + torch.randn_like(q_norm) * ang_rad, p=2, dim=-1, eps=1e-6
                )
        return self.encoder.query_ports(out, q_pos, q_norm)

    def _forward_and_loss(self, batch: dict[str, torch.Tensor]) -> LossBreakdown:
        pts_a = _to_device(batch["points_a"], self.device)
        gf_a = _to_device(batch["global_feat_a"], self.device)
        out_a = self.encoder(pts_a, gf_a)

        out_b = None
        if "points_b" in batch:
            out_b = self.encoder(
                _to_device(batch["points_b"], self.device),
                _to_device(batch["global_feat_b"], self.device),
            )

        occ_logits = None
        occ_targets = None
        udf_pred = None
        udf_targets = None
        if "occ_query_xyz" in batch and "occ_targets" in batch:
            occ_logits, udf_pred = self.aux_heads.decode_part(
                out_a, _to_device(batch["occ_query_xyz"], self.device)
            )
            occ_targets = _to_device(batch["occ_targets"], self.device)
            if "udf_targets" in batch:
                udf_targets = _to_device(batch["udf_targets"], self.device)
            if (
                out_b is not None
                and "occ_query_xyz_b" in batch
                and "occ_targets_b" in batch
            ):
                occ_logits_b, udf_pred_b = self.aux_heads.decode_part(
                    out_b, _to_device(batch["occ_query_xyz_b"], self.device)
                )
                occ_logits = torch.cat([occ_logits, occ_logits_b], dim=0)
                occ_targets = torch.cat(
                    [occ_targets, _to_device(batch["occ_targets_b"], self.device)], dim=0
                )
                if udf_targets is not None and "udf_targets_b" in batch:
                    udf_pred = torch.cat([udf_pred, udf_pred_b], dim=0)
                    udf_targets = torch.cat(
                        [udf_targets, _to_device(batch["udf_targets_b"], self.device)], dim=0
                    )

        e_part_geo_pred = None
        target_e_part_geo = _to_device(batch.get("e_part_geo"), self.device)
        if target_e_part_geo is not None:
            e_part_geo_pred = self.aux_heads.predict_e_part_geo(out_a.e_part)

        e_part_view2 = None
        if "points_a_view2" in batch and self.cfg.e_part_inv_weight > 0.0:
            out_a2 = self.encoder(_to_device(batch["points_a_view2"], self.device), gf_a)
            e_part_view2 = out_a2.e_part

        if self.cfg.port_query_mode and "anchor_pos_mm" in batch:
            # Plan B dual-branch path: query Mesh2Token's 33 spatial latents at exact port coords
            # (zero Hungarian mismatch noise, exact valid-cell masking, preserves Stage 0A geometry)
            base_bd = stage0_mesh2token_loss(
                out_a=out_a,
                occ_logits=occ_logits,
                occ_targets=occ_targets,
                udf_pred=udf_pred if udf_targets is not None else None,
                udf_targets=udf_targets,
                e_part_geo_pred=e_part_geo_pred,
                target_e_part_geo=target_e_part_geo,
                e_part_view2=e_part_view2,
                occ_weight=self.cfg.occ_replay_weight,
                dice_weight=self.cfg.dice_weight,
                udf_weight=self.cfg.udf_replay_weight,
                e_part_geo_weight=self.cfg.e_part_geo_weight,
                e_part_inv_weight=self.cfg.e_part_inv_weight,
                use_hungarian=False,
            )
            total = base_bd.total
            terms = dict(base_bd.terms)

            apply_jitter = bool(self.encoder.training)
            port_a = self._query_ports_with_jitter(
                out_a, batch["anchor_pos_mm"], batch["anchor_normal"], apply_jitter=apply_jitter
            )
            valid_a = (
                _to_device(batch["anchor_valid"], self.device).to(torch.bool)
                if "anchor_valid" in batch
                else torch.ones(port_a.anchor_pos_mm.shape[:2], dtype=torch.bool, device=self.device)
            )

            role_losses: list[torch.Tensor] = []
            if "anchor_type" in batch and bool(valid_a.any()):
                ta = _to_device(batch["anchor_type"], self.device).long()
                role_losses.append(F.cross_entropy(port_a.anchor_type_logits[valid_a], ta[valid_a]))

            port_b = None
            valid_b = None
            if out_b is not None and "anchor_pos_mm_b" in batch:
                port_b = self._query_ports_with_jitter(
                    out_b,
                    batch["anchor_pos_mm_b"],
                    batch["anchor_normal_b"],
                    apply_jitter=apply_jitter,
                )
                valid_b = (
                    _to_device(batch["anchor_valid_b"], self.device).to(torch.bool)
                    if "anchor_valid_b" in batch
                    else torch.ones(
                        port_b.anchor_pos_mm.shape[:2], dtype=torch.bool, device=self.device
                    )
                )
                if "anchor_type_b" in batch and bool(valid_b.any()):
                    tb = _to_device(batch["anchor_type_b"], self.device).long()
                    role_losses.append(
                        F.cross_entropy(port_b.anchor_type_logits[valid_b], tb[valid_b])
                    )

            if role_losses and self.cfg.port_type_weight > 0.0:
                l_role = torch.stack(role_losses).mean()
                total = total + float(self.cfg.port_type_weight) * l_role
                terms["port_type"] = float(l_role.item())

            if port_b is not None and valid_b is not None:
                pair_valid = valid_a.unsqueeze(2) & valid_b.unsqueeze(1)  # [B, Ka, Kb]
                if "contact_heatmap_targets" in batch and self.cfg.contact_weight > 0.0:
                    rel_pos = (
                        _to_device(batch.get("rel_pos_mm"), self.device)
                        if self.cfg.use_rel_pose_for_contact
                        else None
                    )
                    rel_rot = (
                        _to_device(batch.get("rel_rot"), self.device)
                        if self.cfg.use_rel_pose_for_contact
                        else None
                    )
                    c_logits = self._contact_logits(port_a, port_b, rel_pos, rel_rot)
                    c_tgt = _to_device(batch["contact_heatmap_targets"], self.device).float()
                    if bool(pair_valid.any()):
                        pw = c_logits.new_tensor(float(self.cfg.contact_pos_weight))
                        raw_c = F.binary_cross_entropy_with_logits(
                            c_logits, c_tgt, pos_weight=pw, reduction="none"
                        )
                        l_ct = raw_c[pair_valid].mean()
                        total = total + float(self.cfg.contact_weight) * l_ct
                        terms["contact_heatmap"] = float(l_ct.item())

                if self.cfg.compat_weight > 0.0:
                    compat_targets, compat_mask = self._resolve_compat_targets(batch)
                    if compat_targets is not None:
                        compat_logits = self.aux_heads.predict_compatibility_heatmap(port_a, port_b)
                        c_msk = (
                            (compat_mask.float() > 0.5) & pair_valid
                            if compat_mask is not None
                            else pair_valid
                        )
                        if bool(c_msk.any()):
                            l_cp = class_balanced_masked_bce(
                                compat_logits, compat_targets.float(), c_msk
                            )
                            total = total + float(self.cfg.compat_weight) * l_cp
                            terms["compat_bce"] = float(l_cp.item())

            terms["total"] = float(total.item())
            return LossBreakdown(total=total, terms=terms)

        contact_logits = None
        contact_targets = None
        compat_logits = None
        compat_targets = None
        compat_mask = None
        if out_b is not None:
            if "contact_heatmap_targets" in batch:
                rel_pos = (
                    _to_device(batch.get("rel_pos_mm"), self.device)
                    if self.cfg.use_rel_pose_for_contact
                    else None
                )
                rel_rot = (
                    _to_device(batch.get("rel_rot"), self.device)
                    if self.cfg.use_rel_pose_for_contact
                    else None
                )
                contact_logits = self._contact_logits(out_a, out_b, rel_pos, rel_rot)
                contact_targets = _to_device(batch["contact_heatmap_targets"], self.device)

            if self.cfg.compat_weight > 0.0:
                compat_targets, compat_mask = self._resolve_compat_targets(batch)
                if compat_targets is not None:
                    compat_logits = self.aux_heads.predict_compatibility_heatmap(out_a, out_b)

        return stage0_mesh2token_loss(
            out_a=out_a,
            occ_logits=occ_logits,
            occ_targets=occ_targets,
            udf_pred=udf_pred if udf_targets is not None else None,
            udf_targets=udf_targets,
            target_anchor_pos_mm=_to_device(batch.get("anchor_pos_mm"), self.device),
            target_anchor_normal=_to_device(batch.get("anchor_normal"), self.device),
            target_anchor_type=_to_device(batch.get("anchor_type"), self.device),
            target_anchor_valid=_to_device(batch.get("anchor_valid"), self.device),
            out_b=out_b,
            target_anchor_pos_mm_b=_to_device(batch.get("anchor_pos_mm_b"), self.device),
            target_anchor_normal_b=_to_device(batch.get("anchor_normal_b"), self.device),
            target_anchor_type_b=_to_device(batch.get("anchor_type_b"), self.device),
            target_anchor_valid_b=_to_device(batch.get("anchor_valid_b"), self.device),
            contact_heatmap_logits=contact_logits,
            contact_heatmap_targets=contact_targets,
            compat_logits=compat_logits,
            compat_targets=compat_targets,
            compat_mask=compat_mask,
            e_part_geo_pred=e_part_geo_pred,
            target_e_part_geo=target_e_part_geo,
            e_part_view2=e_part_view2,
            occ_weight=self.cfg.occ_replay_weight,
            dice_weight=self.cfg.dice_weight,
            udf_weight=self.cfg.udf_replay_weight,
            anchor_pos_weight=self.cfg.anchor_pos_weight,
            anchor_normal_weight=self.cfg.anchor_normal_weight,
            anchor_type_weight=self.cfg.anchor_type_weight,
            contact_weight=self.cfg.contact_weight,
            contact_pos_weight=self.cfg.contact_pos_weight,
            compat_weight=self.cfg.compat_weight,
            e_part_geo_weight=self.cfg.e_part_geo_weight,
            e_part_inv_weight=self.cfg.e_part_inv_weight,
            use_hungarian=True,
            unmatched_chamfer_weight=self.cfg.unmatched_chamfer_weight,
        )

    def train_step(self, batch: dict[str, torch.Tensor]) -> LossBreakdown:
        self.encoder.train()
        self.aux_heads.train()
        self.optimizer.zero_grad(set_to_none=True)

        with _make_autocast(self.device, self.cfg.fp16):
            bd = self._forward_and_loss(batch)
        if not torch.isfinite(bd.total).item():
            raise FloatingPointError("Non-finite Stage 0B loss before optimizer update")

        trainable_params = [
            p
            for p in list(self.encoder.parameters()) + list(self.aux_heads.parameters())
            if p.requires_grad
        ]
        if self.scaler is not None:
            self.scaler.scale(bd.total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            bd.total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.max_grad_norm)
            self.optimizer.step()
        return bd

    @torch.no_grad()
    def _eval_batch_internal(
        self,
        batch: dict[str, torch.Tensor],
        contact_threshold: float = 0.0,
        return_contact_arrays: bool = False,
    ) -> tuple[dict[str, float], np.ndarray | None, np.ndarray | None]:
        was_enc = self.encoder.training
        was_aux = self.aux_heads.training
        self.encoder.eval()
        self.aux_heads.eval()
        hm_logits_np = None
        hm_tgt_np = None
        try:
            pts_a = _to_device(batch["points_a"], self.device)
            gf_a = _to_device(batch["global_feat_a"], self.device)
            out_a = self.encoder(pts_a, gf_a)

            metrics: dict[str, float] = {}

            if self.cfg.port_query_mode and "anchor_pos_mm" in batch:
                port_a = self._query_ports_with_jitter(
                    out_a, batch["anchor_pos_mm"], batch["anchor_normal"], apply_jitter=False
                )
                valid_a = (
                    _to_device(batch["anchor_valid"], self.device).to(torch.bool)
                    if "anchor_valid" in batch
                    else torch.ones(
                        port_a.anchor_pos_mm.shape[:2], dtype=torch.bool, device=self.device
                    )
                )
                role_hits: list[float] = []
                if "anchor_type" in batch and bool(valid_a.any()):
                    ta = _to_device(batch["anchor_type"], self.device).long()
                    pred_a = port_a.anchor_type_logits[valid_a].argmax(dim=-1)
                    role_hits.extend((pred_a == ta[valid_a]).float().cpu().tolist())

                if "points_b" in batch and "anchor_pos_mm_b" in batch:
                    out_b = self.encoder(
                        _to_device(batch["points_b"], self.device),
                        _to_device(batch["global_feat_b"], self.device),
                    )
                    port_b = self._query_ports_with_jitter(
                        out_b,
                        batch["anchor_pos_mm_b"],
                        batch["anchor_normal_b"],
                        apply_jitter=False,
                    )
                    valid_b = (
                        _to_device(batch["anchor_valid_b"], self.device).to(torch.bool)
                        if "anchor_valid_b" in batch
                        else torch.ones(
                            port_b.anchor_pos_mm.shape[:2], dtype=torch.bool, device=self.device
                        )
                    )
                    if "anchor_type_b" in batch and bool(valid_b.any()):
                        tb = _to_device(batch["anchor_type_b"], self.device).long()
                        pred_b = port_b.anchor_type_logits[valid_b].argmax(dim=-1)
                        role_hits.extend((pred_b == tb[valid_b]).float().cpu().tolist())

                    pair_valid = valid_a.unsqueeze(2) & valid_b.unsqueeze(1)
                    if "contact_heatmap_targets" in batch and bool(pair_valid.any()):
                        rel_pos = (
                            _to_device(batch.get("rel_pos_mm"), self.device)
                            if self.cfg.use_rel_pose_for_contact
                            else None
                        )
                        rel_rot = (
                            _to_device(batch.get("rel_rot"), self.device)
                            if self.cfg.use_rel_pose_for_contact
                            else None
                        )
                        hm_logits = self._contact_logits(port_a, port_b, rel_pos, rel_rot)
                        hm_tgt = _to_device(batch["contact_heatmap_targets"], self.device).float()
                        raw_bce = F.binary_cross_entropy_with_logits(
                            hm_logits, hm_tgt, reduction="none"
                        )
                        metrics["contact_bce"] = float(raw_bce[pair_valid].mean().item())
                        pred_pos = (hm_logits >= float(contact_threshold)) & pair_valid
                        true_pos = (hm_tgt > 0.5) & pair_valid
                        tp = float((pred_pos & true_pos).sum().item())
                        fp = float((pred_pos & (~true_pos) & pair_valid).sum().item())
                        fn = float(((~pred_pos) & true_pos).sum().item())
                        metrics["contact_f1"] = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                        metrics.update(contact_tp=tp, contact_fp=fp, contact_fn=fn)
                        if return_contact_arrays:
                            hm_logits_np = (
                                hm_logits[pair_valid].detach().cpu().numpy().astype(np.float32)
                            )
                            hm_tgt_np = (
                                hm_tgt[pair_valid].detach().cpu().numpy().astype(np.float32)
                            )

                        masked_logits = hm_logits.masked_fill(~pair_valid, -1e4)
                        top1_hits: list[float] = []
                        for b in range(hm_logits.shape[0]):
                            if bool(true_pos[b].any()):
                                flat_top = int(masked_logits[b].reshape(-1).argmax().item())
                                top1_hits.append(float(true_pos[b].reshape(-1)[flat_top].item()))
                        if top1_hits:
                            metrics["contact_top1_acc"] = float(np.mean(top1_hits))
                            metrics["top1_hits"] = float(sum(top1_hits))
                            metrics["positive_pairs"] = float(len(top1_hits))

                    compat_tgt, compat_msk = self._resolve_compat_targets(batch)
                    if compat_tgt is not None:
                        compat_logits = self.aux_heads.predict_compatibility_heatmap(port_a, port_b)
                        c_tgt = compat_tgt.float()
                        valid_c = (
                            (compat_msk.float() > 0.5) & pair_valid
                            if compat_msk is not None
                            else pair_valid
                        )
                        if bool(valid_c.any()):
                            raw_c = F.binary_cross_entropy_with_logits(
                                compat_logits, c_tgt, reduction="none"
                            )
                            metrics["compat_bce"] = float(raw_c[valid_c].mean().item())
                            cp = (compat_logits >= 0.0) & valid_c
                            ct = (c_tgt > 0.5) & valid_c
                            ctp = float((cp & ct).sum().item())
                            cfp = float((cp & (~ct) & valid_c).sum().item())
                            cfn = float(((~cp) & ct).sum().item())
                            ctn = float(((~cp) & (~ct) & valid_c).sum().item())
                            metrics["compat_tp"] = ctp
                            metrics["compat_fp"] = cfp
                            metrics["compat_fn"] = cfn
                            metrics["compat_tn"] = ctn
                            c_prec = ctp / max(ctp + cfp, 1.0)
                            c_rec = ctp / max(ctp + cfn, 1.0)
                            c_neg_acc = ctn / max(ctn + cfp, 1.0)
                            metrics["compat_f1"] = (2.0 * ctp) / max(2.0 * ctp + cfp + cfn, 1.0)
                            metrics["compat_acc"] = (ctp + ctn) / max(ctp + ctn + cfp + cfn, 1.0)
                            metrics["compat_precision"] = c_prec
                            metrics["compat_recall"] = c_rec
                            metrics["compat_neg_acc"] = c_neg_acc
                            metrics["compat_balanced_acc"] = 0.5 * (c_rec + c_neg_acc)

                if role_hits:
                    acc_val = float(np.mean(role_hits))
                    metrics["port_role_acc"] = acc_val
                    metrics["anchor_role_acc"] = acc_val
            else:
                matches_a = None
                matches_b = None

                def _accumulate_anchor_stats(
                    out,
                    t_pos: torch.Tensor,
                    t_norm: torch.Tensor,
                    t_type: torch.Tensor,
                    t_valid: torch.Tensor | None,
                ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[float], list[float], list[float]]:
                    ms = match_anchors_hungarian(
                        out.anchor_pos_mm,
                        out.anchor_normal,
                        out.anchor_type_logits,
                        t_pos,
                        t_norm,
                        t_type,
                        t_valid,
                    )
                    pos_errs: list[float] = []
                    ang_errs: list[float] = []
                    role_hits_local: list[float] = []
                    for b, (pi, gi) in enumerate(ms):
                        if pi.numel() == 0:
                            continue
                        dist = torch.norm(out.anchor_pos_mm[b, pi] - t_pos[b, gi], dim=-1)
                        pos_errs.extend(dist.cpu().tolist())
                        tn = F.normalize(t_norm[b, gi].float(), p=2, dim=-1, eps=1e-6)
                        cos = (out.anchor_normal[b, pi] * tn).sum(dim=-1).clamp(-1.0, 1.0)
                        deg = torch.rad2deg(torch.acos(cos))
                        ang_errs.extend(deg.cpu().tolist())
                        pred_cls = out.anchor_type_logits[b, pi].argmax(dim=-1)
                        role_hits_local.extend((pred_cls == t_type[b, gi].long()).float().cpu().tolist())
                    return ms, pos_errs, ang_errs, role_hits_local

                all_pos_errs: list[float] = []
                all_ang_errs: list[float] = []
                all_role_hits: list[float] = []

                if "anchor_pos_mm" in batch:
                    matches_a, pe, ae, rh = _accumulate_anchor_stats(
                        out_a,
                        _to_device(batch["anchor_pos_mm"], self.device),
                        _to_device(batch["anchor_normal"], self.device),
                        _to_device(batch["anchor_type"], self.device),
                        _to_device(batch.get("anchor_valid"), self.device),
                    )
                    all_pos_errs.extend(pe)
                    all_ang_errs.extend(ae)
                    all_role_hits.extend(rh)

                if "points_b" in batch:
                    out_b = self.encoder(
                        _to_device(batch["points_b"], self.device),
                        _to_device(batch["global_feat_b"], self.device),
                    )
                    if "anchor_pos_mm_b" in batch:
                        matches_b, pe_b, ae_b, rh_b = _accumulate_anchor_stats(
                            out_b,
                            _to_device(batch["anchor_pos_mm_b"], self.device),
                            _to_device(batch["anchor_normal_b"], self.device),
                            _to_device(batch["anchor_type_b"], self.device),
                            _to_device(batch.get("anchor_valid_b"), self.device),
                        )
                        all_pos_errs.extend(pe_b)
                        all_ang_errs.extend(ae_b)
                        all_role_hits.extend(rh_b)

                    if "contact_heatmap_targets" in batch:
                        rel_pos = (
                            _to_device(batch.get("rel_pos_mm"), self.device)
                            if self.cfg.use_rel_pose_for_contact
                            else None
                        )
                        rel_rot = (
                            _to_device(batch.get("rel_rot"), self.device)
                            if self.cfg.use_rel_pose_for_contact
                            else None
                        )
                        hm_logits = self._contact_logits(out_a, out_b, rel_pos, rel_rot)
                        hm_tgt = _to_device(batch["contact_heatmap_targets"], self.device).float()
                        if matches_a is not None and matches_b is not None:
                            hm_tgt = align_contact_heatmap_targets(hm_tgt, matches_a, matches_b)
                        metrics["contact_bce"] = float(
                            F.binary_cross_entropy_with_logits(hm_logits, hm_tgt).item()
                        )
                        pred_pos = hm_logits >= float(contact_threshold)
                        true_pos = hm_tgt > 0.5
                        tp = float((pred_pos & true_pos).sum().item())
                        fp = float((pred_pos & (~true_pos)).sum().item())
                        fn = float(((~pred_pos) & true_pos).sum().item())
                        metrics["contact_f1"] = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                        metrics.update(contact_tp=tp, contact_fp=fp, contact_fn=fn)
                        if return_contact_arrays:
                            hm_logits_np = hm_logits.detach().cpu().numpy().astype(np.float32)
                            hm_tgt_np = hm_tgt.detach().cpu().numpy().astype(np.float32)

                        top1_hits_legacy: list[float] = []
                        for b in range(hm_logits.shape[0]):
                            if bool(true_pos[b].any()):
                                flat_top = int(hm_logits[b].reshape(-1).argmax().item())
                                top1_hits_legacy.append(
                                    float(true_pos[b].reshape(-1)[flat_top].item())
                                )
                        if top1_hits_legacy:
                            metrics["contact_top1_acc"] = float(np.mean(top1_hits_legacy))
                            metrics["top1_hits"] = float(sum(top1_hits_legacy))
                            metrics["positive_pairs"] = float(len(top1_hits_legacy))

                    # Evaluate dedicated pose-free compatibility head over valid masked cells
                    compat_tgt, compat_msk = self._resolve_compat_targets(batch)
                    if compat_tgt is not None:
                        compat_logits = self.aux_heads.predict_compatibility_heatmap(out_a, out_b)
                        c_tgt = compat_tgt.float()
                        c_msk = compat_msk.float() if compat_msk is not None else torch.ones_like(c_tgt)
                        if matches_a is not None and matches_b is not None:
                            c_tgt = align_contact_heatmap_targets(c_tgt, matches_a, matches_b)
                            c_msk = align_contact_heatmap_targets(c_msk, matches_a, matches_b)
                        valid_c = c_msk > 0.5
                        if bool(valid_c.any()):
                            raw_c = F.binary_cross_entropy_with_logits(
                                compat_logits, c_tgt, reduction="none"
                            )
                            metrics["compat_bce"] = float(raw_c[valid_c].mean().item())
                            cp = (compat_logits >= 0.0) & valid_c
                            ct = (c_tgt > 0.5) & valid_c
                            ctp = float((cp & ct).sum().item())
                            cfp = float((cp & (~ct) & valid_c).sum().item())
                            cfn = float(((~cp) & ct).sum().item())
                            ctn = float(((~cp) & (~ct) & valid_c).sum().item())
                            metrics["compat_tp"] = ctp
                            metrics["compat_fp"] = cfp
                            metrics["compat_fn"] = cfn
                            metrics["compat_tn"] = ctn
                            c_prec = ctp / max(ctp + cfp, 1.0)
                            c_rec = ctp / max(ctp + cfn, 1.0)
                            c_neg_acc = ctn / max(ctn + cfp, 1.0)
                            metrics["compat_f1"] = (2.0 * ctp) / max(2.0 * ctp + cfp + cfn, 1.0)
                            metrics["compat_acc"] = (ctp + ctn) / max(ctp + ctn + cfp + cfn, 1.0)
                            metrics["compat_precision"] = c_prec
                            metrics["compat_recall"] = c_rec
                            metrics["compat_neg_acc"] = c_neg_acc
                            metrics["compat_balanced_acc"] = 0.5 * (c_rec + c_neg_acc)

                if all_pos_errs:
                    metrics["anchor_pos_mae_mm"] = float(np.mean(all_pos_errs))
                    metrics["anchor_normal_deg"] = float(np.mean(all_ang_errs))
                    metrics["anchor_role_acc"] = float(np.mean(all_role_hits))

            if "occ_query_xyz" in batch and "occ_targets" in batch:
                occ_logits, udf_pred = self.aux_heads.decode_part(
                    out_a, _to_device(batch["occ_query_xyz"], self.device)
                )
                occ_m = compute_calibrated_occupancy_metrics(
                    occ_logits.cpu().numpy(),
                    batch["occ_targets"].cpu().numpy(),
                )
                metrics["replay_iou"] = occ_m["calibrated_iou"]
                if "udf_targets" in batch:
                    udf_tgt = _to_device(batch["udf_targets"], self.device).float()
                    metrics["replay_udf_mae_mm"] = float(
                        (udf_pred - udf_tgt).abs().mean().item() * self.aux_heads.max_udf_mm
                    )
            return metrics, hm_logits_np, hm_tgt_np
        finally:
            if was_enc:
                self.encoder.train()
            if was_aux:
                self.aux_heads.train()

    @torch.no_grad()
    def evaluate_batch(
        self,
        batch: dict[str, torch.Tensor],
        contact_threshold: float = 0.0,
    ) -> dict[str, float]:
        """Evaluate Hungarian-matched anchor accuracy, pose-free compat, 16x16 contact & replay."""
        metrics, _, _ = self._eval_batch_internal(
            batch, contact_threshold=contact_threshold, return_contact_arrays=False
        )
        return metrics

    @torch.no_grad()
    def evaluate_loader(
        self,
        loader: DataLoader,
        *,
        prefix: str = "val",
        contact_threshold: float | None = None,
        tune_threshold: bool = False,
    ) -> dict[str, float]:
        """Evaluate a full DataLoader with optional validation-only F1 threshold sweep."""
        if loader is None or len(loader) == 0:
            return {}
        acc: dict[str, list[float]] = {}
        all_logits: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        base_thr = 0.0 if contact_threshold is None else float(contact_threshold)

        for batch in loader:
            m, lg, tg = self._eval_batch_internal(
                batch,
                contact_threshold=base_thr,
                return_contact_arrays=(tune_threshold or contact_threshold is not None),
            )
            for k, v in m.items():
                acc.setdefault(k, []).append(float(v))
            if lg is not None and tg is not None:
                all_logits.append(lg.reshape(-1))
                all_targets.append(tg.reshape(-1))

        raw_summary = summarize_validation(acc)
        summary = {
            (f"{prefix}_{k[4:]}" if k.startswith("val_") else f"{prefix}_{k}"): v
            for k, v in raw_summary.items()
        }

        if all_logits:
            cat_l = np.concatenate(all_logits, axis=0)
            cat_t = np.concatenate(all_targets, axis=0)
            if tune_threshold:
                cal = sweep_contact_threshold(cat_l, cat_t)
                summary[f"{prefix}_cal_threshold"] = cal["best_threshold"]
                summary[f"{prefix}_cal_contact_f1"] = cal["best_f1"]
                summary[f"{prefix}_cal_contact_precision"] = cal["best_precision"]
                summary[f"{prefix}_cal_contact_recall"] = cal["best_recall"]
                summary[f"{prefix}_cal_contact_fp"] = cal["best_fp"]
            elif contact_threshold is not None:
                cal = _eval_contact_at_threshold(cat_l, cat_t, contact_threshold)
                summary[f"{prefix}_cal_threshold"] = cal["threshold"]
                summary[f"{prefix}_cal_contact_f1"] = cal["f1"]
                summary[f"{prefix}_cal_contact_precision"] = cal["precision"]
                summary[f"{prefix}_cal_contact_recall"] = cal["recall"]
                summary[f"{prefix}_cal_contact_fp"] = cal["fp"]
        return summary

    @torch.no_grad()
    def evaluate_geometry_retention(
        self,
        parts_cache: Mapping[str, Mapping[str, np.ndarray]] | str | Path,
        *,
        part_ids: Sequence[str] | None = None,
        max_parts: int | None = None,
        batch_size: int = 16,
    ) -> dict[str, float]:
        """Measure independent Stage 0A Occupancy IoU & UDF MAE (mm) to verify zero geometry forgetting."""
        cache = (
            torch.load(parts_cache, map_location="cpu", weights_only=False)
            if isinstance(parts_cache, (str, Path))
            else parts_cache
        )
        keys = list(part_ids) if part_ids is not None else sorted(cache.keys())
        keys = [k for k in keys if k in cache]
        if max_parts is not None:
            keys = keys[: int(max_parts)]
        if not keys:
            return {}

        was_enc, was_aux = self.encoder.training, self.aux_heads.training
        self.encoder.eval()
        self.aux_heads.eval()
        inter_tot = 0.0
        union_tot = 0.0
        udf_errs: list[float] = []
        try:
            for i0 in range(0, len(keys), batch_size):
                batch_keys = keys[i0 : i0 + batch_size]
                pts = torch.from_numpy(
                    np.stack([cache[k].get("points_v1", cache[k].get("points")) for k in batch_keys])
                ).to(self.device)
                gf = torch.from_numpy(np.stack([cache[k]["global_feat"] for k in batch_keys])).to(self.device)
                q_xyz = torch.from_numpy(np.stack([cache[k]["occ_query_xyz"] for k in batch_keys])).to(self.device)
                occ_y = np.stack([cache[k]["occ_targets"] for k in batch_keys]) > 0.5
                udf_y = torch.from_numpy(np.stack([cache[k]["udf_targets"] for k in batch_keys])).to(self.device).float()

                out = self.encoder(pts, gf)
                occ_l, udf_p = self.aux_heads.decode_part(out, q_xyz)
                pred = occ_l.cpu().numpy() >= 0.0
                inter_tot += float(np.sum(pred & occ_y))
                union_tot += float(np.sum(pred | occ_y))
                udf_errs.append(float((udf_p - udf_y).abs().mean().item() * self.aux_heads.max_udf_mm))
            return {
                "geo_retention_parts": float(len(keys)),
                "geo_retention_iou": float(inter_tot / max(union_tot, 1.0)),
                "geo_retention_udf_mae_mm": float(np.mean(udf_errs)) if udf_errs else 0.0,
            }
        finally:
            if was_enc:
                self.encoder.train()
            if was_aux:
                self.aux_heads.train()

    @torch.no_grad()
    def evaluate_epart_retrieval(
        self,
        parts_cache: Mapping[str, Mapping[str, np.ndarray]] | str | Path,
        *,
        part_ids: Sequence[str] | None = None,
        max_parts: int | None = None,
        batch_size: int = 32,
    ) -> dict[str, float]:
        """Measure 448D `e_part` cross-view retrieval (Top-1, Top-5, MRR, cosine gap) across cached parts."""
        cache = (
            torch.load(parts_cache, map_location="cpu", weights_only=False)
            if isinstance(parts_cache, (str, Path))
            else parts_cache
        )
        keys = list(part_ids) if part_ids is not None else sorted(cache.keys())
        keys = [k for k in keys if k in cache and "points_v1" in cache[k] and "points_v2" in cache[k]]
        if max_parts is not None:
            keys = keys[: int(max_parts)]
        if len(keys) < 2:
            return {}

        was_enc = self.encoder.training
        self.encoder.eval()
        z1_list: list[torch.Tensor] = []
        z2_list: list[torch.Tensor] = []
        try:
            for i0 in range(0, len(keys), batch_size):
                bk = keys[i0 : i0 + batch_size]
                p1 = torch.from_numpy(np.stack([cache[k]["points_v1"] for k in bk])).to(self.device)
                p2 = torch.from_numpy(np.stack([cache[k]["points_v2"] for k in bk])).to(self.device)
                gf = torch.from_numpy(np.stack([cache[k]["global_feat"] for k in bk])).to(self.device)
                z1_list.append(F.normalize(self.encoder(p1, gf).e_part, p=2, dim=-1).cpu())
                z2_list.append(F.normalize(self.encoder(p2, gf).e_part, p=2, dim=-1).cpu())

            z1 = torch.cat(z1_list, dim=0)  # [N, 448]
            z2 = torch.cat(z2_list, dim=0)  # [N, 448]
            sim = torch.matmul(z1, z2.transpose(0, 1))  # [N, N]
            n = sim.shape[0]
            diag = sim.diagonal()
            # Rank of true match (1-indexed)
            ranks = (sim > diag[:, None]).sum(dim=1) + 1
            top1 = float((ranks == 1).float().mean().item())
            top5 = float((ranks <= min(5, n)).float().mean().item())
            mrr = float((1.0 / ranks.float()).mean().item())
            neg_mask = ~torch.eye(n, dtype=torch.bool)
            pos_cos = float(diag.mean().item())
            neg_cos = float(sim[neg_mask].mean().item())
            return {
                "epart_num_parts": float(n),
                "epart_top1_acc": top1,
                "epart_top5_acc": top5,
                "epart_mrr": mrr,
                "epart_pos_cos": pos_cos,
                "epart_neg_cos": neg_cos,
                "epart_cos_margin": pos_cos - neg_cos,
            }
        finally:
            if was_enc:
                self.encoder.train()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 15,
        out_dir: str | Path | None = None,
        extra_val_loaders: Mapping[str, DataLoader] | None = None,
        geo_retention_cache: Mapping[str, Mapping[str, np.ndarray]] | str | Path | None = None,
        geo_retention_part_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run full Stage 0B training with differential LR, optional warmup freeze & 4-tier eval."""
        steps_per_epoch = max(len(train_loader), 1)
        total_steps = max(steps_per_epoch * max(epochs, 1), 1)
        warmup_steps = min(max(total_steps // 20, 1), 500)
        freeze_steps = int(round(max(0.0, float(self.cfg.freeze_encoder_epochs)) * steps_per_epoch))
        unfreeze_ramp_steps = min(max(warmup_steps, 1), max(total_steps - freeze_steps, 1))
        global_step = 0
        best_score = float("inf")
        best_passing_score = float("inf")
        has_passing_ckpt = False
        history: list[dict[str, Any]] = []

        out_path = Path(out_dir) if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        stage0a_frozen = False
        try:
            for epoch in range(1, epochs + 1):
                term_sums: dict[str, float] = {}
                n_batches = 0
                for batch in train_loader:
                    global_step += 1
                    if global_step <= warmup_steps:
                        lr_now = self.cfg.lr * float(global_step) / float(warmup_steps)
                    else:
                        prog = float(global_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                        lr_now = self.cfg.min_lr + 0.5 * (self.cfg.lr - self.cfg.min_lr) * (
                            1.0 + math.cos(math.pi * min(prog, 1.0))
                        )

                    should_freeze = freeze_steps > 0 and global_step <= freeze_steps
                    if should_freeze != stage0a_frozen:
                        self._set_stage0a_frozen(should_freeze)
                        stage0a_frozen = should_freeze

                    if should_freeze:
                        enc_ramp = 0.0
                    elif freeze_steps > 0:
                        steps_since_unfreeze = global_step - freeze_steps
                        enc_ramp = min(1.0, float(steps_since_unfreeze) / float(unfreeze_ramp_steps))
                    else:
                        enc_ramp = 1.0

                    for pg in self.optimizer.param_groups:
                        scale = float(pg.get("lr_scale", 1.0))
                        if pg.get("name") == "stage0a_backbone":
                            pg["lr"] = lr_now * scale * enc_ramp
                        else:
                            pg["lr"] = lr_now * scale

                    bd = self.train_step(batch)
                    for k, v in bd.terms.items():
                        term_sums[k] = term_sums.get(k, 0.0) + float(v)
                    n_batches += 1

                train_summary = {f"train_{k}": v / max(n_batches, 1) for k, v in term_sums.items()}
                val_summary: dict[str, float] = {}
                cal_thr = self.best_contact_threshold
                if val_loader is not None and len(val_loader) > 0:
                    val_summary = self.evaluate_loader(val_loader, prefix="val", tune_threshold=True)
                    cal_thr = float(val_summary.get("val_cal_threshold", 0.0))
                    self.best_contact_threshold = cal_thr

                if extra_val_loaders:
                    for tier_name, t_loader in extra_val_loaders.items():
                        if t_loader is not None and len(t_loader) > 0:
                            val_summary.update(
                                self.evaluate_loader(
                                    t_loader,
                                    prefix=tier_name,
                                    contact_threshold=cal_thr,
                                    tune_threshold=False,
                                )
                            )

                if geo_retention_cache is not None:
                    val_summary.update(
                        self.evaluate_geometry_retention(
                            geo_retention_cache, part_ids=geo_retention_part_ids
                        )
                    )

                row: dict[str, Any] = {"epoch": epoch, **train_summary, **val_summary}
                history.append(row)

                if out_path is not None:
                    self.save_checkpoint(out_path / "last_stage0b.pt", epoch=epoch, metrics=val_summary)
                    if self.cfg.port_query_mode and val_summary:
                        compat_score = 0.5 * (
                            float(val_summary.get("val_compat_f1", 0.0))
                            + float(val_summary.get("val_compat_balanced_acc", 0.0))
                        )
                        score = -(
                            compat_score
                            + float(val_summary.get("val_port_role_acc", 0.0))
                            + 0.5 * float(val_summary.get("val_cal_contact_f1", 0.0))
                        )
                    else:
                        score = val_summary.get(
                            "val_anchor_pos_mae_mm", train_summary.get("train_total", 0.0)
                        )
                    geo_iou = val_summary.get("geo_retention_iou")
                    passes_geo = (
                        geo_iou is None
                        or float(self.cfg.min_geo_retention_iou) <= 0.0
                        or float(geo_iou) >= float(self.cfg.min_geo_retention_iou)
                    )
                    if passes_geo:
                        if (not has_passing_ckpt) or (score < best_passing_score):
                            has_passing_ckpt = True
                            best_passing_score = score
                            best_score = min(best_score, score)
                            self.save_checkpoint(
                                out_path / "best_stage0b.pt", epoch=epoch, metrics=val_summary
                            )
                    elif (not has_passing_ckpt) and (score < best_score):
                        best_score = score
                        self.save_checkpoint(
                            out_path / "best_stage0b.pt", epoch=epoch, metrics=val_summary
                        )
                    with open(out_path / "history.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
        finally:
            if stage0a_frozen:
                self._set_stage0a_frozen(False)

        return history

    @staticmethod
    def make_synthetic_stage0b_batch(
        batch_size: int = 4,
        num_occ_queries: int = 64,
        voxel_resolution: int = 32,
        seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Generate procedural LEGO-scale contacting + negative pairs for Stage 0B smoke tests."""
        pts_a, pts_a2, gf_a = [], [], []
        anc_pa, anc_na, anc_ta, anc_va, e_geo_a = [], [], [], [], []
        pts_b, gf_b = [], []
        anc_pb, anc_nb, anc_tb, anc_vb = [], [], [], []
        hm_list, compat_t_list, compat_m_list = [], [], []
        rel_p_list, rel_r_list = [], []
        occ_q, occ_y, udf_y = [], [], []

        for i in range(batch_size):
            is_pos = (i % 2 == 0) or (batch_size == 1)
            ma, aa, mb, ab, hm, rel_p, rel_r = generate_synthetic_contact_pair(
                seed=seed + i * 17, positive=is_pos
            )
            sa1 = sample_part_surface(ma, seed=seed + i * 4)
            sa2 = sample_part_surface(ma, seed=seed + i * 4 + 1)
            sb = sample_part_surface(mb, seed=seed + i * 4 + 2)
            geo = sample_stage0_geometry_queries(
                ma, num_queries=num_occ_queries, voxel_resolution=voxel_resolution, seed=seed + i
            )
            ct, cm = build_pose_free_compatibility_targets(
                aa.role_ids, aa.valid_mask, ab.role_ids, ab.valid_mask, observed_contact=hm
            )

            pts_a.append(sa1.points)
            pts_a2.append(sa2.points)
            gf_a.append(sa1.global_feat)
            anc_pa.append(aa.pos_mm)
            anc_na.append(aa.normal)
            anc_ta.append(aa.role_ids)
            anc_va.append(aa.valid_mask)
            e_geo_a.append(np.concatenate([sa1.global_feat, aa.role_histogram()], axis=0))

            pts_b.append(sb.points)
            gf_b.append(sb.global_feat)
            anc_pb.append(ab.pos_mm)
            anc_nb.append(ab.normal)
            anc_tb.append(ab.role_ids)
            anc_vb.append(ab.valid_mask)

            hm_list.append(hm)
            compat_t_list.append(ct)
            compat_m_list.append(cm)
            rel_p_list.append(rel_p)
            rel_r_list.append(rel_r)
            occ_q.append(geo.query_xyz_scaled)
            occ_y.append(geo.occupancy)
            udf_y.append(geo.udf_norm)

        return {
            "points_a": torch.from_numpy(np.stack(pts_a)),
            "points_a_view2": torch.from_numpy(np.stack(pts_a2)),
            "global_feat_a": torch.from_numpy(np.stack(gf_a)),
            "anchor_pos_mm": torch.from_numpy(np.stack(anc_pa)),
            "anchor_normal": torch.from_numpy(np.stack(anc_na)),
            "anchor_type": torch.from_numpy(np.stack(anc_ta)),
            "anchor_valid": torch.from_numpy(np.stack(anc_va)),
            "e_part_geo": torch.from_numpy(np.stack(e_geo_a).astype(np.float32)),
            "points_b": torch.from_numpy(np.stack(pts_b)),
            "global_feat_b": torch.from_numpy(np.stack(gf_b)),
            "anchor_pos_mm_b": torch.from_numpy(np.stack(anc_pb)),
            "anchor_normal_b": torch.from_numpy(np.stack(anc_nb)),
            "anchor_type_b": torch.from_numpy(np.stack(anc_tb)),
            "anchor_valid_b": torch.from_numpy(np.stack(anc_vb)),
            "contact_heatmap_targets": torch.from_numpy(np.stack(hm_list)),
            "compat_targets": torch.from_numpy(np.stack(compat_t_list)),
            "compat_mask": torch.from_numpy(np.stack(compat_m_list)),
            "rel_pos_mm": torch.from_numpy(np.stack(rel_p_list)),
            "rel_rot": torch.from_numpy(np.stack(rel_r_list)),
            "occ_query_xyz": torch.from_numpy(np.stack(occ_q)),
            "occ_targets": torch.from_numpy(np.stack(occ_y)),
            "udf_targets": torch.from_numpy(np.stack(udf_y)),
        }
