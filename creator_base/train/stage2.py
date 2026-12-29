"""Stage 2A Multimodal Vision SFT: offline multi-view rendering, streaming dataset,
two-phase training (adapter warmup -> discriminative-LR joint fine-tune), and 6-way
anti-shortcut Visual Lift evaluation.

Hardware-engineered for RTX 3060 12 GB VRAM + 16 GB Windows RAM:
  - Offline pure-NumPy Z-buffer rendering (0 OpenGL/Blender deps, ~270 MB JPEG q95 on SSD)
  - Zero persistent image caching in RAM (streamed via Pillow on demand)
  - Shared Stage1PartBank across splits + optional in-process threaded prefetcher (no Windows spawn bloat)
  - Mixed V=4 canonical + V=1 single-view batches + per-sample blind-box dropout
  - Strict zero-leakage split inheritance from Stage 1 (`runs/stage1b_data`)
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from creator_base.geometry.kinematics import quat_to_rotmat_np, rotmat_to_quat_np
from creator_base.geometry.mesh_io import TriangleMesh, load_mesh, make_box_mesh
from creator_base.geometry.stage0b_contacts import parse_ldraw_assembly
from creator_base.train.losses import assembly_decision_loss
from creator_base.train.omr_steps import (
    _LDRAW_CARBON_STRUCTURAL,
    _LDRAW_GLASS,
    _LDRAW_HEADLIGHT,
    _LDRAW_INTERIOR,
    _LDRAW_TAILLIGHT,
    ldraw_color_to_semantic_role,
)
from creator_base.train.stage1 import (
    Stage1PartBank,
    Stage1SequenceDataset,
    _parse_omr_placed_sequence,
    collate_stage1_batch,
)
from creator_base.train.stages import (
    Stage2VisionSFTTrainer,
    ZeroLeakageFilter,
    _make_autocast,
    _to_device,
)
from creator_base.vision.renderer import (
    DomainRandomizationConfig,
    ldraw_color_to_rgb,
    load_rgb_image_tensor,
    load_rgb_image_u8,
    prepare_images_tensor,
    render_assembly_multiview,
    save_rgb_jpeg,
    transform_camera_params_se3,
)


def _index_omr_files(omr_dir: Path) -> dict[str, Path]:
    """Map OMR `set_id` (matching `ZeroLeakageFilter.set_key`) -> `.mpd`/`.ldr` path case-insensitively."""
    mapping: dict[str, Path] = {}
    all_files = sorted(
        p for p in omr_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".mpd", ".ldr"}
    )
    for p in all_files:
        for key in (ZeroLeakageFilter.set_key(p.name), p.stem.lower(), p.stem):
            if key and key not in mapping:
                mapping[key] = p
    return mapping


def _resolve_part_mesh(
    part_id: str,
    ldraw_dir: Path | None,
    part_bank: Stage1PartBank,
    mesh_cache: dict[str, TriangleMesh],
) -> TriangleMesh:
    """Load and cache a part's local-frame TriangleMesh (falling back to OBB box if mesh absent)."""
    if part_id in mesh_cache:
        return mesh_cache[part_id]

    mesh: TriangleMesh | None = None
    if ldraw_dir is not None:
        search_dirs = [ldraw_dir, ldraw_dir / "parts", ldraw_dir / "p"]
        cand_paths = [
            ldraw_dir / "parts" / part_id,
            ldraw_dir / part_id,
            ldraw_dir / "p" / part_id,
        ]
        for cp in cand_paths:
            if cp.is_file():
                try:
                    mesh = load_mesh(cp, ldraw_search_dirs=search_dirs)
                    if len(mesh.faces) > 0:
                        break
                    mesh = None
                except Exception:
                    mesh = None

    if mesh is None:
        vidx = part_bank.part_to_idx.get(part_id.lower())
        if vidx is not None:
            entry = part_bank.entries[vidx]
            bbox = np.asarray(entry["bbox_size_mm"], dtype=np.float32)
            centroid_mm = np.asarray(entry["centroid_mm"], dtype=np.float32)
            obb_off = np.asarray(entry.get("obb_center_offset_mm", np.zeros(3, dtype=np.float32)), dtype=np.float32)
            mesh = make_box_mesh(
                size_mm=bbox.tolist(),
                center_mm=(centroid_mm + obb_off).tolist(),
                name=part_id,
            )
        else:
            mesh = make_box_mesh(name=part_id)

    mesh_cache[part_id] = mesh
    return mesh


def _extract_placed_colors(
    omr_path: Path, placed: Sequence[dict[str, Any]]
) -> tuple[list[int], int, int]:
    """Extract raw LDraw `color_id`s aligned 1-to-1 with `placed` via `p['order']`, dominant role, and dominant raw LDraw color."""
    raw_insts = parse_ldraw_assembly(omr_path)
    cids: list[int] = []
    roles: list[int] = []
    body_cids: list[int] = []
    for p in placed:
        ord_idx = int(p.get("order", -1))
        cid = int(raw_insts[ord_idx].color_id) if 0 <= ord_idx < len(raw_insts) else 16
        cids.append(cid)
        roles.append(int(p.get("color_role", 0)))
        if (
            cid not in (16, 24)
            and cid not in _LDRAW_CARBON_STRUCTURAL
            and cid not in _LDRAW_GLASS
            and cid not in _LDRAW_HEADLIGHT
            and cid not in _LDRAW_TAILLIGHT
            and cid not in _LDRAW_INTERIOR
        ):
            body_cids.append(cid)
    dom_role = int(Counter(roles).most_common(1)[0][0]) if roles else 0
    dom_cid = (
        int(Counter(body_cids).most_common(1)[0][0])
        if body_cids
        else (int(Counter(cids).most_common(1)[0][0]) if cids else 16)
    )
    return cids, dom_role, dom_cid


def prepare_stage2_vision_cache(
    *,
    stage1_data_dir: str | Path,
    omr_dir: str | Path,
    out_dir: str | Path,
    ldraw_dir: str | Path | None = None,
    num_views: int = 6,
    image_size: int = 640,
    jpeg_quality: int = 95,
    fov_deg: float = 40.0,
    margin: float = 1.28,
    min_visible_px: int = 12,
    max_sets: int | None = None,
    splits: Sequence[str] = ("train", "val", "test"),
    resume: bool = True,
    domain_rand_train: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Offline render finished OMR assemblies from an existing Stage 1 cache with zero split leakage.

    Guarantees exact world-frame alignment between `steps_{split}.pt` and rendered camera extrinsics
    by calling the exact same `_parse_omr_placed_sequence` used during `prep-stage1`.
    """
    s1_root = Path(stage1_data_dir)
    omr_root = Path(omr_dir)
    out_root = Path(out_dir)
    img_root = out_root / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    ldraw_path = Path(ldraw_dir) if ldraw_dir is not None else None

    part_bank = Stage1PartBank.load(s1_root / "part_bank.pt")
    meta_path = s1_root / "stage1_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Expected Stage 1 metadata at {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        s1_meta = json.load(f)

    split_sets: dict[str, list[str]] = s1_meta.get("set_ids") or s1_meta.get("set_splits") or {}
    omr_index = _index_omr_files(omr_root)

    views_meta_path = out_root / "views_meta.pt"
    views_meta: dict[str, dict[str, Any]] = (
        torch.load(views_meta_path, map_location="cpu", weights_only=False)
        if (resume and views_meta_path.is_file())
        else {}
    )

    mesh_cache: dict[str, TriangleMesh] = {}
    rng = np.random.default_rng(seed)

    rendered_new = 0
    reused = 0
    missing_omr: list[str] = []
    coord_max_err_mm = 0.0

    # Collect ordered (split, set_id) list while respecting max_sets cap if given
    targets: list[tuple[str, str]] = []
    for sp in splits:
        for sid in split_sets.get(sp, []):
            targets.append((sp, str(sid)))
    if max_sets is not None:
        targets = targets[: int(max_sets)]

    # Pre-index one sample step per set_id for strict world-frame coordinate verification
    step_anchor_check: dict[str, np.ndarray] = {}
    for sp in splits:
        sp_file = s1_root / f"steps_{sp}.pt"
        if not sp_file.is_file():
            continue
        sp_steps = torch.load(sp_file, map_location="cpu", weights_only=False)
        for rec in sp_steps:
            sid = str(rec.get("set_id", ""))
            if sid and sid not in step_anchor_check and len(rec.get("prior_pos_mm", [])) > 0:
                step_anchor_check[sid] = np.asarray(rec["prior_pos_mm"][0], dtype=np.float32)
        del sp_steps

    for sp, sid in targets:
        if resume and sid in views_meta:
            existing_paths = views_meta[sid].get("image_relpaths", [])
            if len(existing_paths) == int(num_views) and all((out_root / rp).is_file() for rp in existing_paths):
                # Fast metadata-only backfill for complete OMR part_vocab_idx & part_color_role (0 JPEG re-render)
                if "part_vocab_idx" not in views_meta[sid] or "part_color_role" not in views_meta[sid]:
                    omr_path_bf = (
                        omr_index.get(sid)
                        or omr_index.get(sid.lower())
                        or omr_index.get(ZeroLeakageFilter.set_key(sid))
                    )
                    if omr_path_bf is not None:
                        placed_bf, _ = _parse_omr_placed_sequence(omr_path_bf, part_bank)
                        if placed_bf:
                            views_meta[sid]["part_vocab_idx"] = np.array(
                                [int(p["vocab_idx"]) for p in placed_bf], dtype=np.int32
                            )
                            views_meta[sid]["part_color_role"] = np.array(
                                [int(p["color_role"]) for p in placed_bf], dtype=np.uint8
                            )
                reused += 1
                continue

        omr_path = omr_index.get(sid) or omr_index.get(sid.lower()) or omr_index.get(ZeroLeakageFilter.set_key(sid))
        if omr_path is None:
            missing_omr.append(sid)
            continue

        placed, _ = _parse_omr_placed_sequence(omr_path, part_bank)
        if not placed:
            missing_omr.append(sid)
            continue

        raw_cids, dom_role, dom_cid = _extract_placed_colors(omr_path, placed)
        part_meshes_world: list[TriangleMesh] = []
        part_colors_rgb: list[tuple[int, int, int]] = []
        part_centers: list[np.ndarray] = []

        for idx, p in enumerate(placed):
            local_mesh = _resolve_part_mesh(p["part_id"], ldraw_path, part_bank, mesh_cache)
            rot = quat_to_rotmat_np(p["quat_xyzw"])
            # `p["pos_mm"]` is the world position of the part's centroid matching Stage 1
            entry = part_bank.entries[int(p["vocab_idx"])]
            centroid_local = np.asarray(entry["centroid_mm"], dtype=np.float32)
            # `p["pos_mm"] = R @ centroid_local + t_world` -> recover exact mesh translation `t_world`
            t_mesh = p["pos_mm"] - rot @ centroid_local
            part_meshes_world.append(local_mesh.transformed(rot, t_mesh))
            cid = raw_cids[idx] if idx < len(raw_cids) else None
            part_colors_rgb.append(ldraw_color_to_rgb(cid, int(p["color_role"])))
            part_centers.append(p["pos_mm"])

        centers_arr = np.stack(part_centers, axis=0).astype(np.float32)

        # Verify world coordinate contract against Stage 1 steps_*.pt (must match < 1e-3 mm)
        if sid in step_anchor_check:
            dists = np.linalg.norm(centers_arr - step_anchor_check[sid][None, :], axis=-1)
            coord_max_err_mm = max(coord_max_err_mm, float(dists.min()))

        dr_cfg = DomainRandomizationConfig(enabled=(domain_rand_train and sp == "train"))
        renders = render_assembly_multiview(
            part_meshes_world,
            part_colors_rgb,
            centers_arr,
            num_views=int(num_views),
            width=int(image_size),
            height=int(image_size),
            fov_deg=float(fov_deg),
            margin=float(margin),
            min_visible_px=int(min_visible_px),
            domain_rand=dr_cfg,
            rng=rng if dr_cfg.enabled else None,
        )

        relpaths: list[str] = []
        cams: list[np.ndarray] = []
        uvs: list[np.ndarray] = []
        viss: list[np.ndarray] = []
        for v_idx, rr in enumerate(renders):
            rel = f"images/{sid}/view_{v_idx}.jpg"
            save_rgb_jpeg(rr.rgb, out_root / rel, quality=int(jpeg_quality))
            relpaths.append(rel)
            cams.append(rr.camera_params)
            uvs.append(rr.part_uv)
            viss.append(rr.part_vis)

        views_meta[sid] = {
            "split": sp,
            "image_relpaths": relpaths,
            "camera_params": np.stack(cams, axis=0).astype(np.float32),       # [V, 16]
            "part_pos_mm": centers_arr.astype(np.float32),                    # [N_set, 3]
            "part_vocab_idx": np.array([int(p["vocab_idx"]) for p in placed], dtype=np.int32),
            "part_color_role": np.array([int(p["color_role"]) for p in placed], dtype=np.uint8),
            "part_uv": np.stack(uvs, axis=0).astype(np.float16),              # [V, N_set, 2]
            "part_vis": np.stack(viss, axis=0).astype(np.uint8),              # [V, N_set]
            "dominant_color_role": int(dom_role),
            "dominant_ldraw_color_id": int(dom_cid),
            "num_parts": int(len(placed)),
        }
        rendered_new += 1

    torch.save(views_meta, views_meta_path)

    split_coverage = {
        sp: sum(1 for sid in split_sets.get(sp, []) if str(sid) in views_meta)
        for sp in splits
    }
    stage2_meta = {
        "stage1_data_dir": str(s1_root),
        "num_views": int(num_views),
        "image_size": int(image_size),
        "jpeg_quality": int(jpeg_quality),
        "rendered_new": int(rendered_new),
        "reused": int(reused),
        "total_sets_cached": int(len(views_meta)),
        "split_coverage": split_coverage,
        "missing_omr_count": int(len(missing_omr)),
        "missing_omr_sample": missing_omr[:10],
        "coord_alignment_max_err_mm": float(coord_max_err_mm),
        "set_overlap_audit": s1_meta.get("set_overlap_audit", {}),
    }
    with open(out_root / "stage2_meta.json", "w", encoding="utf-8") as f:
        json.dump(stage2_meta, f, indent=2, ensure_ascii=False)
    return stage2_meta


def _apply_se3_aug_to_item(
    item: dict[str, Any],
    cam_params: np.ndarray,
    rng: np.random.Generator,
    yaw_choices_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
    xz_jitter_mm: float = 20.0,
) -> np.ndarray:
    """Jointly rotate/translate 3D `local_pos_mm` & `local_quat_xyzw` AND `cam_params` in SE(3).

    Because camera extrinsics transform identically (`R_c' = R_c R_w^T`, `t_c' = t_c - R_c' t_w`),
    all rendered RGB pixels and 2D `(u, v)` projection targets remain mathematically invariant,
    forcing `world_pose_proj` to learn true camera-to-3D geometry rather than memorizing world origin.
    """
    yaw_deg = float(yaw_choices_deg[int(rng.integers(0, len(yaw_choices_deg)))])
    tx = float(rng.uniform(-xz_jitter_mm, xz_jitter_mm)) if xz_jitter_mm > 0.0 else 0.0
    tz = float(rng.uniform(-xz_jitter_mm, xz_jitter_mm)) if xz_jitter_mm > 0.0 else 0.0
    if abs(yaw_deg) < 1e-6 and abs(tx) < 1e-6 and abs(tz) < 1e-6:
        return cam_params

    rad = np.deg2rad(yaw_deg)
    cy, sy = float(np.cos(rad)), float(np.sin(rad))
    Rw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    tw = np.array([tx, 0.0, tz], dtype=np.float32)

    pos = item["local_pos_mm"].numpy()  # [L, 3]
    quat = item["local_quat_xyzw"].numpy()  # [L, 4]
    mask = item["local_mask"].numpy().astype(bool)

    pos_new = pos.copy()
    quat_new = quat.copy()
    for i in np.flatnonzero(mask):
        pos_new[i] = Rw @ pos[i] + tw
        Ri = quat_to_rotmat_np(quat[i])
        quat_new[i] = rotmat_to_quat_np(Rw @ Ri)

    item["local_pos_mm"] = torch.from_numpy(pos_new)
    item["local_quat_xyzw"] = torch.from_numpy(quat_new)

    # Rotate world-frame macro_meta vectors (rel centroid 0:3, AABB extents 3:6, outward normal 6:9)
    if "macro_meta" in item and "macro_mask" in item and abs(yaw_deg) > 1e-6:
        mm_arr = item["macro_meta"].numpy().copy()
        m_mask = item["macro_mask"].numpy().astype(bool)
        swap_xz = abs((yaw_deg % 180.0) - 90.0) < 1e-3
        for j in np.flatnonzero(m_mask):
            mm_arr[j, 0:3] = Rw @ mm_arr[j, 0:3]
            if swap_xz:
                mm_arr[j, 3], mm_arr[j, 5] = mm_arr[j, 5], mm_arr[j, 3]
            mm_arr[j, 6:9] = Rw @ mm_arr[j, 6:9]
        item["macro_meta"] = torch.from_numpy(mm_arr)

    return transform_camera_params_se3(cam_params, Rw, tw)


def _match_local_parts_to_view_projections(
    local_pos_mm: np.ndarray,
    local_mask: np.ndarray,
    set_part_pos_mm: np.ndarray,
    view_uv: np.ndarray,   # [V, N_set, 2]
    view_vis: np.ndarray,  # [V, N_set]
    match_tol_mm: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Match each valid local 3D part token to its exact Z-buffer `(u, v, vis)` in selected views."""
    V = int(view_uv.shape[0])
    L = int(local_pos_mm.shape[0])
    out_uv = np.zeros((V, L, 2), dtype=np.float32)
    out_vis = np.full((V, L), -1.0, dtype=np.float32)  # -1 = ignore padded / unmatched slot

    if set_part_pos_mm.shape[0] == 0:
        return out_uv, out_vis

    valid_l = np.flatnonzero(local_mask.astype(bool))
    if valid_l.size == 0:
        return out_uv, out_vis

    # Nearest-neighbor lookup in world mm (exact match distance ~0.0 mm)
    dists = np.linalg.norm(
        local_pos_mm[valid_l, None, :] - set_part_pos_mm[None, :, :], axis=-1
    )  # [M, N_set]
    nn_idx = np.argmin(dists, axis=-1)
    nn_dist = dists[np.arange(len(valid_l)), nn_idx]

    for k, l_idx in enumerate(valid_l):
        if float(nn_dist[k]) <= float(match_tol_mm):
            j = int(nn_idx[k])
            out_uv[:, l_idx, :] = view_uv[:, j, :].astype(np.float32)
            out_vis[:, l_idx] = view_vis[:, j].astype(np.float32)
    return out_uv, out_vis


class Stage2VisionDataset(Dataset):
    """Streaming Stage 2A dataset pairing Stage 1 3D assembly steps with rendered target views.

    Memory profile: 0 MB persistent image RAM (streams 640x640 JPEGs from SSD on demand) and
    supports sharing a single `Stage1PartBank` + `views_meta` + `base_dataset` across V=4/V=1.
    """

    def __init__(
        self,
        stage1_data_dir: str | Path,
        vision_cache_dir: str | Path,
        split: str = "train",
        *,
        num_views: int = 4,
        image_size: int = 640,
        part_bank: Stage1PartBank | None = None,
        views_meta: dict[str, dict[str, Any]] | None = None,
        base_dataset: Stage1SequenceDataset | None = None,
        max_local_parts: int = 32,
        num_global_blocks: int = 64,
        hard_neg_prob: float = 0.25,
        se3_aug: bool = False,
        wild_camera_drop_prob: float = 0.0,
        seed: int = 42,
        target_override_mode: str = "true",
        cache_images_ram: bool = False,
        image_ram_cache: dict[str, torch.Tensor] | None = None,
        skip_images: bool = False,
    ) -> None:
        self.base = (
            base_dataset
            if base_dataset is not None
            else Stage1SequenceDataset(
                stage1_data_dir,
                split=split,
                part_bank=part_bank,
                max_local_parts=max_local_parts,
                num_global_blocks=num_global_blocks,
                hard_neg_prob=hard_neg_prob,
                seed=seed,
            )
        )
        self.part_bank = self.base.part_bank
        self.split = split
        self.vision_root = Path(vision_cache_dir)
        self.views_meta: dict[str, dict[str, Any]] = (
            views_meta
            if views_meta is not None
            else torch.load(self.vision_root / "views_meta.pt", map_location="cpu", weights_only=False)
        )
        self.num_views = int(num_views)
        self.image_size = int(image_size)
        self.se3_aug = bool(se3_aug and split == "train")
        self.wild_camera_drop_prob = float(wild_camera_drop_prob if split == "train" else 0.0)
        self.seed = int(seed)
        self.target_override_mode = str(target_override_mode)
        self.cache_images_ram = bool(cache_images_ram or image_ram_cache is not None)
        self._image_cache: dict[str, torch.Tensor] = image_ram_cache if image_ram_cache is not None else {}
        self.skip_images = bool(skip_images)

        # Keep only steps whose set_id exists in views_meta
        self.valid_indices: list[int] = [
            i for i, rec in enumerate(self.base.steps) if str(rec.get("set_id", "")) in self.views_meta
        ]
        # Build deterministic distractor tables for anti-shortcut Visual Lift evaluation
        self._split_set_ids: list[str] = sorted(
            {str(self.base.steps[i]["set_id"]) for i in self.valid_indices}
        )
        self._palette_to_sets: dict[int, list[str]] = {}
        for sid in self._split_set_ids:
            vm_s = self.views_meta[sid]
            color = vm_s.get("dominant_ldraw_color_id")
            if color is not None and int(color) not in (16, 24):
                self._palette_to_sets.setdefault(int(color), []).append(sid)

        # Precompute per-set pure-vision auxiliary targets (Bag-of-Words, 8-class color hist, yaw-invariant 3D bbox).
        # Prefers complete OMR part_vocab_idx / part_color_role stored in views_meta.pt; when absent in legacy
        # caches, scans EVERY step's full prior_vocab_idx + child_vocab_idx + mtp_vocab and deduplicates placed
        # colors by step_index so skipped-step parts in assembly history are never dropped or double-counted!
        v_size = int(self.part_bank.e_vocab.shape[0])
        sets_needing_step_scan = [
            sid
            for sid in self._split_set_ids
            if ("part_vocab_idx" not in self.views_meta[sid] or "part_color_role" not in self.views_meta[sid])
        ]
        step_bow_sets: dict[str, set[int]] = {sid: set() for sid in sets_needing_step_scan}
        step_color_by_idx: dict[str, dict[int, int]] = {sid: {} for sid in sets_needing_step_scan}
        step_color_fallback: dict[str, np.ndarray] = {
            sid: np.zeros(8, dtype=np.float32) for sid in sets_needing_step_scan
        }
        if sets_needing_step_scan:
            need_set = set(sets_needing_step_scan)
            for base_i in self.valid_indices:
                rec = self.base.steps[base_i]
                sid = str(rec["set_id"])
                if sid not in need_set:
                    continue
                bset = step_bow_sets[sid]
                cv = int(rec.get("child_vocab_idx", -1))
                if 0 <= cv < v_size:
                    bset.add(cv)
                for pv in rec.get("prior_vocab_idx", ()):
                    pvi = int(pv)
                    if 0 <= pvi < v_size:
                        bset.add(pvi)
                for mv in rec.get("mtp_vocab", ()):
                    mvi = int(mv)
                    if 0 <= mvi < v_size:
                        bset.add(mvi)

                cc = int(rec.get("child_color_role", 0))
                c_step = rec.get("child_step")
                p_steps = rec.get("prior_step")
                p_colors = rec.get("prior_color_role", ())
                if c_step is not None and 0 <= cc < 8:
                    step_color_by_idx[sid][int(c_step)] = cc
                elif 0 <= cc < 8:
                    step_color_fallback[sid][cc] += 1.0
                if p_steps is not None and len(p_steps) == len(p_colors):
                    cdict = step_color_by_idx[sid]
                    for st_i, cr_i in zip(p_steps, p_colors):
                        cri = int(cr_i)
                        if 0 <= cri < 8:
                            cdict[int(st_i)] = cri

        self._set_vision_targets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._set_part_vocab_seq: dict[str, np.ndarray] = {}
        self._set_has_complete_vision_labels: dict[str, bool] = {}
        for sid in self._split_set_ids:
            vm_s = self.views_meta[sid]
            has_complete = "part_vocab_idx" in vm_s and "part_color_role" in vm_s
            self._set_has_complete_vision_labels[sid] = has_complete
            if has_complete:
                pv_arr = np.asarray(vm_s["part_vocab_idx"], dtype=np.int64)
                self._set_part_vocab_seq[sid] = pv_arr
                valid_pv = pv_arr[(pv_arr >= 0) & (pv_arr < v_size)]
                bow_idx = np.unique(valid_pv)
                pr_arr = np.asarray(vm_s["part_color_role"], dtype=np.int64)
                valid_pr = pr_arr[(pr_arr >= 0) & (pr_arr < 8)]
                ch = np.bincount(valid_pr, minlength=8).astype(np.float32)
            else:
                bow_idx = np.array(sorted(step_bow_sets[sid]), dtype=np.int64)
                if step_color_by_idx[sid]:
                    vals = np.fromiter(step_color_by_idx[sid].values(), dtype=np.int64)
                    ch = np.bincount(vals, minlength=8).astype(np.float32)
                else:
                    ch = step_color_fallback[sid]

            c_sum = float(ch.sum())
            if c_sum > 0.0:
                ch = ch / c_sum
            else:
                ch = np.full(8, 1.0 / 8.0, dtype=np.float32)
            pts = np.asarray(vm_s.get("part_pos_mm", np.zeros((0, 3))), dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 2:
                ext = (pts.max(axis=0) - pts.min(axis=0)).astype(np.float32)
                # Yaw-invariant 3D physical extents: [max(dx, dz), min(dx, dz), dy]
                dx, dy, dz = float(ext[0]), float(ext[1]), float(ext[2])
                bbox_mm = np.array([max(dx, dz), min(dx, dz), dy], dtype=np.float32)
            else:
                bbox_mm = np.array([16.0, 16.0, 9.6], dtype=np.float32)
            self._set_vision_targets[sid] = (bow_idx, ch.astype(np.float32), bbox_mm)
        self._vocab_size = v_size
        self.missing_vision_label_sets: list[str] = [
            sid for sid in self._split_set_ids if not self._set_has_complete_vision_labels[sid]
        ]
        self.has_complete_vision_labels: bool = len(self.missing_vision_label_sets) == 0
        self._valid_placed_idx: list[int | None] = self._resolve_placed_indices()
        self.placed_idx_aligned_count: int = sum(1 for k in self._valid_placed_idx if k is not None)
        self.placed_idx_unaligned_count: int = len(self._valid_placed_idx) - self.placed_idx_aligned_count

    def _resolve_placed_indices(self) -> list[int | None]:
        """Recover the exact 0-based index into `views_meta[sid]['part_vocab_idx']` for every valid step.

        Note: `rec['child_step']` is the LDraw `0 STEP` instruction counter (which groups multiple
        parts per step and resets to 0 inside MPD submodels), NOT the 0-based assembly sequence
        index. Matching `child_vocab_idx` + contiguous `prior_vocab_idx` + exact 3D `part_pos_mm`
        with a monotonic per-set cursor recovers the exact `placed` index (even past the 96-part
        `prior_vocab_idx` truncation window) without regenerating Stage 1/2 caches.
        """
        resolved: list[int | None] = [None] * len(self.valid_indices)
        by_set: dict[str, list[int]] = {}
        for ds_idx, base_idx in enumerate(self.valid_indices):
            sid = str(self.base.steps[base_idx]["set_id"])
            by_set.setdefault(sid, []).append(ds_idx)

        for sid, ds_indices in by_set.items():
            pv_arr = self._set_part_vocab_seq.get(sid)
            if pv_arr is None or pv_arr.size == 0:
                continue
            n_set = int(pv_arr.shape[0])
            vm = self.views_meta[sid]
            raw_pos = vm.get("part_pos_mm")
            pos_arr = (
                np.asarray(raw_pos, dtype=np.float32)
                if raw_pos is not None and len(raw_pos) == n_set
                else None
            )
            raw_col = vm.get("part_color_role")
            col_arr = (
                np.asarray(raw_col, dtype=np.int64)
                if raw_col is not None and len(raw_col) == n_set
                else None
            )
            pos_by_vocab: dict[int, list[int]] = {}
            for k, v in enumerate(pv_arr.tolist()):
                pos_by_vocab.setdefault(int(v), []).append(k)

            def _match_in_cands(
                cands: list[int],
                prior_v: np.ndarray,
                child_pos: np.ndarray | None,
                prior_pos: np.ndarray | None,
                child_col: int | None,
                prior_col: np.ndarray | None,
            ) -> int | None:
                m = int(prior_v.shape[0])
                if not cands:
                    return None

                def _window_ok(k: int, pos_tol: float | None, check_col: bool) -> bool:
                    if k < m:
                        return False
                    if check_col and col_arr is not None and child_col is not None:
                        if int(col_arr[k]) != child_col:
                            return False
                    if pos_tol is not None and pos_arr is not None and child_pos is not None:
                        if float(np.linalg.norm(pos_arr[k] - child_pos)) > pos_tol:
                            return False
                    if m > 0:
                        if not np.array_equal(pv_arr[k - m : k], prior_v):
                            return False
                        if check_col and col_arr is not None and prior_col is not None and len(prior_col) == m:
                            if not np.array_equal(col_arr[k - m : k], prior_col):
                                return False
                        if pos_tol is not None and pos_arr is not None and prior_pos is not None and len(prior_pos) == m:
                            diffs = pos_arr[k - m : k] - prior_pos
                            if float(np.max(np.linalg.norm(diffs, axis=-1))) > pos_tol:
                                return False
                    return True

                for k in cands:
                    if _window_ok(k, pos_tol=0.05, check_col=True):
                        return k
                for k in cands:
                    if _window_ok(k, pos_tol=1.0, check_col=False):
                        return k
                for k in cands:
                    if _window_ok(k, pos_tol=None, check_col=True):
                        return k
                for k in cands:
                    if _window_ok(k, pos_tol=None, check_col=False):
                        return k
                return None

            min_k = 0
            for ds_idx in ds_indices:
                rec = self.base.steps[self.valid_indices[ds_idx]]
                child_v = int(rec.get("child_vocab_idx", -1))
                all_cands = pos_by_vocab.get(child_v)
                if not all_cands:
                    continue
                prior_v = np.asarray(rec.get("prior_vocab_idx", ()), dtype=np.int64)
                m = int(prior_v.shape[0])
                c_pos_raw = rec.get("child_pos_mm")
                child_pos = np.asarray(c_pos_raw, dtype=np.float32) if c_pos_raw is not None else None
                p_pos_raw = rec.get("prior_pos_mm")
                prior_pos = np.asarray(p_pos_raw, dtype=np.float32) if p_pos_raw is not None else None
                c_col_raw = rec.get("child_color_role")
                child_col = int(c_col_raw) if c_col_raw is not None else None
                p_col_raw = rec.get("prior_color_role")
                prior_col = np.asarray(p_col_raw, dtype=np.int64) if p_col_raw is not None else None

                mono_cands = [k for k in all_cands if k >= max(min_k, m)]
                best_k = _match_in_cands(mono_cands, prior_v, child_pos, prior_pos, child_col, prior_col)
                if best_k is None and min_k > m:
                    full_cands = [k for k in all_cands if k >= m]
                    best_k = _match_in_cands(full_cands, prior_v, child_pos, prior_pos, child_col, prior_col)
                if best_k is not None:
                    resolved[ds_idx] = best_k
                    if best_k >= min_k:
                        min_k = best_k + 1
        return resolved

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _pick_distractor_set(self, true_sid: str, idx: int, same_palette: bool) -> str | None:
        true_n_views = len(self.views_meta[true_sid]["image_relpaths"])
        color = self.views_meta[true_sid].get("dominant_ldraw_color_id")
        candidates = self._palette_to_sets.get(color, []) if same_palette else self._split_set_ids
        pool = [
            s
            for s in candidates
            if s != true_sid and len(self.views_meta[s]["image_relpaths"]) == true_n_views
        ]
        return pool[(idx * 2654435761) % len(pool)] if pool else None

    def _step_bow_and_novelty(
        self, idx: int, true_sid: str, rec: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, bool, int]:
        """Compute full-set BoW, remaining-to-place BoW, novelty flag, label validity, and true step index.

        Uses the exact 0-based assembly sequence index (`self._valid_placed_idx[idx]`) into
        `views_meta[sid]['part_vocab_idx']` rather than LDraw `0 STEP` (`child_step`), which
        resets to 0 inside MPD submodels and groups multiple parts per step.
        """
        v_size = self._vocab_size
        bow_idx, _, _ = self._set_vision_targets[true_sid]
        bow_vec = np.zeros(v_size, dtype=np.float32)
        if bow_idx.size > 0:
            bow_vec[bow_idx] = 1.0

        has_complete = bool(self._set_has_complete_vision_labels[true_sid])
        child_v = int(rec.get("child_vocab_idx", -1))
        pv_arr = self._set_part_vocab_seq.get(true_sid)
        placed_idx = self._valid_placed_idx[idx] if 0 <= idx < len(self._valid_placed_idx) else None

        if pv_arr is not None and placed_idx is not None and 0 <= placed_idx < len(pv_arr):
            placed_prefix = pv_arr[:placed_idx]
            rem_suffix = pv_arr[placed_idx:]
            rem_bow_vec = np.zeros(v_size, dtype=np.float32)
            rem_valid = rem_suffix[(rem_suffix >= 0) & (rem_suffix < v_size)]
            if rem_valid.size > 0:
                rem_bow_vec[rem_valid] = 1.0
            is_novel = bool(0 <= child_v < v_size and not np.any(placed_prefix == child_v))
            rem_bow_valid = has_complete
            step_index_val = int(placed_idx)
        elif pv_arr is not None:
            valid_all = pv_arr[(pv_arr >= 0) & (pv_arr < v_size)]
            total_cnt = np.bincount(valid_all, minlength=v_size)
            prior_arr = np.asarray(rec.get("prior_vocab_idx", ()), dtype=np.int64)
            prior_valid = prior_arr[(prior_arr >= 0) & (prior_arr < v_size)]
            prior_cnt = np.bincount(prior_valid, minlength=v_size)
            rem_bow_vec = (total_cnt > prior_cnt).astype(np.float32)
            if 0 <= child_v < v_size:
                rem_bow_vec[child_v] = 1.0
            is_novel = bool(0 <= child_v < v_size and prior_cnt[child_v] == 0)
            rem_bow_valid = False
            step_index_val = max(int(len(prior_arr)), int(rec.get("child_step", 0)))
        else:
            prior_arr = np.asarray(rec.get("prior_vocab_idx", ()), dtype=np.int64)
            prior_valid = prior_arr[(prior_arr >= 0) & (prior_arr < v_size)]
            rem_bow_vec = bow_vec.copy()
            is_novel = bool(0 <= child_v < v_size and not np.any(prior_valid == child_v))
            rem_bow_valid = False
            step_index_val = max(int(len(prior_arr)), int(rec.get("child_step", 0)))
        return bow_vec, rem_bow_vec, is_novel, has_complete, rem_bow_valid, step_index_val

    def __getitem__(self, idx: int) -> dict[str, Any]:
        base_idx = self.valid_indices[idx]
        rec = self.base.steps[base_idx]
        item = self.base[base_idx]
        true_sid = str(rec["set_id"])

        rng = (
            np.random.default_rng()
            if self.split == "train"
            else np.random.default_rng(self.seed + idx * 97)
        )

        mode = self.target_override_mode
        if mode == "random_wrong":
            vis_sid = self._pick_distractor_set(true_sid, idx, same_palette=False)
        elif mode == "same_palette_wrong":
            vis_sid = self._pick_distractor_set(true_sid, idx, same_palette=True)
        else:
            vis_sid = true_sid

        if vis_sid is None:
            raise ValueError(f"No eligible {mode} distractor for {true_sid}")
        vm = self.views_meta[vis_sid]
        true_vm = self.views_meta[true_sid]
        if len(vm["image_relpaths"]) != len(true_vm["image_relpaths"]):
            raise ValueError("Wrong-image controls require matching view counts")
        relpaths: list[str] = vm["image_relpaths"]
        v_avail = len(relpaths)
        if self.num_views == 1:
            if self.split == "train":
                chosen_v = [int(rng.integers(0, v_avail))]
            else:
                chosen_v = [0]
        else:
            chosen_v = list(range(min(self.num_views, v_avail)))
            while len(chosen_v) < self.num_views:
                chosen_v.append(chosen_v[-1])

        bow_vec, rem_bow_vec, is_novel, has_complete, rem_bow_valid, step_index_val = (
            self._step_bow_and_novelty(idx, true_sid, rec)
        )

        if self.skip_images:
            cam_np = np.asarray(
                true_vm["camera_params"][chosen_v[0]]
                if self.num_views == 1
                else true_vm["camera_params"][chosen_v],
                dtype=np.float32,
            )
            item["camera_params"] = torch.from_numpy(cam_np)
            item["target_vis_bow"] = torch.from_numpy(bow_vec)
            item["target_rem_bow"] = torch.from_numpy(rem_bow_vec)
            item["target_rem_bow_valid"] = torch.tensor(rem_bow_valid, dtype=torch.bool)
            item["target_is_novel"] = torch.tensor(is_novel, dtype=torch.bool)
            item["target_vis_labels_valid"] = torch.tensor(has_complete, dtype=torch.bool)
            item["step_index"] = torch.tensor(step_index_val, dtype=torch.long)
            item["mode_id"] = torch.tensor(2 if self.num_views > 1 else 1, dtype=torch.long)
            return item

        # For `geom_broken`, reverse image view order WITHOUT reversing camera_params AND mirror horizontally:
        # this preserves exact color palette & bag-of-parts while destroying 3D camera-to-image geometry!
        img_views = list(reversed(chosen_v)) if (mode == "geom_broken" and len(chosen_v) > 1) else chosen_v

        imgs: list[torch.Tensor] = []
        if mode == "camera_only":
            # Zero after ImageNet normalization gives a constant mean-color frame (no disk IO needed).
            imgs = [
                torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32)
                for _ in img_views
            ]
        elif self.cache_images_ram:
            for v in img_views:
                rel = relpaths[v]
                t = self._image_cache.get(rel)
                if t is None:
                    t = load_rgb_image_u8(self.vision_root / rel, image_size=self.image_size)
                    self._image_cache[rel] = t
                if mode == "geom_broken":
                    t = torch.flip(t, dims=[-1])
                imgs.append(t)
        else:
            for v in img_views:
                t = load_rgb_image_tensor(
                    self.vision_root / relpaths[v],
                    image_size=self.image_size,
                    normalize_imagenet=True,
                )
                if mode == "geom_broken":
                    t = torch.flip(t, dims=[-1])
                imgs.append(t)

        if self.num_views == 1:
            images_t = imgs[0]  # [3, H, W]
            cam_np = np.asarray(true_vm["camera_params"][chosen_v[0]], dtype=np.float32)  # [16]
        else:
            images_t = torch.stack(imgs, dim=0)  # [V, 3, H, W]
            cam_np = np.asarray(true_vm["camera_params"][chosen_v], dtype=np.float32)  # [V, 16]

        # Match local 3D parts to exact Z-buffer occlusion projections from the TRUE set
        p_uv, p_vis = _match_local_parts_to_view_projections(
            local_pos_mm=item["local_pos_mm"].numpy(),
            local_mask=item["local_mask"].numpy(),
            set_part_pos_mm=np.asarray(true_vm["part_pos_mm"], dtype=np.float32),
            view_uv=np.asarray(true_vm["part_uv"][chosen_v], dtype=np.float32),
            view_vis=np.asarray(true_vm["part_vis"][chosen_v], dtype=np.float32),
        )

        # Optional joint SE(3) augmentation (keeps rendered image & 2D (u, v) strictly invariant!)
        if self.se3_aug:
            cam_np = _apply_se3_aug_to_item(item, cam_np, rng)

        # Optional wild-camera dropout (routes to learnable wild_camera_token).
        # For V > 1, mask multi-view 2D-3D projection supervision so 4 identical wild camera tokens
        # are not asked to predict 4 contradictory opposite-angle view projections.
        wild_dropped = False
        if self.wild_camera_drop_prob > 0.0 and float(rng.random()) < self.wild_camera_drop_prob:
            cam_np = np.zeros_like(cam_np)
            wild_dropped = True
            if self.num_views > 1:
                p_vis.fill(-1.0)

        # Derive true active-frontier anchor_uv from the most recently placed valid local part
        # using strict chronological placement order (local_mask's last valid slot, matching
        # build_multiscale_context / Creator2Model.forward_step / ORTCreator2Backend identically).
        # Uses sentinel -2.0 when wild-camera dropped or unmatched so PoseFreeDeformableFoveation falls back cleanly.
        V_sel = int(p_uv.shape[0])
        anc_uv = np.full((V_sel, 2), -2.0, dtype=np.float32)
        if not wild_dropped:
            lm_np = item["local_mask"].numpy().astype(bool)
            valid_slots = np.flatnonzero(lm_np)
            if valid_slots.size > 0:
                frontier_l = int(valid_slots[-1])
                for v_i in range(V_sel):
                    if p_vis[v_i, frontier_l] >= -0.5:
                        anc_uv[v_i] = np.clip(p_uv[v_i, frontier_l], -1.0, 1.0)

        _, col_hist, bbox_mm = self._set_vision_targets[true_sid]

        item["images"] = images_t
        item["camera_params"] = torch.from_numpy(cam_np)
        item["anchor_uv"] = torch.from_numpy(anc_uv[0] if self.num_views == 1 else anc_uv)
        item["target_proj_uv"] = torch.from_numpy(p_uv[0] if self.num_views == 1 else p_uv)
        item["target_proj_vis"] = torch.from_numpy(p_vis[0] if self.num_views == 1 else p_vis)
        item["target_vis_bow"] = torch.from_numpy(bow_vec)
        item["target_rem_bow"] = torch.from_numpy(rem_bow_vec)
        item["target_rem_bow_valid"] = torch.tensor(rem_bow_valid, dtype=torch.bool)
        item["target_is_novel"] = torch.tensor(is_novel, dtype=torch.bool)
        item["target_vis_color_hist"] = torch.from_numpy(col_hist.copy())
        item["target_vis_bbox_mm"] = torch.from_numpy(bbox_mm.copy())
        item["target_vis_labels_valid"] = torch.tensor(has_complete, dtype=torch.bool)
        item["step_index"] = torch.tensor(step_index_val, dtype=torch.long)
        # Mode ID: 1 = single-view reference image, 2 = 4-view canonical inspection
        item["mode_id"] = torch.tensor(2 if self.num_views > 1 else 1, dtype=torch.long)
        return item


def collate_stage2_batch(
    items: Sequence[dict[str, Any]],
    e_vocab: torch.Tensor,
) -> dict[str, Any]:
    """Collate Stage 2 vision + variable-length real-port Stage 1 batch cleanly."""
    batch = collate_stage1_batch(items, e_vocab=e_vocab)
    for key in (
        "images",
        "camera_params",
        "anchor_uv",
        "target_proj_uv",
        "target_proj_vis",
        "target_vis_bow",
        "target_rem_bow",
        "target_rem_bow_valid",
        "target_is_novel",
        "target_vis_color_hist",
        "target_vis_bbox_mm",
        "target_vis_labels_valid",
        "step_index",
        "mode_id",
    ):
        if key in items[0]:
            batch[key] = torch.stack([it[key] for it in items], dim=0)
    return batch


def select_stratified_stage2_indices(
    dataset: Stage2VisionDataset,
    max_samples: int | None = None,
    *,
    seed: int = 42,
) -> list[int]:
    """Select deterministic cross-set stratified sample indices covering all sets evenly.

    Groups dataset indices by `set_id`, deterministically shuffles steps within each set
    using a per-set CRC32 seed (independent of Python hash randomization), and interleaves
    round-robin across all sets so any prefix of length `N` spans `min(N, num_sets)` unique
    sets evenly before drawing an additional step from any set.
    """
    by_set: dict[str, list[tuple[int, int]]] = {}
    placed_map = getattr(dataset, "_valid_placed_idx", None)
    for idx, base_idx in enumerate(dataset.valid_indices):
        rec = dataset.base.steps[base_idx]
        sid = str(rec.get("set_id", ""))
        p_idx = placed_map[idx] if (placed_map is not None and idx < len(placed_map)) else None
        step_i = int(p_idx) if p_idx is not None else int(rec.get("child_step", 0))
        by_set.setdefault(sid, []).append((step_i, idx))

    if not by_set:
        return []

    set_ids = sorted(by_set.keys())
    per_set_queues: list[list[int]] = []
    for sid in set_ids:
        entries = sorted(by_set[sid])
        set_seed = (int(seed) * 1000003 + zlib.crc32(sid.encode("utf-8"))) & 0xFFFFFFFF
        perm = np.random.default_rng(set_seed).permutation(len(entries))
        per_set_queues.append([entries[int(p)][1] for p in perm])

    set_order = np.random.default_rng(int(seed) & 0xFFFFFFFF).permutation(len(per_set_queues))
    ordered_queues = [per_set_queues[int(i)] for i in set_order]

    limit = len(dataset) if max_samples is None else min(len(dataset), max(0, int(max_samples)))
    selected: list[int] = []
    round_i = 0
    while len(selected) < limit:
        progressed = False
        for q in ordered_queues:
            if round_i < len(q):
                selected.append(q[round_i])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        round_i += 1
    return selected


class ThreadedBatchPrefetcher:
    """Zero-RAM-duplication in-process background prefetcher for Windows 16GB machines.

    Overlaps Pillow JPEG decode + NumPy context construction with GPU compute via a single
    daemon thread without triggering Windows `multiprocessing` `spawn` heap copies.
    Uses a stop event + queue drain in `finally` so early breaks or OOM never leak threads/RAM.
    """

    def __init__(self, loader: DataLoader | Sequence[dict[str, Any]], prefetch_depth: int = 2) -> None:
        self.loader = loader
        self.prefetch_depth = max(1, int(prefetch_depth))

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_depth)
        stop_event = threading.Event()
        sentinel = object()
        err_holder: list[BaseException] = []

        def _put_interruptible(obj: Any) -> bool:
            while not stop_event.is_set():
                try:
                    q.put(obj, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                for batch in self.loader:
                    if not _put_interruptible(batch):
                        break
            except BaseException as exc:  # pragma: no cover
                err_holder.append(exc)
            finally:
                # Never drop EOF when a slow GPU leaves the queue full.
                _put_interruptible(sentinel)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                yield item
        finally:
            stop_event.set()
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=2.0)
        if err_holder:
            raise err_holder[0]


@torch.no_grad()
def evaluate_stage2_loader(
    trainer: Stage2VisionSFTTrainer,
    loader: DataLoader | Sequence[dict[str, Any]],
    *,
    num_loops: int = 2,
    prefix: str = "val",
    force_no_image: bool = False,
    target_override_mode: str | None = None,
    early_step_max: int = 10,
    use_thread_prefetch: bool = False,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate Stage 2 model on decision accuracy + Remaining BoW + Novel Part Acc + 2D-3D metrics."""
    model = trainer.model
    was_train = model.training
    model.eval()
    dev = trainer.device

    loss_sums: dict[str, float] = {}
    n_batches = 0
    pos_total = 0.0
    focus_hits = 0.0
    vocab_top1 = 0.0
    vocab_top5 = 0.0
    pair_top1 = 0.0
    color_hits = 0.0

    early_total = 0.0
    early_focus = 0.0
    early_vocab1 = 0.0
    early_pair1 = 0.0
    early_color = 0.0
    rem_bow_hit1 = 0.0
    rem_bow_hit5 = 0.0
    rem_bow_total = 0.0
    novel_vocab1 = 0.0
    novel_vocab5 = 0.0
    novel_total = 0.0

    proj_uv_abs_sum = 0.0
    proj_uv_count = 0.0
    proj_vis_hits = 0.0
    proj_vis_count = 0.0
    vis_attn_sum = 0.0
    vis_attn_count = 0
    vis_bow_tp = 0.0
    vis_bow_fp = 0.0
    vis_bow_fn = 0.0
    vis_bow_rec20_sum = 0.0
    vis_bow_rec20_n = 0.0
    vis_dom_col_hits = 0.0
    vis_col_l1_sum = 0.0
    vis_col_n = 0.0
    vis_bbox_mae_sum = 0.0
    vis_bbox_n = 0.0

    backbone_attn_modules = [
        blk.attn
        for blk in (*model.backbone.prelude, *model.backbone.core, *model.backbone.coda)
        if hasattr(blk, "attn") and hasattr(blk.attn, "_record_attn_vis_len")
    ]
    n_vis_tok = int(model.cfg.backbone.num_vision_tokens)
    n_mode_tok = int(model.cfg.backbone.num_mode_style_tokens)

    ds_target: Any = getattr(loader, "dataset", None)
    while isinstance(ds_target, torch.utils.data.Subset):
        ds_target = ds_target.dataset
    prev_skip_images: bool | None = None
    if force_no_image and ds_target is not None and hasattr(ds_target, "skip_images"):
        prev_skip_images = bool(ds_target.skip_images)
        ds_target.skip_images = True
    prev_override_mode: str | None = None
    if (
        target_override_mode is not None
        and ds_target is not None
        and hasattr(ds_target, "target_override_mode")
    ):
        prev_override_mode = str(ds_target.target_override_mode)
        ds_target.target_override_mode = str(target_override_mode)

    started = time.perf_counter()
    limit = len(loader) if max_batches is None else min(len(loader), max_batches)
    if prefix == "base":
        print(f"[Stage 2A baseline] starting {limit} batches (no images)", flush=True)
    try:
        source = ThreadedBatchPrefetcher(loader) if use_thread_prefetch else loader
        for b_idx, batch in enumerate(source):
            if max_batches is not None and b_idx >= int(max_batches):
                break
            if prefix == "base" and (b_idx == 0 or b_idx % 50 == 0):
                elapsed = time.perf_counter() - started
                print(f"[Stage 2A baseline] loaded {b_idx+1}/{limit} elapsed={elapsed:.1f}s", flush=True)
            local_mask = _to_device(batch["local_mask"], dev)
            e_vocab = _to_device(batch["e_vocab"], dev)
            use_images = None if force_no_image else prepare_images_tensor(batch.get("images"), dev)
            use_cam = None if force_no_image else _to_device(batch.get("camera_params"), dev)
            use_anc = None if force_no_image else _to_device(batch.get("anchor_uv"), dev)
            raw_mode = _to_device(batch.get("mode_id"), dev)
            use_mode = (
                torch.zeros_like(raw_mode)
                if (force_no_image and raw_mode is not None)
                else raw_mode
            )

            macro_len = int(batch["macro_e_part"].shape[1])
            local_off = n_vis_tok + n_mode_tok + macro_len
            for am in backbone_attn_modules:
                am._record_attn_vis_len = n_vis_tok
                am._record_attn_local_offset = local_off
                am._last_local_to_vis_attn = None

            with _make_autocast(dev, trainer.cfg.fp16 or trainer.cfg.bf16, bf16=trainer.cfg.bf16):
                step_out = model.forward_step(
                    macro_e_part=_to_device(batch["macro_e_part"], dev),
                    macro_meta=_to_device(batch["macro_meta"], dev),
                    macro_mask=_to_device(batch["macro_mask"], dev),
                    local_e_part=_to_device(batch["local_e_part"], dev),
                    local_meta=_to_device(batch["local_meta"], dev),
                    local_pos_mm=_to_device(batch["local_pos_mm"], dev),
                    local_quat_xyzw=_to_device(batch["local_quat_xyzw"], dev),
                    local_mask=local_mask,
                    local_contact_types=_to_device(batch.get("local_contact_types"), dev),
                    e_vocab=e_vocab,
                    images=use_images,
                    camera_params=use_cam,
                    anchor_uv=use_anc,
                    mode_id=use_mode,
                    num_loops=num_loops,
                    focus_index=_to_device(batch["target_focus_idx"], dev),
                    parent_anchors=_to_device(batch.get("parent_anchors"), dev),
                    child_anchors=_to_device(batch.get("child_anchors"), dev),
                    parent_anchor_idx=_to_device(batch.get("parent_anchor_idx"), dev),
                    child_anchor_idx=_to_device(batch.get("child_anchor_idx"), dev),
                    candidate_cos_sin=_to_device(batch.get("candidate_cos_sin"), dev),
                    candidate_delta_mm=_to_device(batch.get("candidate_delta_mm"), dev),
                    vision_chunk_size=trainer.vision_chunk_size,
                )

            attn_vals = [
                am._last_local_to_vis_attn
                for am in backbone_attn_modules
                if am._last_local_to_vis_attn is not None
            ]
            if attn_vals:
                vis_attn_sum += sum(attn_vals) / len(attn_vals)
                vis_attn_count += 1

            t_focus = _to_device(batch["target_focus_idx"], dev)
            t_op = _to_device(batch["target_op"], dev)
            t_vocab = _to_device(batch.get("target_vocab_idx"), dev)
            t_color = _to_device(batch.get("target_color_role"), dev)
            t_pair = _to_device(batch.get("target_pair_flat_idx"), dev)
            t_valid = _to_device(batch.get("target_valid"), dev)
            pa_mask = _to_device(batch.get("parent_anchor_mask"), dev)
            ca_mask = _to_device(batch.get("child_anchor_mask"), dev)
            t_puv = None if force_no_image else _to_device(batch.get("target_proj_uv"), dev)
            t_pvis = None if force_no_image else _to_device(batch.get("target_proj_vis"), dev)
            t_vbow_eval = _to_device(batch.get("target_vis_bow"), dev)
            t_rem_bow_eval = _to_device(batch.get("target_rem_bow"), dev)
            t_rem_valid_eval = _to_device(batch.get("target_rem_bow_valid"), dev)
            t_is_novel_eval = _to_device(batch.get("target_is_novel"), dev)
            t_vvalid_eval = _to_device(batch.get("target_vis_labels_valid"), dev)
            t_vbow = None if force_no_image else t_vbow_eval
            t_vcol = None if force_no_image else _to_device(batch.get("target_vis_color_hist"), dev)
            t_vbb = None if force_no_image else _to_device(batch.get("target_vis_bbox_mm"), dev)
            t_vvalid = None if force_no_image else t_vvalid_eval

            bd = assembly_decision_loss(
                actions=step_out.actions,
                target_focus_idx=t_focus,
                target_op=t_op,
                target_vocab_idx=t_vocab,
                target_color_role=t_color,
                target_pair_flat_idx=t_pair,
                target_cos_sin=_to_device(batch.get("target_cos_sin"), dev),
                target_angle_mode=_to_device(batch.get("target_angle_mode"), dev),
                target_delta_mm=_to_device(batch.get("target_delta_mm"), dev),
                target_zero_delta=_to_device(batch.get("target_zero_delta"), dev),
                target_valid=t_valid,
                target_mtp_ops=_to_device(batch.get("target_mtp_ops"), dev),
                target_mtp_colors=_to_device(batch.get("target_mtp_colors"), dev),
                target_mtp_vocab=_to_device(batch.get("target_mtp_vocab"), dev),
                proj_uv=step_out.proj_2d_uv if (not force_no_image) else None,
                proj_vis_logit=step_out.proj_2d_vis_logit if (not force_no_image) else None,
                target_proj_uv=t_puv,
                target_proj_vis=t_pvis,
                local_mask=local_mask,
                parent_anchor_mask=pa_mask,
                child_anchor_mask=ca_mask,
                proj_weight=trainer.cfg.proj_weight,
                vision_aux=step_out.vision_aux if (not force_no_image) else None,
                target_vis_bow=t_vbow,
                target_vis_color_hist=t_vcol,
                target_vis_bbox_mm=t_vbb,
                vis_aux_label_valid_mask=t_vvalid,
                vis_aux_weight=trainer.cfg.vis_aux_weight,
            )
            for k, v in bd.terms.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + float(v)
            n_batches += 1

            act = step_out.actions
            is_pos = (t_valid > 0.5) if t_valid is not None else torch.ones_like(t_op, dtype=torch.bool)
            step_idx_t = _to_device(batch.get("step_index"), dev)
            is_early = is_pos & (step_idx_t <= int(early_step_max)) if step_idx_t is not None else is_pos

            if bool(is_pos.any()):
                pos_total += float(is_pos.sum().item())
                f_ok = act.focus_logits.argmax(dim=-1) == t_focus
                focus_hits += float(f_ok[is_pos].sum().item())

                v_ok = None
                if act.vocab_logits is not None and t_vocab is not None:
                    pred_v1 = act.vocab_logits.argmax(dim=-1)
                    v_ok = pred_v1 == t_vocab
                    vocab_top1 += float(v_ok[is_pos].sum().item())
                    k5 = min(5, act.vocab_logits.shape[-1])
                    top5_all = act.vocab_logits.topk(k5, dim=-1).indices
                    v_ok5 = (top5_all == t_vocab.unsqueeze(-1)).any(dim=-1)
                    vocab_top5 += float(v_ok5[is_pos].sum().item())

                    if (
                        t_rem_bow_eval is not None
                        and t_rem_bow_eval.shape[-1] == act.vocab_logits.shape[-1]
                    ):
                        rem_mask = is_pos
                        rem_valid_t = t_rem_valid_eval if t_rem_valid_eval is not None else t_vvalid_eval
                        if rem_valid_t is not None:
                            rem_mask = rem_mask & rem_valid_t.to(device=dev, dtype=torch.bool)
                        if bool(rem_mask.any()):
                            rb_sub = t_rem_bow_eval[rem_mask].float() > 0.5
                            p1_sub = pred_v1[rem_mask].unsqueeze(-1)
                            p5_sub = top5_all[rem_mask]
                            rem_bow_hit1 += float(rb_sub.gather(1, p1_sub).squeeze(-1).sum().item())
                            rem_bow_hit5 += float(rb_sub.gather(1, p5_sub).any(dim=-1).sum().item())
                            rem_bow_total += float(rem_mask.sum().item())

                    if t_is_novel_eval is not None:
                        novel_mask = is_pos & t_is_novel_eval.to(device=dev, dtype=torch.bool)
                        if bool(novel_mask.any()):
                            novel_vocab1 += float(v_ok[novel_mask].sum().item())
                            novel_vocab5 += float(v_ok5[novel_mask].sum().item())
                            novel_total += float(novel_mask.sum().item())

                c_ok = None
                if t_color is not None:
                    c_ok = act.color_logits.argmax(dim=-1) == t_color
                    color_hits += float(c_ok[is_pos].sum().item())

                p_ok = None
                if act.contact is not None and t_pair is not None:
                    pl = act.contact.pair_logits
                    if pa_mask is not None or ca_mask is not None:
                        pm = pa_mask.to(torch.bool) if pa_mask is not None else torch.ones(pl.shape[:2], dtype=torch.bool, device=dev)
                        cm = ca_mask.to(torch.bool) if ca_mask is not None else torch.ones((pl.shape[0], pl.shape[2]), dtype=torch.bool, device=dev)
                        pl = pl.masked_fill(~(pm.unsqueeze(2) & cm.unsqueeze(1)), -1e4)
                    p_ok = pl.flatten(1).argmax(dim=-1) == t_pair
                    pair_top1 += float(p_ok[is_pos].sum().item())

                if bool(is_early.any()):
                    early_total += float(is_early.sum().item())
                    early_focus += float(f_ok[is_early].sum().item())
                    if v_ok is not None:
                        early_vocab1 += float(v_ok[is_early].sum().item())
                    if p_ok is not None:
                        early_pair1 += float(p_ok[is_early].sum().item())
                    if c_ok is not None:
                        early_color += float(c_ok[is_early].sum().item())

            if (
                not force_no_image
                and step_out.proj_2d_uv is not None
                and step_out.proj_2d_vis_logit is not None
                and t_puv is not None
                and t_pvis is not None
            ):
                p_uv = step_out.proj_2d_uv.float()
                p_vl = step_out.proj_2d_vis_logit.float()
                tu = t_puv.float()
                tv = t_pvis.float()
                if p_uv.ndim == 3 and tu.ndim == 4 and tu.shape[1] == 1:
                    tu, tv = tu[:, 0], tv[:, 0]
                lm = local_mask.bool()
                valid_v = (lm.unsqueeze(1).expand_as(tv) if tv.ndim == 3 else lm) & (tv >= -0.5)
                if bool(valid_v.any()):
                    proj_vis_hits += float(((p_vl >= 0.0) == (tv > 0.5))[valid_v].sum().item())
                    proj_vis_count += float(valid_v.sum().item())
                    vis_only = valid_v & (tv > 0.5)
                    if bool(vis_only.any()):
                        proj_uv_abs_sum += float((p_uv - tu).abs().mean(dim=-1)[vis_only].sum().item())
                        proj_uv_count += float(vis_only.sum().item())

            if not force_no_image and step_out.vision_aux is not None:
                vaux = step_out.vision_aux
                lbl_ok = (
                    t_vvalid.to(device=vaux.color_hist_logits.device, dtype=torch.bool)
                    if t_vvalid is not None
                    else torch.ones(int(vaux.color_hist_logits.shape[0]), dtype=torch.bool, device=vaux.color_hist_logits.device)
                )
                if vaux.bow_logits is not None and t_vbow is not None and bool(lbl_ok.any()):
                    tb = t_vbow[lbl_ok].float() > 0.5
                    pb_logits = vaux.bow_logits[lbl_ok].float()
                    pb = pb_logits >= 0.0
                    vis_bow_tp += float((pb & tb).sum().item())
                    vis_bow_fp += float((pb & ~tb).sum().item())
                    vis_bow_fn += float((~pb & tb).sum().item())
                    k20 = min(20, int(pb_logits.shape[-1]))
                    top20 = pb_logits.topk(k20, dim=-1).indices
                    hits20 = tb.gather(1, top20).float().sum(dim=-1)
                    pos_per_row = tb.float().sum(dim=-1)
                    has_pos = pos_per_row > 0.5
                    if bool(has_pos.any()):
                        vis_bow_rec20_sum += float((hits20[has_pos] / pos_per_row[has_pos]).sum().item())
                        vis_bow_rec20_n += float(has_pos.sum().item())
                if t_vcol is not None and bool(lbl_ok.any()):
                    p_col = torch.softmax(vaux.color_hist_logits[lbl_ok].float(), dim=-1)
                    t_c = t_vcol[lbl_ok].float()
                    t_c = t_c / t_c.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    vis_col_l1_sum += float((p_col - t_c).abs().sum(dim=-1).sum().item())
                    vis_dom_col_hits += float((p_col.argmax(dim=-1) == t_c.argmax(dim=-1)).sum().item())
                    vis_col_n += float(t_c.shape[0])
                if t_vbb is not None:
                    pred_bb_mm = vaux.bbox_extents_scaled.float() * 50.0
                    vis_bbox_mae_sum += float((pred_bb_mm - t_vbb.float()).abs().mean(dim=-1).sum().item())
                    vis_bbox_n += float(t_vbb.shape[0])
    finally:
        for am in backbone_attn_modules:
            am._record_attn_vis_len = 0
            am._record_attn_local_offset = 0
            am._last_local_to_vis_attn = None
        if prev_skip_images is not None and ds_target is not None:
            ds_target.skip_images = prev_skip_images
        if prev_override_mode is not None and ds_target is not None:
            ds_target.target_override_mode = prev_override_mode
        if was_train:
            model.train()

    out = {f"{prefix}_{k}": v / max(n_batches, 1) for k, v in loss_sums.items()}
    if pos_total > 0.0:
        out[f"{prefix}_focus_acc"] = focus_hits / pos_total
        out[f"{prefix}_vocab_top1"] = vocab_top1 / pos_total
        out[f"{prefix}_vocab_top5"] = vocab_top5 / pos_total
        out[f"{prefix}_pair_top1"] = pair_top1 / pos_total
        out[f"{prefix}_color_acc"] = color_hits / pos_total
    if early_total > 0.0:
        out[f"{prefix}_early_focus_acc"] = early_focus / early_total
        out[f"{prefix}_early_vocab_top1"] = early_vocab1 / early_total
        out[f"{prefix}_early_pair_top1"] = early_pair1 / early_total
        out[f"{prefix}_early_color_acc"] = early_color / early_total
    if rem_bow_total > 0.0:
        out[f"{prefix}_rem_bow_top1"] = rem_bow_hit1 / rem_bow_total
        out[f"{prefix}_rem_bow_top5"] = rem_bow_hit5 / rem_bow_total
    if novel_total > 0.0:
        out[f"{prefix}_novel_vocab_top1"] = novel_vocab1 / novel_total
        out[f"{prefix}_novel_vocab_top5"] = novel_vocab5 / novel_total
        out[f"{prefix}_novel_frac"] = novel_total / max(pos_total, 1.0)
    if proj_uv_count > 0.0:
        out[f"{prefix}_proj_uv_mae"] = proj_uv_abs_sum / proj_uv_count
    if proj_vis_count > 0.0:
        out[f"{prefix}_proj_vis_acc"] = proj_vis_hits / proj_vis_count
    if vis_attn_count > 0:
        out[f"{prefix}_local_to_vis_attn"] = vis_attn_sum / vis_attn_count
    if (2.0 * vis_bow_tp + vis_bow_fp + vis_bow_fn) > 0.0:
        out[f"{prefix}_vis_bow_f1"] = (2.0 * vis_bow_tp) / (2.0 * vis_bow_tp + vis_bow_fp + vis_bow_fn)
    if vis_bow_rec20_n > 0.0:
        out[f"{prefix}_vis_bow_recall20"] = vis_bow_rec20_sum / vis_bow_rec20_n
    if vis_col_n > 0.0:
        out[f"{prefix}_vis_dom_color_acc"] = vis_dom_col_hits / vis_col_n
        out[f"{prefix}_vis_color_l1"] = vis_col_l1_sum / vis_col_n
    if vis_bbox_n > 0.0:
        out[f"{prefix}_vis_bbox_mae_mm"] = vis_bbox_mae_sum / vis_bbox_n
    return out


def evaluate_stage2_visual_lift(
    trainer: Stage2VisionSFTTrainer,
    stage1_data_dir: str | Path,
    vision_cache_dir: str | Path,
    *,
    split: str = "val",
    num_views: int = 4,
    image_size: int = 640,
    batch_size: int = 4,
    max_local_parts: int = 32,
    num_loops: int = 2,
    max_batches: int | None = None,
    part_bank: Stage1PartBank | None = None,
    views_meta: dict[str, dict[str, Any]] | None = None,
    cache_images_ram: bool = False,
    stratified: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare RGB controls at fixed target cameras, on matched held-out steps."""
    if split == "train" or (max_batches is not None and max_batches < 1):
        raise ValueError("Visual Lift requires held-out steps and a positive batch limit")
    from functools import partial

    bank = part_bank if part_bank is not None else Stage1PartBank.load(Path(stage1_data_dir) / "part_bank.pt")
    vmeta = (
        views_meta
        if views_meta is not None
        else torch.load(Path(vision_cache_dir) / "views_meta.pt", map_location="cpu", weights_only=False)
    )
    collate_fn = partial(collate_stage2_batch, e_vocab=bank.e_vocab)

    ds = Stage2VisionDataset(
        stage1_data_dir, vision_cache_dir, split=split, num_views=num_views,
        image_size=image_size, part_bank=bank, views_meta=vmeta,
        max_local_parts=max_local_parts, hard_neg_prob=0.0, se3_aug=False,
        cache_images_ram=cache_images_ram,
    )
    if not len(ds):
        raise ValueError("No held-out steps with cached images")
    count = len(ds) if max_batches is None else min(len(ds), max_batches * batch_size)
    indices: Sequence[int] = (
        select_stratified_stage2_indices(ds, max_samples=count, seed=int(seed))
        if stratified
        else list(range(count))
    )
    unique_sets = len({str(ds.base.steps[ds.valid_indices[i]]["set_id"]) for i in indices})

    def _run(mode: str, subset: Sequence[int] = indices, force_no_image: bool = False) -> dict[str, float]:
        if not len(subset):
            return {}
        ds.target_override_mode = mode
        loader = DataLoader(torch.utils.data.Subset(ds, subset), batch_size=batch_size,
                            shuffle=False, num_workers=0, collate_fn=collate_fn)
        return evaluate_stage2_loader(trainer, loader, num_loops=num_loops,
                                      prefix=mode, force_no_image=force_no_image)

    random_indices = [
        i for i in indices if ds._pick_distractor_set(str(ds.base.steps[ds.valid_indices[i]]["set_id"]), i, False) is not None
    ] if len(ds._split_set_ids) > 1 else []
    matched_sets = {sid for sid in ds._split_set_ids if ds._pick_distractor_set(sid, 0, True) is not None}
    palette_indices = [
        i for i in indices if str(ds.base.steps[ds.valid_indices[i]]["set_id"]) in matched_sets
    ]
    res_true = _run("true")
    res_none = _run("true", force_no_image=True)
    res_camera = _run("camera_only")
    res_rand = _run("random_wrong", random_indices)
    res_pal = _run("same_palette_wrong", palette_indices)
    matched_true = res_true if len(palette_indices) == count else _run("true", palette_indices)
    res_geom = _run("geom_broken")

    def _lift(metric: str, ref: dict[str, float], ref_prefix: str) -> float | None:
        target = matched_true if ref_prefix == "same_palette_wrong" else res_true
        a, b = target.get(f"true_{metric}"), ref.get(f"{ref_prefix}_{metric}")
        return None if a is None or b is None else float(a - b)

    return {
        "split": split,
        "num_views": int(num_views),
        "true_target": res_true,
        "no_image": res_none,
        "camera_only": res_camera,
        "control_coverage": {
            "steps": len(indices),
            "unique_sets": unique_sets,
            "total_sets": len(ds._split_set_ids),
            "stratified": bool(stratified),
            "seed": int(seed),
            "placed_idx_aligned_steps": sum(1 for i in indices if ds._valid_placed_idx[i] is not None),
            "placed_idx_unaligned_steps": sum(1 for i in indices if ds._valid_placed_idx[i] is None),
            "random_wrong_steps": len(random_indices),
            "same_palette_steps": len(palette_indices),
            "same_palette_fraction": len(palette_indices) / max(len(indices), 1),
        },
        "same_palette_matched_true": matched_true,
        "random_wrong_target": res_rand,
        "same_palette_wrong_target": res_pal,
        "geom_broken_target": res_geom,
        "visual_lift": {
            "vocab_top1_vs_camera_only": _lift("vocab_top1", res_camera, "camera_only"),
            "focus_acc_vs_camera_only": _lift("focus_acc", res_camera, "camera_only"),
            "vocab_top1_vs_no_image": _lift("vocab_top1", res_none, "true"),
            "vocab_top1_vs_random_wrong": _lift("vocab_top1", res_rand, "random_wrong"),
            "vocab_top1_vs_same_palette_wrong": _lift("vocab_top1", res_pal, "same_palette_wrong"),
            "vocab_top1_vs_geom_broken": _lift("vocab_top1", res_geom, "geom_broken"),
            "focus_acc_vs_no_image": _lift("focus_acc", res_none, "true"),
            "focus_acc_vs_geom_broken": _lift("focus_acc", res_geom, "geom_broken"),
            "early_vocab_top1_vs_no_image": _lift("early_vocab_top1", res_none, "true"),
            "early_vocab_top1_vs_geom_broken": _lift("early_vocab_top1", res_geom, "geom_broken"),
            "rem_bow_top1_vs_no_image": _lift("rem_bow_top1", res_none, "true"),
            "rem_bow_top1_vs_random_wrong": _lift("rem_bow_top1", res_rand, "random_wrong"),
            "rem_bow_top1_vs_same_palette_wrong": _lift("rem_bow_top1", res_pal, "same_palette_wrong"),
            "rem_bow_top1_vs_geom_broken": _lift("rem_bow_top1", res_geom, "geom_broken"),
            "novel_vocab_top1_vs_no_image": _lift("novel_vocab_top1", res_none, "true"),
            "novel_vocab_top1_vs_random_wrong": _lift("novel_vocab_top1", res_rand, "random_wrong"),
            "novel_vocab_top1_vs_same_palette_wrong": _lift("novel_vocab_top1", res_pal, "same_palette_wrong"),
            "novel_vocab_top1_vs_geom_broken": _lift("novel_vocab_top1", res_geom, "geom_broken"),
            "color_acc_vs_no_image": _lift("color_acc", res_none, "true"),
            "color_acc_vs_random_wrong": _lift("color_acc", res_rand, "random_wrong"),
            "early_color_acc_vs_no_image": _lift("early_color_acc", res_none, "true"),
            "early_color_acc_vs_random_wrong": _lift("early_color_acc", res_rand, "random_wrong"),
        },
    }


class _IndexedMixedViewDataset(Dataset):
    """Route `(sample_idx, use_v1)` keys to V=1 or V=4 dataset over one unified index space."""

    def __init__(self, ds_v4: Dataset, ds_v1: Dataset) -> None:
        self.ds_v4 = ds_v4
        self.ds_v1 = ds_v1

    def __len__(self) -> int:
        return len(self.ds_v4)

    def __getitem__(self, key: tuple[int, bool]) -> dict[str, Any]:
        idx, use_v1 = key
        return self.ds_v1[int(idx)] if use_v1 else self.ds_v4[int(idx)]


class _UnifiedMixedViewBatchSampler:
    """Single-permutation batch sampler guaranteeing 100% unique sample coverage per epoch.

    Permutes `0..N-1` once, partitions into disjoint batches of size `batch_size`, and decides
    per-batch whether to render/fetch V=1 (`single_view_prob`) or V=4 (`1 - single_view_prob`).
    """

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        *,
        single_view_prob: float = 0.25,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        self.num_samples = int(num_samples)
        self.batch_size = max(1, int(batch_size))
        self.single_view_prob = float(single_view_prob)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = seed

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[tuple[int, bool]]]:
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(self.num_samples) if self.shuffle else np.arange(self.num_samples)
        limit = (self.num_samples // self.batch_size) * self.batch_size if self.drop_last else self.num_samples
        for start in range(0, limit, self.batch_size):
            chunk = order[start : start + self.batch_size]
            use_v1 = float(rng.random()) < self.single_view_prob
            yield [(int(i), use_v1) for i in chunk]


def _iter_interleaved_loaders(
    loader_a: DataLoader | Sequence[dict[str, Any]],
    loader_b: DataLoader | Sequence[dict[str, Any]] | None,
    use_thread_prefetch: bool = False,
    *,
    single_view_prob: float = 0.25,
    seed: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Single-pass 100%-coverage mixer between V=4 (`loader_a`) and V=1 (`loader_b`).

    When both inputs are `DataLoader`s over equal-length aligned datasets, creates a single
    random permutation over all `N` samples, slices disjoint batches (0 duplicates, 0 missed
    samples), and selects V=1 vs V=4 per batch with probability `single_view_prob`.
    """
    p_v1 = float(single_view_prob)
    if loader_b is None or p_v1 <= 0.0:
        src: Any = ThreadedBatchPrefetcher(loader_a) if use_thread_prefetch else loader_a
        yield from src
        return
    if p_v1 >= 1.0:
        src_b: Any = ThreadedBatchPrefetcher(loader_b) if use_thread_prefetch else loader_b
        yield from src_b
        return

    if (
        isinstance(loader_a, DataLoader)
        and isinstance(loader_b, DataLoader)
        and loader_a.batch_size is not None
        and len(loader_a.dataset) == len(loader_b.dataset)
    ):
        shuffle = isinstance(loader_a.sampler, torch.utils.data.RandomSampler)
        mixed_ds = _IndexedMixedViewDataset(loader_a.dataset, loader_b.dataset)
        batch_sampler = _UnifiedMixedViewBatchSampler(
            num_samples=len(loader_a.dataset),
            batch_size=int(loader_a.batch_size),
            single_view_prob=p_v1,
            shuffle=shuffle,
            drop_last=bool(loader_a.drop_last),
            seed=seed,
        )
        unified_loader = DataLoader(
            mixed_ds,
            batch_sampler=batch_sampler,
            num_workers=int(loader_a.num_workers),
            collate_fn=loader_a.collate_fn,
            pin_memory=bool(loader_a.pin_memory),
        )
        if use_thread_prefetch and int(loader_a.num_workers) == 0:
            yield from ThreadedBatchPrefetcher(unified_loader)
        else:
            yield from unified_loader
        return

    # Sequence-of-batches fallback (e.g. unit tests): advance both in lockstep so every index is visited once
    target_batches = len(loader_a)
    rng = np.random.default_rng(seed)

    def _mixed_sequence_pass() -> Iterator[dict[str, Any]]:
        it_a = iter(loader_a)
        it_b = iter(loader_b)
        for _ in range(target_batches):
            has_a = True
            has_b = True
            try:
                ba = next(it_a)
            except StopIteration:
                has_a = False
                ba = None
            try:
                bb = next(it_b)
            except StopIteration:
                has_b = False
                bb = None
            if not has_a and not has_b:
                break
            pick_b = has_b and (not has_a or float(rng.random()) < p_v1)
            yield bb if pick_b else ba

    if use_thread_prefetch:
        yield from ThreadedBatchPrefetcher(_mixed_sequence_pass())
    else:
        yield from _mixed_sequence_pass()


def _phase_lr_factor(
    phase_step: int,
    phase_total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Linear warmup from 0->1 over `warmup_steps`, followed by cosine decay to `min_lr_ratio`."""
    total = max(int(phase_total_steps), 1)
    step = max(int(phase_step), 1)
    eff_warmup = min(max(int(warmup_steps), 1), max(total // 2, 1)) if int(warmup_steps) > 0 else 0
    if eff_warmup > 0 and step <= eff_warmup:
        return float(step) / float(eff_warmup)
    prog = float(step - eff_warmup) / float(max(total - eff_warmup, 1))
    return float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (
        1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0))
    )


_DECISIONS = ("focus_acc", "vocab_top1", "pair_top1")


def _selection_scores(metrics: dict[str, float], baseline: dict[str, float],
                      max_drop: float) -> tuple[float, float, bool]:
    """Equal task weights. Losing blind accuracy can never increase either score."""
    visual = sum(metrics[f"val_{k}"] for k in _DECISIONS) / len(_DECISIONS)
    blind = [metrics[f"val_noimg_{k}"] for k in _DECISIONS]
    retained = all(v + max_drop >= baseline[k] for k, v in zip(_DECISIONS, blind))
    return visual, (visual + sum(blind) / len(blind)) / 2, retained


def _unwrap_stage2_dataset(obj: Any) -> Stage2VisionDataset | None:
    ds = getattr(obj, "dataset", obj)
    while isinstance(ds, torch.utils.data.Subset):
        ds = ds.dataset
    return ds if isinstance(ds, Stage2VisionDataset) else None


def validate_stage2_vision_aux_labels(
    sources: Sequence[Any],
    *,
    vis_aux_weight: float,
) -> None:
    """Fail fast when pure-vision aux supervision is enabled on a legacy cache missing full OMR labels."""
    if float(vis_aux_weight) <= 0.0:
        return
    for src in sources:
        if src is None:
            continue
        ds = _unwrap_stage2_dataset(src)
        if ds is not None and not ds.has_complete_vision_labels:
            sample = ", ".join(ds.missing_vision_label_sets[:5])
            raise ValueError(
                f"Legacy views_meta.pt is missing complete OMR part_vocab_idx/part_color_role for "
                f"{len(ds.missing_vision_label_sets)} {ds.split} set(s) (e.g. {sample}) while "
                f"vis_aux_weight={float(vis_aux_weight):.3g}. Run `prep-stage2` (default resume=True) "
                f"to backfill metadata with zero JPEG re-renders, or pass `--vis-aux-weight 0`."
            )


def fit_stage2(
    trainer: Stage2VisionSFTTrainer,
    train_loader_v4: DataLoader | Sequence[dict[str, Any]],
    *,
    train_loader_v1: DataLoader | Sequence[dict[str, Any]] | None = None,
    val_loader: DataLoader | Sequence[dict[str, Any]] | None = None,
    warmup_epochs: int = 1,
    joint_epochs: int = 5,
    unfreeze_all_vision_epoch: int | None = None,
    unfreeze_deep_vision_stages: int = 2,
    num_loops: int = 2,
    out_dir: str | Path | None = None,
    min_lr_ratio: float = 0.1,
    warmup_lr_steps: int = 300,
    joint_warmup_steps: int = 500,
    single_view_prob: float = 0.25,
    use_thread_prefetch: bool = False,
    max_train_batches: int | None = None,
    val_max_batches: int | None = None,
    start_epoch: int = 0,
    start_global_step: int = 0,
    start_phase2_step: int | None = None,
    initial_best_score: float = -float("inf"),
    selection: dict[str, Any] | None = None,
    max_noimg_drop: float = 0.02,
    eval_wrong_image: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run two-phase Stage 2A Vision SFT (Phase 1 adapter warmup -> Phase 2 discriminative-LR joint)."""
    if not 0.0 <= float(single_view_prob) <= 1.0:
        raise ValueError("single_view_prob must be in [0, 1]")
    if max_train_batches is not None and int(max_train_batches) < 1:
        raise ValueError("max_train_batches must be >= 1")
    total_epochs = max(int(warmup_epochs) + int(joint_epochs), 1)
    # Single-pass epoch: 75% V=4 + 25% V=1 (when train_loader_v1 is set) sums to 1x dataset pass
    steps_per_epoch = max(len(train_loader_v4), 1)
    if max_train_batches is not None:
        steps_per_epoch = min(steps_per_epoch, int(max_train_batches))
    phase1_total_steps = max(steps_per_epoch * max(int(warmup_epochs), 1), 1)
    phase2_total_steps = max(steps_per_epoch * max(int(joint_epochs), 1), 1)
    # Guard against resuming an older 2x-step warmup ckpt (e.g. 8204 steps) under new 1x warmup_epochs=2
    phase1_start_step = 0
    phase1_eff_total = phase1_total_steps
    if int(start_epoch) > 0 and int(start_epoch) < int(warmup_epochs) and int(start_global_step) >= phase1_total_steps:
        phase1_start_step = int(start_global_step)
        phase1_eff_total = max(steps_per_epoch * max(int(warmup_epochs) - int(start_epoch), 1), 1)

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    global_step = int(start_global_step)
    best_score = float(initial_best_score)
    history: list[dict[str, Any]] = []
    joint_unfrozen = not trainer._adapter_warmup
    all_vision_unfrozen = not trainer._freeze_shallow_vision and joint_unfrozen
    phase2_start_step: int | None = (
        int(start_phase2_step)
        if start_phase2_step is not None
        else (0 if (joint_unfrozen and int(warmup_epochs) <= 0) else (
            steps_per_epoch * int(warmup_epochs) if joint_unfrozen else None
        ))
    )

    if val_loader is None or not len(val_loader) or (val_max_batches is not None and val_max_batches < 1):
        raise ValueError("Checkpoint selection requires a nonempty validation sample")
    validate_stage2_vision_aux_labels(
        [train_loader_v4, train_loader_v1, val_loader],
        vis_aux_weight=trainer.cfg.vis_aux_weight,
    )
    if not 0 <= max_noimg_drop <= 1:
        raise ValueError("max_noimg_drop must be in [0, 1]")
    if selection is None:
        if start_epoch:
            raise ValueError("Cannot resume without the original blind baseline")
        if out_path is not None and any((out_path / name).exists() for name in (
            "best_stage2.pt", "best_visual_stage2.pt", "last_stage2.pt", "history.jsonl"
        )):
            raise ValueError("Use a fresh output directory or resume the existing Stage 2 run")
        t0_base = time.perf_counter()
        before = evaluate_stage2_loader(
            trainer, val_loader, use_thread_prefetch=use_thread_prefetch, num_loops=num_loops, prefix="base",
            force_no_image=True, max_batches=val_max_batches,
        )
        if "base_vocab_top1" not in before:
            raise ValueError("No positive validation actions for the Stage 1 baseline")
        selection = {
            "baseline": {k: before[f"base_{k}"] for k in _DECISIONS},
            "best_visual": -1.0, "max_noimg_drop": max_noimg_drop,
        }
        if steps_per_epoch >= 50:
            print(
                f"[Stage 2A baseline] done in {time.perf_counter() - t0_base:.1f}s | "
                f"noimg={json.dumps(selection['baseline'])}",
                flush=True,
            )
    elif selection["max_noimg_drop"] != max_noimg_drop:
        raise ValueError("Resume with the same --max-noimg-drop as the original run")
    first_epoch = max(1, int(start_epoch) + 1)
    log_every = min(100, max(steps_per_epoch // 10, 1)) if steps_per_epoch >= 50 else 0
    for epoch in range(first_epoch, total_epochs + 1):
        t0_ep = time.perf_counter()
        in_warmup_phase = epoch <= int(warmup_epochs)
        if not in_warmup_phase and not joint_unfrozen:
            trainer.unfreeze_joint_finetune(
                unfreeze_deep_vision_stages=int(unfreeze_deep_vision_stages)
            )
            joint_unfrozen = True
            phase2_start_step = global_step
        if (
            unfreeze_all_vision_epoch is not None
            and epoch >= int(unfreeze_all_vision_epoch)
            and joint_unfrozen
            and not all_vision_unfrozen
        ):
            trainer.unfreeze_vision()
            all_vision_unfrozen = True

        phase_name = "warmup" if in_warmup_phase else ("joint_full_vis" if all_vision_unfrozen else "joint")
        # Force 0% vision dropout during Phase 1 warmup so vision adapters receive 100% signal
        drop_override = 0.0 if in_warmup_phase else None

        term_sums: dict[str, float] = {}
        n_batches = 0
        wait_s = 0.0
        wait_start = time.perf_counter()
        last_factor = 1.0
        accum = max(1, int(trainer.cfg.grad_accum_steps))
        phase1_total_opt = max(1, (phase1_eff_total + accum - 1) // accum)
        phase2_total_opt = max(1, (phase2_total_steps + accum - 1) // accum)
        for batch in _iter_interleaved_loaders(
            train_loader_v4,
            train_loader_v1,
            use_thread_prefetch=use_thread_prefetch,
            single_view_prob=single_view_prob,
            seed=int(seed) + epoch * 1009,
        ):
            if max_train_batches is not None and n_batches >= int(max_train_batches):
                break
            wait_s += time.perf_counter() - wait_start
            global_step += 1
            if in_warmup_phase:
                p_micro = max(1, global_step - phase1_start_step)
                p_opt = ((p_micro - 1) // accum) + 1
                factor = _phase_lr_factor(
                    phase_step=p_opt,
                    phase_total_steps=phase1_total_opt,
                    warmup_steps=warmup_lr_steps,
                    min_lr_ratio=min_lr_ratio,
                )
            else:
                p2_start = 0 if phase2_start_step is None else phase2_start_step
                p_micro = max(1, global_step - p2_start)
                p_opt = ((p_micro - 1) // accum) + 1
                factor = _phase_lr_factor(
                    phase_step=p_opt,
                    phase_total_steps=phase2_total_opt,
                    warmup_steps=joint_warmup_steps,
                    min_lr_ratio=min_lr_ratio,
                )
            last_factor = factor
            trainer.optimizer.apply_lr_factor(factor)

            bd = trainer.train_step(
                batch, num_loops=num_loops, vision_drop_prob_override=drop_override
            )
            for k, v in bd.terms.items():
                term_sums[k] = term_sums.get(k, 0.0) + float(v)
            n_batches += 1
            if log_every and (n_batches == 1 or n_batches % log_every == 0 or n_batches == steps_per_epoch):
                elapsed = time.perf_counter() - t0_ep
                rate = n_batches / max(elapsed, 1e-6)
                eta = (steps_per_epoch - n_batches) / max(rate, 1e-6)
                avg_loss = term_sums.get("total", 0.0) / n_batches
                print(
                    f"[Stage 2A ep {epoch}/{total_epochs} {phase_name}] "
                    f"step {n_batches}/{steps_per_epoch} ({100.0 * n_batches / steps_per_epoch:.0f}%) "
                    f"loss={avg_loss:.3f} lr_fac={factor:.3f} {rate:.2f} it/s elapsed={elapsed:.0f}s eta={eta:.0f}s "
                    f"loader_wait={100*wait_s/max(elapsed, 1e-6):.1f}%",
                    flush=True,
                )

            wait_start = time.perf_counter()

        trainer.flush_grad()
        train_summary = {f"train_{k}": v / max(n_batches, 1) for k, v in term_sums.items()}

        val_summary = evaluate_stage2_loader(
            trainer, val_loader, use_thread_prefetch=use_thread_prefetch, num_loops=num_loops, prefix="val", max_batches=val_max_batches
        )
        val_summary.update(evaluate_stage2_loader(
            trainer, val_loader, use_thread_prefetch=use_thread_prefetch, num_loops=num_loops, prefix="val_noimg",
            force_no_image=True, max_batches=val_max_batches
        ))
        val_ds_unwrapped = _unwrap_stage2_dataset(val_loader)
        can_eval_wrong_img = (
            bool(eval_wrong_image)
            and val_ds_unwrapped is not None
            and len(val_ds_unwrapped._split_set_ids) > 1
            and all(
                val_ds_unwrapped._pick_distractor_set(sid, 0, False) is not None
                for sid in val_ds_unwrapped._split_set_ids
            )
        )
        if can_eval_wrong_img:
            val_summary.update(
                evaluate_stage2_loader(
                    trainer,
                    val_loader,
                    use_thread_prefetch=use_thread_prefetch,
                    num_loops=num_loops,
                    prefix="val_wrong_img",
                    target_override_mode="random_wrong",
                    max_batches=val_max_batches,
                )
            )
        for key, base in selection["baseline"].items():
            val_summary[f"baseline_noimg_{key}"] = base
            val_summary[f"val_lift_{key}"] = val_summary[f"val_{key}"] - val_summary[f"val_noimg_{key}"]
        for diag_key in (
            "focus_acc",
            "vocab_top1",
            "pair_top1",
            "color_acc",
            "early_color_acc",
            "vocab_top5",
            "early_focus_acc",
            "early_vocab_top1",
            "rem_bow_top1",
            "rem_bow_top5",
            "novel_vocab_top1",
            "novel_vocab_top5",
            "local_to_vis_attn",
        ):
            if (
                f"val_lift_{diag_key}" not in val_summary
                and f"val_{diag_key}" in val_summary
                and f"val_noimg_{diag_key}" in val_summary
            ):
                val_summary[f"val_lift_{diag_key}"] = (
                    val_summary[f"val_{diag_key}"] - val_summary[f"val_noimg_{diag_key}"]
                )
            if (
                diag_key != "local_to_vis_attn"
                and f"val_{diag_key}" in val_summary
                and f"val_wrong_img_{diag_key}" in val_summary
            ):
                val_summary[f"val_wrong_img_lift_{diag_key}"] = (
                    val_summary[f"val_{diag_key}"] - val_summary[f"val_wrong_img_{diag_key}"]
                )
        visual, score, retained = _selection_scores(val_summary, selection["baseline"], max_noimg_drop)
        visual_improved = visual > selection["best_visual"]
        improved = retained and score > best_score
        if visual_improved:
            selection["best_visual"] = visual
        if improved:
            best_score = score
        val_summary.update(
            visual_score=visual,
            combined_score=score,
            noimg_retained=float(retained),
            lr_factor=float(last_factor),
            steps_in_epoch=int(n_batches),
        )
        row: dict[str, Any] = {"epoch": epoch, "phase": phase_name, **train_summary, **val_summary}
        history.append(row)

        if out_path is not None:
            names = ["last_stage2.pt"]
            if improved:
                names.append("best_stage2.pt")
            if visual_improved:
                names.append("best_visual_stage2.pt")
            for name in names:
                trainer.save_checkpoint(
                    out_path / name, epoch=epoch, phase=phase_name, metrics=val_summary,
                    global_step=global_step, best_score=best_score, selection=selection,
                    phase2_start_step=phase2_start_step,
                )
            with open(out_path / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    return history
