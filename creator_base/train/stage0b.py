"""Stage 0B: Local Contact Anchor & Pairwise 16x16 Contact Manifold Pretraining Pipeline.

Bridges Stage 0A (spatial Occupancy + Truncated UDF) to Stage 1–3 (`DynamicPartVocab` +
`ContactManifoldHead`) with direct loading of spatial Stage 0A checkpoints.

Key capabilities:
  1. `prepare_stage0b_dataset`: offline extraction of LDraw primitive + geometric anchors,
     dual-view 1024-point surfaces, Stage 0A replay queries, and ZeroLeakage-filtered OMR
     pairwise contact heatmaps (`16x16` + relative pose).
  2. `Stage0BDataset`: lightweight PyTorch dataset yielding matched contacting & hard
     negative pairs with random view augmentation.
  3. `Stage0BContactTrainer`: checkpoint-compatible loader for Stage 0A weights, Hungarian
     bipartite anchor matching, slot-aligned `16x16` contact heatmap training, 448D `e_part`
     geometric & resampling-invariance supervision, and Stage 0A geometry anti-forgetting replay.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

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
    extract_omr_contact_pairs,
    generate_synthetic_contact_pair,
)
from creator_base.models.mesh2token import Mesh2Token, Mesh2TokenStage0AuxHeads
from creator_base.train.losses import (
    LossBreakdown,
    align_contact_heatmap_targets,
    match_anchors_hungarian,
    stage0_mesh2token_loss,
)
from creator_base.train.stages import ZeroLeakageFilter, _make_autocast, _to_device


@dataclass
class Stage0BConfig:
    """Hyperparameters for Stage 0B anchor & pairwise contact manifold training."""

    device: str = "cpu"
    fp16: bool = False
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    # Anti-forgetting Stage 0A geometry replay weights
    occ_replay_weight: float = 0.25
    dice_weight: float = 0.5
    udf_replay_weight: float = 0.5
    # Primary Stage 0B anchor & contact weights
    anchor_pos_weight: float = 2.0
    anchor_normal_weight: float = 0.5
    anchor_type_weight: float = 0.5
    contact_weight: float = 1.5
    contact_pos_weight: float = 12.0
    contact_distance_scale_mm: float = 0.0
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


def prepare_stage0b_dataset(
    ldraw_dir: str | Path,
    omr_dir: str | Path,
    out_dir: str | Path,
    splits_lock_path: str | Path | None = None,
    num_replay_queries: int = 512,
    voxel_resolution: int = 64,
    neg_ratio: float = 0.5,
    max_pairs_per_set: int = 512,
    max_sets: int | None = None,
    val_fraction: float = 0.10,
    test_fraction: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Build cached Stage 0B parts + OMR pairwise contact datasets under `out_dir`.

    Guarantees:
      - Zero leakage: skips heldout OMR sets and excluded LDraw parts from `splits_lock.json`.
      - Set-disjoint splits: train / val / test are split at OMR assembly level.
      - Each cached part stores two independent 1024-pt surface samplings, 16 canonical anchors,
        global descriptors, and compact Stage 0A Occupancy/UDF replay queries.
    """
    ldraw_root = Path(ldraw_dir)
    omr_root = Path(omr_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    zl_filter = ZeroLeakageFilter.from_lock_file(splits_lock_path) if splits_lock_path else None

    omr_files = sorted(
        [
            p
            for p in omr_root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".ldr", ".mpd"}
        ]
    )
    if max_sets is not None:
        omr_files = omr_files[: int(max_sets)]

    # Phase 1: Filter assemblies & discover referenced LDraw leaf parts
    from creator_base.geometry.stage0b_contacts import parse_ldraw_assembly

    allowed_assemblies: list[tuple[str, Path]] = []
    referenced_parts: set[str] = set()
    skipped_sets = 0

    for omr_path in omr_files:
        set_id = ZeroLeakageFilter.set_key(omr_path.stem)
        if zl_filter is not None and not zl_filter.is_omr_set_allowed(set_id):
            skipped_sets += 1
            continue
        insts = parse_ldraw_assembly(omr_path)
        if len(insts) < 2:
            continue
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

    # Phase 3: Split OMR assemblies into disjoint train / val / test sets and extract contact pairs
    rng = np.random.default_rng(seed)
    set_ids = sorted({sid for sid, _ in allowed_assemblies})
    perm = rng.permutation(set_ids)
    n_total = len(set_ids)
    n_test = int(round(n_total * float(test_fraction))) if n_total >= 5 else 0
    n_val = int(round(n_total * float(val_fraction))) if n_total >= 3 else 0
    if n_total >= 3 and n_val == 0 and val_fraction > 0:
        n_val = 1

    test_ids = set(perm[:n_test])
    val_ids = set(perm[n_test : n_test + n_val])

    split_pairs: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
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
        split = "test" if set_id in test_ids else ("val" if set_id in val_ids else "train")
        for rec in records:
            split_pairs[split].append(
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

    torch.save(parts_cache, out_root / "parts_cache.pt")
    for split, items in split_pairs.items():
        torch.save(items, out_root / f"pairs_{split}.pt")

    meta = {
        "set_ids": {"train": sorted(set(set_ids) - test_ids - val_ids),
                    "val": sorted(val_ids), "test": sorted(test_ids)},
        "skipped_reasons": skipped_reasons,
        "num_assemblies_scanned": len(omr_files),
        "num_assemblies_allowed": len(allowed_assemblies),
        "num_assemblies_skipped_leakage": skipped_sets,
        "num_parts_cached": len(parts_cache),
        "num_parts_skipped": skipped_parts,
        "anchor_role_counts": {ANCHOR_ROLES[i]: int(role_counts[i]) for i in range(len(ANCHOR_ROLES))},
        "pairs": {
            split: {
                "total": len(items),
                "positive": sum(1 for x in items if x["is_positive"]),
                "negative": sum(1 for x in items if not x["is_positive"]),
            }
            for split, items in split_pairs.items()
        },
    }
    with open(out_root / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


class Stage0BDataset(Dataset):
    """PyTorch Dataset yielding paired parts, canonical 16 anchors, contact maps & Stage 0A replay."""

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

        q_total = len(pa["occ_query_xyz"])
        if q_total > self.num_replay_queries:
            sel = (np.random.choice(q_total, size=self.num_replay_queries, replace=False)
                   if self.augment_views else np.arange(self.num_replay_queries))
            occ_xyz = pa["occ_query_xyz"][sel]
            occ_y = pa["occ_targets"][sel]
            udf_y = pa["udf_targets"][sel]
        else:
            occ_xyz = pa["occ_query_xyz"]
            occ_y = pa["occ_targets"]
            udf_y = pa["udf_targets"]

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
            "rel_pos_mm": torch.from_numpy(pair["rel_pos_mm"].copy()),
            "rel_rot": torch.from_numpy(pair["rel_rot"].copy()),
            "occ_query_xyz": torch.from_numpy(occ_xyz.copy()),
            "occ_targets": torch.from_numpy(occ_y.copy()),
            "udf_targets": torch.from_numpy(udf_y.copy()),
        }


def summarize_validation(metrics: dict[str, list[float]]) -> dict[str, float]:
    """Micro-average contact cells and top-1 hits across the entire split."""
    summary = {f"val_{k}": float(np.mean(vs)) for k, vs in metrics.items()}
    if "contact_tp" in metrics:
        for key in ("contact_tp", "contact_fp", "contact_fn", "positive_pairs", "top1_hits"):
            summary["val_" + key] = float(sum(metrics.get(key, [])))
        tp = summary["val_contact_tp"]
        fp = summary["val_contact_fp"]
        fn = summary["val_contact_fn"]
        summary["val_contact_f1"] = 2 * tp / max(1., 2 * tp + fp + fn)
        summary["val_contact_precision"] = tp / max(1., tp + fp)
        summary["val_contact_recall"] = tp / max(1., tp + fn)
        summary["val_contact_top1_acc"] = summary["val_top1_hits"] / max(1., summary["val_positive_pairs"])
    return summary


class Stage0BContactTrainer:
    """Stage 0B Trainer: Hungarian Anchors + 16x16 Contact Heatmap + 448D e_part + Stage 0A Replay."""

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
        self.optimizer = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.aux_heads.parameters()),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        use_scaler = bool(self.cfg.fp16 and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    def load_stage0a_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Load Stage 0A weights cleanly (supports both Creator-base and local Stage 0A ckpt formats).

        `Mesh2Token` loads strictly when keys match; `aux_heads` loads with `strict=False` so
        Stage 0B heads (`rel_pose_proj`, `e_part_geo_head`) initialize fresh without errors.
        """
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc_state = None
        aux_state = None

        if isinstance(raw, dict):
            for k in ("mesh2token", "encoder", "enc", "model_state_dict"):
                if k in raw and isinstance(raw[k], dict):
                    enc_state = raw[k]
                    break
            for k in ("aux_heads", "aux", "stage0_aux", "decoder"):
                if k in raw and isinstance(raw[k], dict):
                    aux_state = raw[k]
                    break
            # Handle unified Creator2Model or flat state_dict with `mesh2token.` prefixes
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

    def save_checkpoint(self, path: str | Path, epoch: int = 0, metrics: dict[str, float] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": int(epoch),
                "mesh2token": self.encoder.state_dict(),
                "aux_heads": self.aux_heads.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "stage0b_cfg": asdict(self.cfg),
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
            # Poses are expressed in centroid frames. Use predicted anchors only.
            # Keep the heatmap from pulling anchor positions away from their targets.
            with torch.no_grad():
                b_in_a = out_b.anchor_pos_mm @ rel_rot.transpose(-1, -2) + rel_pos[:, None]
                d2 = (out_a.anchor_pos_mm[:, :, None] - b_in_a[:, None]).square().sum(-1)
                bias = (1.5 - 0.5 * d2 / scale**2).clamp_min(-8.0)
            logits = logits + bias
        return logits

    def _forward_and_loss(self, batch: dict[str, torch.Tensor]) -> LossBreakdown:
        pts_a = _to_device(batch["points_a"], self.device)
        gf_a = _to_device(batch["global_feat_a"], self.device)
        out_a = self.encoder(pts_a, gf_a)

        out_b = None
        contact_logits = None
        contact_targets = None
        if "points_b" in batch:
            out_b = self.encoder(
                _to_device(batch["points_b"], self.device),
                _to_device(batch["global_feat_b"], self.device),
            )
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

        occ_logits = None
        udf_pred = None
        if "occ_query_xyz" in batch and "occ_targets" in batch:
            occ_logits, udf_pred = self.aux_heads.decode_part(out_a, _to_device(batch["occ_query_xyz"], self.device))

        e_part_geo_pred = None
        target_e_part_geo = _to_device(batch.get("e_part_geo"), self.device)
        if target_e_part_geo is not None:
            e_part_geo_pred = self.aux_heads.predict_e_part_geo(out_a.e_part)

        e_part_view2 = None
        if "points_a_view2" in batch and self.cfg.e_part_inv_weight > 0.0:
            out_a2 = self.encoder(_to_device(batch["points_a_view2"], self.device), gf_a)
            e_part_view2 = out_a2.e_part

        return stage0_mesh2token_loss(
            out_a=out_a,
            occ_logits=occ_logits,
            occ_targets=_to_device(batch.get("occ_targets"), self.device),
            udf_pred=udf_pred if "udf_targets" in batch else None,
            udf_targets=_to_device(batch.get("udf_targets"), self.device),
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

        if self.scaler is not None:
            self.scaler.scale(bd.total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.aux_heads.parameters()),
                self.cfg.max_grad_norm,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            bd.total.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.aux_heads.parameters()),
                self.cfg.max_grad_norm,
            )
            self.optimizer.step()
        return bd

    @torch.no_grad()
    def evaluate_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Evaluate Hungarian-matched anchor accuracy, 16x16 contact quality, and Stage 0A replay."""
        was_enc = self.encoder.training
        was_aux = self.aux_heads.training
        self.encoder.eval()
        self.aux_heads.eval()
        try:
            pts_a = _to_device(batch["points_a"], self.device)
            gf_a = _to_device(batch["global_feat_a"], self.device)
            out_a = self.encoder(pts_a, gf_a)

            metrics: dict[str, float] = {}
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
                role_hits: list[float] = []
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
                    role_hits.extend((pred_cls == t_type[b, gi].long()).float().cpu().tolist())
                return ms, pos_errs, ang_errs, role_hits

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
                    pred_pos = hm_logits >= 0.0
                    true_pos = hm_tgt > 0.5
                    tp = float((pred_pos & true_pos).sum().item())
                    fp = float((pred_pos & (~true_pos)).sum().item())
                    fn = float(((~pred_pos) & true_pos).sum().item())
                    metrics["contact_f1"] = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
                    metrics.update(contact_tp=tp, contact_fp=fp, contact_fn=fn)

                    # Top-1 contact accuracy on positive pairs
                    top1_hits: list[float] = []
                    for b in range(hm_logits.shape[0]):
                        if bool(true_pos[b].any()):
                            flat_top = int(hm_logits[b].reshape(-1).argmax().item())
                            top1_hits.append(float(true_pos[b].reshape(-1)[flat_top].item()))
                    if top1_hits:
                        metrics["contact_top1_acc"] = float(np.mean(top1_hits))
                        metrics["top1_hits"] = float(sum(top1_hits))
                        metrics["positive_pairs"] = float(len(top1_hits))

            if all_pos_errs:
                metrics["anchor_pos_mae_mm"] = float(np.mean(all_pos_errs))
                metrics["anchor_normal_deg"] = float(np.mean(all_ang_errs))
                metrics["anchor_role_acc"] = float(np.mean(all_role_hits))

            if "occ_query_xyz" in batch and "occ_targets" in batch:
                occ_logits, udf_pred = self.aux_heads.decode_part(out_a, _to_device(batch["occ_query_xyz"], self.device))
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
            return metrics
        finally:
            if was_enc:
                self.encoder.train()
            if was_aux:
                self.aux_heads.train()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 15,
        out_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Run full Stage 0B training with cosine LR schedule, validation, and checkpointing."""
        total_steps = max(len(train_loader) * max(epochs, 1), 1)
        warmup_steps = min(max(total_steps // 20, 1), 500)
        global_step = 0
        best_score = float("inf")
        history: list[dict[str, Any]] = []

        out_path = Path(out_dir) if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            term_sums: dict[str, float] = {}
            n_batches = 0
            for batch in train_loader:
                global_step += 1
                # Linear warmup -> cosine decay
                if global_step <= warmup_steps:
                    lr_now = self.cfg.lr * float(global_step) / float(warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                    lr_now = self.cfg.min_lr + 0.5 * (self.cfg.lr - self.cfg.min_lr) * (
                        1.0 + math.cos(math.pi * min(prog, 1.0))
                    )
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

                bd = self.train_step(batch)
                for k, v in bd.terms.items():
                    term_sums[k] = term_sums.get(k, 0.0) + float(v)
                n_batches += 1

            train_summary = {f"train_{k}": v / max(n_batches, 1) for k, v in term_sums.items()}
            val_summary: dict[str, float] = {}
            if val_loader is not None and len(val_loader) > 0:
                val_acc: dict[str, list[float]] = {}
                for v_batch in val_loader:
                    vm = self.evaluate_batch(v_batch)
                    for k, v in vm.items():
                        val_acc.setdefault(k, []).append(float(v))
                val_summary = summarize_validation(val_acc)

            row: dict[str, Any] = {"epoch": epoch, **train_summary, **val_summary}
            history.append(row)

            if out_path is not None:
                self.save_checkpoint(out_path / "last_stage0b.pt", epoch=epoch, metrics=val_summary)
                # Lower anchor_pos_mae_mm (or train_total if no val) is better
                score = val_summary.get("val_anchor_pos_mae_mm", train_summary.get("train_total", 0.0))
                if score < best_score:
                    best_score = score
                    self.save_checkpoint(out_path / "best_stage0b.pt", epoch=epoch, metrics=val_summary)
                with open(out_path / "history.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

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
        hm_list, rel_p_list, rel_r_list = [], [], []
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
            "rel_pos_mm": torch.from_numpy(np.stack(rel_p_list)),
            "rel_rot": torch.from_numpy(np.stack(rel_r_list)),
            "occ_query_xyz": torch.from_numpy(np.stack(occ_q)),
            "occ_targets": torch.from_numpy(np.stack(occ_y)),
            "udf_targets": torch.from_numpy(np.stack(udf_y)),
        }
