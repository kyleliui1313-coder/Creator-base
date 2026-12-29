"""Stage 1 Production Pipeline: Pre-Encoded Part Bank, All-Category OMR Sequences, Trainer & Closed-Loop Rollout.

Connects frozen Stage 0B Plan B (`Mesh2Token` + `SpatialPortQueryHead`, locking Stage 0A/0B
geometry IoU & port semantics with 0% drift) to Stage 1 (`RecurrentUnifiedBackbone` ~20.7M +
`ActionAndCriticHeads` ~4.17M):
  1. `build_stage1_part_bank`: Pre-encodes all cached parts ONCE into `e_vocab [V, 448]` +
     per-part variable-length queried ports `(port_pos_mm, port_normal, port_type_logits, port_feat)`.
  2. `prepare_stage1_dataset`: Extracts leak-free chronological OMR ADD sequences with exact
     inverse manifold pose targets `(cos_sin, delta_mm)`, semantic color roles, and MTP k=2
     lookahead targets, reusing Stage 0B's strict zero-overlap set splits.
  3. `Stage1SequenceDataset` + `collate_stage1_batch`: Builds multiscale 3D context (64 macro +
     local window + 3D contact graph), on-the-fly verified hard negatives (zero contradictory
     supervision), and dynamically padded variable-length parent/child port batches.
  4. `fit_stage1` + `evaluate_stage1_loader`: Muon+AdamW cosine training loop with full Stage 1
     validation metrics (`focus_acc`, `vocab_top1/5`, `pair_top1/5`, `angle_deg`, `delta_mm`,
     `valid_pos/neg_acc`).
  5. `evaluate_stage1_rollout`: Zero-cheat pose-free closed-loop autonomous rollout benchmark
     (20-50 free steps, reporting strict model-only vs fallback-assisted acceptance, connectivity,
     part diversity, 3D span, and Critic scores).
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from creator_base.context.multiscale_window import AssemblyPartState, build_multiscale_context
from creator_base.rollout_trace import trace_step
from creator_base.geometry.kinematics import (
    contact_manifold_to_world_pose,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    world_pose_to_contact_manifold,
)
from creator_base.geometry.mesh_io import (
    TriangleMesh,
    _resolve_ldraw_subfile,
    load_mesh,
    sample_part_surface,
)
from creator_base.geometry.stage0b_anchors import ROLE_TO_ID, extract_ldraw_part_anchors
from creator_base.geometry.stage0b_contacts import (
    COMPATIBLE_ROLE_PAIRS,
    INCOMPATIBLE_ROLE_PAIRS,
    parse_ldraw_assembly,
)
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2Token
from creator_base.train.losses import assembly_decision_loss
from creator_base.train.omr_steps import (
    _LDRAW_CARBON_STRUCTURAL,
    _LDRAW_GLASS,
    _LDRAW_HEADLIGHT,
    _LDRAW_INTERIOR,
    _LDRAW_TAILLIGHT,
    ldraw_color_to_semantic_role,
)
from creator_base.train.stage0b import _assembly_content_hash
from creator_base.train.stages import (
    Stage1MicrostructureTrainer,
    StageTrainConfig,
    ZeroLeakageFilter,
    _to_device,
)
from creator_base.verifier.physics_verifier import (
    PhysicsVerifier,
    multi_obb_penetration_and_gap_mm,
    part_to_obbs,
)
from creator_base.vocab.dynamic_vocab import DynamicPartVocab, VocabPartEntry


def _resolve_part_dat_path(part_id: str, ldraw_root: Path) -> Path | None:
    """Resolve an LDraw part_id (e.g. '3001.dat' or '3001') inside an LDraw library directory."""
    name = part_id if part_id.lower().endswith(".dat") else f"{part_id}.dat"
    direct = ldraw_root / "parts" / name
    if direct.is_file():
        return direct
    alt = ldraw_root / name
    if alt.is_file():
        return alt
    return _resolve_ldraw_subfile(name, ldraw_root / "parts", [ldraw_root])


def _connector_role_to_anchor_role(pilot_role: int) -> int:
    """Project Pilot roles onto the frozen six-class head."""
    roles = {1: "stud", 2: "tube_hole", 3: "tube_hole", 4: "axle_hinge", 5: "axle_hinge"}
    return ROLE_TO_ID[roles.get(int(pilot_role), "flat_face")]


def _expand_bidirectional_axial_ports(ports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Duplicate undirected axial Technic ports (role 3=bore, 4=pin, 5=axle) with `-normal` twins.

    Ensures both axial entry directions share an identical opposing-normal encoding across
    Stage 1 training (`build_stage1_part_bank`) and inference (`to_dynamic_vocab`), preserving
    coaxial Technic samples without 180-deg contact-manifold flips.
    """
    expanded = list(ports)
    for port in ports:
        role = int(port.get("role", -1))
        if role not in (3, 4, 5):
            continue
        pt = np.asarray(port["point"], dtype=np.float32)
        nrm = np.asarray(port["normal"], dtype=np.float32)
        # Skip if an opposite-direction twin of the same role already exists at the same location
        has_opposite = False
        for other in expanded:
            if int(other.get("role", -1)) != role:
                continue
            o_pt = np.asarray(other["point"], dtype=np.float32)
            o_nrm = np.asarray(other["normal"], dtype=np.float32)
            if float(np.linalg.norm(o_pt - pt)) <= 0.5 and float(np.dot(o_nrm, nrm)) <= -0.95:
                has_opposite = True
                break
        if has_opposite:
            continue
        twin = dict(port)
        twin["point"] = pt.copy()
        twin["normal"] = (-nrm).astype(np.float32)
        if isinstance(twin.get("feature"), torch.Tensor):
            twin["feature"] = twin["feature"].detach().cpu().clone()
        twin["axial_flipped"] = True
        expanded.append(twin)
    return expanded


def _expand_ldraw_axial_anchors(
    pos_mm: np.ndarray,
    normal: np.ndarray,
    role_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Append `-normal` twins for undirected LDraw axial connectors (axles & horizontal bores)."""
    pos_list = [pos_mm]
    nrm_list = [normal]
    role_list = [role_ids]
    extra_p: list[np.ndarray] = []
    extra_n: list[np.ndarray] = []
    extra_r: list[int] = []
    axle_id = ROLE_TO_ID["axle_hinge"]
    hole_id = ROLE_TO_ID["tube_hole"]
    for i in range(len(role_ids)):
        r = int(role_ids[i])
        nrm = normal[i]
        is_axial = (r == axle_id) or (r == hole_id and abs(float(nrm[1])) < 0.9)
        if not is_axial:
            continue
        pt = pos_mm[i]
        has_opp = False
        for j in range(len(role_ids)):
            if int(role_ids[j]) == r and float(np.linalg.norm(pos_mm[j] - pt)) <= 0.5:
                if float(np.dot(normal[j], nrm)) <= -0.95:
                    has_opp = True
                    break
        if not has_opp:
            extra_p.append(pt.copy())
            extra_n.append((-nrm).astype(np.float32))
            extra_r.append(r)
    if extra_p:
        pos_list.append(np.stack(extra_p, axis=0))
        nrm_list.append(np.stack(extra_n, axis=0))
        role_list.append(np.array(extra_r, dtype=np.int64))
    return (
        np.concatenate(pos_list, axis=0).astype(np.float32),
        np.concatenate(nrm_list, axis=0).astype(np.float32),
        np.concatenate(role_list, axis=0).astype(np.int64),
    )


def _pilot_ports(connector, mesh, centroid, *, bidirectional_axial: bool = True):
    ports = []
    for raw in connector.ports(mesh.vertices, mesh.faces):
        port = dict(raw, point=np.asarray(raw["point"], dtype=np.float32) - centroid)
        # Avoid serializing an entire dense feature map for a single port.
        if isinstance(port.get("feature"), torch.Tensor):
            port["feature"] = port["feature"].detach().cpu().clone()
        ports.append(port)
    if bidirectional_axial:
        ports = _expand_bidirectional_axial_ports(ports)
    return ports


def _pilot_pair_allowed(a, b) -> bool:
    """Filter positives by profile. A failed fit alone is not a negative label."""
    if a["role"] in (1, 2) and b["role"] in (1, 2):
        return a["role"] != b["role"]
    if a["role"] == 3:
        a, b = b, a
    if a["role"] not in (4, 5) or b["role"] != 3:
        return False
    if not a.get("kind") or not b.get("kind") or "width" not in a:
        return False
    from creator_base.connectors import shaft_compatible

    return shaft_compatible(a, b)


def _mesh_local_boxes(mesh: TriangleMesh, c_mm: np.ndarray, obb_off: np.ndarray, bbox: np.ndarray):
    """Build canonical centroid-centered local collision boxes from a real TriangleMesh."""
    if mesh.collision_boxes is not None:
        return [
            (
                (np.asarray(bc, dtype=np.float32) - c_mm).astype(np.float32),
                np.asarray(bsz, dtype=np.float32).copy(),
                np.asarray(brot, dtype=np.float32).copy(),
            )
            for bc, bsz, brot in mesh.collision_boxes
        ]
    return [(obb_off.copy(), bbox.copy(), np.eye(3, dtype=np.float32))]


@dataclass
class Stage1PartBank:
    """Offline pre-encoded open-vocabulary part bank for zero-drift, fast Stage 1 training."""

    part_ids: list[str]
    e_vocab: torch.Tensor              # [V, 448] float32 CPU
    entries: list[dict[str, Any]]      # per-part port_pos_mm, port_normal, port_type_logits, port_feat, ...

    def __post_init__(self) -> None:
        self.part_to_idx: dict[str, int] = {pid: i for i, pid in enumerate(self.part_ids)}

    def __len__(self) -> int:
        return len(self.part_ids)

    def __contains__(self, part_id: str) -> bool:
        return part_id.lower() in self.part_to_idx

    def get(self, part_id: str) -> dict[str, Any]:
        return self.entries[self.part_to_idx[part_id.lower()]]

    def index_of(self, part_id: str) -> int:
        return self.part_to_idx[part_id.lower()]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "part_ids": self.part_ids,
                "e_vocab": self.e_vocab.detach().cpu(),
                "entries": self.entries,
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path) -> Stage1PartBank:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            part_ids=[str(x) for x in raw["part_ids"]],
            e_vocab=raw["e_vocab"].float().cpu(),
            entries=list(raw["entries"]),
        )

    @torch.no_grad()
    def to_dynamic_vocab(
        self,
        encoder: Mesh2Token,
        device: str | torch.device = "cpu",
        part_ids: Sequence[str] | None = None,
        *,
        ldraw_dir: str | Path | None = None,
        connector: Any | None = None,
    ) -> DynamicPartVocab:
        """Materialize a DynamicPartVocab from the Stage 1 part bank.

        When `ldraw_dir` is provided, restores real `TriangleMesh` geometry and unbounded real
        ports (via `connector` / `Pilot` if supplied, otherwise unbounded LDraw anchors) so
        closed-loop rollout runs full fine-grained mesh + connector physics verification.
        """
        dev = torch.device(device)
        vocab = DynamicPartVocab(encoder=encoder, device=dev, connector=connector)
        ldraw_root = Path(ldraw_dir) if ldraw_dir is not None else None
        chosen_ids = list(part_ids) if part_ids is not None else self.part_ids

        was_training = encoder.training
        encoder = encoder.to(dev).eval()
        try:
            for pid in chosen_ids:
                key = pid.lower()
                if key not in self.part_to_idx:
                    continue
                src_idx = self.part_to_idx[key]
                rec = self.entries[src_idx]
                idx = len(vocab._entries)
                bbox = np.asarray(rec["bbox_size_mm"], dtype=np.float32)
                c_mm = np.asarray(rec["centroid_mm"], dtype=np.float32)
                obb_off = np.asarray(
                    rec.get("obb_center_offset_mm", np.zeros(3, dtype=np.float32)),
                    dtype=np.float32,
                )
                p_pos = rec["port_pos_mm"].float().cpu()
                p_nrm = rec["port_normal"].float().cpu()
                p_tl = rec["port_type_logits"].float().cpu()
                p_ft = rec["port_feat"].float().cpu()
                e_part = self.e_vocab[src_idx].float().cpu()

                mesh: TriangleMesh | None = None
                local_boxes = [(obb_off.copy(), bbox.copy(), np.eye(3, dtype=np.float32))]
                ports: list[dict[str, Any]] = []

                if ldraw_root is not None:
                    dat_path = _resolve_part_dat_path(key, ldraw_root)
                    if dat_path is not None:
                        try:
                            mesh = load_mesh(
                                dat_path,
                                ldraw_search_dirs=[ldraw_root],
                                strict=(connector is not None),
                            )
                            # Keep geometry in the same centroid frame as the training bank.
                            obb_off = (mesh.bbox_center - c_mm).astype(np.float32)
                            local_boxes = _mesh_local_boxes(mesh, c_mm, obb_off, bbox)
                            upgrade = None
                            if connector is not None:
                                cached = rec.get("pilot_ports")
                                if cached:
                                    ports = [dict(port) for port in cached]
                                else:
                                    ports = _pilot_ports(connector, mesh, c_mm)
                                    if ports:
                                        upgrade = (
                                            np.stack([port["point"] for port in ports]),
                                            np.stack([port["normal"] for port in ports]),
                                        )
                            elif rec.get("ports_source", "parts_cache") == "parts_cache":
                                full_anc = extract_ldraw_part_anchors(
                                    dat_path, ldraw_search_dirs=[ldraw_root], mesh=mesh, num_anchors=None,
                                )
                                valid = np.flatnonzero(full_anc.valid_mask)
                                if len(valid):
                                    pp_exp, pn_exp, _ = _expand_ldraw_axial_anchors(
                                        (full_anc.pos_mm[valid] + (full_anc.centroid_mm - c_mm)).astype(np.float32),
                                        full_anc.normal[valid].astype(np.float32),
                                        full_anc.role_ids[valid].astype(np.int64),
                                    )
                                    upgrade = (pp_exp, pn_exp)
                            if upgrade is not None:
                                # Legacy banks may need new port features. Always retain e_vocab.
                                sampled = sample_part_surface(
                                    mesh,
                                    num_points=encoder.cfg.num_surface_points,
                                    uniform_ratio=encoder.cfg.uniform_ratio,
                                    physical_scale_mm=encoder.cfg.physical_scale_mm,
                                    seed=42,
                                )
                                out = encoder(
                                    torch.from_numpy(sampled.points).unsqueeze(0).to(dev),
                                    torch.from_numpy(sampled.global_feat).unsqueeze(0).to(dev),
                                )
                                pp, pn = upgrade
                                pq = encoder.query_ports(
                                    out,
                                    torch.as_tensor(pp, dtype=torch.float32, device=dev)[None],
                                    torch.as_tensor(pn, dtype=torch.float32, device=dev)[None],
                                )
                                p_pos = pq.anchor_pos_mm[0].detach().float().cpu()
                                p_nrm = pq.anchor_normal[0].detach().float().cpu()
                                p_tl = pq.anchor_type_logits[0].detach().float().cpu()
                                p_ft = pq.anchor_feat[0].detach().float().cpu()
                            for ip, port in enumerate(ports):
                                port["role_logits"] = p_tl[ip].numpy()
                                port["port_feat"] = p_ft[ip].numpy()
                        except (ValueError, OSError):
                            mesh = None

                entry = VocabPartEntry(
                    part_id=key,
                    vocab_index=idx,
                    e_part=e_part,
                    anchor_pos_mm=p_pos,
                    anchor_normal=p_nrm,
                    anchor_type_logits=p_tl,
                    anchor_feat=p_ft,
                    bbox_size_mm=bbox,
                    centroid_mm=c_mm,
                    obb_center_offset_mm=obb_off,
                    collision_boxes_local=local_boxes,
                    mesh=mesh,
                    is_folded=False,
                    ports=ports,
                    port_pos_mm=p_pos,
                    port_normal=p_nrm,
                    port_type_logits=p_tl,
                    port_feat=p_ft,
                )
                vocab._entries.append(entry)
                vocab._id_to_idx[key] = idx
        finally:
            if was_training:
                encoder.train()
        vocab._e_vocab_cache = None
        return vocab


@torch.no_grad()
def build_stage1_part_bank(
    parts_cache_path: str | Path,
    encoder: Mesh2Token,
    device: str = "cpu",
    batch_size: int = 32,
    *,
    ldraw_dir: str | Path | None = None,
    connector: Any | None = None,
) -> Stage1PartBank:
    """Pre-encode all parts in Stage 0B `parts_cache.pt` once via frozen Mesh2Token + query_ports.

    When `ldraw_dir` is provided, extracts unbounded variable-length real ports (using `connector`
    if supplied, otherwise `extract_ldraw_part_anchors(..., num_anchors=None)`) instead of the
    16-slot summary stored in `parts_cache.pt`.
    """
    parts_cache: dict[str, dict[str, Any]] = torch.load(
        parts_cache_path, map_location="cpu", weights_only=False
    )
    dev = torch.device(device)
    ldraw_root = Path(ldraw_dir) if ldraw_dir is not None else None
    was_training = encoder.training
    encoder = encoder.to(dev).eval()

    part_ids = sorted(str(k).lower() for k in parts_cache.keys())
    e_parts: list[torch.Tensor] = []
    entries: list[dict[str, Any]] = []

    try:
        for start in range(0, len(part_ids), max(1, int(batch_size))):
            chunk_ids = part_ids[start : start + max(1, int(batch_size))]
            pts = torch.from_numpy(
                np.stack(
                    [np.asarray(parts_cache[pid]["points_v1"], dtype=np.float32) for pid in chunk_ids]
                )
            ).to(dev)
            gf = torch.from_numpy(
                np.stack(
                    [np.asarray(parts_cache[pid]["global_feat"], dtype=np.float32) for pid in chunk_ids]
                )
            ).to(dev)
            out = encoder(pts, gf)

            # Fast batched query for parts_cache fallback ports
            a_pos_cached = torch.from_numpy(
                np.stack(
                    [np.asarray(parts_cache[pid]["anchor_pos_mm"], dtype=np.float32) for pid in chunk_ids]
                )
            ).to(dev)
            a_nrm_cached = torch.from_numpy(
                np.stack(
                    [np.asarray(parts_cache[pid]["anchor_normal"], dtype=np.float32) for pid in chunk_ids]
                )
            ).to(dev)
            pq_cached = encoder.query_ports(out, a_pos_cached, a_nrm_cached)

            for bi, pid in enumerate(chunk_ids):
                raw = parts_cache[pid]
                c_mm = np.asarray(raw["centroid_mm"], dtype=np.float32).copy()
                bbox = np.asarray(raw["bbox_size_mm"], dtype=np.float32).copy()
                obb_off = np.asarray(
                    raw.get("obb_center_offset_mm", np.zeros(3, dtype=np.float32)),
                    dtype=np.float32,
                ).copy()
                pilot_ports = []
                ports_source = "parts_cache"
                port_pos_t: torch.Tensor | None = None
                port_nrm_t: torch.Tensor | None = None
                port_tl_t: torch.Tensor | None = None
                port_ft_t: torch.Tensor | None = None
                port_roles_np: np.ndarray | None = None

                if ldraw_root is not None:
                    dat_path = _resolve_part_dat_path(pid, ldraw_root)
                    if dat_path is not None:
                        try:
                            mesh = load_mesh(
                                dat_path,
                                ldraw_search_dirs=[ldraw_root],
                                strict=(connector is not None),
                            )
                            single_out = type(out)(
                                e_part=out.e_part[bi : bi + 1],
                                anchor_pos_mm=out.anchor_pos_mm[bi : bi + 1],
                                anchor_normal=out.anchor_normal[bi : bi + 1],
                                anchor_type_logits=out.anchor_type_logits[bi : bi + 1],
                                anchor_feat=out.anchor_feat[bi : bi + 1],
                                global_latent=out.global_latent[bi : bi + 1],
                                spatial=out.spatial[bi : bi + 1],
                                seed_xyz=out.seed_xyz[bi : bi + 1],
                                anchor_latents=out.anchor_latents[bi : bi + 1],
                            )
                            if connector is not None:
                                det = _pilot_ports(connector, mesh, c_mm)
                                if det:
                                    pp_np = np.stack(
                                        [p["point"] for p in det],
                                        axis=0,
                                    )
                                    pn_np = np.stack(
                                        [np.asarray(p["normal"], dtype=np.float32) for p in det],
                                        axis=0,
                                    )
                                    pq_u = encoder.query_ports(
                                        single_out,
                                        torch.from_numpy(pp_np).unsqueeze(0).to(dev),
                                        torch.from_numpy(pn_np).unsqueeze(0).to(dev),
                                    )
                                    port_pos_t = pq_u.anchor_pos_mm[0].detach().float().cpu()
                                    port_nrm_t = pq_u.anchor_normal[0].detach().float().cpu()
                                    port_tl_t = pq_u.anchor_type_logits[0].detach().float().cpu()
                                    port_ft_t = pq_u.anchor_feat[0].detach().float().cpu()
                                    port_roles_np = np.array(
                                        [_connector_role_to_anchor_role(p["role"]) for p in det],
                                        dtype=np.int64,
                                    )
                                    pilot_ports = det
                                    ports_source = "connector_pilot"
                            else:
                                full_anc = extract_ldraw_part_anchors(
                                    dat_path,
                                    ldraw_search_dirs=[ldraw_root],
                                    mesh=mesh,
                                    num_anchors=None,
                                )
                                v_idx = np.flatnonzero(full_anc.valid_mask)
                                if len(v_idx) > 0:
                                    # Re-align to parts_cache centroid_mm for exact coordinate continuity
                                    delta_c = (full_anc.centroid_mm - c_mm).astype(np.float32)
                                    pp_np, pn_np, roles_np = _expand_ldraw_axial_anchors(
                                        (full_anc.pos_mm[v_idx] + delta_c).astype(np.float32),
                                        full_anc.normal[v_idx].astype(np.float32),
                                        full_anc.role_ids[v_idx].astype(np.int64),
                                    )
                                    pq_u = encoder.query_ports(
                                        single_out,
                                        torch.from_numpy(pp_np).unsqueeze(0).to(dev),
                                        torch.from_numpy(pn_np).unsqueeze(0).to(dev),
                                    )
                                    port_pos_t = pq_u.anchor_pos_mm[0].detach().float().cpu()
                                    port_nrm_t = pq_u.anchor_normal[0].detach().float().cpu()
                                    port_tl_t = pq_u.anchor_type_logits[0].detach().float().cpu()
                                    port_ft_t = pq_u.anchor_feat[0].detach().float().cpu()
                                    port_roles_np = roles_np
                                    ports_source = "ldraw_unbounded"
                        except (ValueError, OSError):
                            pass

                if port_pos_t is None:
                    valid = np.asarray(raw["anchor_valid"], dtype=bool)
                    valid_idx = np.flatnonzero(valid)
                    if len(valid_idx) == 0:
                        valid_idx = np.array([0], dtype=np.int64)
                    vi_t = torch.from_numpy(valid_idx).long().to(dev)
                    port_pos_t = pq_cached.anchor_pos_mm[bi, vi_t].detach().float().cpu()
                    port_nrm_t = pq_cached.anchor_normal[bi, vi_t].detach().float().cpu()
                    port_tl_t = pq_cached.anchor_type_logits[bi, vi_t].detach().float().cpu()
                    port_ft_t = pq_cached.anchor_feat[bi, vi_t].detach().float().cpu()
                    port_roles_np = np.asarray(raw["anchor_type"], dtype=np.int64)[valid_idx].copy()

                e_parts.append(out.e_part[bi].detach().float().cpu())
                entries.append(
                    {
                        "part_id": pid,
                        "port_pos_mm": port_pos_t,
                        "port_normal": port_nrm_t,
                        "port_type_logits": port_tl_t,
                        "port_feat": port_ft_t,
                        "port_roles": port_roles_np,
                        "centroid_mm": c_mm,
                        "bbox_size_mm": bbox,
                        "obb_center_offset_mm": obb_off,
                        "ports_source": ports_source,
                        "pilot_ports": pilot_ports,
                    }
                )
    finally:
        if was_training:
            encoder.train()

    e_vocab = (
        torch.stack(e_parts, dim=0)
        if e_parts
        else torch.empty(0, encoder.cfg.d_vocab, dtype=torch.float32)
    )
    return Stage1PartBank(part_ids=part_ids, e_vocab=e_vocab, entries=entries)


def _roundtrip_pose_error(
    parent_pos_mm: np.ndarray,
    parent_quat_xyzw: np.ndarray,
    parent_anchor_pos_mm: np.ndarray,
    parent_anchor_normal: np.ndarray,
    child_pos_mm: np.ndarray,
    child_quat_xyzw: np.ndarray,
    child_anchor_pos_mm: np.ndarray,
    child_anchor_normal: np.ndarray,
    max_delta_mm: float = 2.0,
) -> tuple[float, float]:
    """Compute world-space `(rot_err_deg, pos_err_mm)` after inverse->forward contact-manifold round-trip."""
    cs, delta = world_pose_to_contact_manifold(
        parent_pos_mm=parent_pos_mm,
        parent_quat_xyzw=parent_quat_xyzw,
        parent_anchor_pos_mm=parent_anchor_pos_mm,
        parent_anchor_normal=parent_anchor_normal,
        child_pos_mm=child_pos_mm,
        child_quat_xyzw=child_quat_xyzw,
        child_anchor_pos_mm=child_anchor_pos_mm,
        child_anchor_normal=child_anchor_normal,
    )
    delta_c = np.clip(delta, -float(max_delta_mm), float(max_delta_mm)).astype(np.float32)
    pw_rt, qw_rt, _ = contact_manifold_to_world_pose(
        parent_pos_mm=parent_pos_mm,
        parent_quat_xyzw=parent_quat_xyzw,
        parent_anchor_pos_mm=parent_anchor_pos_mm,
        parent_anchor_normal=parent_anchor_normal,
        child_anchor_pos_mm=child_anchor_pos_mm,
        child_anchor_normal=child_anchor_normal,
        cos_theta=float(cs[0]),
        sin_theta=float(cs[1]),
        delta_mm=delta_c,
    )
    rot_err = _rot_err_deg(qw_rt, child_quat_xyzw)
    pos_err = float(np.linalg.norm(pw_rt - np.asarray(child_pos_mm, dtype=np.float32)))
    return rot_err, pos_err


def _match_bank_contact_pair(
    parent_pos_mm: np.ndarray,
    parent_quat_xyzw: np.ndarray,
    parent_entry: dict[str, Any],
    child_pos_mm: np.ndarray,
    child_quat_xyzw: np.ndarray,
    child_entry: dict[str, Any],
    dist_tol_mm: float = 1.5,
    normal_dot_max: float = -0.85,
    require_opposing: bool = False,
    select_min_pose_error: bool = False,
    max_delta_mm: float = 2.0,
) -> tuple[int, int, float] | None:
    """Find best physically mating (parent_port_idx, child_port_idx, dist_mm) in pre-encoded bank."""
    p_loc = parent_entry["port_pos_mm"].numpy().astype(np.float64)
    p_nrm = parent_entry["port_normal"].numpy().astype(np.float64)
    p_roles = np.asarray(parent_entry["port_roles"], dtype=np.int64)
    c_loc = child_entry["port_pos_mm"].numpy().astype(np.float64)
    c_nrm = child_entry["port_normal"].numpy().astype(np.float64)
    c_roles = np.asarray(child_entry["port_roles"], dtype=np.int64)
    if len(p_loc) == 0 or len(c_loc) == 0:
        return None

    ra = quat_to_rotmat_np(parent_quat_xyzw).astype(np.float64)
    rb = quat_to_rotmat_np(child_quat_xyzw).astype(np.float64)
    pw = p_loc @ ra.T + np.asarray(parent_pos_mm, dtype=np.float64)[None, :]
    cw = c_loc @ rb.T + np.asarray(child_pos_mm, dtype=np.float64)[None, :]
    nw_a = p_nrm @ ra.T
    nw_b = c_nrm @ rb.T

    dist = np.linalg.norm(pw[:, None, :] - cw[None, :, :], axis=-1)
    dot = nw_a @ nw_b.T

    p_ports = parent_entry.get("pilot_ports")
    c_ports = child_entry.get("pilot_ports")
    # Check profiles only for nearby candidates, especially on large plates.
    opposing = (dist <= dist_tol_mm) & (dot <= normal_dot_max)
    coaxial_opp = (dist <= 2.0) & (dot <= -0.90)
    coaxial_any = (dist <= 2.0) & (np.abs(dot) >= 0.90)
    coaxial = coaxial_opp if require_opposing else coaxial_any

    candidates: list[tuple[int, int, float, bool]] = []
    for ia, ib in zip(*np.nonzero(opposing | coaxial)):
        roles = (int(p_roles[ia]), int(c_roles[ib]))
        if p_ports and c_ports:
            pa, cb = p_ports[ia], c_ports[ib]
            if not _pilot_pair_allowed(pa, cb):
                continue
            allow_coaxial = pa["role"] == 3 or cb["role"] == 3
        else:
            if roles not in COMPATIBLE_ROLE_PAIRS:
                continue
            allow_coaxial = all(role in (1, 2) for role in roles)
        if opposing[ia, ib] or (allow_coaxial and coaxial[ia, ib]):
            is_opp = bool(dot[ia, ib] <= normal_dot_max)
            candidates.append((int(ia), int(ib), float(dist[ia, ib]), is_opp))

    if not candidates:
        return None
    if len(candidates) == 1 or not select_min_pose_error:
        best_ia, best_ib, best_d, _ = min(candidates, key=lambda c: (0 if c[3] else 1, c[2]))
        return (best_ia, best_ib, best_d)

    best_cand = None
    best_rank = None
    for ia, ib, d, is_opp in candidates:
        rot_err, pos_err = _roundtrip_pose_error(
            parent_pos_mm=parent_pos_mm,
            parent_quat_xyzw=parent_quat_xyzw,
            parent_anchor_pos_mm=p_loc[ia].astype(np.float32),
            parent_anchor_normal=p_nrm[ia].astype(np.float32),
            child_pos_mm=child_pos_mm,
            child_quat_xyzw=child_quat_xyzw,
            child_anchor_pos_mm=c_loc[ib].astype(np.float32),
            child_anchor_normal=c_nrm[ib].astype(np.float32),
            max_delta_mm=max_delta_mm,
        )
        rank = (
            0 if is_opp else 1,
            round(rot_err, 2),
            round(pos_err, 3),
            round(d, 4),
            ia,
            ib,
        )
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_cand = (ia, ib, d)
    return best_cand


def _parse_omr_placed_sequence(
    omr_path: Path,
    part_bank: Stage1PartBank,
) -> tuple[list[dict[str, Any]], str]:
    """Parse an OMR file into canonical ground-shifted world-space part sequence + content hash."""
    raw_insts = parse_ldraw_assembly(omr_path)
    if len(raw_insts) < 2:
        return [], ""
    content_hash = _assembly_content_hash(raw_insts)

    body_colors = Counter(
        inst.color_id
        for inst in raw_insts
        if inst.color_id not in (16, 24)
        and inst.color_id not in _LDRAW_CARBON_STRUCTURAL
        and inst.color_id not in _LDRAW_GLASS
        and inst.color_id not in _LDRAW_HEADLIGHT
        and inst.color_id not in _LDRAW_TAILLIGHT
        and inst.color_id not in _LDRAW_INTERIOR
    )
    top_colors = [c for c, _ in body_colors.most_common(2)]
    primary_c = top_colors[0] if len(top_colors) >= 1 else None
    secondary_c = top_colors[1] if len(top_colors) >= 2 else None

    placed: list[dict[str, Any]] = []
    for i, inst in enumerate(raw_insts):
        pid = inst.part_id.lower()
        if pid not in part_bank:
            continue
        vidx = part_bank.index_of(pid)
        entry = part_bank.entries[vidx]
        pos_w = (inst.rotation @ entry["centroid_mm"] + inst.translation_mm).astype(np.float32)
        quat_w = rotmat_to_quat_np(inst.rotation).astype(np.float32)
        c_role = ldraw_color_to_semantic_role(inst.color_id, primary_c, secondary_c)
        placed.append(
            {
                "vocab_idx": vidx,
                "part_id": pid,
                "pos_mm": pos_w,
                "quat_xyzw": quat_w,
                "bbox_size_mm": entry["bbox_size_mm"],
                "color_role": int(c_role),
                "step_index": int(inst.step_index),
                "order": i,
            }
        )

    if len(placed) < 2:
        return [], content_hash

    # Shift entire assembly so lowest bounding extent sits cleanly on y=0 ground plane
    y_min = min(
        float(p["pos_mm"][1] - 0.5 * float(np.linalg.norm(p["bbox_size_mm"]))) for p in placed
    )
    shift = np.array([0.0, -y_min, 0.0], dtype=np.float32)
    for p in placed:
        p["pos_mm"] = p["pos_mm"] + shift
    return placed, content_hash


def _extract_assembly_stage1_steps(
    set_id: str,
    omr_path: Path,
    part_bank: Stage1PartBank,
    *,
    max_steps_per_set: int = 128,
    max_prior_parts: int = 96,
    max_delta_mm: float = 2.0,
    dist_tol_mm: float = 1.5,
) -> tuple[list[dict[str, Any]], str]:
    """Parse one OMR assembly into chronological Stage 1 ADD step records + content hash."""
    placed, content_hash = _parse_omr_placed_sequence(omr_path, part_bank)
    if len(placed) < 2:
        return [], content_hash

    records: list[dict[str, Any]] = []
    built: list[dict[str, Any]] = [placed[0]]

    for idx in range(1, len(placed)):
        child = placed[idx]
        c_entry = part_bank.entries[child["vocab_idx"]]
        window = built[-max_prior_parts:]

        # Find best physically mating parent in recent prior assembly (prefer minimal pose
        # reconstruction error, then smallest port distance, then most recent on tie).
        # Bidirectional axial twins guarantee opposing normals without losing Technic samples.
        best_parent_j: int | None = None
        best_pair: tuple[int, int] | None = None
        best_parent_rank: tuple[float, float, float] | None = None
        for j in range(len(window) - 1, -1, -1):
            cand_p = window[j]
            # Fast sphere pre-filter before port pairwise check
            rad_sum = 0.5 * (
                float(np.linalg.norm(cand_p["bbox_size_mm"]))
                + float(np.linalg.norm(child["bbox_size_mm"]))
            ) + 4.0
            if float(np.linalg.norm(cand_p["pos_mm"] - child["pos_mm"])) > rad_sum:
                continue
            cand_p_entry = part_bank.entries[cand_p["vocab_idx"]]
            m = _match_bank_contact_pair(
                cand_p["pos_mm"],
                cand_p["quat_xyzw"],
                cand_p_entry,
                child["pos_mm"],
                child["quat_xyzw"],
                c_entry,
                dist_tol_mm=dist_tol_mm,
                require_opposing=True,
                select_min_pose_error=True,
                max_delta_mm=max_delta_mm,
            )
            if m is not None:
                rot_err, pos_err = _roundtrip_pose_error(
                    parent_pos_mm=cand_p["pos_mm"],
                    parent_quat_xyzw=cand_p["quat_xyzw"],
                    parent_anchor_pos_mm=cand_p_entry["port_pos_mm"][m[0]].numpy(),
                    parent_anchor_normal=cand_p_entry["port_normal"][m[0]].numpy(),
                    child_pos_mm=child["pos_mm"],
                    child_quat_xyzw=child["quat_xyzw"],
                    child_anchor_pos_mm=c_entry["port_pos_mm"][m[1]].numpy(),
                    child_anchor_normal=c_entry["port_normal"][m[1]].numpy(),
                    max_delta_mm=max_delta_mm,
                )
                p_rank = (round(rot_err, 1), round(pos_err, 2), round(m[2], 4))
                if best_parent_rank is None or p_rank < best_parent_rank:
                    best_parent_rank = p_rank
                    best_parent_j = j
                    best_pair = (m[0], m[1])

        if best_parent_j is not None and best_pair is not None:
            parent = window[best_parent_j]
            p_entry = part_bank.entries[parent["vocab_idx"]]
            pa_idx, cb_idx = best_pair
            pa_nrm_local = p_entry["port_normal"][pa_idx].numpy()
            cb_nrm_local = c_entry["port_normal"][cb_idx].numpy()
            world_dot = float(
                (quat_to_rotmat_np(parent["quat_xyzw"]) @ pa_nrm_local)
                @ (quat_to_rotmat_np(child["quat_xyzw"]) @ cb_nrm_local)
            )
            target_cs, target_delta = world_pose_to_contact_manifold(
                parent_pos_mm=parent["pos_mm"],
                parent_quat_xyzw=parent["quat_xyzw"],
                parent_anchor_pos_mm=p_entry["port_pos_mm"][pa_idx].numpy(),
                parent_anchor_normal=pa_nrm_local,
                child_pos_mm=child["pos_mm"],
                child_quat_xyzw=child["quat_xyzw"],
                child_anchor_pos_mm=c_entry["port_pos_mm"][cb_idx].numpy(),
                child_anchor_normal=cb_nrm_local,
            )
            target_delta = np.clip(
                target_delta, -float(max_delta_mm), float(max_delta_mm)
            ).astype(np.float32)

            # MTP k=2 lookahead targets from next 2 placed parts in this assembly
            nxt1 = placed[idx + 1] if idx + 1 < len(placed) else child
            nxt2 = placed[idx + 2] if idx + 2 < len(placed) else nxt1
            records.append(
                {
                    "set_id": set_id,
                    "prior_vocab_idx": np.array([p["vocab_idx"] for p in window], dtype=np.int64),
                    "prior_pos_mm": np.stack([p["pos_mm"] for p in window], axis=0).astype(np.float32),
                    "prior_quat_xyzw": np.stack([p["quat_xyzw"] for p in window], axis=0).astype(
                        np.float32
                    ),
                    "prior_color_role": np.array(
                        [p["color_role"] for p in window], dtype=np.int64
                    ),
                    "prior_step": np.array([p["step_index"] for p in window], dtype=np.int64),
                    "focus_idx_in_prior": int(best_parent_j),
                    "child_vocab_idx": int(child["vocab_idx"]),
                    "child_pos_mm": child["pos_mm"].astype(np.float32),
                    "child_quat_xyzw": child["quat_xyzw"].astype(np.float32),
                    "child_color_role": int(child["color_role"]),
                    "child_step": int(child["step_index"]),
                    "parent_port_idx": int(pa_idx),
                    "child_port_idx": int(cb_idx),
                    "world_normal_dot": world_dot,
                    "target_cos_sin": target_cs.astype(np.float32),
                    "target_delta_mm": target_delta,
                    "mtp_ops": np.array([0, 0], dtype=np.int64),
                    "mtp_colors": np.array(
                        [nxt1["color_role"], nxt2["color_role"]], dtype=np.int64
                    ),
                    "mtp_vocab": np.array([nxt1["vocab_idx"], nxt2["vocab_idx"]], dtype=np.int64),
                }
            )
        built.append(child)
        if len(records) >= max_steps_per_set:
            break

    return records, content_hash


def _load_stage0b_set_splits(meta_path: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Load Stage 0B train/val/test set splits from `metadata.json` (`set_ids`) or `stage0b_meta.json` (`set_splits`)."""
    with open(meta_path, "r", encoding="utf-8") as f:
        s0b_meta = json.load(f)
    if not isinstance(s0b_meta, dict):
        raise ValueError(f"Stage 0B metadata must be a JSON object: {meta_path}")
    raw_splits = s0b_meta.get("set_ids")
    if not isinstance(raw_splits, dict):
        raw_splits = s0b_meta.get("set_splits")
    if not isinstance(raw_splits, dict):
        raise ValueError(
            f"Stage 0B metadata {meta_path} missing 'set_ids' / 'set_splits' dictionary; "
            "refusing to silently re-split datasets."
        )

    predefined: dict[str, str] = {}
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for split_name in ("train", "val", "test"):
        entries = raw_splits.get(split_name, [])
        if not isinstance(entries, list):
            continue
        for sid in entries:
            key = ZeroLeakageFilter.set_key(str(sid))
            if key in predefined and predefined[key] != split_name:
                raise ValueError(
                    f"Stage 0B metadata {meta_path} assigns set '{key}' to multiple splits "
                    f"({predefined[key]} vs {split_name})."
                )
            predefined[key] = split_name
            by_split[split_name].add(key)

    if not predefined:
        raise ValueError(
            f"Stage 0B metadata {meta_path} contained 0 train/val/test sets; "
            "refusing to silently fall back to random re-splitting."
        )
    return predefined, by_split


def _normal_alignment_audit(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure tilt the opposing-normal pose head cannot express. Never filter records."""
    dots = np.asarray([x["world_normal_dot"] for x in steps], dtype=np.float64)
    if not np.isfinite(dots).all():
        raise ValueError("Non-finite world normal dot in Stage 1 labels")
    tilt = np.degrees(np.arccos(np.clip(-dots, -1.0, 1.0)))
    return {
        "count": len(steps),
        "p95_deg": float(np.percentile(tilt, 95)) if len(steps) else None,
        "max_deg": float(tilt.max()) if len(steps) else None,
        "over_1_deg": int((tilt > 1).sum()),
        "over_5_deg": int((tilt > 5).sum()),
        "over_90_deg": int((tilt > 90).sum()),
    }


def prepare_stage1_dataset(
    omr_dir: str | Path,
    parts_cache_path: str | Path,
    stage0b_ckpt: str | Path | None,
    out_dir: str | Path,
    *,
    encoder: Mesh2Token | None = None,
    splits_lock_path: str | Path | None = None,
    stage0b_meta_path: str | Path | None = None,
    ldraw_dir: str | Path | None = None,
    connector: Any | None = None,
    allow_unassigned_sets: bool = False,
    filter_l0_physics: bool = False,
    device: str = "cpu",
    max_sets: int | None = None,
    max_steps_per_set: int = 128,
    max_prior_parts: int = 96,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build leak-free Stage 1 pre-encoded part bank & chronological OMR assembly step caches.

    Strictly inherits Stage 0B's `metadata.json` (`set_ids`) or `stage0b_meta.json` (`set_splits`)
    whenever present so Stage 0B blind val/test sets NEVER leak into Stage 1 training.
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1) Build pre-encoded Stage 1 part bank from frozen Stage 0B Mesh2Token
    if encoder is None:
        encoder = Mesh2Token()
    if stage0b_ckpt is not None:
        raw = torch.load(stage0b_ckpt, map_location="cpu", weights_only=False)
        sd = raw.get("mesh2token", raw.get("encoder", raw.get("model", raw))) if isinstance(raw, dict) else raw
        if isinstance(sd, dict) and any(k.startswith("mesh2token.") for k in sd):
            sd = {k[len("mesh2token.") :]: v for k, v in sd.items() if k.startswith("mesh2token.")}
        encoder.load_state_dict(sd, strict=False)

    part_bank = build_stage1_part_bank(
        parts_cache_path,
        encoder,
        device=device,
        ldraw_dir=ldraw_dir,
        connector=connector,
    )
    part_bank.save(out_root / "part_bank.pt")

    # 2) Zero-leakage filter & strict Stage 0B split inheritance (auto-detect metadata.json / stage0b_meta.json)
    zl_filter = (
        ZeroLeakageFilter.from_lock_file(splits_lock_path) if splits_lock_path is not None else None
    )
    meta_resolved: Path | None = None
    if stage0b_meta_path is not None:
        meta_resolved = Path(stage0b_meta_path)
        if not meta_resolved.is_file():
            raise FileNotFoundError(f"Explicitly provided stage0b_meta_path not found: {meta_resolved}")
    else:
        cache_dir = Path(parts_cache_path).parent
        for cand_name in ("metadata.json", "stage0b_meta.json"):
            cand = cache_dir / cand_name
            if cand.is_file():
                meta_resolved = cand
                break

    predefined_set_split: dict[str, str] = {}
    s0b_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    if meta_resolved is not None:
        predefined_set_split, s0b_by_split = _load_stage0b_set_splits(meta_resolved)

    omr_root = Path(omr_dir)
    omr_files = sorted(
        p for p in omr_root.rglob("*") if p.is_file() and p.suffix.lower() in (".ldr", ".mpd")
    )
    if max_sets is not None:
        omr_files = omr_files[: int(max_sets)]

    seen_hashes: set[str] = set()
    set_to_records: dict[str, list[dict[str, Any]]] = {}
    skipped_leakage = 0
    skipped_dup = 0
    skipped_empty = 0

    for omr_path in omr_files:
        sid = ZeroLeakageFilter.set_key(omr_path.name)
        if zl_filter is not None and not zl_filter.is_omr_set_allowed(sid):
            skipped_leakage += 1
            continue
        if sid in set_to_records:
            skipped_dup += 1
            continue
        recs, chash = _extract_assembly_stage1_steps(
            sid,
            omr_path,
            part_bank,
            max_steps_per_set=max_steps_per_set,
            max_prior_parts=max_prior_parts,
        )
        if not recs:
            skipped_empty += 1
            continue
        if chash and chash in seen_hashes:
            skipped_dup += 1
            continue
        if chash:
            seen_hashes.add(chash)
        set_to_records[sid] = recs

    # 3) Partition sets strictly disjointly (pinning Stage 0B train/val/test assignments)
    rng = np.random.default_rng(seed)
    split_sets: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    inherited_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    unassigned: list[str] = []
    for sid in sorted(set_to_records.keys()):
        if sid in predefined_set_split:
            sp = predefined_set_split[sid]
            split_sets[sp].append(sid)
            inherited_counts[sp] += 1
        else:
            unassigned.append(sid)

    unassigned_skipped: list[str] = []
    unassigned_added: list[str] = []
    if unassigned:
        if predefined_set_split and not allow_unassigned_sets:
            # Strict inheritance: skip sets absent from Stage 0B splits unless explicitly opted in
            unassigned_skipped = list(unassigned)
        else:
            unassigned_added = list(unassigned)
            order = rng.permutation(len(unassigned))
            n_u = len(unassigned)
            n_test = int(round(n_u * float(test_fraction))) if n_u >= 3 else 0
            n_val = int(round(n_u * float(val_fraction))) if n_u >= 2 else 0
            if n_u >= 2 and n_val == 0 and val_fraction > 0:
                n_val = 1
            if n_u >= 3 and n_test == 0 and test_fraction > 0:
                n_test = 1
            if n_val + n_test >= n_u:
                n_test = max(0, min(n_test, n_u - 2))
                n_val = max(0, min(n_val, n_u - 1 - n_test))
            for idx_pos, o_i in enumerate(order):
                sid = unassigned[int(o_i)]
                if idx_pos < n_test:
                    split_sets["test"].append(sid)
                elif idx_pos < n_test + n_val:
                    split_sets["val"].append(sid)
                else:
                    split_sets["train"].append(sid)

    for k in split_sets:
        split_sets[k] = sorted(split_sets[k])

    tr_s, va_s, te_s = set(split_sets["train"]), set(split_sets["val"]), set(split_sets["test"])
    overlap_audit = {
        "train_val": len(tr_s & va_s),
        "train_test": len(tr_s & te_s),
        "val_test": len(va_s & te_s),
    }
    assert overlap_audit == {"train_val": 0, "train_test": 0, "val_test": 0}

    leaked_from_s0b_eval = len(tr_s & (s0b_by_split["val"] | s0b_by_split["test"]))
    assert leaked_from_s0b_eval == 0, (
        f"CRITICAL: {leaked_from_s0b_eval} Stage 0B val/test sets leaked into Stage 1 train!"
    )

    present_all = set(set_to_records.keys())
    inheritance_audit = {
        "source_meta_path": str(meta_resolved) if meta_resolved is not None else None,
        "stage0b_set_counts": {k: len(v) for k, v in s0b_by_split.items()},
        "inherited_set_counts": inherited_counts,
        "missing_from_omr_counts": {
            k: len(v - present_all) for k, v in s0b_by_split.items()
        },
        "unassigned_sets_skipped_count": len(unassigned_skipped),
        "unassigned_sets_added_count": len(unassigned_added),
        "leaked_stage0b_val_or_test_into_train": leaked_from_s0b_eval,
    }

    l0_physics_audit: dict[str, Any] | None = None
    l0_vocab: DynamicPartVocab | None = None
    l0_verifier: PhysicsVerifier | None = None
    if filter_l0_physics:
        l0_vocab = part_bank.to_dynamic_vocab(
            encoder, device=device, ldraw_dir=ldraw_dir, connector=connector
        )
        l0_verifier = PhysicsVerifier()
        if connector is not None:
            l0_verifier.bind_connector_vocab(l0_vocab)
        l0_physics_audit = {}

    step_counts: dict[str, int] = {}
    normal_alignment = {}
    for split_name, sids in split_sets.items():
        steps = [rec for sid in sids for rec in set_to_records[sid]]
        if filter_l0_physics and l0_vocab is not None and l0_verifier is not None:
            steps, sp_audit = filter_steps_l0_physics(
                steps,
                part_bank,
                l0_vocab,
                l0_verifier,
                filter_failures=(split_name == "train"),
            )
            assert l0_physics_audit is not None
            l0_physics_audit[split_name] = sp_audit
        normal_alignment[split_name] = _normal_alignment_audit(steps)
        torch.save(steps, out_root / f"steps_{split_name}.pt")
        step_counts[split_name] = len(steps)

    port_counts = [int(e["port_pos_mm"].shape[0]) for e in part_bank.entries]
    meta = {
        "num_parts_in_bank": len(part_bank),
        "max_ports_per_part": max(port_counts) if port_counts else 0,
        "mean_ports_per_part": float(np.mean(port_counts)) if port_counts else 0.0,
        "set_counts": {k: len(v) for k, v in split_sets.items()},
        "step_counts": step_counts,
        "normal_alignment_audit": normal_alignment,
        "set_overlap_audit": overlap_audit,
        "stage0b_inheritance_audit": inheritance_audit,
        "l0_physics_audit": l0_physics_audit,
        "set_ids": split_sets,
        "set_splits": split_sets,
        "audit_counts": {
            "skipped_leakage": skipped_leakage,
            "skipped_duplicate": skipped_dup,
            "skipped_empty": skipped_empty,
            "skipped_unassigned": len(unassigned_skipped),
        },
    }
    with open(out_root / "stage1_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


_CARDINAL_COS_SIN_NP = np.array(
    [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float32
)
_CARDINAL_COS_TOL = 0.99939  # cos(2.0 deg), exact match to ContactManifoldHead & losses.py


def _cardinal_snap_for_target(cs: np.ndarray) -> tuple[int, np.ndarray] | None:
    """Return `(cardinal_idx, cardinal_cs)` if `cs` falls in `angle_mode_ce`'s 2-deg bucket."""
    v = np.asarray(cs, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n <= 1e-8:
        return None
    dots = _CARDINAL_COS_SIN_NP.astype(np.float64) @ (v / n)
    best_idx = int(np.argmax(dots))
    if float(dots[best_idx]) >= _CARDINAL_COS_TOL:
        return best_idx, _CARDINAL_COS_SIN_NP[best_idx].copy()
    return None


def filter_steps_l0_physics(
    steps: Sequence[dict[str, Any]],
    part_bank: Stage1PartBank,
    vocab: DynamicPartVocab,
    verifier: PhysicsVerifier,
    *,
    filter_failures: bool = True,
    zero_delta_max_mm: float = 0.10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit raw L0 OMR world poses against `PhysicsVerifier` and optionally filter dirty CAD overlaps.

    Use `filter_failures=True` for `train` (preventing imitation of permanently overlapping CAD
    subassemblies such as factory-preassembled minifigure shoulders) and `filter_failures=False`
    for `val`/`test` so benchmarks remain unfiltered while carrying `l0_physics_valid` flags.
    Jointly stamps physically consistent `(target_angle_mode, target_zero_delta)` on L0-valid steps:
      1. Cardinal angle + delta=0 valid (and GT angle + delta=0 valid, ||gt_delta|| <= zero_delta_max_mm)
         -> `(cardinal_idx, 1.0)`
      2. Cardinal angle + gt_delta valid (but delta=0 invalid or ||gt_delta|| > zero_delta_max_mm)
         -> `(cardinal_idx, 0.0)`
      3. Cardinal angle + gt_delta still invalid -> force free angle `(4, 0.0)` so training targets
         never instruct a physically illegal pose combination.
    """
    kept: list[dict[str, Any]] = []
    checked = 0
    passed = 0
    filtered = 0
    skipped_uncheckable = 0
    zero_delta_checked = 0
    zero_delta_valid = 0
    zero_delta_cardinal_rejected = 0
    angle_mode_forced_free = 0
    reasons: Counter[str] = Counter()

    for rec in steps:
        if "child_pos_mm" not in rec or "child_quat_xyzw" not in rec:
            skipped_uncheckable += 1
            kept.append(rec)
            continue
        vidxs = rec["prior_vocab_idx"]
        prior_pids = [part_bank.part_ids[int(v)] for v in vidxs]
        child_pid = part_bank.part_ids[int(rec["child_vocab_idx"])]
        if child_pid not in vocab or any(pid not in vocab for pid in prior_pids):
            skipped_uncheckable += 1
            kept.append(rec)
            continue

        prior_parts: list[AssemblyPartState] = []
        for i, pid in enumerate(prior_pids):
            ve = vocab.get(pid)
            prior_parts.append(
                AssemblyPartState(
                    instance_id=i,
                    part_id=ve.part_id,
                    vocab_index=ve.vocab_index,
                    pos_mm=np.asarray(rec["prior_pos_mm"][i], dtype=np.float32),
                    quat_xyzw=np.asarray(rec["prior_quat_xyzw"][i], dtype=np.float32),
                    bbox_size_mm=ve.bbox_size_mm.copy(),
                    obb_center_offset_mm=ve.obb_center_offset_mm.copy(),
                    collision_boxes_local=ve.collision_boxes_local,
                    color_role=int(rec["prior_color_role"][i]),
                    step_placed=int(rec["prior_step"][i]),
                    grounded=(i == 0),
                )
            )
        cve = vocab.get(child_pid)
        cand = AssemblyPartState(
            instance_id=len(prior_parts),
            part_id=cve.part_id,
            vocab_index=cve.vocab_index,
            pos_mm=np.asarray(rec["child_pos_mm"], dtype=np.float32),
            quat_xyzw=np.asarray(rec["child_quat_xyzw"], dtype=np.float32),
            bbox_size_mm=cve.bbox_size_mm.copy(),
            obb_center_offset_mm=cve.obb_center_offset_mm.copy(),
            collision_boxes_local=cve.collision_boxes_local,
            color_role=int(rec["child_color_role"]),
            step_placed=len(prior_parts),
            grounded=False,
        )
        chk = verifier.check_placement(cand, prior_parts)
        checked += 1
        rec_out = dict(rec)
        rec_out["l0_physics_valid"] = bool(chk.valid)

        # Joint physics verification for (target_angle_mode, target_zero_delta) so the supervised
        # target combination itself is always physically feasible under PhysicsVerifier.
        if (
            chk.valid
            and "focus_idx_in_prior" in rec
            and "parent_port_idx" in rec
            and "child_port_idx" in rec
            and "target_cos_sin" in rec
        ):
            focus_j = int(rec["focus_idx_in_prior"])
            pa_idx = int(rec["parent_port_idx"])
            cb_idx = int(rec["child_port_idx"])
            p_ent = part_bank.entries[int(rec["prior_vocab_idx"][focus_j])]
            c_ent = part_bank.entries[int(rec["child_vocab_idx"])]
            if (
                0 <= focus_j < len(prior_parts)
                and "port_pos_mm" in p_ent
                and "port_pos_mm" in c_ent
                and pa_idx < len(p_ent["port_pos_mm"])
                and cb_idx < len(c_ent["port_pos_mm"])
            ):
                gt_delta_vec = np.asarray(rec.get("target_delta_mm", [0.0, 0.0, 0.0]), dtype=np.float32)
                gt_delta_norm = float(np.linalg.norm(gt_delta_vec.astype(np.float64)))
                pa_pos_np = p_ent["port_pos_mm"][pa_idx].detach().cpu().numpy()
                pa_nrm_np = p_ent["port_normal"][pa_idx].detach().cpu().numpy()
                ca_pos_np = c_ent["port_pos_mm"][cb_idx].detach().cpu().numpy()
                ca_nrm_np = c_ent["port_normal"][cb_idx].detach().cpu().numpy()
                zero_vec = np.zeros(3, dtype=np.float32)

                def _pose_passes(cs_vec: np.ndarray, d_vec: np.ndarray) -> bool:
                    pw_z, qw_z, _ = contact_manifold_to_world_pose(
                        parent_pos_mm=prior_parts[focus_j].pos_mm,
                        parent_quat_xyzw=prior_parts[focus_j].quat_xyzw,
                        parent_anchor_pos_mm=pa_pos_np,
                        parent_anchor_normal=pa_nrm_np,
                        child_anchor_pos_mm=ca_pos_np,
                        child_anchor_normal=ca_nrm_np,
                        cos_theta=float(cs_vec[0]),
                        sin_theta=float(cs_vec[1]),
                        delta_mm=d_vec,
                    )
                    cand_try = AssemblyPartState(
                        instance_id=len(prior_parts),
                        part_id=cve.part_id,
                        vocab_index=cve.vocab_index,
                        pos_mm=pw_z,
                        quat_xyzw=qw_z,
                        bbox_size_mm=cve.bbox_size_mm.copy(),
                        obb_center_offset_mm=cve.obb_center_offset_mm.copy(),
                        collision_boxes_local=cve.collision_boxes_local,
                        color_role=int(rec["child_color_role"]),
                        step_placed=len(prior_parts),
                        grounded=False,
                    )
                    return bool(verifier.check_placement(cand_try, prior_parts).valid)

                cs_gt = np.asarray(rec["target_cos_sin"], dtype=np.float32)
                card_info = _cardinal_snap_for_target(cs_gt)
                small_delta = gt_delta_norm <= float(zero_delta_max_mm)

                if card_info is None:
                    # Genuinely free angle (> 2 deg from any 90-deg cardinal)
                    tgt_angle_mode = 4
                    is_zero_valid = bool(small_delta and _pose_passes(cs_gt, zero_vec))
                else:
                    card_idx, cs_card = card_info
                    gt_zero_ok = bool(small_delta and _pose_passes(cs_gt, zero_vec))
                    card_zero_ok = bool(gt_zero_ok and _pose_passes(cs_card, zero_vec))
                    if card_zero_ok:
                        # (1) Discrete cardinal + zero delta valid
                        tgt_angle_mode = card_idx
                        is_zero_valid = True
                    else:
                        if gt_zero_ok:
                            zero_delta_cardinal_rejected += 1
                        if _pose_passes(cs_card, gt_delta_vec):
                            # (2) Discrete cardinal + real delta valid -> keep cardinal, disallow zeroing
                            tgt_angle_mode = card_idx
                            is_zero_valid = False
                        else:
                            # (3) Discrete cardinal + real delta still invalid -> force free angle & keep delta
                            tgt_angle_mode = 4
                            is_zero_valid = False
                            angle_mode_forced_free += 1

                zero_delta_checked += 1
                if is_zero_valid:
                    zero_delta_valid += 1
                rec_out["target_angle_mode"] = int(tgt_angle_mode)
                rec_out["target_zero_delta"] = 1.0 if is_zero_valid else 0.0

        if chk.valid:
            passed += 1
            kept.append(rec_out)
        else:
            r_key = str(chk.reason).split("(")[0].strip() or "invalid"
            reasons[r_key] += 1
            if filter_failures and chk.colliding_indices:
                filtered += 1
            else:
                kept.append(rec_out)

    audit = {
        "checked": checked,
        "passed": passed,
        "filtered": filtered,
        "skipped_uncheckable": skipped_uncheckable,
        "pass_rate": float(passed) / max(float(checked), 1.0),
        "zero_delta_checked": zero_delta_checked,
        "zero_delta_valid": zero_delta_valid,
        "zero_delta_valid_rate": float(zero_delta_valid) / max(float(zero_delta_checked), 1.0),
        "zero_delta_cardinal_rejected": zero_delta_cardinal_rejected,
        "angle_mode_forced_free": angle_mode_forced_free,
        "failure_reasons": dict(sorted(reasons.items())),
    }
    return kept, audit


class Stage1SequenceDataset(Dataset):
    """Dataset building multiscale 3D assembly context + variable-length real ports + hard negatives."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        *,
        part_bank: Stage1PartBank | None = None,
        max_local_parts: int = 32,
        num_global_blocks: int = 64,
        hard_neg_prob: float = 0.25,
        max_delta_mm: float = 2.0,
        yaw_aug: bool = False,
        seed: int = 42,
    ) -> None:
        root = Path(data_dir)
        self.split = split
        self.part_bank = part_bank if part_bank is not None else Stage1PartBank.load(root / "part_bank.pt")
        self.steps: list[dict[str, Any]] = torch.load(
            root / f"steps_{split}.pt", map_location="cpu", weights_only=False
        )
        self.max_local_parts = int(max_local_parts)
        self.num_global_blocks = int(num_global_blocks)
        self.hard_neg_prob = float(hard_neg_prob)
        self.max_delta_mm = float(max_delta_mm)
        self.yaw_aug = bool(yaw_aug and split == "train")
        self.seed = int(seed)
        self._verifier = PhysicsVerifier()

    def __len__(self) -> int:
        return len(self.steps)

    def _build_prior_states(self, rec: dict[str, Any]) -> list[AssemblyPartState]:
        vidxs = rec["prior_vocab_idx"]
        poss = rec["prior_pos_mm"]
        quats = rec["prior_quat_xyzw"]
        croles = rec["prior_color_role"]
        steps = rec["prior_step"]
        parts: list[AssemblyPartState] = []
        for i in range(len(vidxs)):
            vidx = int(vidxs[i])
            entry = self.part_bank.entries[vidx]
            bbox = entry["bbox_size_mm"]
            obb_off = entry["obb_center_offset_mm"]
            parts.append(
                AssemblyPartState(
                    instance_id=i,
                    part_id=entry["part_id"],
                    vocab_index=vidx,
                    pos_mm=np.asarray(poss[i], dtype=np.float32),
                    quat_xyzw=np.asarray(quats[i], dtype=np.float32),
                    bbox_size_mm=bbox,
                    color_role=int(croles[i]),
                    step_placed=int(steps[i]),
                    obb_center_offset_mm=obb_off,
                    collision_boxes_local=[(obb_off, bbox, np.eye(3, dtype=np.float32))],
                )
            )
        return parts

    def _make_candidate_state(
        self,
        parent_state: AssemblyPartState,
        parent_vidx: int,
        cand_vidx: int,
        pa_idx: int,
        cb_idx: int,
        cand_cs: np.ndarray,
        cand_delta: np.ndarray,
        instance_id: int,
    ) -> AssemblyPartState:
        p_entry = self.part_bank.entries[parent_vidx]
        c_entry = self.part_bank.entries[cand_vidx]
        pos_w, quat_w, _ = contact_manifold_to_world_pose(
            parent_pos_mm=parent_state.pos_mm,
            parent_quat_xyzw=parent_state.quat_xyzw,
            parent_anchor_pos_mm=p_entry["port_pos_mm"][pa_idx].numpy(),
            parent_anchor_normal=p_entry["port_normal"][pa_idx].numpy(),
            child_anchor_pos_mm=c_entry["port_pos_mm"][cb_idx].numpy(),
            child_anchor_normal=c_entry["port_normal"][cb_idx].numpy(),
            cos_theta=float(cand_cs[0]),
            sin_theta=float(cand_cs[1]),
            delta_mm=cand_delta,
        )
        bbox = np.asarray(c_entry["bbox_size_mm"], dtype=np.float32)
        obb_off = np.asarray(c_entry["obb_center_offset_mm"], dtype=np.float32)
        return AssemblyPartState(
            instance_id=instance_id,
            part_id=c_entry["part_id"],
            vocab_index=cand_vidx,
            pos_mm=pos_w,
            quat_xyzw=quat_w,
            bbox_size_mm=bbox,
            color_role=0,
            step_placed=instance_id,
            obb_center_offset_mm=obb_off,
            collision_boxes_local=[(obb_off, bbox, np.eye(3, dtype=np.float32))],
        )

    def _verify_candidate_invalid(
        self,
        parent_state: AssemblyPartState,
        prior_parts: list[AssemblyPartState],
        parent_vidx: int,
        cand_vidx: int,
        pa_idx: int,
        cb_idx: int,
        cand_cs: np.ndarray,
        cand_delta: np.ndarray,
        base_chk: Any,
    ) -> bool:
        """Return True iff the candidate is demonstrably physically invalid (zero false negatives).

        Avoids mislabeling rotationally symmetric parts (round studs, 1x1 bricks, axles) as invalid
        by verifying either:
          1) incompatible port role pair (`INCOMPATIBLE_ROLE_PAIRS`),
          2) ground-plane violation or floating (zero supports & not grounded), or
          3) strictly worse physical collision than the ground-truth positive placement
             (new colliding neighbor part or >0.5 mm deeper interpenetration).
        """
        p_entry = self.part_bank.entries[parent_vidx]
        c_entry = self.part_bank.entries[cand_vidx]
        p_role = int(p_entry["port_roles"][pa_idx])
        c_role = int(c_entry["port_roles"][cb_idx])
        if (p_role, c_role) in INCOMPATIBLE_ROLE_PAIRS:
            return True

        cand_state = self._make_candidate_state(
            parent_state, parent_vidx, cand_vidx, pa_idx, cb_idx, cand_cs, cand_delta, len(prior_parts)
        )
        chk = self._verifier.check_placement(cand_state, prior_parts)
        if chk.valid:
            return False
        if chk.reason.startswith("below_ground_plane"):
            return True
        if chk.max_penetration_mm <= self._verifier.cfg.penetration_tolerance_mm:
            # Rejected for floating / insufficient support (not a coarse stud-OBB overlap artifact)
            return True
        if base_chk.valid:
            return True
        new_colliders = set(chk.colliding_indices) - set(base_chk.colliding_indices)
        if new_colliders:
            return True
        if chk.max_penetration_mm > base_chk.max_penetration_mm + 0.5:
            return True
        return False

    def _sample_hard_negative(
        self,
        rec: dict[str, Any],
        prior_parts: list[AssemblyPartState],
        rng: np.random.Generator,
    ) -> tuple[int, int, int, np.ndarray, np.ndarray, float]:
        """Synthesize a physics-verified hard negative `(child_vidx, pa, cb, cs, delta, target_valid)`.

        Returns `target_valid = 0.0` ONLY when invalidity is verified by incompatible port role or
        `PhysicsVerifier`; otherwise returns `target_valid = -1.0` so `p_valid_bce` is cleanly masked.
        """
        focus_j = int(rec["focus_idx_in_prior"])
        parent_state = prior_parts[focus_j]
        parent_vidx = int(rec["prior_vocab_idx"][focus_j])
        child_vidx = int(rec["child_vocab_idx"])
        pos_a = int(rec["parent_port_idx"])
        pos_b = int(rec["child_port_idx"])
        base_cs = np.asarray(rec["target_cos_sin"], dtype=np.float32).copy()
        base_delta = np.asarray(rec["target_delta_mm"], dtype=np.float32).copy()

        base_state = self._make_candidate_state(
            parent_state, parent_vidx, child_vidx, pos_a, pos_b, base_cs, base_delta, len(prior_parts)
        )
        base_chk = self._verifier.check_placement(base_state, prior_parts)

        p_entry = self.part_bank.entries[parent_vidx]
        c_entry = self.part_bank.entries[child_vidx]
        n_p = len(p_entry["port_pos_mm"])
        n_c = len(c_entry["port_pos_mm"])

        kinds = [
            "occupied_port",
            "occupied_port",
            "wrong_anchor",
            "wrong_angle",
            "wrong_offset",
            "wrong_part",
        ]
        kind = str(kinds[int(rng.integers(0, len(kinds)))])

        # Normal-axis shifts (penetrating -Z or floating +Z) and lateral shifts
        shifts = [
            np.array([0.0, 0.0, -self.max_delta_mm], dtype=np.float32),
            np.array([0.0, 0.0, self.max_delta_mm], dtype=np.float32),
            np.array([self.max_delta_mm, 0.0, 0.0], dtype=np.float32),
            np.array([-self.max_delta_mm, 0.0, 0.0], dtype=np.float32),
        ]

        if kind == "occupied_port" and n_p > 1 and len(prior_parts) > 1:
            # Find parent ports already occupied/blocked by another existing prior part in the scene,
            # then confirm placing the child there fails PhysicsVerifier (zero false-negative labels).
            R_p = quat_to_rotmat_np(parent_state.quat_xyzw).astype(np.float64)
            p_world = (
                p_entry["port_pos_mm"].detach().cpu().numpy().astype(np.float64) @ R_p.T
                + np.asarray(parent_state.pos_mm, dtype=np.float64)[None, :]
            )
            p_roles = p_entry["port_roles"]
            c_role_pos = int(c_entry["port_roles"][pos_b])
            p_pilots = p_entry.get("pilot_ports") or []
            c_pilots = c_entry.get("pilot_ports") or []
            has_pilots = len(p_pilots) == n_p and len(c_pilots) == n_c

            # Collect world port centers of other prior parts that lie within 1.5 mm of parent's ports
            occ_cands: list[int] = []
            other_pts_list: list[np.ndarray] = []
            for j, op in enumerate(prior_parts):
                if j == focus_j:
                    continue
                if float(np.linalg.norm(op.pos_mm - parent_state.pos_mm)) > (
                    float(np.linalg.norm(op.bbox_size_mm) + np.linalg.norm(parent_state.bbox_size_mm))
                ):
                    continue
                o_ent = self.part_bank.entries[int(rec["prior_vocab_idx"][j])]
                if "port_pos_mm" not in o_ent or len(o_ent["port_pos_mm"]) == 0:
                    continue
                R_o = quat_to_rotmat_np(op.quat_xyzw).astype(np.float64)
                o_w = (
                    o_ent["port_pos_mm"].detach().cpu().numpy().astype(np.float64) @ R_o.T
                    + np.asarray(op.pos_mm, dtype=np.float64)[None, :]
                )
                other_pts_list.append(o_w)
            if other_pts_list:
                other_pts = np.concatenate(other_pts_list, axis=0)
                min_d = np.linalg.norm(p_world[:, None, :] - other_pts[None, :, :], axis=-1).min(axis=1)
                for ia in np.flatnonzero(min_d <= 1.0).tolist():
                    if ia == pos_a:
                        continue
                    if has_pilots:
                        if not Creator2AssemblyEngine._pilot_ports_compatible(
                            p_pilots[ia], c_pilots[pos_b]
                        ):
                            continue
                    elif (int(p_roles[ia]), c_role_pos) in INCOMPATIBLE_ROLE_PAIRS:
                        continue
                    occ_cands.append(int(ia))
            if occ_cands:
                for ia in rng.permutation(occ_cands)[:6].tolist():
                    if self._verify_candidate_invalid(
                        parent_state, prior_parts, parent_vidx, child_vidx, int(ia), pos_b, base_cs, base_delta, base_chk
                    ):
                        return child_vidx, int(ia), pos_b, base_cs, base_delta, 0.0

        if kind in ("wrong_anchor", "occupied_port") and (n_p > 1 or n_c > 1):
            p_roles = p_entry["port_roles"]
            c_roles = c_entry["port_roles"]
            p_pilots = p_entry.get("pilot_ports") or []
            c_pilots = c_entry.get("pilot_ports") or []
            has_pilots = len(p_pilots) == n_p and len(c_pilots) == n_c
            incompat: list[tuple[int, int]] = []
            if has_pilots:
                for ia in range(n_p):
                    for ib in range(n_c):
                        if (ia != pos_a or ib != pos_b) and not Creator2AssemblyEngine._pilot_ports_compatible(
                            p_pilots[ia], c_pilots[ib]
                        ):
                            incompat.append((ia, ib))
            else:
                incompat = [
                    (ia, ib)
                    for ia in range(n_p)
                    for ib in range(n_c)
                    if (int(p_roles[ia]), int(c_roles[ib])) in INCOMPATIBLE_ROLE_PAIRS
                    and (ia != pos_a or ib != pos_b)
                ]
            if incompat:
                na, nb = incompat[int(rng.integers(0, len(incompat)))]
                return child_vidx, na, nb, base_cs, base_delta, 0.0
            na = (pos_a + 1) % n_p
            nb = (pos_b + 1) % n_c
            if self._verify_candidate_invalid(
                parent_state, prior_parts, parent_vidx, child_vidx, na, nb, base_cs, base_delta, base_chk
            ):
                return child_vidx, na, nb, base_cs, base_delta, 0.0

        elif kind == "wrong_angle":
            theta0 = math.atan2(float(base_cs[1]), float(base_cs[0]))
            for delta_th in rng.permutation([0.65, -0.65, 1.1, -1.1, math.pi / 4.0]):
                theta_bad = theta0 + float(delta_th)
                bad_cs = np.array([math.cos(theta_bad), math.sin(theta_bad)], dtype=np.float32)
                if self._verify_candidate_invalid(
                    parent_state, prior_parts, parent_vidx, child_vidx, pos_a, pos_b, bad_cs, base_delta, base_chk
                ):
                    return child_vidx, pos_a, pos_b, bad_cs, base_delta, 0.0
            # Rotated placement remained physically legal (e.g. round stud / free swivel):
            # fall through to physics-verified wrong_offset or mask (-1.0) rather than mislabeling!

        elif kind == "wrong_part" and len(self.part_bank) > 1:
            p_role = int(p_entry["port_roles"][pos_a])
            for _ in range(4):
                alt_vidx = int(rng.integers(0, len(self.part_bank)))
                if alt_vidx == child_vidx:
                    alt_vidx = (child_vidx + 1) % len(self.part_bank)
                alt_roles = self.part_bank.entries[alt_vidx]["port_roles"]
                incompat_b = [
                    ib for ib, r in enumerate(alt_roles) if (p_role, int(r)) in INCOMPATIBLE_ROLE_PAIRS
                ]
                if incompat_b:
                    alt_b = incompat_b[int(rng.integers(0, len(incompat_b)))]
                    return alt_vidx, pos_a, alt_b, base_cs, base_delta, 0.0
                alt_b = int(rng.integers(0, max(len(alt_roles), 1)))
                if self._verify_candidate_invalid(
                    parent_state, prior_parts, parent_vidx, alt_vidx, pos_a, alt_b, base_cs, base_delta, base_chk
                ):
                    return alt_vidx, pos_a, alt_b, base_cs, base_delta, 0.0

        # Try physics-verified wrong_offset (normal penetration or floating separation)
        ordered_shifts = sorted(shifts, key=lambda d: -float(np.linalg.norm(d - base_delta)))
        for cand_delta in ordered_shifts:
            if self._verify_candidate_invalid(
                parent_state, prior_parts, parent_vidx, child_vidx, pos_a, pos_b, base_cs, cand_delta, base_chk
            ):
                return child_vidx, pos_a, pos_b, base_cs, cand_delta, 0.0

        # Unable to prove invalidity under physics check -> mask validity loss (-1.0)
        return child_vidx, pos_a, pos_b, base_cs, ordered_shifts[0], -1.0

    def enable_context_cache(self, budget_bytes: int) -> None:
        """Cache only deterministic CPU tensors. Share across the V=1/V=4 threads."""
        from functools import lru_cache
        n, m = self.max_local_parts, self.num_global_blocks
        # Fixed shapes, float32 embeddings, int64 contacts, bool masks, plus object overhead.
        cost = 4 * ((n + m) * self.part_bank.e_vocab.shape[-1] + n * 23 + m * 13)
        cost += 8 * n * n + n + m + 8192
        slots = min(len(self.steps), max(0, int(budget_bytes) // cost))
        self._cached_context = lru_cache(maxsize=slots)(self._context_at) if slots else None

    def _context_at(self, idx: int):
        rec = self.steps[idx]
        return self._make_context(rec, self._build_prior_states(rec))

    def _make_context(self, rec, prior_parts):
        focus_j = int(rec["focus_idx_in_prior"])
        # Fast spatial contact graph among prior parts
        graph = self._verifier.build_contact_graph(prior_parts)
        ctx = build_multiscale_context(
            prior_parts,
            self.part_bank.e_vocab,
            adjacency=graph,
            max_local_parts=self.max_local_parts,
            num_global_blocks=self.num_global_blocks,
            current_step=int(rec["child_step"]),
        )

        # Ensure focus part is inside local window (if truncated, include focus_j cleanly)
        hits = np.flatnonzero(ctx.local_indices == focus_j)
        if len(hits) == 0:
            start = max(0, len(prior_parts) - self.max_local_parts)
            if focus_j >= start:
                trimmed = prior_parts[start:]
                new_focus_j = focus_j - start
            else:
                trimmed = [prior_parts[focus_j], *prior_parts[start + 1 :]]
                new_focus_j = 0
            graph = self._verifier.build_contact_graph(trimmed)
            ctx = build_multiscale_context(
                trimmed,
                self.part_bank.e_vocab,
                adjacency=graph,
                max_local_parts=self.max_local_parts,
                num_global_blocks=self.num_global_blocks,
                current_step=int(rec["child_step"]),
            )
            hits = np.flatnonzero(ctx.local_indices == new_focus_j)
        local_slot = int(hits[0]) if len(hits) > 0 else 0

        return local_slot, {
            key: getattr(ctx, key)[0] for key in (
                "macro_e_part", "macro_meta", "macro_mask", "local_e_part", "local_meta",
                "local_pos_mm", "local_quat_xyzw", "local_mask", "local_contact_types",
            )
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.steps[idx]
        focus_j = int(rec["focus_idx_in_prior"])
        cached = getattr(self, "_cached_context", None)
        if cached is None:
            prior_parts = self._build_prior_states(rec)
            local_slot, context = self._make_context(rec, prior_parts)
        else:
            local_slot, stored = cached(int(idx))
            context = {k: v.clone() for k, v in stored.items()}

        rng = (
            np.random.default_rng()
            if self.split == "train"
            else np.random.default_rng(self.seed + idx * 31)
        )
        if self.yaw_aug:
            # Exact global 90-deg Y-axis yaw augmentation (4x geometric multiplier; ground plane y>=0
            # and all parent-local contact-manifold targets remain 100% physically invariant).
            k_yaw = int(rng.integers(0, 4))
            if k_yaw != 0:
                theta = float(k_yaw) * (0.5 * np.pi)
                c_y, s_y = float(np.cos(theta)), float(np.sin(theta))
                r_y = torch.tensor([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=torch.float32)
                lm = context["local_mask"].bool()
                if bool(lm.any()):
                    pos = context["local_pos_mm"].clone()
                    pos[lm] = pos[lm] @ r_y.T
                    context["local_pos_mm"] = pos
                    # Left-multiply quaternion by q_y = [0, sin(theta/2), 0, cos(theta/2)]
                    qy = np.array([0.0, np.sin(0.5 * theta), 0.0, np.cos(0.5 * theta)], dtype=np.float32)
                    q_loc = context["local_quat_xyzw"].numpy().copy()
                    for qi in np.flatnonzero(lm.numpy()):
                        x1, y1, z1, w1 = qy
                        x2, y2, z2, w2 = q_loc[qi]
                        q_loc[qi] = np.array([
                            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                        ], dtype=np.float32)
                    context["local_quat_xyzw"] = torch.from_numpy(q_loc)
                mm = context["macro_mask"].bool()
                if bool(mm.any()):
                    m_meta = context["macro_meta"].clone()
                    m_meta[mm, 0:3] = m_meta[mm, 0:3] @ r_y.T
                    if k_yaw in (1, 3):
                        # Swap axis-aligned X and Z macro-block bbox extents under 90/270 deg Y-rotation
                        dx_col = m_meta[mm, 3].clone()
                        m_meta[mm, 3] = m_meta[mm, 5]
                        m_meta[mm, 5] = dx_col
                    m_meta[mm, 6:9] = m_meta[mm, 6:9] @ r_y.T
                    context["macro_meta"] = m_meta
        is_neg = self.hard_neg_prob > 0.0 and float(rng.random()) < self.hard_neg_prob

        parent_vidx = int(rec["prior_vocab_idx"][focus_j])
        if is_neg:
            if cached is not None:
                prior_parts = self._build_prior_states(rec)
            cand_vidx, pa_idx, cb_idx, cand_cs, cand_delta, target_valid = self._sample_hard_negative(
                rec, prior_parts, rng
            )
        else:
            cand_vidx = int(rec["child_vocab_idx"])
            pa_idx = int(rec["parent_port_idx"])
            cb_idx = int(rec["child_port_idx"])
            cand_cs = np.asarray(rec["target_cos_sin"], dtype=np.float32)
            cand_delta = np.asarray(rec["target_delta_mm"], dtype=np.float32)
            target_valid = 1.0

        p_entry = self.part_bank.entries[parent_vidx]
        c_entry = self.part_bank.entries[cand_vidx]

        tgt_cs_np = np.asarray(rec["target_cos_sin"], dtype=np.float32)
        if "target_angle_mode" in rec:
            tgt_angle_mode = int(rec["target_angle_mode"])
        else:
            c_info = _cardinal_snap_for_target(tgt_cs_np)
            tgt_angle_mode = int(c_info[0]) if c_info is not None else 4

        tgt_delta_np = np.asarray(rec["target_delta_mm"], dtype=np.float32)
        if "target_zero_delta" in rec:
            tgt_zero_delta = float(rec["target_zero_delta"])
        else:
            tgt_zero_delta = 1.0 if float(np.linalg.norm(tgt_delta_np)) <= 0.005 else 0.0

        return {
            **context,
            "target_focus_idx": torch.tensor(self.num_global_blocks + local_slot, dtype=torch.long),
            "target_op": torch.tensor(0, dtype=torch.long),
            "target_vocab_idx": torch.tensor(int(rec["child_vocab_idx"]), dtype=torch.long),
            "target_color_role": torch.tensor(int(rec["child_color_role"]), dtype=torch.long),
            "parent_pos_mm": p_entry["port_pos_mm"],
            "parent_normal": p_entry["port_normal"],
            "parent_type_logits": p_entry["port_type_logits"],
            "parent_feat": p_entry["port_feat"],
            "child_pos_mm": c_entry["port_pos_mm"],
            "child_normal": c_entry["port_normal"],
            "child_type_logits": c_entry["port_type_logits"],
            "child_feat": c_entry["port_feat"],
            "parent_anchor_idx": torch.tensor(pa_idx, dtype=torch.long),
            "child_anchor_idx": torch.tensor(cb_idx, dtype=torch.long),
            "target_cos_sin": torch.from_numpy(tgt_cs_np),
            "target_angle_mode": torch.tensor(tgt_angle_mode, dtype=torch.long),
            "target_delta_mm": torch.from_numpy(tgt_delta_np),
            "target_zero_delta": torch.tensor(tgt_zero_delta, dtype=torch.float32),
            "candidate_cos_sin": torch.from_numpy(cand_cs),
            "candidate_delta_mm": torch.from_numpy(cand_delta),
            "target_valid": torch.tensor(target_valid, dtype=torch.float32),
            "target_mtp_ops": torch.from_numpy(np.asarray(rec["mtp_ops"], dtype=np.int64)),
            "target_mtp_colors": torch.from_numpy(np.asarray(rec["mtp_colors"], dtype=np.int64)),
            "target_mtp_vocab": torch.from_numpy(np.asarray(rec["mtp_vocab"], dtype=np.int64)),
        }


def collate_stage1_batch(
    items: Sequence[dict[str, Any]],
    e_vocab: torch.Tensor,
) -> dict[str, Any]:
    """Pad variable-length parent/child real ports within a batch and compute flat pair indices."""
    B = len(items)
    max_p = max(int(it["parent_pos_mm"].shape[0]) for it in items)
    max_c = max(int(it["child_pos_mm"].shape[0]) for it in items)
    d_type = int(items[0]["parent_type_logits"].shape[-1])
    d_feat = int(items[0]["parent_feat"].shape[-1])

    p_pos = torch.zeros(B, max_p, 3, dtype=torch.float32)
    p_nrm = torch.zeros(B, max_p, 3, dtype=torch.float32)
    p_nrm[..., 1] = 1.0
    p_typ = torch.zeros(B, max_p, d_type, dtype=torch.float32)
    p_fet = torch.zeros(B, max_p, d_feat, dtype=torch.float32)
    p_msk = torch.zeros(B, max_p, dtype=torch.bool)

    c_pos = torch.zeros(B, max_c, 3, dtype=torch.float32)
    c_nrm = torch.zeros(B, max_c, 3, dtype=torch.float32)
    c_nrm[..., 1] = 1.0
    c_typ = torch.zeros(B, max_c, d_type, dtype=torch.float32)
    c_fet = torch.zeros(B, max_c, d_feat, dtype=torch.float32)
    c_msk = torch.zeros(B, max_c, dtype=torch.bool)

    pa_idx = torch.zeros(B, dtype=torch.long)
    cb_idx = torch.zeros(B, dtype=torch.long)
    flat_idx = torch.zeros(B, dtype=torch.long)

    for b, it in enumerate(items):
        np_b = int(it["parent_pos_mm"].shape[0])
        nc_b = int(it["child_pos_mm"].shape[0])
        p_pos[b, :np_b] = it["parent_pos_mm"]
        p_nrm[b, :np_b] = it["parent_normal"]
        p_typ[b, :np_b] = it["parent_type_logits"]
        p_fet[b, :np_b] = it["parent_feat"]
        p_msk[b, :np_b] = True

        c_pos[b, :nc_b] = it["child_pos_mm"]
        c_nrm[b, :nc_b] = it["child_normal"]
        c_typ[b, :nc_b] = it["child_type_logits"]
        c_fet[b, :nc_b] = it["child_feat"]
        c_msk[b, :nc_b] = True

        ai = int(it["parent_anchor_idx"].item())
        bi = int(it["child_anchor_idx"].item())
        pa_idx[b] = ai
        cb_idx[b] = bi
        flat_idx[b] = ai * max_c + bi

    batch: dict[str, Any] = {
        "e_vocab": e_vocab,
        "parent_anchors": {
            "pos_mm": p_pos,
            "normal": p_nrm,
            "type_logits": p_typ,
            "feat": p_fet,
        },
        "child_anchors": {
            "pos_mm": c_pos,
            "normal": c_nrm,
            "type_logits": c_typ,
            "feat": c_fet,
        },
        "parent_anchor_mask": p_msk,
        "child_anchor_mask": c_msk,
        "parent_anchor_idx": pa_idx,
        "child_anchor_idx": cb_idx,
        "target_pair_flat_idx": flat_idx,
    }
    for key in (
        "macro_e_part",
        "macro_meta",
        "macro_mask",
        "local_e_part",
        "local_meta",
        "local_pos_mm",
        "local_quat_xyzw",
        "local_mask",
        "local_contact_types",
        "target_focus_idx",
        "target_op",
        "target_vocab_idx",
        "target_color_role",
        "target_cos_sin",
        "target_angle_mode",
        "target_delta_mm",
        "target_zero_delta",
        "candidate_cos_sin",
        "candidate_delta_mm",
        "target_valid",
        "target_mtp_ops",
        "target_mtp_colors",
        "target_mtp_vocab",
    ):
        batch[key] = torch.stack([it[key] for it in items], dim=0)
    return batch


@torch.no_grad()
def evaluate_stage1_loader(
    trainer: Stage1MicrostructureTrainer,
    loader: DataLoader | Sequence[dict[str, Any]],
    *,
    num_loops: int = 2,
    prefix: str = "val",
) -> dict[str, float]:
    """Evaluate Stage 1 focus, open-vocab part, color, variable-length port pair, pose & valid accuracy."""
    model = trainer.model
    dev = trainer.device
    was_train = model.training
    model.eval()

    loss_sums: dict[str, float] = {}
    n_batches = 0

    pos_total = 0.0
    focus_hits = 0.0
    op_hits = 0.0
    vocab_top1 = 0.0
    vocab_top5 = 0.0
    color_hits = 0.0
    pair_top1 = 0.0
    pair_top5 = 0.0
    angle_mode_hits = 0.0
    angle_mode_total = 0.0
    zero_delta_hits = 0.0
    zero_delta_total = 0.0
    angle_errs_deg: list[float] = []
    delta_errs_mm: list[float] = []

    val_tp = 0.0
    val_tn = 0.0
    val_pos_n = 0.0
    val_neg_n = 0.0

    try:
        for batch in loader:
            local_mask = _to_device(batch["local_mask"], dev)
            e_vocab = _to_device(batch["e_vocab"], dev)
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
                images=None,
                num_loops=num_loops,
                focus_index=_to_device(batch["target_focus_idx"], dev),
                parent_anchors=_to_device(batch.get("parent_anchors"), dev),
                child_anchors=_to_device(batch.get("child_anchors"), dev),
                parent_anchor_idx=_to_device(batch.get("parent_anchor_idx"), dev),
                child_anchor_idx=_to_device(batch.get("child_anchor_idx"), dev),
                candidate_cos_sin=_to_device(batch.get("candidate_cos_sin"), dev),
                candidate_delta_mm=_to_device(batch.get("candidate_delta_mm"), dev),
            )
            t_focus = _to_device(batch["target_focus_idx"], dev)
            t_op = _to_device(batch["target_op"], dev)
            t_vocab = _to_device(batch.get("target_vocab_idx"), dev)
            t_color = _to_device(batch.get("target_color_role"), dev)
            t_pair = _to_device(batch.get("target_pair_flat_idx"), dev)
            t_cs = _to_device(batch.get("target_cos_sin"), dev)
            t_angle_mode = _to_device(batch.get("target_angle_mode"), dev)
            t_delta = _to_device(batch.get("target_delta_mm"), dev)
            t_zero_delta = _to_device(batch.get("target_zero_delta"), dev)
            t_valid = _to_device(batch.get("target_valid"), dev)
            pa_mask = _to_device(batch.get("parent_anchor_mask"), dev)
            ca_mask = _to_device(batch.get("child_anchor_mask"), dev)

            bd = assembly_decision_loss(
                actions=step_out.actions,
                target_focus_idx=t_focus,
                target_op=t_op,
                target_vocab_idx=t_vocab,
                target_color_role=t_color,
                target_pair_flat_idx=t_pair,
                target_cos_sin=t_cs,
                target_angle_mode=t_angle_mode,
                target_delta_mm=t_delta,
                target_zero_delta=t_zero_delta,
                target_valid=t_valid,
                target_mtp_ops=_to_device(batch.get("target_mtp_ops"), dev),
                target_mtp_colors=_to_device(batch.get("target_mtp_colors"), dev),
                target_mtp_vocab=_to_device(batch.get("target_mtp_vocab"), dev),
                local_mask=local_mask,
                parent_anchor_mask=pa_mask,
                child_anchor_mask=ca_mask,
            )
            for k, v in bd.terms.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + float(v)
            n_batches += 1

            act = step_out.actions
            is_pos = (t_valid > 0.5) if t_valid is not None else torch.ones_like(t_op, dtype=torch.bool)
            if bool(is_pos.any()):
                pos_n = float(is_pos.sum().item())
                pos_total += pos_n
                focus_hits += float((act.focus_logits.argmax(dim=-1)[is_pos] == t_focus[is_pos]).sum().item())
                op_hits += float((act.op_logits.argmax(dim=-1)[is_pos] == t_op[is_pos]).sum().item())
                if act.vocab_logits is not None and t_vocab is not None:
                    v_lg = act.vocab_logits[is_pos]
                    tv = t_vocab[is_pos]
                    vocab_top1 += float((v_lg.argmax(dim=-1) == tv).sum().item())
                    k5 = min(5, v_lg.shape[-1])
                    top5_idx = v_lg.topk(k5, dim=-1).indices
                    vocab_top5 += float((top5_idx == tv.unsqueeze(-1)).any(dim=-1).sum().item())
                if t_color is not None:
                    color_hits += float((act.color_logits.argmax(dim=-1)[is_pos] == t_color[is_pos]).sum().item())
                if act.contact is not None and t_pair is not None:
                    pl = act.contact.pair_logits
                    if pa_mask is not None or ca_mask is not None:
                        pm = pa_mask.to(torch.bool) if pa_mask is not None else torch.ones(pl.shape[:2], dtype=torch.bool, device=dev)
                        cm = ca_mask.to(torch.bool) if ca_mask is not None else torch.ones((pl.shape[0], pl.shape[2]), dtype=torch.bool, device=dev)
                        pl = pl.masked_fill(~(pm.unsqueeze(2) & cm.unsqueeze(1)), -1e4)
                    pl_flat = pl.flatten(1)[is_pos]
                    tp_pos = t_pair[is_pos]
                    pair_top1 += float((pl_flat.argmax(dim=-1) == tp_pos).sum().item())
                    k5p = min(5, pl_flat.shape[-1])
                    top5_p = pl_flat.topk(k5p, dim=-1).indices
                    pair_top5 += float((top5_p == tp_pos.unsqueeze(-1)).any(dim=-1).sum().item())
                if act.contact is not None and t_cs is not None:
                    t_cs_n = F.normalize(t_cs[is_pos].float(), p=2, dim=-1, eps=1e-6)
                    cos = (act.contact.cos_sin[is_pos].float() * t_cs_n).sum(dim=-1).clamp(-1.0, 1.0)
                    angle_errs_deg.extend(torch.rad2deg(torch.acos(cos)).cpu().tolist())
                    if act.contact.angle_mode_logits is not None:
                        if t_angle_mode is not None:
                            t_mode = t_angle_mode[is_pos].long()
                        else:
                            card_cs = t_cs_n.new_tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
                            b_dot, b_card = torch.matmul(t_cs_n, card_cs.transpose(0, 1)).max(dim=-1)
                            t_mode = torch.where(b_dot >= 0.99939, b_card, torch.full_like(b_card, 4))
                        pred_mode = act.contact.angle_mode_logits[is_pos].argmax(dim=-1)
                        angle_mode_hits += float((pred_mode == t_mode).sum().item())
                        angle_mode_total += pos_n
                if act.contact is not None and t_delta is not None:
                    d_err = torch.norm(act.contact.delta_mm[is_pos].float() - t_delta[is_pos].float(), dim=-1)
                    delta_errs_mm.extend(d_err.cpu().tolist())
                    if act.contact.zero_delta_logit is not None:
                        if t_zero_delta is not None:
                            z_pos_mask = is_pos & (t_zero_delta >= -0.5)
                            if bool(z_pos_mask.any()):
                                t_zero = t_zero_delta[z_pos_mask] > 0.5
                                p_zero = act.contact.zero_delta_logit[z_pos_mask] > 0.0
                                zero_delta_hits += float((p_zero == t_zero).sum().item())
                                zero_delta_total += float(z_pos_mask.sum().item())
                        else:
                            t_zero = torch.norm(t_delta[is_pos].float(), dim=-1) <= 0.005
                            p_zero = act.contact.zero_delta_logit[is_pos] > 0.0
                            zero_delta_hits += float((p_zero == t_zero).sum().item())
                            zero_delta_total += pos_n

            if act.contact is not None and t_valid is not None:
                has_v = t_valid >= -0.5
                if bool(has_v.any()):
                    pred_v = act.contact.p_valid_logit[has_v] >= 0.0
                    true_v = t_valid[has_v] > 0.5
                    val_tp += float((pred_v & true_v).sum().item())
                    val_tn += float(((~pred_v) & (~true_v)).sum().item())
                    val_pos_n += float(true_v.sum().item())
                    val_neg_n += float((~true_v).sum().item())
    finally:
        if was_train:
            model.train()

    summary = {f"{prefix}_{k}": v / max(n_batches, 1) for k, v in loss_sums.items()}
    if pos_total > 0.0:
        summary[f"{prefix}_focus_acc"] = focus_hits / pos_total
        summary[f"{prefix}_op_acc"] = op_hits / pos_total
        summary[f"{prefix}_vocab_top1"] = vocab_top1 / pos_total
        summary[f"{prefix}_vocab_top5"] = vocab_top5 / pos_total
        summary[f"{prefix}_color_acc"] = color_hits / pos_total
        summary[f"{prefix}_pair_top1"] = pair_top1 / pos_total
        summary[f"{prefix}_pair_top5"] = pair_top5 / pos_total
    if angle_mode_total > 0.0:
        summary[f"{prefix}_angle_mode_acc"] = angle_mode_hits / angle_mode_total
    if zero_delta_total > 0.0:
        summary[f"{prefix}_zero_delta_acc"] = zero_delta_hits / zero_delta_total
    if angle_errs_deg:
        summary[f"{prefix}_angle_deg"] = float(np.mean(angle_errs_deg))
    if delta_errs_mm:
        summary[f"{prefix}_delta_mm"] = float(np.mean(delta_errs_mm))
    if (val_pos_n + val_neg_n) > 0.0:
        summary[f"{prefix}_valid_acc"] = (val_tp + val_tn) / max(val_pos_n + val_neg_n, 1.0)
        if val_pos_n > 0.0:
            summary[f"{prefix}_valid_pos_acc"] = val_tp / val_pos_n
        if val_neg_n > 0.0:
            summary[f"{prefix}_valid_neg_acc"] = val_tn / val_neg_n
    return summary


def fit_stage1(
    trainer: Stage1MicrostructureTrainer,
    train_loader: DataLoader | Sequence[dict[str, Any]],
    val_loader: DataLoader | Sequence[dict[str, Any]] | None = None,
    *,
    epochs: int = 10,
    num_loops: int = 2,
    out_dir: str | Path | None = None,
    min_lr_ratio: float = 0.1,
) -> list[dict[str, Any]]:
    """Run full Stage 1 cosine-scheduled Muon+AdamW training with checkpointing & metrics."""
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = max(steps_per_epoch * max(epochs, 1), 1)
    warmup_steps = min(max(total_steps // 20, 1), 500)
    base_lrs = [float(pg["lr"]) for pg in trainer.optimizer.param_groups]

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    global_step = 0
    best_score = -float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        term_sums: dict[str, float] = {}
        n_batches = 0
        for batch in train_loader:
            global_step += 1
            if global_step <= warmup_steps:
                factor = float(global_step) / float(warmup_steps)
            else:
                prog = float(global_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                factor = float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (
                    1.0 + math.cos(math.pi * min(prog, 1.0))
                )
            for pg, base_lr in zip(trainer.optimizer.param_groups, base_lrs):
                pg["lr"] = base_lr * factor

            bd = trainer.train_step(batch, num_loops=num_loops)
            for k, v in bd.terms.items():
                term_sums[k] = term_sums.get(k, 0.0) + float(v)
            n_batches += 1

        trainer.flush_grad()
        train_summary = {f"train_{k}": v / max(n_batches, 1) for k, v in term_sums.items()}
        val_summary: dict[str, float] = {}
        if val_loader is not None and len(val_loader) > 0:
            val_summary = evaluate_stage1_loader(
                trainer, val_loader, num_loops=num_loops, prefix="val"
            )

        row: dict[str, Any] = {"epoch": epoch, **train_summary, **val_summary}
        history.append(row)

        if out_path is not None:
            trainer.save_checkpoint(out_path / "last_stage1.pt", epoch=epoch, metrics=val_summary)
            if val_summary:
                score = (
                    float(val_summary.get("val_focus_acc", 0.0))
                    + float(val_summary.get("val_vocab_top1", 0.0))
                    + float(val_summary.get("val_pair_top1", 0.0))
                    + 0.5 * float(val_summary.get("val_valid_acc", 0.0))
                )
            else:
                score = -float(train_summary.get("train_total", 0.0))
            if score > best_score:
                best_score = score
                trainer.save_checkpoint(
                    out_path / "best_stage1.pt", epoch=epoch, metrics=val_summary
                )
            with open(out_path / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    return history


def rank_part_ids_by_frequency(
    part_bank: Stage1PartBank,
    steps: Sequence[dict[str, Any]],
) -> list[str]:
    """Order `part_bank.part_ids` by descending action frequency (`child_vocab_idx`) in `steps`.

    Ties are broken deterministically by original `part_bank.part_ids` index, and parts with zero
    occurrences are appended at the end so the returned list is always a permutation of
    `part_bank.part_ids`.
    """
    counts: Counter[int] = Counter()
    n_bank = len(part_bank.part_ids)
    for rec in steps:
        vidx = int(rec.get("child_vocab_idx", -1))
        if 0 <= vidx < n_bank:
            counts[vidx] += 1
    order = sorted(range(n_bank), key=lambda i: (-counts.get(i, 0), i))
    return [part_bank.part_ids[i] for i in order]


def select_stratified_steps(
    steps: Sequence[dict[str, Any]],
    max_steps: int | None = 64,
    *,
    steps_per_set: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    indices = _stratified_indices(steps, max_steps, steps_per_set=steps_per_set, seed=seed)
    return [steps[i] for i in indices]


def _stratified_indices(
    steps: Sequence[dict[str, Any]],
    max_steps: int | None = 64,
    *,
    steps_per_set: int | None = None,
    seed: int = 42,
) -> list[int]:
    """Sample the same per-set rows as the epoch-6 reference evaluation."""
    if len(steps) == 0:
        return []
    limit = None if (max_steps is None or int(max_steps) <= 0) else int(max_steps)
    per_set = None if (steps_per_set is None or int(steps_per_set) <= 0) else int(steps_per_set)

    by_set: dict[str, list[int]] = {}
    for idx, rec in enumerate(steps):
        sid = str(rec.get("set_id") or "__default__")
        by_set.setdefault(sid, []).append(idx)

    rng = random.Random(int(seed))
    buckets = []
    for sid in sorted(by_set):
        ids = by_set[sid]
        buckets.append(rng.sample(ids, min(per_set or len(ids), len(ids))))
    # Avoid always choosing the alphabetically first sets for short runs.
    rng.shuffle(buckets)
    selected: list[int] = []
    round_idx = 0
    while True:
        added = False
        for b in buckets:
            if round_idx < len(b):
                selected.append(b[round_idx])
                added = True
                if limit is not None and len(selected) >= limit:
                    return selected
        if not added:
            break
        round_idx += 1
    return selected


@torch.no_grad()
def evaluate_stage1_rollout(
    model: Creator2Model,
    vocab: DynamicPartVocab,
    *,
    num_episodes: int = 5,
    episode_start: int = 0,
    max_model_candidates: int | None = None,
    trace_steps: bool = False,
    num_steps: int = 20,
    num_loops: int = 2,
    top_k_candidates: int = 4,
    top_f_focus: int = 3,
    top_p_pairs: int = 4,
    top_a_angles: int = 1,
    max_consecutive_stalls: int = 3,
    allow_fallback: bool = False,
    occupied_port_penalty: float = 8.0,
    incompatible_pair_penalty: float = 12.0,
    adaptive_search: bool = True,
    adaptive_max_focus: int = 6,
    adaptive_max_vocab: int = 8,
    adaptive_max_pairs: int = 16,
    adaptive_max_angles: int = 4,
    vocab_repeat_penalty: float = 0.0,
    vocab_repeat_window: int = 8,
    vocab_temperature: float = 0.0,
    buildable_seeds_only: bool = False,
    seed: int = 42,
    require_compatible_contact: bool = True,
    enable_compliance_settling: bool = True,
    settling_max_angle_deg: float = 5.0,
    device: str = "cpu",
    export_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Zero-cheat pose-free autonomous closed-loop rollout evaluation (no GT poses or hints).

    When `allow_fallback=False` (strict mode), ONLY placements predicted by the Stage 1 model
    (`ContactManifoldHead` over the model's own Top-F focus x Top-K vocab x Top-P port pairs x
    Top-A angle modes, with optional soft occupancy/compatibility deprioritization, tiered
    pure-model expansion, strict compatible mechanical contact gating, and optional bounded <=5 deg
    compliance settling) and verified by `PhysicsVerifier` are accepted.
    """
    model.eval()
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device=device)

    out_dir = Path(export_dir) if export_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    n_vocab = len(vocab)
    if n_vocab == 0:
        raise ValueError("DynamicPartVocab must contain at least one registered part.")

    n_eps = max(1, int(num_episodes))
    if episode_start < 0:
        raise ValueError("episode_start must be non-negative")
    if trace_steps and out_dir is None:
        raise ValueError("trace_steps requires export_dir")
    step_times = []
    exhausted_steps = []
    seed_quat_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    def _audit_seed(v_idx: int) -> tuple[Any, np.ndarray, bool, int, str]:
        ent = vocab.get_by_index(v_idx)
        _, b2c = engine._collision_body_height_and_y_offset(ent)
        s_pos = np.array([0.0, b2c, 0.0], dtype=np.float32)
        ok, n_exp, reason = engine.is_seed_part_buildable(ent, s_pos, seed_quat_id)
        return ent, s_pos, ok, n_exp, reason

    # Audit the requested cohort before filtering. Never replace a blocked
    # start with a later seed or silently cycle through the survivors.
    skipped_seeds = []
    episode_ids = []
    for ep in range(episode_start, episode_start + n_eps):
        if buildable_seeds_only:
            ent, _, ok, _, reason = _audit_seed(ep % n_vocab)
            if not ok:
                skipped_seeds.append({"episode": ep, "part_id": ent.part_id, "reason": reason})
                continue
        episode_ids.append(ep)
    if not episode_ids:
        raise ValueError("No buildable seeds in requested cohort; rerun without --buildable-seeds-only")

    ep_parts_placed: list[float] = []
    settling_max_angle_deg = min(5.0, max(0.0, float(settling_max_angle_deg)))
    ep_steps_succeeded: list[float] = []
    ep_model_direct: list[float] = []
    ep_model_settled: list[float] = []
    ep_fallback: list[float] = []
    ep_tier0: list[float] = []
    ep_tier1: list[float] = []
    ep_tier2: list[float] = []
    ep_connected: list[float] = []
    ep_unique_parts: list[float] = []
    ep_unique_placed_parts: list[float] = []
    ep_bbox_spans: list[float] = []
    ep_critics: list[tuple[float, float, float]] = []
    ep_first_stall: list[float] = []

    total_tried = 0
    total_occ_tried = 0
    total_incompat_tried = 0
    rej_pen = 0
    rej_pen_delta_gt = 0
    rej_float = 0
    rej_ground = 0
    rej_incompat_contact = 0
    precheck_incompatible = 0
    delta_samples: list[float] = []
    acc_focus_ranks: list[float] = []
    acc_vocab_ranks: list[float] = []
    acc_pair_ranks: list[float] = []
    acc_joint_ranks: list[float] = []
    acc_angle_ranks: list[float] = []

    global_placed_counts: Counter[str] = Counter()
    single_part_episodes = 0
    buildable_ep_count = 0
    buildable_completed_count = 0
    buildable_steps_ok: list[float] = []
    non_buildable_seeds: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []

    for ep in episode_ids:
        trace_path = out_dir / f"trace_ep{ep:02d}.jsonl" if trace_steps else None
        if trace_path is not None:
            trace_path.write_text("", encoding="utf8")
        engine.action_queue.clear()
        seed_idx = ep % n_vocab
        seed_entry, seed_pos, seed_buildable, seed_exposed_ports, seed_reason = _audit_seed(seed_idx)
        seed_part = engine._make_part_state(
            entry=seed_entry,
            instance_id=0,
            pos_mm=seed_pos,
            quat_xyzw=seed_quat_id.copy(),
            color_role=0,
            color_hex="#e85d19",
            step_placed=0,
            grounded=True,
            subassembly_id="root",
        )
        parts: list[AssemblyPartState] = [seed_part]

        steps_ok = 0
        direct_ok = 0
        settled_ok = 0
        fallback_ok = 0
        tier_counts = [0, 0, 0]
        consec_stalls = 0
        first_stall_step = float(num_steps + 1)
        last_critic = (0.0, 0.0, 0.0)
        episode_failed: set[tuple] = set()
        episode_occupied_ports: set[tuple[int, int]] = set()
        ep_rng: torch.Generator | None = None
        if vocab_temperature > 0.0:
            ep_rng = torch.Generator(device="cpu")
            ep_rng.manual_seed(int(seed) + ep * 1009)

        for step_id in range(1, int(num_steps) + 1):
            start = perf_counter()
            with trace_step(trace_path, ep, step_id) as trace:
                ir, last_critic = engine.step_build(
                    parts=parts,
                    max_model_candidates=max_model_candidates,
                    step_id=step_id,
                    num_loops=num_loops,
                    top_k_candidates=top_k_candidates,
                    top_f_focus=top_f_focus,
                    top_p_pairs=top_p_pairs,
                    top_a_angles=top_a_angles,
                    force_op="ADD",
                    allow_fallback=allow_fallback,
                    prefer_model_pose=True,
                    failed_actions=episode_failed,
                    occupied_ports=episode_occupied_ports,
                    occupied_port_penalty=occupied_port_penalty,
                    incompatible_pair_penalty=incompatible_pair_penalty,
                    adaptive_search=adaptive_search,
                    adaptive_max_focus=adaptive_max_focus,
                    adaptive_max_vocab=adaptive_max_vocab,
                    adaptive_max_pairs=adaptive_max_pairs,
                    adaptive_max_angles=adaptive_max_angles,
                    vocab_repeat_penalty=vocab_repeat_penalty,
                    vocab_repeat_window=vocab_repeat_window,
                    vocab_temperature=vocab_temperature,
                    rng=ep_rng,
                    require_compatible_contact=require_compatible_contact,
                    enable_compliance_settling=enable_compliance_settling,
                    settling_max_angle_deg=settling_max_angle_deg,
                )
                diag = engine.last_step_diagnostics
                if trace is not None:
                    trace.row.update(accepted=ir is not None, budget_exhausted=diag.get("budget_exhausted", False),
                                     candidates=diag.get("model_candidates_tried", 0))
            step_times.append(perf_counter() - start)
            if diag.get("budget_exhausted"):
                exhausted_steps.append({"episode": ep, "step": step_id})
            total_tried += int(diag.get("model_candidates_tried", 0))
            total_occ_tried += int(diag.get("occupied_pair_candidates_tried", 0))
            total_incompat_tried += int(diag.get("incompatible_pair_candidates_tried", 0))
            rej_pen += int(diag.get("reject_penetration", 0))
            rej_pen_delta_gt += int(diag.get("reject_penetration_delta_gt_0p1mm", 0))
            rej_float += int(diag.get("reject_floating", 0))
            rej_ground += int(diag.get("reject_below_ground", 0))
            rej_incompat_contact += int(diag.get("reject_incompatible_contact", 0))
            precheck_incompatible += int(diag.get("precheck_incompatible", 0))
            d_list = diag.get("model_delta_mm_samples", [])
            if isinstance(d_list, list):
                delta_samples.extend(float(x) for x in d_list)

            if diag.get("budget_exhausted"):
                # A bounded search is inconclusive. Do not silently retry the
                # same state under a new step ID or count it as a physics stall.
                break
            if ir is None:
                consec_stalls += 1
                if first_stall_step > float(num_steps):
                    first_stall_step = float(step_id)
                if max_consecutive_stalls > 0 and consec_stalls >= int(max_consecutive_stalls):
                    break
                continue
            consec_stalls = 0
            episode_failed.clear()
            steps_ok += 1
            if engine.last_placement_source in ("model_contact", "model_contact_settled"):
                if engine.last_placement_source == "model_contact":
                    direct_ok += 1
                else:
                    settled_ok += 1
                t_idx = diag.get("accepted_search_tier")
                if t_idx is not None and 0 <= int(t_idx) <= 2:
                    tier_counts[int(t_idx)] += 1
                if diag.get("accepted_focus_rank") is not None:
                    acc_focus_ranks.append(float(diag["accepted_focus_rank"]))
                if diag.get("accepted_vocab_rank") is not None:
                    acc_vocab_ranks.append(float(diag["accepted_vocab_rank"]))
                if diag.get("accepted_pair_rank") is not None:
                    acc_pair_ranks.append(float(diag["accepted_pair_rank"]))
                if diag.get("accepted_joint_rank") is not None:
                    acc_joint_ranks.append(float(diag["accepted_joint_rank"]))
                if diag.get("accepted_angle_rank") is not None:
                    acc_angle_ranks.append(float(diag["accepted_angle_rank"]))
            elif engine.last_placement_source in ("fallback_face", "connector_align"):
                fallback_ok += 1

        asm_metrics = verifier.evaluate_assembly(parts)
        pts_all = np.stack([p.pos_mm for p in parts], axis=0)
        span_mm = float(np.linalg.norm(pts_all.max(axis=0) - pts_all.min(axis=0)))

        placed_pids = [p.part_id for p in parts[1:]]
        ep_placed_counter = Counter(placed_pids)
        global_placed_counts.update(placed_pids)
        if steps_ok >= 2 and len(ep_placed_counter) == 1:
            single_part_episodes += 1

        if seed_buildable:
            buildable_ep_count += 1
            buildable_steps_ok.append(float(steps_ok))
            if steps_ok == num_steps:
                buildable_completed_count += 1
        else:
            non_buildable_seeds.append(
                {
                    "episode": ep,
                    "part_id": seed_entry.part_id,
                    "reason": seed_reason,
                    "exposed_ports": int(seed_exposed_ports),
                    "steps_succeeded": int(steps_ok),
                }
            )

        top_ep_pid, top_ep_cnt = (
            ep_placed_counter.most_common(1)[0] if ep_placed_counter else (None, 0)
        )
        episode_summaries.append(
            {
                "episode": ep,
                "seed_part_id": seed_entry.part_id,
                "seed_buildable": bool(seed_buildable),
                "budget_exhausted": bool(exhausted_steps and exhausted_steps[-1]["episode"] == ep),
                "seed_reason": seed_reason,
                "steps_succeeded": int(steps_ok),
                "unique_parts_placed": int(len(ep_placed_counter)),
                "top_part_id": top_ep_pid,
                "top_part_count": int(top_ep_cnt),
                "tier0": int(tier_counts[0]),
                "tier1": int(tier_counts[1]),
                "tier2": int(tier_counts[2]),
            }
        )

        ep_parts_placed.append(float(len(parts)))
        ep_steps_succeeded.append(float(steps_ok))
        denom_steps = max(float(num_steps), 1.0)
        ep_model_direct.append(float(direct_ok) / denom_steps)
        ep_model_settled.append(float(settled_ok) / denom_steps)
        ep_fallback.append(float(fallback_ok) / denom_steps)
        ep_tier0.append(float(tier_counts[0]) / denom_steps)
        ep_tier1.append(float(tier_counts[1]) / denom_steps)
        ep_tier2.append(float(tier_counts[2]) / denom_steps)
        ep_connected.append(1.0 if asm_metrics.single_connected else 0.0)
        ep_unique_parts.append(float(len({p.part_id for p in parts})))
        ep_unique_placed_parts.append(float(len(ep_placed_counter)))
        ep_bbox_spans.append(span_mm)
        ep_critics.append(last_critic)
        ep_first_stall.append(first_stall_step)

        if out_dir is not None:
            final = out_dir / f"rollout_ep{ep:02d}.jsonl"
            tmp = final.with_suffix(".jsonl.tmp")
            engine.action_queue.export_jsonl(tmp)
            tmp.replace(final)

    n_with_mesh = sum(1 for i in range(n_vocab) if vocab.get_by_index(i).mesh is not None)
    port_counts = [int(vocab.get_by_index(i).active_anchors()[0].shape[0]) for i in range(n_vocab)]
    mean_direct = float(np.mean(ep_model_direct))
    mean_settled = float(np.mean(ep_model_settled))
    denom_tried = max(float(total_tried), 1.0)
    total_placed = int(sum(global_placed_counts.values()))
    top4_share = (
        float(sum(c for _, c in global_placed_counts.most_common(4))) / float(total_placed)
        if total_placed > 0
        else 0.0
    )

    return {
        "requested_episodes": n_eps,
        "episode_start": episode_start,
        "max_model_candidates": max_model_candidates,
        "budget_exhausted_steps": exhausted_steps,
        "step_seconds": {f"p{q}": float(np.percentile(step_times, q)) for q in (50, 95, 99)} if step_times else {},
        "episodes": float(len(episode_ids)),
        "skipped_seeds": skipped_seeds,
        "cohort": "buildable_only" if buildable_seeds_only else "all_requested",
        "steps_requested": float(num_steps),
        "allow_fallback": 1.0 if allow_fallback else 0.0,
        "enable_compliance_settling": 1.0 if enable_compliance_settling else 0.0,
        "settling_max_angle_deg": float(settling_max_angle_deg),
        "adaptive_search": 1.0 if adaptive_search else 0.0,
        "require_compatible_contact": 1.0 if require_compatible_contact else 0.0,
        "occupied_port_penalty": float(occupied_port_penalty),
        "incompatible_pair_penalty": float(incompatible_pair_penalty),
        "top_f_focus": float(top_f_focus),
        "top_k_candidates": float(top_k_candidates),
        "top_p_pairs": float(top_p_pairs),
        "top_a_angles": float(top_a_angles),
        "adaptive_max_focus": float(adaptive_max_focus),
        "adaptive_max_vocab": float(adaptive_max_vocab),
        "adaptive_max_pairs": float(adaptive_max_pairs),
        "adaptive_max_angles": float(adaptive_max_angles),
        "vocab_repeat_penalty": float(vocab_repeat_penalty),
        "vocab_repeat_window": float(vocab_repeat_window),
        "vocab_temperature": float(vocab_temperature),
        "buildable_seeds_only": 1.0 if buildable_seeds_only else 0.0,
        "fine_mesh_ratio": float(n_with_mesh) / float(n_vocab),
        "connector_physics_enabled": 1.0 if vocab.connector is not None else 0.0,
        "max_ports_per_part": float(max(port_counts)) if port_counts else 0.0,
        "mean_ports_per_part": float(np.mean(port_counts)) if port_counts else 0.0,
        "mean_parts_placed": float(np.mean(ep_parts_placed)),
        "mean_steps_succeeded": float(np.mean(ep_steps_succeeded)),
        "full_episode_success_rate": float(np.mean(np.asarray(ep_steps_succeeded) == num_steps)),
        "completed_episodes": int(sum(x == num_steps for x in ep_steps_succeeded)),
        "completion_rate": float(np.mean(ep_steps_succeeded)) / max(float(num_steps), 1.0),
        "buildable_seed_episodes": int(buildable_ep_count),
        "buildable_seed_completed_episodes": int(buildable_completed_count),
        "buildable_seed_full_episode_success_rate": (
            float(buildable_completed_count) / float(buildable_ep_count)
            if buildable_ep_count > 0
            else 0.0
        ),
        "buildable_seed_completion_rate": (
            float(np.mean(buildable_steps_ok)) / max(float(num_steps), 1.0)
            if buildable_steps_ok
            else 0.0
        ),
        "non_buildable_seed_count": int(len(non_buildable_seeds)),
        "non_buildable_seeds": non_buildable_seeds,
        "model_direct_accept_rate": mean_direct,
        "model_settled_accept_rate": mean_settled,
        "model_total_accept_rate": mean_direct + mean_settled,
        "tier0_accept_rate": float(np.mean(ep_tier0)),
        "tier1_accept_rate": float(np.mean(ep_tier1)),
        "tier2_accept_rate": float(np.mean(ep_tier2)),
        "fallback_rate": float(np.mean(ep_fallback)),
        "single_connected_rate": float(np.mean(ep_connected)),
        "mean_unique_parts": float(np.mean(ep_unique_parts)),
        "mean_unique_parts_placed": float(np.mean(ep_unique_placed_parts)),
        "total_placed_parts": total_placed,
        "global_unique_parts_used": int(len(global_placed_counts)),
        "top4_part_share": top4_share,
        "top_placed_parts": [
            {"part_id": pid, "count": int(cnt)} for pid, cnt in global_placed_counts.most_common(10)
        ],
        "single_part_episode_count": int(single_part_episodes),
        "mean_bbox_span_mm": float(np.mean(ep_bbox_spans)),
        "first_stall_step_mean": float(np.mean(ep_first_stall)),
        "total_model_candidates_tried": float(total_tried),
        "occupied_candidates_tried": float(total_occ_tried),
        "occupied_candidates_tried_rate": float(total_occ_tried) / denom_tried,
        "incompatible_candidates_tried": float(total_incompat_tried),
        "incompatible_candidates_tried_rate": float(total_incompat_tried) / denom_tried,
        "mean_model_delta_mm": float(np.mean(delta_samples)) if delta_samples else 0.0,
        "reject_penetration_count": float(rej_pen),
        "reject_penetration_delta_gt_0p1mm_count": float(rej_pen_delta_gt),
        "reject_floating_count": float(rej_float),
        "reject_below_ground_count": float(rej_ground),
        "reject_incompatible_contact_count": float(rej_incompat_contact),
        "precheck_incompatible_count": precheck_incompatible,
        "mean_accepted_focus_rank": float(np.mean(acc_focus_ranks)) if acc_focus_ranks else -1.0,
        "mean_accepted_vocab_rank": float(np.mean(acc_vocab_ranks)) if acc_vocab_ranks else -1.0,
        "mean_accepted_joint_rank": float(np.mean(acc_joint_ranks)) if acc_joint_ranks else -1.0,
        "mean_accepted_pair_rank": float(np.mean(acc_pair_ranks)) if acc_pair_ranks else -1.0,
        "mean_accepted_angle_rank": float(np.mean(acc_angle_ranks)) if acc_angle_ranks else -1.0,
        "angle_top2_plus_accept_rate": (
            float(sum(1 for r in acc_angle_ranks if r >= 1.0)) / float(len(acc_angle_ranks))
            if acc_angle_ranks
            else 0.0
        ),
        "mean_critic_stability": float(np.mean([c[0] for c in ep_critics])),
        "mean_critic_parsimony": float(np.mean([c[1] for c in ep_critics])),
        "mean_critic_aesthetics": float(np.mean([c[2] for c in ep_critics])),
        "episode_summaries": episode_summaries,
    }


def _snap_cos_sin_90(cs: np.ndarray, tol_deg: float = 10.0) -> np.ndarray:
    """Snap `(cos, sin)` to nearest 90-degree multiple ONLY if within `tol_deg` (preserves angled builds)."""
    theta = math.atan2(float(cs[1]), float(cs[0]))
    nearest = round(theta / (0.5 * math.pi)) * (0.5 * math.pi)
    diff = abs(math.atan2(math.sin(theta - nearest), math.cos(theta - nearest)))
    if math.degrees(diff) <= float(tol_deg):
        return np.array([math.cos(nearest), math.sin(nearest)], dtype=np.float32)
    return np.asarray(cs, dtype=np.float32)


def _rot_err_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Geodesic SO(3) angle error in degrees between two xyzw unit quaternions."""
    ra = quat_to_rotmat_np(q_a).astype(np.float64)
    rb = quat_to_rotmat_np(q_b).astype(np.float64)
    tr = float(np.trace(ra.T @ rb))
    cos_ang = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_ang)))


def _lookup_raw_omr_child_pose(
    rec: dict[str, Any],
    part_bank: Stage1PartBank,
    omr_file_index: dict[str, Path],
    omr_seq_cache: dict[str, list[dict[str, Any]]],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Resolve raw OMR world `(child_pos_mm, child_quat_xyzw)` from step record or `--omr-dir`."""
    if "child_pos_mm" in rec and "child_quat_xyzw" in rec:
        return (
            np.asarray(rec["child_pos_mm"], dtype=np.float32),
            np.asarray(rec["child_quat_xyzw"], dtype=np.float32),
        )
    sid = ZeroLeakageFilter.set_key(str(rec.get("set_id", "")))
    if sid not in omr_file_index:
        return None
    if sid not in omr_seq_cache:
        placed, _ = _parse_omr_placed_sequence(omr_file_index[sid], part_bank)
        omr_seq_cache[sid] = placed
    placed = omr_seq_cache[sid]
    if not placed:
        return None
    prior_v = [int(v) for v in rec["prior_vocab_idx"]]
    prior_pos = np.asarray(rec["prior_pos_mm"], dtype=np.float32)
    child_v = int(rec["child_vocab_idx"])
    w = len(prior_v)
    if w == 0 or w >= len(placed):
        return None
    # Match exact window ending at idx-1 with child at idx
    for idx in range(w, len(placed)):
        if int(placed[idx]["vocab_idx"]) != child_v:
            continue
        if int(placed[idx - 1]["vocab_idx"]) != prior_v[-1]:
            continue
        if float(np.linalg.norm(placed[idx - 1]["pos_mm"] - prior_pos[-1])) > 1e-2:
            continue
        if int(placed[idx - w]["vocab_idx"]) != prior_v[0]:
            continue
        if float(np.linalg.norm(placed[idx - w]["pos_mm"] - prior_pos[0])) > 1e-2:
            continue
        return (
            np.asarray(placed[idx]["pos_mm"], dtype=np.float32),
            np.asarray(placed[idx]["quat_xyzw"], dtype=np.float32),
        )
    return None


@torch.no_grad()
def diagnose_stage1_pose(
    model: Creator2Model,
    vocab: DynamicPartVocab,
    steps: Sequence[dict[str, Any]],
    part_bank: Stage1PartBank,
    *,
    omr_dir: str | Path | None = None,
    max_steps: int = 64,
    num_loops: int = 1,
    top_f_focus: int = 3,
    top_k_candidates: int = 4,
    top_p_pairs: int = 4,
    top_a_angles: int = 4,
    snap_angle_tol_deg: float = 10.0,
    stratified: bool = False,
    steps_per_set: int | None = None,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """5-level controlled pose-replay diagnostic isolating OMR physics, round-trip, pose, pair, and policy.

    Levels evaluated on identical real OMR prior scenes + PhysicsVerifier:
      - L0_raw_omr:                             Raw OMR world pose directly vs PhysicsVerifier
      - L1_gt_all:                              GT parts + GT ports + GT (cos_sin, delta_mm) round-trip
      - L2_gt_ports_model_pose:                 GT parts + GT ports + Model Top-1 (cos_sin, delta_mm)
      - L2_angle_top2 / L2_angle_top4:          GT parts + GT ports + Model Top-2 / Top-4 angle_mode + pred delta
      - L2_gt_angle_model_delta:                GT parts + GT ports + GT cos_sin + Model delta_mm
      - L2b_gt_ports_model_angle_zero_delta:    GT parts + GT ports + Model cos_sin + zero delta_mm
      - L2c_gt_ports_model_snap90_zero_delta:   GT parts + GT ports + 90-deg snapped cos_sin (±tol) + zero delta_mm
      - L3_gt_part_model_pair_top1 / topp / multi_angle: GT parent & child + Model Top-1 / Top-P / Top-P×Top-A
      - L4_full_model:                          Full autonomous model (zero GT hints, allow_fallback=False)
    """
    dev = torch.device(device)
    model = model.to(dev).eval()
    verifier = PhysicsVerifier(model.cfg.verifier)
    engine = Creator2AssemblyEngine(model=model, vocab=vocab, verifier=verifier, device=dev)
    e_vocab = vocab.e_vocab.to(dev)
    max_local = model.cfg.backbone.max_local_parts
    n_macro = model.cfg.backbone.num_global_blocks

    step_limit = None if (max_steps is None or int(max_steps) <= 0) else int(max_steps)
    sample_indices = (
        _stratified_indices(steps, step_limit, steps_per_set=steps_per_set, seed=seed)
        if stratified
        else list(range(len(steps)))[:step_limit]
    )

    omr_file_index: dict[str, Path] = {}
    if omr_dir is not None:
        omr_root = Path(omr_dir)
        for p in sorted(omr_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".ldr", ".mpd"):
                omr_file_index.setdefault(ZeroLeakageFilter.set_key(p.name), p)
    omr_seq_cache: dict[str, list[dict[str, Any]]] = {}

    def _new_bucket() -> dict[str, int]:
        return {"pass": 0, "penetration": 0, "pen_delta_gt_0p1": 0, "below_ground": 0, "floating": 0}

    def _record(bucket: dict[str, int], chk: Any, delta_norm: float = 0.0) -> None:
        if chk.valid:
            bucket["pass"] += 1
        elif chk.reason.startswith("below_ground_plane"):
            bucket["below_ground"] += 1
        elif chk.reason.startswith("penetration"):
            bucket["penetration"] += 1
            if delta_norm > 0.1:
                bucket["pen_delta_gt_0p1"] += 1
        else:
            bucket["floating"] += 1

    b_l0 = _new_bucket()
    b_l1 = _new_bucket()
    b_l2 = _new_bucket()
    b_l2_top2 = _new_bucket()
    b_l2_top4 = _new_bucket()
    b_l2_gt_ang = _new_bucket()
    b_l2b = _new_bucket()
    b_l2c = _new_bucket()
    b_l3_top1 = _new_bucket()
    b_l3_topp = _new_bucket()
    b_l3_topp_multi = _new_bucket()
    b_l4 = _new_bucket()
    l2_angle_errs: list[float] = []
    l2_delta_norms: list[float] = []
    l2_delta_errs: list[float] = []

    def _new_subset_counts() -> dict[str, int]:
        return {
            "count": 0,
            "L2": 0,
            "L2_angle_top2": 0,
            "L2_angle_top4": 0,
            "L2_gt_angle_model_delta": 0,
            "L2b": 0,
            "L2c": 0,
            "L3_top1": 0,
            "L3_topp": 0,
            "L3_topp_multi_angle": 0,
            "L4": 0,
        }

    sub_l0_pass = _new_subset_counts()
    sub_l1_pass = _new_subset_counts()

    steps_with_l0 = 0
    l0_pass_l1_pass = 0
    l0_pass_l1_fail = 0
    l0_fail_l1_pass = 0
    l0_fail_l1_fail = 0
    l0_l1_pos_errs: list[float] = []
    l0_l1_rot_errs: list[float] = []
    parallel_coaxial_count = 0
    non_stud_socket_l0_fail = 0
    l0_collision_skip_reasons: Counter[str] = Counter()
    press_fits = []
    failure_cases: list[dict[str, Any]] = []
    eval_set_ids: set[str] = set()

    evaluated = 0
    skipped_missing_vocab = 0
    cardinal_cs_list = [
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([-1.0, 0.0], dtype=np.float32),
        np.array([0.0, -1.0], dtype=np.float32),
    ]

    for sample_index in sample_indices:
        rec = steps[sample_index]
        vidxs = rec["prior_vocab_idx"]
        focus_j = int(rec["focus_idx_in_prior"])
        child_pid = part_bank.part_ids[int(rec["child_vocab_idx"])]
        prior_pids = [part_bank.part_ids[int(v)] for v in vidxs]
        if child_pid not in vocab or any(pid not in vocab for pid in prior_pids):
            skipped_missing_vocab += 1
            continue

        prior_parts: list[AssemblyPartState] = []
        for i, pid in enumerate(prior_pids):
            ve = vocab.get(pid)
            prior_parts.append(
                engine._make_part_state(
                    entry=ve,
                    instance_id=i,
                    pos_mm=np.asarray(rec["prior_pos_mm"][i], dtype=np.float32),
                    quat_xyzw=np.asarray(rec["prior_quat_xyzw"][i], dtype=np.float32),
                    color_role=int(rec["prior_color_role"][i]),
                    color_hex="#e85d19",
                    step_placed=int(rec["prior_step"][i]),
                    grounded=(i == 0),
                    subassembly_id="root",
                )
            )

        parent_part = prior_parts[focus_j]
        parent_ve = vocab.get(parent_part.part_id)
        child_ve = vocab.get(child_pid)
        pa_idx = int(rec["parent_port_idx"])
        cb_idx = int(rec["child_port_idx"])
        p_pos_all, p_nrm_all, _, _ = parent_ve.active_anchors()
        c_pos_all, c_nrm_all, _, _ = child_ve.active_anchors()
        if pa_idx >= int(p_pos_all.shape[0]) or cb_idx >= int(c_pos_all.shape[0]):
            skipped_missing_vocab += 1
            continue

        evaluated += 1
        gt_cs = np.asarray(rec["target_cos_sin"], dtype=np.float32)
        gt_delta = np.asarray(rec["target_delta_mm"], dtype=np.float32)
        p_a_pos = p_pos_all[pa_idx].cpu().numpy()
        p_a_nrm = p_nrm_all[pa_idx].cpu().numpy()
        c_a_pos = c_pos_all[cb_idx].cpu().numpy()
        c_a_nrm = c_nrm_all[cb_idx].cpu().numpy()

        def _make_cand(pw: np.ndarray, qw: np.ndarray) -> AssemblyPartState:
            return engine._make_part_state(
                entry=child_ve,
                instance_id=len(prior_parts),
                pos_mm=pw,
                quat_xyzw=qw,
                color_role=int(rec["child_color_role"]),
                color_hex="#e85d19",
                step_placed=len(prior_parts),
                grounded=False,
                subassembly_id="root",
            )

        def _check_world_pose(pw: np.ndarray, qw: np.ndarray) -> Any:
            return verifier.check_placement(_make_cand(pw, qw), prior_parts)

        def _check_pose(cs_vec: np.ndarray, d_vec: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
            pw, qw, _ = contact_manifold_to_world_pose(
                parent_pos_mm=parent_part.pos_mm,
                parent_quat_xyzw=parent_part.quat_xyzw,
                parent_anchor_pos_mm=p_a_pos,
                parent_anchor_normal=p_a_nrm,
                child_anchor_pos_mm=c_a_pos,
                child_anchor_normal=c_a_nrm,
                cos_theta=float(cs_vec[0]),
                sin_theta=float(cs_vec[1]),
                delta_mm=d_vec,
            )
            return _check_world_pose(pw, qw), pw, qw

        # Level 1: GT parts + GT ports + GT pose round-trip
        eval_set_ids.add(str(rec.get("set_id") or "__default__"))
        gt_dnorm = float(np.linalg.norm(gt_delta))
        chk_l1, pw_l1, qw_l1 = _check_pose(gt_cs, gt_delta)
        _record(b_l1, chk_l1, gt_dnorm)

        # Level 0: Raw OMR world pose directly vs PhysicsVerifier + L0 vs L1 failure attribution
        l0_is_pass: bool | None = None
        raw_pose = _lookup_raw_omr_child_pose(rec, part_bank, omr_file_index, omr_seq_cache)
        p_bank_e = part_bank.entries[int(rec["prior_vocab_idx"][focus_j])]
        c_bank_e = part_bank.entries[int(rec["child_vocab_idx"])]
        p_role_id = int(p_bank_e["port_roles"][pa_idx]) if pa_idx < len(p_bank_e["port_roles"]) else -1
        c_role_id = int(c_bank_e["port_roles"][cb_idx]) if cb_idx < len(c_bank_e["port_roles"]) else -1
        p_pilot = p_bank_e.get("pilot_ports") or []
        c_pilot = c_bank_e.get("pilot_ports") or []
        p_pilot_role = int(p_pilot[pa_idx]["role"]) if pa_idx < len(p_pilot) else None
        c_pilot_role = int(c_pilot[cb_idx]["role"]) if cb_idx < len(c_pilot) else None

        if raw_pose is not None:
            pw_l0, qw_l0 = raw_pose
            steps_with_l0 += 1
            cand_l0 = _make_cand(pw_l0, qw_l0)
            chk_l0 = verifier.check_placement(cand_l0, prior_parts)
            l0_is_pass = bool(chk_l0.valid)
            _record(b_l0, chk_l0, 0.0)
            pos_err = float(np.linalg.norm(pw_l1 - pw_l0))
            rot_err = _rot_err_deg(qw_l1, qw_l0)
            l0_l1_pos_errs.append(pos_err)
            l0_l1_rot_errs.append(rot_err)
            world_dot = float(
                (quat_to_rotmat_np(parent_part.quat_xyzw) @ p_a_nrm)
                @ (quat_to_rotmat_np(qw_l0) @ c_a_nrm)
            )
            if world_dot > 0.0:
                parallel_coaxial_count += 1
            if chk_l0.valid and chk_l1.valid:
                l0_pass_l1_pass += 1
            elif chk_l0.valid and not chk_l1.valid:
                l0_pass_l1_fail += 1
            elif not chk_l0.valid and chk_l1.valid:
                l0_fail_l1_pass += 1
            else:
                l0_fail_l1_fail += 1
            if chk_l0.compliant_indices or chk_l1.compliant_indices:
                press_fits.append({
                    "set_id": str(rec.get("set_id", "")),
                    "child_part_id": child_pid,
                    "l0_prior_indices": chk_l0.compliant_indices,
                    "l1_prior_indices": chk_l1.compliant_indices,
                })
            l0_colliders: list[dict[str, Any]] = []
            if not chk_l0.valid:
                if p_pilot_role is not None and c_pilot_role is not None:
                    if {p_pilot_role, c_pilot_role} != {1, 2}:
                        non_stud_socket_l0_fail += 1
                elif {p_role_id, c_role_id} != {0, 1}:
                    non_stud_socket_l0_fail += 1
                if chk_l0.colliding_indices:
                    cand_l0_obbs = part_to_obbs(cand_l0)
                    inspect_fn = None
                    if vocab.connector is not None:
                        from creator_base.connectors.contact import inspect_mating_gap as inspect_fn

                    for c_idx in chk_l0.colliding_indices:
                        other = prior_parts[int(c_idx)]
                        obb_pen, obb_gap = multi_obb_penetration_and_gap_mm(
                            cand_l0_obbs, part_to_obbs(other)
                        )
                        if inspect_fn is not None:
                            fg = inspect_fn(
                                vocab, cand_l0, other, verifier.cfg.penetration_tolerance_mm
                            )
                        else:
                            fg = {
                                "has_stud_socket_fine_check": True,
                                "has_axial_fine_check": False,
                                "mating_gap_triggered": False,
                                "mesh_clearance_mm": None,
                                "skip_reason": "missing_mesh_or_connector",
                                "closest_stud_socket_dist_mm": None,
                                "closest_stud_socket_angle_deg": None,
                                "closest_stud_socket_width_metric": None,
                                "closest_stud_socket_affinity": None,
                                "closest_axial_dist_mm": None,
                                "closest_axial_angle_deg": None,
                                "closest_axial_roles": None,
                            }
                        skip_reason = str(fg["skip_reason"])
                        l0_collision_skip_reasons[skip_reason] += 1
                        mesh_clr = fg["mesh_clearance_mm"]
                        l0_colliders.append(
                            {
                                "prior_idx": int(c_idx),
                                "is_focus_parent": bool(int(c_idx) == focus_j),
                                "part_id": str(other.part_id),
                                "obb_penetration_mm": round(float(obb_pen), 4),
                                "obb_gap_mm": round(float(obb_gap), 4),
                                "mating_gap_triggered": bool(fg["mating_gap_triggered"]),
                                "mesh_clearance_mm": (
                                    round(float(mesh_clr), 4) if mesh_clr is not None else None
                                ),
                                "skip_reason": skip_reason,
                                "regime": fg.get("regime", "illegal_penetration"),
                                "press_fit_gate": fg.get("press_fit_gate"),
                                "axial_radial_gap_mm": fg.get("axial_radial_gap_mm"),
                                "axial_whole_gap_mm": fg.get("axial_whole_gap_mm"),
                                "axial_shoulder_bracket_mm": fg.get("axial_shoulder_bracket_mm"),
                                "axial_end_gap_mm": fg.get("axial_end_gap_mm"),
                                "axial_gate": fg.get("axial_gate"),
                                "stud_gate": fg.get("stud_gate"),
                                "has_stud_socket_fine_check": bool(fg["has_stud_socket_fine_check"]),
                                "has_axial_fine_check": bool(fg["has_axial_fine_check"]),
                                "closest_stud_socket_dist_mm": fg["closest_stud_socket_dist_mm"],
                                "closest_stud_socket_angle_deg": fg["closest_stud_socket_angle_deg"],
                                "closest_stud_socket_width_metric": fg["closest_stud_socket_width_metric"],
                                "closest_stud_socket_affinity": fg["closest_stud_socket_affinity"],
                                "closest_axial_dist_mm": fg["closest_axial_dist_mm"],
                                "closest_axial_angle_deg": fg["closest_axial_angle_deg"],
                                "closest_axial_roles": fg["closest_axial_roles"],
                            }
                        )
            if (not chk_l0.valid or not chk_l1.valid) and len(failure_cases) < 32:
                failure_cases.append(
                    {
                        "set_id": str(rec.get("set_id", "")),
                        "parent_part_id": parent_part.part_id,
                        "child_part_id": child_pid,
                        "parent_role_id": p_role_id,
                        "child_role_id": c_role_id,
                        "pilot_parent_role": p_pilot_role,
                        "pilot_child_role": c_pilot_role,
                        "world_normal_dot": round(world_dot, 4),
                        "gt_delta_norm_mm": round(gt_dnorm, 4),
                        "l0_valid": bool(chk_l0.valid),
                        "l0_reason": str(chk_l0.reason),
                        "l0_colliders": l0_colliders,
                        "l1_valid": bool(chk_l1.valid),
                        "l1_reason": str(chk_l1.reason),
                        "l0_l1_pos_err_mm": round(pos_err, 4),
                        "l0_l1_rot_err_deg": round(rot_err, 3),
                    }
                )
        elif not chk_l1.valid and len(failure_cases) < 32:
            failure_cases.append(
                {
                    "set_id": str(rec.get("set_id", "")),
                    "parent_part_id": parent_part.part_id,
                    "child_part_id": child_pid,
                    "parent_role_id": p_role_id,
                    "child_role_id": c_role_id,
                    "pilot_parent_role": p_pilot_role,
                    "pilot_child_role": c_pilot_role,
                    "gt_delta_norm_mm": round(gt_dnorm, 4),
                    "l0_valid": None,
                    "l1_valid": False,
                    "l1_reason": str(chk_l1.reason),
                }
            )

        # Build multiscale context around GT focus for Level 2 & Level 3
        adj = verifier.build_contact_graph(prior_parts)
        ctx = build_multiscale_context(
            parts=prior_parts,
            e_vocab=e_vocab,
            adjacency=adj,
            focus_idx=focus_j,
            max_local_parts=max_local,
            num_global_blocks=n_macro,
            current_step=int(rec["child_step"]),
            device=dev,
        )
        hits = np.flatnonzero(ctx.local_indices == focus_j)
        gt_local_slot = int(hits[0]) if len(hits) > 0 else 0
        out = model.forward_step(
            macro_e_part=ctx.macro_e_part,
            macro_meta=ctx.macro_meta,
            macro_mask=ctx.macro_mask,
            local_e_part=ctx.local_e_part,
            local_meta=ctx.local_meta,
            local_pos_mm=ctx.local_pos_mm,
            local_quat_xyzw=ctx.local_quat_xyzw,
            local_mask=ctx.local_mask,
            local_contact_types=ctx.local_contact_types,
            e_vocab=e_vocab,
            num_loops=num_loops,
            focus_index=torch.tensor([n_macro + gt_local_slot], dtype=torch.long, device=dev),
        )
        gt_focus_feat = out.backbone.local_tokens[:, gt_local_slot]
        p_anc = engine._pack_anchors(parent_ve.vocab_index)
        c_anc = engine._pack_anchors(child_ve.vocab_index)

        # Level 2: GT parts + GT ports + Model (cos_sin, delta_mm)
        cm = model.heads.contact_manifold(
            summary_token=out.backbone.summary_token,
            focus_feat=gt_focus_feat,
            parent_anchor_pos_mm=p_anc["pos_mm"],
            parent_anchor_normal=p_anc["normal"],
            parent_anchor_type_logits=p_anc["type_logits"],
            parent_anchor_feat=p_anc["feat"],
            child_anchor_pos_mm=c_anc["pos_mm"],
            child_anchor_normal=c_anc["normal"],
            child_anchor_type_logits=c_anc["type_logits"],
            child_anchor_feat=c_anc["feat"],
            parent_anchor_idx=torch.tensor([pa_idx], dtype=torch.long, device=dev),
            child_anchor_idx=torch.tensor([cb_idx], dtype=torch.long, device=dev),
        )
        pred_cs = cm.cos_sin[0].cpu().numpy().astype(np.float32)
        pred_delta = cm.delta_mm[0].cpu().numpy().astype(np.float32)
        cos_err = float(np.clip(np.dot(pred_cs, gt_cs) / max(float(np.linalg.norm(gt_cs)), 1e-6), -1.0, 1.0))
        l2_angle_errs.append(float(math.degrees(math.acos(cos_err))))
        l2_delta_norms.append(float(np.linalg.norm(pred_delta)))
        l2_delta_errs.append(float(np.linalg.norm(pred_delta - gt_delta)))

        pred_dnorm = float(np.linalg.norm(pred_delta))
        chk_l2, _, _ = _check_pose(pred_cs, pred_delta)
        _record(b_l2, chk_l2, pred_dnorm)

        # Level 2 multi-angle: pure-model Top-2 / Top-4 angle_mode_logits with predicted delta
        raw_cs_np = (
            cm.raw_cos_sin[0].cpu().numpy().astype(np.float32)
            if cm.raw_cos_sin is not None
            else pred_cs
        )
        if cm.angle_mode_logits is not None:
            am_order = torch.argsort(cm.angle_mode_logits[0], descending=True).cpu().tolist()
            cand_angles_cs = [
                cardinal_cs_list[m] if m < 4 else raw_cs_np for m in am_order
            ]
        else:
            cand_angles_cs = [pred_cs]

        chk_l2_top2 = chk_l2
        if not chk_l2_top2.valid and len(cand_angles_cs) >= 2:
            c2, _, _ = _check_pose(cand_angles_cs[1], pred_delta)
            if c2.valid:
                chk_l2_top2 = c2
        _record(b_l2_top2, chk_l2_top2, pred_dnorm)

        chk_l2_top4 = chk_l2_top2
        if not chk_l2_top4.valid and len(cand_angles_cs) >= 3:
            for cs_alt in cand_angles_cs[2:4]:
                c_alt, _, _ = _check_pose(cs_alt, pred_delta)
                if c_alt.valid:
                    chk_l2_top4 = c_alt
                    break
        _record(b_l2_top4, chk_l2_top4, pred_dnorm)

        # Level 2 GT-angle + model-delta oracle ceiling (isolates angle error vs micro-displacement)
        chk_l2_gt_ang, _, _ = _check_pose(gt_cs, pred_delta)
        _record(b_l2_gt_ang, chk_l2_gt_ang, pred_dnorm)

        # Level 2b: zero delta_mm (isolates delta > 0.1 mm bypassing mating_gap)
        zero_d = np.zeros(3, dtype=np.float32)
        chk_l2b, _, _ = _check_pose(pred_cs, zero_d)
        _record(b_l2b, chk_l2b, 0.0)
        # Level 2c: 90-deg local compliance snap + zero delta_mm (isolates 2.7-4.7 deg lever-arm)
        snap_cs = _snap_cos_sin_90(pred_cs, tol_deg=snap_angle_tol_deg)
        chk_l2c, _, _ = _check_pose(snap_cs, zero_d)
        _record(b_l2c, chk_l2c, 0.0)

        # Level 3: GT parent & child + Model Top-1 / Top-P port pair & pose (top_a=1 baseline)
        proposals = engine._predict_contact_poses_topk(
            summary_token=out.backbone.summary_token,
            focus_feat=gt_focus_feat,
            parent_part=parent_part,
            parent_anchors=p_anc,
            child_anchors=c_anc,
            top_p_pairs=top_p_pairs,
            top_a_angles=1,
        )
        l3_passed = False
        first_chk = None
        first_dnorm = 0.0
        for p_rank, (pw, qw, _app, _pv, dnorm, _pa, _ca, _pbin) in enumerate(proposals):
            chk = _check_world_pose(pw, qw)
            if p_rank == 0:
                first_chk = chk
                first_dnorm = dnorm
            if chk.valid:
                l3_passed = True
                _record(b_l3_topp, chk, dnorm)
                break
        if first_chk is not None:
            _record(b_l3_top1, first_chk, first_dnorm)
            if not l3_passed:
                _record(b_l3_topp, first_chk, first_dnorm)

        # Level 3 multi-angle: GT parent & child + Model Top-P pairs x Top-A angles
        l3_multi_passed = l3_passed
        if l3_passed:
            b_l3_topp_multi["pass"] += 1
        elif int(top_a_angles) > 1:
            proposals_ma = engine._predict_contact_poses_topk(
                summary_token=out.backbone.summary_token,
                focus_feat=gt_focus_feat,
                parent_part=parent_part,
                parent_anchors=p_anc,
                child_anchors=c_anc,
                top_p_pairs=top_p_pairs,
                top_a_angles=max(1, min(int(top_a_angles), 5)),
            )
            for pw, qw, _app, _pv, dnorm, _pa, _ca, _pbin in proposals_ma:
                chk_ma = _check_world_pose(pw, qw)
                if chk_ma.valid:
                    l3_multi_passed = True
                    _record(b_l3_topp_multi, chk_ma, dnorm)
                    break
            if not l3_multi_passed and first_chk is not None:
                _record(b_l3_topp_multi, first_chk, first_dnorm)
        elif first_chk is not None:
            _record(b_l3_topp_multi, first_chk, first_dnorm)

        # Level 4: Full autonomous model (zero GT hints, allow_fallback=False)
        trial_parts = list(prior_parts)
        engine.action_queue.clear()
        ir, _ = engine.step_build(
            parts=trial_parts,
            step_id=len(prior_parts) + 1,
            num_loops=num_loops,
            top_k_candidates=top_k_candidates,
            top_f_focus=top_f_focus,
            top_p_pairs=top_p_pairs,
            adaptive_max_angles=max(1, min(int(top_a_angles), 5)),
            force_op="ADD",
            allow_fallback=False,
            prefer_model_pose=True,
        )
        l4_passed = ir is not None
        if l4_passed:
            b_l4["pass"] += 1
        else:
            d4 = engine.last_step_diagnostics
            if int(d4.get("reject_below_ground", 0)) > int(d4.get("reject_penetration", 0)):
                b_l4["below_ground"] += 1
            elif int(d4.get("reject_penetration", 0)) > 0:
                b_l4["penetration"] += 1
                if int(d4.get("reject_penetration_delta_gt_0p1mm", 0)) > 0:
                    b_l4["pen_delta_gt_0p1"] += 1
            else:
                b_l4["floating"] += 1

        def _accum_subset(sub: dict[str, int]) -> None:
            sub["count"] += 1
            if chk_l2.valid:
                sub["L2"] += 1
            if chk_l2_top2.valid:
                sub["L2_angle_top2"] += 1
            if chk_l2_top4.valid:
                sub["L2_angle_top4"] += 1
            if chk_l2_gt_ang.valid:
                sub["L2_gt_angle_model_delta"] += 1
            if chk_l2b.valid:
                sub["L2b"] += 1
            if chk_l2c.valid:
                sub["L2c"] += 1
            if first_chk is not None and first_chk.valid:
                sub["L3_top1"] += 1
            if l3_passed:
                sub["L3_topp"] += 1
            if l3_multi_passed:
                sub["L3_topp_multi_angle"] += 1
            if l4_passed:
                sub["L4"] += 1

        if l0_is_pass is True:
            _accum_subset(sub_l0_pass)
        if chk_l1.valid:
            _accum_subset(sub_l1_pass)

    def _summarize(bucket: dict[str, int], denom: int | None = None) -> dict[str, Any]:
        d = evaluated if denom is None else denom
        return {
            "pass_rate": float(bucket["pass"]) / max(float(d), 1.0),
            **bucket,
        }

    def _summarize_subset(sub: dict[str, int]) -> dict[str, Any]:
        n = int(sub["count"])
        denom = max(float(n), 1.0)
        return {
            "count": n,
            **{
                f"{k}_pass_rate": (float(sub[k]) / denom if n > 0 else 0.0)
                for k in (
                    "L2",
                    "L2_angle_top2",
                    "L2_angle_top4",
                    "L2_gt_angle_model_delta",
                    "L2b",
                    "L2c",
                    "L3_top1",
                    "L3_topp",
                    "L3_topp_multi_angle",
                    "L4",
                )
            },
        }

    n_mesh = sum(1 for i in range(len(vocab)) if vocab.get_by_index(i).mesh is not None)
    return {
        "steps_evaluated": evaluated,
        "sets_covered": len(eval_set_ids),
        "sample_indices": sample_indices,
        "stratified": bool(stratified),
        "steps_per_set": steps_per_set,
        "top_a_angles": int(top_a_angles),
        "steps_with_l0": steps_with_l0,
        "steps_skipped_missing_vocab": skipped_missing_vocab,
        "fine_mesh_ratio": float(n_mesh) / max(float(len(vocab)), 1.0),
        "connector_physics_enabled": 1.0 if vocab.connector is not None else 0.0,
        "L2_mean_angle_err_deg": float(np.mean(l2_angle_errs)) if l2_angle_errs else 0.0,
        "L2_mean_pred_delta_norm_mm": float(np.mean(l2_delta_norms)) if l2_delta_norms else 0.0,
        "L2_mean_delta_err_mm": float(np.mean(l2_delta_errs)) if l2_delta_errs else 0.0,
        "L0_raw_omr": _summarize(b_l0, denom=steps_with_l0) if steps_with_l0 > 0 else None,
        "L0_vs_L1_audit": {
            "steps_with_l0": steps_with_l0,
            "l0_pass_l1_pass": l0_pass_l1_pass,
            "l0_pass_l1_fail": l0_pass_l1_fail,
            "l0_fail_l1_pass": l0_fail_l1_pass,
            "l0_fail_l1_fail": l0_fail_l1_fail,
            "mean_l0_l1_pos_err_mm": float(np.mean(l0_l1_pos_errs)) if l0_l1_pos_errs else 0.0,
            "max_l0_l1_pos_err_mm": float(np.max(l0_l1_pos_errs)) if l0_l1_pos_errs else 0.0,
            "mean_l0_l1_rot_err_deg": float(np.mean(l0_l1_rot_errs)) if l0_l1_rot_errs else 0.0,
            "max_l0_l1_rot_err_deg": float(np.max(l0_l1_rot_errs)) if l0_l1_rot_errs else 0.0,
            "parallel_coaxial_count": parallel_coaxial_count,
            "non_stud_socket_l0_fail_count": non_stud_socket_l0_fail,
            "has_stud_socket_fine_check": True,
            "has_axial_fine_check": vocab.connector is not None,
            "l0_collision_skip_reasons": dict(sorted(l0_collision_skip_reasons.items())),
            "compliant_press_fits": press_fits,
        },
        "L1_gt_all": _summarize(b_l1),
        "L2_gt_ports_model_pose": _summarize(b_l2),
        "L2_angle_top2": _summarize(b_l2_top2),
        "L2_angle_top4": _summarize(b_l2_top4),
        "L2_gt_angle_model_delta": _summarize(b_l2_gt_ang),
        "L2b_gt_ports_model_angle_zero_delta": _summarize(b_l2b),
        "L2c_gt_ports_model_snap90_zero_delta": _summarize(b_l2c),
        "L3_gt_part_model_pair_top1": _summarize(b_l3_top1),
        "L3_gt_part_model_pair_topp": _summarize(b_l3_topp),
        "L3_gt_part_model_pair_topp_multi_angle": _summarize(b_l3_topp_multi),
        "L4_full_model": _summarize(b_l4),
        "L0_pass_subset": _summarize_subset(sub_l0_pass) if steps_with_l0 > 0 else None,
        "L1_pass_subset": _summarize_subset(sub_l1_pass),
        "failure_cases": failure_cases,
    }
