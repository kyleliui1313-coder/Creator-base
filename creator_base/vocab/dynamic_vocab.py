"""Dynamic 3D Part Vocabulary (E_vocab) and 3D BPE Recursive Mesh Folding."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from creator_base.connectors import Pilot

import numpy as np
import torch

from creator_base.geometry.kinematics import (
    mirror_quat_np,
    mirror_rotation_matrix_np,
    quat_to_rotmat_np,
)
from creator_base.geometry.mesh_io import (
    TriangleMesh,
    load_mesh,
    merge_meshes,
    sample_part_surface,
)
from creator_base.models.mesh2token import Mesh2Token


@dataclass
class VocabPartEntry:
    """Single registered part or recursively folded rigid subassembly in E_vocab.

    All anchor coordinates (`anchor_pos_mm`), `obb_center_offset_mm`, and
    `collision_boxes_local` share the EXACT same canonical local origin:
    the part's surface centroid (`centroid_mm` in raw mesh coordinates).
    """

    part_id: str
    vocab_index: int
    e_part: torch.Tensor              # [448]
    anchor_pos_mm: torch.Tensor       # [16, 3] relative to part centroid
    anchor_normal: torch.Tensor       # [16, 3]
    anchor_type_logits: torch.Tensor  # [16, 6]
    anchor_feat: torch.Tensor         # [16, 64]
    bbox_size_mm: np.ndarray          # [3]
    centroid_mm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    obb_center_offset_mm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    collision_boxes_local: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
    mesh: TriangleMesh | None = None
    is_folded: bool = False
    children_spec: list[dict] = field(default_factory=list)
    # Unbounded CPU connector records, expressed relative to centroid_mm.
    ports: list[dict] = field(default_factory=list)
    # Variable-length real ports enriched with Mesh2Token.query_ports semantics (Plan B)
    port_pos_mm: torch.Tensor | None = None      # [M, 3]
    port_normal: torch.Tensor | None = None      # [M, 3]
    port_type_logits: torch.Tensor | None = None # [M, 6]
    port_feat: torch.Tensor | None = None        # [M, 64]

    def active_anchors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pos_mm, normal, type_logits, feat), preferring exact real ports when present."""
        if (
            self.port_pos_mm is not None
            and self.port_normal is not None
            and self.port_type_logits is not None
            and self.port_feat is not None
            and self.port_pos_mm.shape[0] > 0
        ):
            return self.port_pos_mm, self.port_normal, self.port_type_logits, self.port_feat
        return (
            self.anchor_pos_mm,
            self.anchor_normal,
            self.anchor_type_logits,
            self.anchor_feat,
        )


class DynamicPartVocab:
    """Open-vocabulary 3D part cache separating static geometry memory from reasoning.

    - Any .glb/.fbx/.stl/.dat mesh is encoded ONCE via Mesh2Token into E_vocab [V_dyn, 448].
    - When a connector detector (`creator_base.connectors.Pilot`) is bound, variable-length
      exact 3D ports (`0.0395 mm` P95) are queried through `Mesh2Token.query_ports` over all
      33 spatial tokens to produce exact `(port_pos_mm, port_normal, port_type_logits, port_feat)`.
    - Supports 3D BPE recursive folding: verified rigid subassemblies are merged,
      encoded in ~2 ms, and temporarily registered into the active session E_vocab
      for 1-step mirrored or arbitrary-angle placement.
    """

    def __init__(self, encoder: Mesh2Token, device: torch.device | str = "cpu",
                 *, connector: Pilot | None = None) -> None:
        self.encoder = encoder
        self.connector = connector
        self.device = torch.device(device)
        self._entries: list[VocabPartEntry] = []
        self._id_to_idx: dict[str, int] = {}
        self._e_vocab_cache: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, part_id: str) -> bool:
        return part_id in self._id_to_idx

    @property
    def part_ids(self) -> list[str]:
        return [e.part_id for e in self._entries]

    @property
    def e_vocab(self) -> torch.Tensor:
        """Dynamic vocabulary matrix E_vocab [V_dyn, 448] on target device."""
        if not self._entries:
            return torch.empty(0, self.encoder.cfg.d_vocab, device=self.device)
        if self._e_vocab_cache is None:
            self._e_vocab_cache = torch.stack(
                [e.e_part for e in self._entries], dim=0
            ).to(self.device)
        return self._e_vocab_cache

    def get(self, part_id: str) -> VocabPartEntry:
        return self._entries[self._id_to_idx[part_id]]

    def get_by_index(self, idx: int) -> VocabPartEntry:
        return self._entries[idx]

    @torch.no_grad()
    def register_mesh(
        self,
        part_id: str,
        mesh: TriangleMesh,
        is_folded: bool = False,
        children_spec: list[dict] | None = None,
        seed: int = 42,
    ) -> VocabPartEntry:
        """Encode a TriangleMesh once and register it into E_vocab."""
        sampled = sample_part_surface(
            mesh,
            num_points=self.encoder.cfg.num_surface_points,
            uniform_ratio=self.encoder.cfg.uniform_ratio,
            physical_scale_mm=self.encoder.cfg.physical_scale_mm,
            seed=seed,
        )
        pts = torch.from_numpy(sampled.points).unsqueeze(0).to(self.device)
        gf = torch.from_numpy(sampled.global_feat).unsqueeze(0).to(self.device)

        # Express collision boxes in the canonical centroid-centered local frame
        c_mm = sampled.centroid_mm.astype(np.float32)
        obb_offset = (sampled.bbox_center_mm - c_mm).astype(np.float32)
        if mesh.collision_boxes is not None:
            local_boxes = [
                (
                    (np.asarray(bc, dtype=np.float32) - c_mm).astype(np.float32),
                    np.asarray(bsz, dtype=np.float32).copy(),
                    np.asarray(brot, dtype=np.float32).copy(),
                )
                for bc, bsz, brot in mesh.collision_boxes
            ]
        else:
            local_boxes = [
                (obb_offset.copy(), sampled.bbox_size_mm.astype(np.float32).copy(), np.eye(3, dtype=np.float32))
            ]

        ports: list[dict] = []
        if self.connector is not None:
            ports = [
                dict(p, point=np.asarray(p["point"], dtype=np.float32) - c_mm)
                for p in self.connector.ports(mesh.vertices, mesh.faces)
            ]

        was_training = self.encoder.training
        self.encoder.eval()
        out = self.encoder(pts, gf)

        port_pos_mm = None
        port_normal = None
        port_type_logits = None
        port_feat = None
        if ports:
            p_pos_np = np.stack([np.asarray(p["point"], dtype=np.float32) for p in ports], axis=0)
            p_nrm_np = np.stack([np.asarray(p["normal"], dtype=np.float32) for p in ports], axis=0)
            p_pos_t = torch.from_numpy(p_pos_np).unsqueeze(0).to(self.device)
            p_nrm_t = torch.from_numpy(p_nrm_np).unsqueeze(0).to(self.device)
            pq = self.encoder.query_ports(out, p_pos_t, p_nrm_t)
            port_pos_mm = pq.anchor_pos_mm[0].detach().cpu()
            port_normal = pq.anchor_normal[0].detach().cpu()
            port_type_logits = pq.anchor_type_logits[0].detach().cpu()
            port_feat = pq.anchor_feat[0].detach().cpu()
            for idx_p, rec in enumerate(ports):
                rec["role_logits"] = port_type_logits[idx_p].numpy()
                rec["port_feat"] = port_feat[idx_p].numpy()

        if was_training:
            self.encoder.train()

        idx = self._id_to_idx.get(part_id, len(self._entries))
        entry = VocabPartEntry(
            part_id=part_id,
            vocab_index=idx,
            e_part=out.e_part[0].detach().cpu(),
            anchor_pos_mm=out.anchor_pos_mm[0].detach().cpu(),
            anchor_normal=out.anchor_normal[0].detach().cpu(),
            anchor_type_logits=out.anchor_type_logits[0].detach().cpu(),
            anchor_feat=out.anchor_feat[0].detach().cpu(),
            bbox_size_mm=sampled.bbox_size_mm,
            centroid_mm=c_mm,
            obb_center_offset_mm=obb_offset,
            collision_boxes_local=local_boxes,
            mesh=mesh,
            is_folded=is_folded,
            children_spec=list(children_spec or []),
            ports=ports,
            port_pos_mm=port_pos_mm,
            port_normal=port_normal,
            port_type_logits=port_type_logits,
            port_feat=port_feat,
        )

        if part_id in self._id_to_idx:
            self._entries[idx] = entry
        else:
            self._entries.append(entry)
            self._id_to_idx[part_id] = idx
        self._e_vocab_cache = None
        return entry

    def register_file(
        self,
        path: str | Path,
        part_id: str | None = None,
        ldraw_search_dirs: Sequence[str | Path] = (),
        scale_to_mm: float = 1.0,
    ) -> VocabPartEntry:
        """Load any .glb / .fbx / .stl / .dat file and register it into E_vocab."""
        mesh = load_mesh(path, ldraw_search_dirs=ldraw_search_dirs, scale_to_mm=scale_to_mm,
                         strict=self.connector is not None)
        return self.register_mesh(part_id or mesh.name, mesh)

    def fold_subassembly(
        self,
        subassembly_id: str,
        placed_parts: Sequence[dict],
        mirror_axis: int | None = None,
    ) -> VocabPartEntry:
        """3D BPE Recursive Mesh Folding: merge rigid subassembly meshes into E_vocab.

        Each item in placed_parts must contain:
            - part_id: str (must exist in this vocab with mesh)
            - pos_mm: array-like [3] (world position of part centroid)
            - quat_xyzw: array-like [4]
            - color: optional str

        If mirror_axis is specified (0=X, 1=Y, 2=Z), produces the mirrored rigid
        subassembly mesh, mirrored constituent collision boxes, and mirrored child
        orientations (`local_quat_xyzw`) so symmetrical modules can be placed in 1 step.
        """
        transformed_meshes: list[TriangleMesh] = []
        world_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        children_spec: list[dict] = []

        for item in placed_parts:
            entry = self.get(item["part_id"])
            if entry.mesh is None:
                raise ValueError(f"Part '{item['part_id']}' has no cached mesh for folding.")
            R = quat_to_rotmat_np(np.asarray(item["quat_xyzw"], dtype=np.float32))
            t = np.asarray(item["pos_mm"], dtype=np.float32)

            # Transform mesh around its canonical centroid so vertices align with pos_mm & anchors
            centered_verts = entry.mesh.vertices - entry.centroid_mm[None, :]
            centered_mesh = TriangleMesh(
                vertices=centered_verts,
                faces=entry.mesh.faces.copy(),
                name=entry.part_id,
            )
            m = centered_mesh.transformed(R, t)
            transformed_meshes.append(m)

            # Preserve exact constituent sub-boxes in world space for multi-OBB collision checks
            src_boxes = entry.collision_boxes_local or [
                (entry.obb_center_offset_mm, entry.bbox_size_mm, np.eye(3, dtype=np.float32))
            ]
            for bc, bsz, brot in src_boxes:
                world_boxes.append(
                    (
                        (R @ bc + t).astype(np.float32),
                        bsz.copy(),
                        (R @ brot).astype(np.float32),
                    )
                )

            children_spec.append(
                {
                    "part_id": item["part_id"],
                    "pos_mm": t.tolist(),
                    "quat_xyzw": np.asarray(item["quat_xyzw"], dtype=np.float32).tolist(),
                    "color": item.get("color", "#cccccc"),
                }
            )

        merged = merge_meshes(transformed_meshes, name=subassembly_id)
        # Re-center merged subassembly around its centroid so local frame is clean.
        centroid = merged.centroid
        verts = merged.vertices - centroid[None, :]
        faces = merged.faces.copy()

        local_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for bc, bsz, brot in world_boxes:
            rel_c = (bc - centroid).astype(np.float32)
            rel_r = brot.astype(np.float32)
            if mirror_axis is not None:
                rel_c[mirror_axis] *= -1.0
                rel_r = mirror_rotation_matrix_np(rel_r, mirror_axis)
            local_boxes.append((rel_c, bsz.copy(), rel_r))

        if mirror_axis is not None:
            verts[:, mirror_axis] *= -1.0
            # Flip winding order to keep outward normals consistent after reflection.
            faces = faces[:, [0, 2, 1]]

        folded_mesh = TriangleMesh(
            vertices=verts,
            faces=faces,
            name=subassembly_id,
            collision_boxes=local_boxes,
        )
        for spec in children_spec:
            rel = np.asarray(spec["pos_mm"], dtype=np.float32) - centroid
            q_local = np.asarray(spec["quat_xyzw"], dtype=np.float32)
            if mirror_axis is not None:
                rel[mirror_axis] *= -1.0
                q_local = mirror_quat_np(q_local, mirror_axis)
            spec["local_pos_mm"] = rel.tolist()
            spec["local_quat_xyzw"] = q_local.tolist()

        return self.register_mesh(
            part_id=subassembly_id,
            mesh=folded_mesh,
            is_folded=True,
            children_spec=children_spec,
        )

    def clear_folded(self) -> None:
        """Remove temporary session-scoped folded subassemblies while preserving base parts."""
        base_entries = [e for e in self._entries if not e.is_folded]
        self._entries = []
        self._id_to_idx = {}
        for idx, entry in enumerate(base_entries):
            entry.vocab_index = idx
            self._entries.append(entry)
            self._id_to_idx[entry.part_id] = idx
        self._e_vocab_cache = None
