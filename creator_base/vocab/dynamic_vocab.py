"""Dynamic 3D Part Vocabulary (E_vocab) and 3D BPE Recursive Mesh Folding."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from creator_base.geometry.kinematics import quat_to_rotmat_np
from creator_base.geometry.mesh_io import (
    TriangleMesh,
    load_mesh,
    merge_meshes,
    sample_part_surface,
)
from creator_base.models.mesh2token import Mesh2Token


@dataclass
class VocabPartEntry:
    """Single registered part or recursively folded rigid subassembly in E_vocab."""

    part_id: str
    vocab_index: int
    e_part: torch.Tensor              # [448]
    anchor_pos_mm: torch.Tensor       # [16, 3]
    anchor_normal: torch.Tensor       # [16, 3]
    anchor_type_logits: torch.Tensor  # [16, 6]
    anchor_feat: torch.Tensor         # [16, 64]
    bbox_size_mm: np.ndarray          # [3]
    mesh: TriangleMesh | None = None
    is_folded: bool = False
    children_spec: list[dict] = field(default_factory=list)


class DynamicPartVocab:
    """Open-vocabulary 3D part cache separating static geometry memory from reasoning.

    - Any .glb/.fbx/.stl/.dat mesh is encoded ONCE via Mesh2Token into E_vocab [V_dyn, 448].
    - During assembly, part embeddings & 16 contact anchors are retrieved in O(1).
    - Supports 3D BPE recursive folding: verified rigid subassemblies are merged,
      encoded in ~2 ms, and temporarily registered into the active session E_vocab
      for 1-step mirrored or arbitrary-angle placement.
    """

    def __init__(self, encoder: Mesh2Token, device: torch.device | str = "cpu") -> None:
        self.encoder = encoder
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

        was_training = self.encoder.training
        self.encoder.eval()
        out = self.encoder(pts, gf)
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
            mesh=mesh,
            is_folded=is_folded,
            children_spec=list(children_spec or []),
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
        mesh = load_mesh(path, ldraw_search_dirs=ldraw_search_dirs, scale_to_mm=scale_to_mm)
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
            - pos_mm: array-like [3]
            - quat_xyzw: array-like [4]
            - color: optional str

        If mirror_axis is specified (0=X, 1=Y, 2=Z), produces the mirrored rigid
        subassembly mesh so symmetrical modules (left/right suspension, scissor doors)
        can be placed in 1 step with zero cumulative error.
        """
        transformed_meshes: list[TriangleMesh] = []
        children_spec: list[dict] = []

        for item in placed_parts:
            entry = self.get(item["part_id"])
            if entry.mesh is None:
                raise ValueError(f"Part '{item['part_id']}' has no cached mesh for folding.")
            R = quat_to_rotmat_np(np.asarray(item["quat_xyzw"], dtype=np.float32))
            t = np.asarray(item["pos_mm"], dtype=np.float32)
            m = entry.mesh.transformed(R, t)
            transformed_meshes.append(m)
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

        if mirror_axis is not None:
            verts[:, mirror_axis] *= -1.0
            # Flip winding order to keep outward normals consistent after reflection.
            faces = faces[:, [0, 2, 1]]

        folded_mesh = TriangleMesh(vertices=verts, faces=faces, name=subassembly_id)
        for spec in children_spec:
            rel = np.asarray(spec["pos_mm"], dtype=np.float32) - centroid
            if mirror_axis is not None:
                rel[mirror_axis] *= -1.0
            spec["local_pos_mm"] = rel.tolist()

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
