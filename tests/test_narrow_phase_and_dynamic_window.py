"""Regression tests for PR-A: narrow-phase physics acceleration & dynamic local window."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.models.creator2 import Creator2Model
from creator_base.verifier.physics_verifier import PhysicsVerifier, part_to_obbs


def test_fast_witness_v2_matches_exact_grid_on_solid_and_boundary(tmp_path) -> None:
    """2-stage fast-witness early exit rejects deep overlaps and preserves 0.05 mm boundaries."""
    pytest.importorskip("trimesh.ray.ray_pyembree")
    import trimesh

    from creator_base import rollout_trace
    from creator_base.connectors import solid

    block = SimpleNamespace(mesh=trimesh.creation.box(extents=(8.0, 8.0, 8.0)), centroid_mm=np.zeros(3))
    fast = solid.solid_gap(block, block, np.eye(3), np.array([4.0, 0.0, 0.0], dtype=np.float64), 0.05)
    assert fast is not None and fast < -0.05

    clear = solid.solid_gap(block, block, np.eye(3), np.array([8.02, 0.0, 0.0], dtype=np.float64), 0.05)
    assert clear is not None and clear >= 0.0

    # Stage 2 hollow-shell coverage: two 1.5 mm perimeter walls around a 9 mm air cavity (12x8x12 mm)
    # so all 7 Stage-1 center/face probes land in air and Stage-2 0.75 mm wall-inset probes certify.
    left_wall = trimesh.creation.box(extents=(1.5, 8.0, 12.0))
    left_wall.apply_translation((-5.25, 0.0, 0.0))
    right_wall = trimesh.creation.box(extents=(1.5, 8.0, 12.0))
    right_wall.apply_translation((5.25, 0.0, 0.0))
    hollow = SimpleNamespace(mesh=trimesh.util.concatenate([left_wall, right_wall]), centroid_mm=np.zeros(3))
    with rollout_trace.trace_step(tmp_path / "hollow_trace.jsonl", 0, 0) as tr:
        hollow_gap = solid.solid_gap(hollow, hollow, np.eye(3), np.array([0.0, 0.0, 0.0], dtype=np.float64), 0.05)
    assert hollow_gap is not None and hollow_gap < -0.05
    assert tr is not None and tr.stats["solid_fast_witness_exits"] == 1


def test_rel_se3_cache_canonicalization_and_safety_guards(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """_pair_gap canonicalizes (a,b) and never caches press-fit, None, near-boundary, or near-gate stud."""
    import sys
    import types

    calls: list[tuple[int, int]] = []
    next_result: dict = {"mesh_clearance_mm": 0.25, "regime": "rigid", "method": "mesh", "selected_dist_mm": None}

    def _fake_inspect(v, p0, p1, tol, exact_depth=False, fast_verdict_only=True):
        calls.append((p0.vocab_index, p1.vocab_index))
        return dict(next_result)

    try:
        import creator_base.connectors.contact as contact_mod
        monkeypatch.setattr(contact_mod, "inspect_mating_gap", _fake_inspect)
    except ModuleNotFoundError:
        # CI runners without optional pyembree/embreex still execute the full _pair_gap cache safety test.
        stub = types.ModuleType("creator_base.connectors.contact")
        stub.inspect_mating_gap = _fake_inspect  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "creator_base.connectors.contact", stub)

    class _FakeVocab:
        connector = object()

        def __len__(self) -> int:
            return 2

        def get_by_index(self, idx: int) -> SimpleNamespace:
            return SimpleNamespace(mesh=object(), bbox_size_mm=np.array([16.0, 9.6, 16.0], dtype=np.float32))

    vocab = _FakeVocab()
    entries = [vocab.get_by_index(0), vocab.get_by_index(1)]
    vocab.get_by_index = lambda i: entries[i]  # type: ignore[method-assign]

    ver = PhysicsVerifier()
    ver.bind_connector_vocab(vocab)  # type: ignore[arg-type]

    a = AssemblyPartState(0, "a", 0, np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([16.0, 9.6, 16.0], dtype=np.float32))
    b = AssemblyPartState(1, "b", 1, np.array([8.0, 0.0, 0.0], dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([16.0, 9.6, 16.0], dtype=np.float32))
    ba, bb = part_to_obbs(a), part_to_obbs(b)

    # Safe rigid verdict: (b, a) canonicalizes to (a, b) and hits cache on second call
    ver._pair_gap(b, a, bb, ba, exact_depth=False)
    ver._pair_gap(a, b, ba, bb, exact_depth=False)
    assert calls == [(0, 1)]

    # Translation invariance: shifting both parts by (+50, 0, -30) hits the same relative-SE(3) entry
    a_s = AssemblyPartState(0, "a", 0, np.array([50.0, 0.0, -30.0], dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([16.0, 9.6, 16.0], dtype=np.float32))
    b_s = AssemblyPartState(1, "b", 1, np.array([58.0, 0.0, -30.0], dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([16.0, 9.6, 16.0], dtype=np.float32))
    ver._pair_gap(a_s, b_s, part_to_obbs(a_s), part_to_obbs(b_s), exact_depth=False)
    assert calls == [(0, 1)]

    # Exact-depth cache hits are also counted via rel_se3_pair_cache_hits
    from creator_base import rollout_trace

    with rollout_trace.trace_step(tmp_path / "cache_trace.jsonl", 0, 0) as tr:
        ver._pair_gap(a, b, ba, bb, exact_depth=True)
        ver._pair_gap(b, a, bb, ba, exact_depth=True)
    assert len(calls) == 2
    assert tr is not None and tr.stats["rel_se3_pair_cache_hits"] == 1

    # Guarded non-cacheable cases must always re-invoke inspect_mating_gap
    for payload in [
        {"mesh_clearance_mm": 0.0, "regime": "compliant_press_fit", "method": "mesh", "selected_dist_mm": None},
        {"mesh_clearance_mm": None, "regime": "rigid", "method": "mesh", "selected_dist_mm": None},
        {"mesh_clearance_mm": -0.048, "regime": "rigid", "method": "mesh", "selected_dist_mm": None},
        {"mesh_clearance_mm": 0.25, "regime": "rigid", "method": "stud", "selected_dist_mm": 0.349},
    ]:
        ver._mesh_gaps.clear()
        calls.clear()
        next_result = payload
        ver._pair_gap(a, b, ba, bb, exact_depth=False)
        ver._pair_gap(a, b, ba, bb, exact_depth=False)
        assert len(calls) == 2


def test_rel_se3_cache_no_quantization_collision_across_discontinuity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two poses differing by 4e-6 mm across a 0 mm vs 2.0 mm discontinuity must NEVER share a cache entry."""
    import sys
    import types

    def _step_inspect(v, p0, p1, tol, exact_depth=False, fast_verdict_only=True):
        dx = float(p1.pos_mm[0] - p0.pos_mm[0])
        if dx <= 8.0:
            return {"mesh_clearance_mm": 0.0, "regime": "rigid", "method": "mesh", "selected_dist_mm": None}
        return {"mesh_clearance_mm": -2.0, "regime": "illegal_penetration", "method": "mesh", "selected_dist_mm": None}

    try:
        import creator_base.connectors.contact as contact_mod
        monkeypatch.setattr(contact_mod, "inspect_mating_gap", _step_inspect)
    except ModuleNotFoundError:
        stub = types.ModuleType("creator_base.connectors.contact")
        stub.inspect_mating_gap = _step_inspect  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "creator_base.connectors.contact", stub)

    class _FakeVocab:
        connector = object()

        def __len__(self) -> int:
            return 2

        def get_by_index(self, idx: int) -> SimpleNamespace:
            return SimpleNamespace(mesh=object(), bbox_size_mm=np.array([16.0, 9.6, 16.0], dtype=np.float32))

    vocab = _FakeVocab()
    entries = [vocab.get_by_index(0), vocab.get_by_index(1)]
    vocab.get_by_index = lambda i: entries[i]  # type: ignore[method-assign]

    ver = PhysicsVerifier()
    ver.bind_connector_vocab(vocab)  # type: ignore[arg-type]

    a = AssemblyPartState(0, "a", 0, np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([16.0, 9.6, 16.0], dtype=np.float32))
    b_safe = AssemblyPartState(1, "b", 1, np.array([8.0, 0.0, 0.0], dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([16.0, 9.6, 16.0], dtype=np.float32))
    # 4e-6 mm shift would have collided under the old 1e-5 mm quantization bucket.
    b_pen = AssemblyPartState(1, "b", 1, np.array([8.0 + 4e-6, 0.0, 0.0], dtype=np.float32), np.array([0, 0, 0, 1.0], dtype=np.float32), np.array([16.0, 9.6, 16.0], dtype=np.float32))
    ba = part_to_obbs(a)

    pen_safe, _, _ = ver._pair_gap(a, b_safe, ba, part_to_obbs(b_safe), exact_depth=True)
    assert pen_safe == 0.0

    # Must NOT hit b_safe's cached 0.0 mm result.
    pen_cached, _, _ = ver._pair_gap(a, b_pen, ba, part_to_obbs(b_pen), exact_depth=True)
    ver._mesh_gaps.clear()
    pen_uncached, _, _ = ver._pair_gap(a, b_pen, ba, part_to_obbs(b_pen), exact_depth=True)
    assert pen_cached == 2.0
    assert pen_cached == pen_uncached


def test_dynamic_local_window_and_empty_macro_skip_parity() -> None:
    """Dynamic L_local trimming + CPU skip_empty_macro match full padded L=64 reference < 1e-4."""
    torch.manual_seed(7)
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    d = cfg.backbone.d_model
    e_vocab = torch.randn(32, d)

    L_act = 10
    macro_e = torch.randn(1, 64, d)
    macro_m = torch.randn(1, 64, 13)
    macro_mask = torch.zeros(1, 64, dtype=torch.bool)
    loc_e_pad = torch.zeros(1, 64, d)
    loc_e_pad[:, :L_act] = torch.randn(1, L_act, d)
    loc_m_pad = torch.zeros(1, 64, 16)
    loc_m_pad[:, :L_act] = torch.randn(1, L_act, 16)
    loc_p_pad = torch.zeros(1, 64, 3)
    loc_p_pad[:, :L_act] = torch.randn(1, L_act, 3) * 15.0
    loc_q_pad = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(1, 64, 4).clone()
    loc_mask_pad = torch.zeros(1, 64, dtype=torch.bool)
    loc_mask_pad[:, :L_act] = True
    loc_ct_pad = torch.zeros(1, 64, 64, dtype=torch.long)

    with torch.enable_grad():
        o_ref = model.forward_step(
            macro_e_part=macro_e, macro_meta=macro_m, macro_mask=macro_mask,
            local_e_part=loc_e_pad, local_meta=loc_m_pad, local_pos_mm=loc_p_pad,
            local_quat_xyzw=loc_q_pad, local_mask=loc_mask_pad, local_contact_types=loc_ct_pad,
            e_vocab=e_vocab, num_loops=2,
        )
    with torch.no_grad():
        o_fast = model.forward_step(
            macro_e_part=macro_e, macro_meta=macro_m, macro_mask=macro_mask,
            local_e_part=loc_e_pad[:, :L_act], local_meta=loc_m_pad[:, :L_act],
            local_pos_mm=loc_p_pad[:, :L_act], local_quat_xyzw=loc_q_pad[:, :L_act],
            local_mask=loc_mask_pad[:, :L_act], local_contact_types=loc_ct_pad[:, :L_act, :L_act],
            e_vocab=e_vocab, num_loops=2,
        )
    assert float((o_ref.actions.vocab_logits.detach() - o_fast.actions.vocab_logits).abs().max()) < 1e-4
    assert float((o_ref.actions.focus_logits[:, : 64 + L_act].detach() - o_fast.actions.focus_logits).abs().max()) < 1e-4
    assert o_fast.backbone.macro_tokens.shape == (1, 64, d)
