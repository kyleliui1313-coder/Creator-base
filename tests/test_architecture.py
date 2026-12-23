"""Unit tests for Creator 2 (~39.8M) core architecture, geometry, vocab, and multi-scale context."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import (
    AssemblyPartState,
    build_multiscale_context,
    compute_pairwise_3d_features,
)
from creator_base.geometry.mesh_io import (
    load_mesh,
    make_box_mesh,
    make_brick_mesh,
    sample_part_surface,
)
from creator_base.models.creator2 import Creator2Model
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def test_parameter_budget_within_40m() -> None:
    cfg = Creator2Config.from_yaml("configs/creator2_40m.yaml")
    model = Creator2Model(cfg, include_aux_heads=False)
    summary = model.parameter_summary()

    assert 3.8e6 <= summary["mesh2token"] <= 4.6e6
    assert 9.0e6 <= summary["vision_stem"] <= 11.0e6
    assert 19.5e6 <= summary["backbone"] <= 22.5e6
    assert 3.2e6 <= summary["heads"] <= 4.2e6
    assert summary["mtp_subhead"] < 0.8e6
    assert summary["total_inference"] <= 40.0e6


def test_true_mm_sampling_and_ldraw_dat_loading(tmp_path: Path) -> None:
    small = make_box_mesh((10.0, 10.0, 10.0), name="small_10mm")
    large = make_box_mesh((50.0, 50.0, 50.0), name="large_50mm")
    s_small = sample_part_surface(small, num_points=512, seed=1)
    s_large = sample_part_surface(large, num_points=512, seed=1)

    assert s_small.points.shape == (512, 7)
    assert s_small.global_feat.shape == (4,)
    # No unit-sphere normalization: 50mm box must have ~5x larger scaled coords than 10mm box
    max_small = float(np.abs(s_small.points[:, :3]).max())
    max_large = float(np.abs(s_large.points[:, :3]).max())
    assert max_large > 4.0 * max_small

    # LDraw .dat parsing (1 LDU = 0.4 mm)
    dat_file = tmp_path / "test_part.dat"
    dat_file.write_text(
        "0 Test LDraw triangle & quad\n"
        "3 16 0 0 0 20 0 0 0 0 20\n"
        "4 16 0 0 0 20 0 0 20 -24 0 0 -24 0\n",
        encoding="utf-8",
    )
    loaded = load_mesh(dat_file)
    assert loaded.faces.shape == (3, 3)
    # 20 LDU * 0.4 mm/LDU = 8.0 mm
    assert np.isclose(loaded.extents[0], 8.0, atol=1e-4)


def test_dynamic_vocab_and_3d_bpe_recursive_folding() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    vocab = DynamicPartVocab(model.mesh2token)

    vocab.register_mesh("brick_2x4", make_brick_mesh(2, 4, 3))
    vocab.register_mesh("brick_2x2", make_brick_mesh(2, 2, 3))
    assert len(vocab) == 2
    assert vocab.e_vocab.shape == (2, 448)

    # Fold 2 placed parts into a rigid subassembly + mirrored twin
    placed = [
        {"part_id": "brick_2x4", "pos_mm": [0.0, 4.8, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
        {"part_id": "brick_2x2", "pos_mm": [0.0, 14.4, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
    ]
    sub = vocab.fold_subassembly("left_suspension", placed)
    sub_mirror = vocab.fold_subassembly("right_suspension", placed, mirror_axis=0)
    assert sub.is_folded and sub_mirror.is_folded
    assert len(vocab) == 4
    assert vocab.e_vocab.shape == (4, 448)

    vocab.clear_folded()
    assert len(vocab) == 2


def test_vision_stem_all_four_modes_constant_136_tokens() -> None:
    cfg = Creator2Config()
    vision = Creator2Model(cfg).vision_stem.eval()
    focus_q = torch.randn(1, 448)

    with torch.no_grad():
        # 1. Single 640x640 wild image (pose-free)
        img1 = torch.randn(1, 3, 640, 640)
        toks_single = vision(images=img1, focus_query=focus_q)
        assert toks_single.shape == (1, 136, 448)

        # 2. 4-view 640x640 real-time inspection with known camera params
        img4 = torch.randn(1, 4, 3, 640, 640)
        cam4 = torch.randn(1, 4, 16)
        toks_4v = vision(images=img4, focus_query=focus_q, camera_params=cam4)
        assert toks_4v.shape == (1, 136, 448)

        # 3. Dual-stream target (68) + current render (68) = 136
        pyr_tgt = vision.encode_pyramid(img1)
        pyr_cur = vision.encode_pyramid(torch.randn(1, 3, 640, 640))
        toks_dual = vision.forward_dual_stream(pyr_tgt, pyr_cur, focus_query=focus_q)
        assert toks_dual.shape == (1, 136, 448)

        # 4. No-image free blind-box mode + style latent
        style = torch.randn(1, 64)
        toks_none = vision(images=None, focus_query=focus_q, style_latent=style)
        assert toks_none.shape == (1, 136, 448)


def test_pairwise_3d_translation_invariance_and_multiscale_500_parts() -> None:
    pos = torch.randn(1, 12, 3) * 30.0
    quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 12, 4).clone()
    shift = torch.tensor([[[123.4, -56.7, 89.1]]])

    f1 = compute_pairwise_3d_features(pos, quat)
    f2 = compute_pairwise_3d_features(pos + shift, quat)
    assert torch.allclose(f1, f2, atol=1e-5)

    # Scale test: 500 parts (>256) must compress cleanly into <=256 local + <=64 global macro blocks
    e_vocab = torch.randn(4, 448)
    parts = [
        AssemblyPartState(
            instance_id=i,
            part_id=f"p{i % 4}",
            vocab_index=i % 4,
            pos_mm=np.array([(i % 20) * 16.0, (i // 400) * 9.6, ((i // 20) % 20) * 16.0], dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=np.array([15.8, 9.6, 15.8], dtype=np.float32),
            grounded=(i < 400),
        )
        for i in range(500)
    ]
    ctx = build_multiscale_context(parts, e_vocab, focus_idx=250)
    assert len(ctx.local_indices) == 256
    assert int(ctx.local_mask.sum().item()) == 256
    assert 1 <= int(ctx.macro_mask.sum().item()) <= 64


def test_recurrent_backbone_depths_r1_to_r4() -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()
    B, L = 1, 8
    e_vocab = torch.randn(6, 448)
    with torch.no_grad():
        for R in (1, 2, 3, 4):
            out = model.forward_step(
                macro_e_part=torch.randn(B, 64, 448),
                macro_meta=torch.randn(B, 64, 13),
                macro_mask=torch.zeros(B, 64, dtype=torch.bool),
                local_e_part=torch.randn(B, L, 448),
                local_meta=torch.randn(B, L, 16),
                local_pos_mm=torch.randn(B, L, 3) * 20.0,
                local_quat_xyzw=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(B, L, 4).clone(),
                local_mask=torch.ones(B, L, dtype=torch.bool),
                e_vocab=e_vocab,
                num_loops=R,
            )
            assert out.backbone.num_loops == R
            assert out.actions.focus_logits.shape == (B, 64 + L)
            assert out.actions.op_logits.shape == (B, 5)
            assert out.actions.vocab_logits.shape == (B, 6)
            assert out.actions.critic_scores.shape == (B, 3)
            assert out.actions.mtp.op_logits.shape == (B, 2, 5)
