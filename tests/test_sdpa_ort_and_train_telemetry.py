"""Regression tests for PR-B: SDPA parity, ORT v4 quant-policy cache, L_macro=0 skip, and TrainingPerfMonitor."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from creator_base.config import Creator2Config
from creator_base.export.onnx_export import INT8_QUANT_POLICY
from creator_base.inference.ort_backend import (
    _EXPORT_MANIFEST_VERSION,
    ORTCreator2Backend,
    compute_onnx_export_fingerprint,
)
from creator_base.models.creator2 import Creator2Model
from creator_base.models.layers import MultiHeadAttentionQKNorm
from creator_base.train.telemetry import TrainingPerfMonitor, compute_grad_norm


def test_sdpa_parity_partial_and_all_masked_rows() -> None:
    """P0-5 regression: SDPA matches manual attention < 1e-5 on BOTH partial and all-False masked rows."""
    torch.manual_seed(7)
    attn = MultiHeadAttentionQKNorm(dim=64, n_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 12, 64)
    bias = torch.randn(2, 4, 12, 12) * 0.2
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[0, 8:] = False
    mask[1, :] = False  # all-masked row must equal uniform mean(v) identically to manual path

    with torch.no_grad():
        attn.use_sdpa = False
        y_man = attn(x, attn_bias=bias, key_padding_mask=mask)
        attn.use_sdpa = True
        y_sdpa = attn(x, attn_bias=bias, key_padding_mask=mask)
    assert torch.isfinite(y_sdpa).all()
    assert float((y_man - y_sdpa).abs().max()) < 1e-5


def test_ort_manifest_v5_quant_policy_fingerprint_and_dynamic_macro_zero(tmp_path: Path) -> None:
    """GPT #4 + Exp 12 regression: manifest v5 binds quant_policy and L_macro=0 matches PyTorch FP32 < 1e-4."""
    torch.manual_seed(11)
    assert _EXPORT_MANIFEST_VERSION == 5
    cfg = Creator2Config()
    model = Creator2Model(cfg).eval()

    fp_a = compute_onnx_export_fingerprint(
        model, local_parts_export_len=8, opset_version=17, precision="int8", quant_policy=INT8_QUANT_POLICY
    )
    fp_b = compute_onnx_export_fingerprint(
        model, local_parts_export_len=8, opset_version=17, precision="int8", quant_policy="legacy_quint8_all"
    )
    assert fp_a != fp_b

    ort_fp32 = ORTCreator2Backend.from_model(
        model, tmp_path / "ort_v5", precision="fp32", local_parts_export_len=8, reuse_existing=False
    )
    assert ort_fp32._supports_dynamic_macro
    manifest = json.loads((tmp_path / "ort_v5" / "fp32" / "export_manifest.json").read_text(encoding="utf8"))
    assert manifest["version"] == 5
    assert manifest["quant_policy"] == "fp32"

    d = cfg.backbone.d_model
    L = 6
    e_vocab = torch.randn(16, d)
    kw = dict(
        macro_e_part=torch.zeros(1, 64, d),
        macro_meta=torch.zeros(1, 64, 13),
        macro_mask=torch.zeros(1, 64, dtype=torch.bool),  # triggers L_macro=0 skip in ORT!
        local_e_part=torch.randn(1, L, d),
        local_meta=torch.randn(1, L, 16),
        local_pos_mm=torch.randn(1, L, 3) * 15.0,
        local_quat_xyzw=torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(1, L, 4).clone(),
        local_mask=torch.ones(1, L, dtype=torch.bool),
        local_contact_types=torch.zeros(1, L, L, dtype=torch.long),
        e_vocab=e_vocab,
        num_loops=2,
    )
    with torch.no_grad():
        o_pt = model.forward_step(**kw)
        o_ort = ort_fp32.forward_step(**kw)

    assert o_ort.actions.focus_logits.shape == o_pt.actions.focus_logits.shape
    assert float((o_pt.actions.vocab_logits - o_ort.actions.vocab_logits).abs().max()) < 1e-4
    assert float((o_pt.actions.focus_logits[:, 64:] - o_ort.actions.focus_logits[:, 64:]).abs().max()) < 1e-4
    assert float(o_ort.actions.focus_logits[:, :64].max()) <= -1e3


def test_training_perf_monitor_tracks_grad_norm_data_wait_throughput_and_mfu() -> None:
    """Verify TrainingPerfMonitor tracks GradNorm, data_wait_ratio, samples/s, and MFU accurately."""
    lin = torch.nn.Linear(32, 16)
    x = torch.randn(4, 32)
    loss = lin(x).pow(2).mean()
    loss.backward()
    gn = compute_grad_norm(lin)
    assert gn > 0.0

    mon = TrainingPerfMonitor(active_params=39_200_000, device="cpu", window_size=8, gpu_peak_tflops=121.0)
    mon.start_epoch()
    time.sleep(0.005)
    wait_ms = mon.mark_data_ready()
    time.sleep(0.010)
    rec = mon.mark_step_end(batch_size=8, seq_len=176, num_loops=2, grad_norm=gn)

    assert wait_ms > 0.0 and rec.compute_ms > 0.0
    assert rec.est_tflops > 0.0 and rec.est_mfu is not None and rec.est_mfu > 0.0
    s = mon.summary()
    assert s["steps"] == 1
    assert 0.0 < s["data_wait_ratio"] < 1.0
    assert s["samples_per_sec"] > 0.0
    assert s["grad_norm_mean"] > 0.0
    assert s["est_mfu"] > 0.0


def test_stage1_cli_context_cache_and_fp16_bf16_validation(monkeypatch, tmp_path: Path) -> None:
    """Regression: cmd_train_stage1 uses enable_context_cache (no TypeError) and rejects --fp16 + --bf16."""
    from types import SimpleNamespace
    import pytest

    from creator_base import cli
    from creator_base.train.stages import Stage2VisionSFTTrainer, StageTrainConfig

    # Stage2VisionSFTTrainer must always initialize last_grad_norm before any step runs.
    cfg = Creator2Config()
    s2 = Stage2VisionSFTTrainer(Creator2Model(cfg), StageTrainConfig(device="cpu"))
    assert s2.last_grad_norm is None

    # Reject simultaneous --fp16 and --bf16 cleanly
    bad_args = SimpleNamespace(
        fp16=True, bf16=True, device="cpu", config=None, data_dir=str(tmp_path), out_dir=str(tmp_path),
        epochs=1, batch_size=2, grad_accum_steps=1, muon_lr=1e-3, adamw_lr=1e-4, num_loops=1,
        max_local_parts=8, hard_neg_prob=0.0, freeze_mesh2token=True, gradient_checkpointing=False,
        context_cache_mib=0, num_workers=0, init_stage0b=None, resume=None, seed=42,
    )
    with pytest.raises(ValueError, match="fp16|bf16"):
        cli.cmd_train_stage1(bad_args)

    # Verify enable_context_cache receives 4:1 train/val split and dataset ctor gets no context_cache_mib kwarg
    cache_calls: list[tuple[str, int]] = []

    class _FakeBank:
        e_vocab = torch.zeros(4, cfg.backbone.d_model)

        @classmethod
        def load(cls, _path):
            return cls()

    class _FakeDS:
        def __init__(self, data_dir, split="train", part_bank=None, max_local_parts=32, hard_neg_prob=0.25):
            self.split = split
            self.part_bank = part_bank

        def __len__(self) -> int:
            return 1

        def enable_context_cache(self, budget_bytes: int) -> None:
            cache_calls.append((self.split, int(budget_bytes)))

    monkeypatch.setattr(cli, "Stage1PartBank", _FakeBank)
    monkeypatch.setattr(cli, "Stage1SequenceDataset", _FakeDS)
    monkeypatch.setattr(cli, "fit_stage1", lambda *a, **kw: [])

    good_args = SimpleNamespace(**{**vars(bad_args), "fp16": False, "bf16": False, "context_cache_mib": 100})
    cli.cmd_train_stage1(good_args)
    assert cache_calls == [("train", 80 * 1024**2), ("val", 20 * 1024**2)]

