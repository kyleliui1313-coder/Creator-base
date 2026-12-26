"""Tiny online Stage 3 regression using the same synthetic OMR workspace as Stage 2."""

import json
import sys

import numpy as np
import pytest
import torch
from test_stage2_vision_pipeline import _make_tiny_stage1_and_omr_workspace

from creator_base.cli import main
from creator_base.models.creator2 import Creator2Model
from creator_base.train.losses import grpo_policy_loss
from creator_base.train.stage2 import prepare_stage2_vision_cache
from creator_base.train.stage3 import _datasets, load_policy


def test_grpo_mixed_and_equal_rewards():
    logits = torch.zeros(2, requires_grad=True)
    ref = logits.detach()
    grpo_policy_loss(logits, ref, ref, torch.tensor([-1., 1.])).total.backward()
    assert logits.grad[0] > 0 and logits.grad[1] < 0
    logits.grad.zero_()
    grpo_policy_loss(logits, ref, ref, torch.ones(2)).total.backward()
    assert torch.equal(logits.grad, torch.zeros(2))
    with pytest.raises(ValueError):
        grpo_policy_loss(logits, ref, ref, torch.ones(1))


def test_train_and_eval_stage3(tmp_path, monkeypatch):
    pytest.importorskip("trimesh.ray.ray_pyembree")
    from creator_base import connectors

    class SyntheticPilot:
        def __init__(self, folder):
            from creator_base.connectors.model import Field
            from creator_base.connectors.profile import MetricHead
            self.model = Field().eval()
            self.metric = MetricHead().eval()

        def ports(self, vertices, faces):
            return [dict(role=r, feature=torch.zeros(24), tangent=np.array([1., 0., 0.]),
                         normal=np.array([0, n, 0], np.float32),
                         point=np.array([0, y, 0], np.float32), width=4.8)
                    for r, n, y in ((1, 1, 9.6), (2, -1, 0))]

    monkeypatch.setattr(connectors, "Pilot", SyntheticPilot)
    torch.manual_seed(12)
    root, omr, lib, cfg = _make_tiny_stage1_and_omr_workspace(tmp_path)
    cache = tmp_path / "cache"
    prepare_stage2_vision_cache(stage1_data_dir=root, omr_dir=omr, ldraw_dir=lib, out_dir=cache,
                                image_size=128, num_views=2, stage3_targets=True)
    sets = _datasets(root, cache)
    assert set(sets["train"]).isdisjoint(sets["val"])
    model = Creator2Model(cfg, include_aux_heads=True)
    ckpt = tmp_path / "stage2.pt"
    torch.save(dict(model=model.state_dict(), stage2_cfg={}), ckpt)
    common = ["--stage1-data-dir", str(root), "--vision-cache-dir", str(cache),
              "--ldraw-dir", str(lib), "--device", "cpu", "--steps", "1", "--views", "2",
              "--image-size", "128", "--group-size", "2", "--horizon", "2", "--num-loops", "1"]
    for mode, split in (("train", "train"), ("eval", "val")):
        out = tmp_path / mode
        monkeypatch.setattr(sys, "argv", ["creator-base", mode + "-stage3", "--out-dir", str(out),
                                          "--ckpt", str(ckpt), *common])
        main()
        row = json.loads((out / "history.jsonl").read_text())
        assert row["set_id"] in sets[split] and row["split"] == split
        assert sum(row["reasons"].values()) == 4
        summary = json.loads((out / "summary.json").read_text())
        assert summary["unique_sets"] == 1 and summary["acceptance"] == row["acceptance"]
        assert 0 <= row["silhouette_iou"] <= 1
        if mode == "train":
            assert row["updated"] and row["qat"] and row["replay_error"] < 1e-4
            ckpt = out / "last_stage3.pt"
            trained = load_policy(ckpt, cfg)
            assert torch.equal(next(model.mesh2token.parameters()), next(trained.mesh2token.parameters()))
            assert any(not torch.equal(a, b) for a, b in zip(model.heads.critic.parameters(),
                                                             trained.heads.critic.parameters()))
        else:
            assert "updated" not in row and not (out / "last_stage3.pt").exists()

    partial = tmp_path / "partial.pt"
    torch.save({"model": {}, "stage2_cfg": {}}, partial)
    with pytest.raises(ValueError, match="Incomplete"):
        load_policy(partial, cfg)
    meta_path = root / "stage1_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["set_ids"]["val"].append(meta["set_ids"]["train"][0])
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Overlapping"):
        _datasets(root, cache)
