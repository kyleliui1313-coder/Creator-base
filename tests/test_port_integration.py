from collections import Counter
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
from creator_base.train.stages import ZeroLeakageFilter
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.vocab.dynamic_vocab import DynamicPartVocab

LIB = Path("data/raw/ldraw")


def test_nested_lock():
    lock = {"zero_leakage_exclusions": {"excluded_ldraw_part_ids": ["3001.dat"],
            "heldout_omr_set_ids": {"vehicles": ["123-1"], "other": ["111-2"]}}}
    guard = ZeroLeakageFilter(lock)
    assert not guard.is_part_allowed("parts/3001.DAT")
    assert not guard.is_part_allowed("3001")
    assert not guard.is_omr_set_allowed("123-1_Car.mpd")
    assert not guard.is_omr_set_allowed("111-2")
    assert guard.is_omr_set_allowed("123-10")
    with pytest.raises(ValueError):
        ZeroLeakageFilter(dict(lock, corpus_summary={"heldout_omr_sets_count": 3}))


def test_step_boundaries_and_duplicate_submodels(tmp_path):
    from creator_base.geometry.stage0b_contacts import parse_ldraw_assembly
    ref = "1 16 0 0 0 1 0 0 0 1 0 0 0 1 "
    path = tmp_path / "toy.mpd"
    path.write_text("\n".join(["0 FILE main.ldr", ref+"child.ldr", ref+"child.ldr",
                               "0 FILE child.ldr", ref+"a.dat", "0 STEP", ref+"b.dat",
                               "0 ROTSTEP 0 90 0 REL", ref+"c.dat"]))
    rows = parse_ldraw_assembly(path)
    assert [r.step_index for r in rows] == [0, 1, 2, 0, 1, 2]
    assert rows[0].scope == rows[2].scope != rows[3].scope


def test_contact_metrics_weight_actual_cells_and_pairs():
    from creator_base.train.stage0b import summarize_validation
    stats = summarize_validation(dict(contact_tp=[1, 0], contact_fp=[0, 1], contact_fn=[0, 9],
                                      positive_pairs=[1, 9], top1_hits=[1, 0]))
    assert stats["val_contact_top1_acc"] == .1
    assert stats["val_contact_f1"] == pytest.approx(2/12)


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("embreex")
    pytest.importorskip("scipy")
    if not (Path("checkpoints/connectors_v2/extended.pt").exists() and LIB.exists()):
        pytest.skip("Local pilot weights and LDraw data required")
    from creator_base.connectors import Pilot
    model = Creator2Model()
    vocab = DynamicPartVocab(model.mesh2token, connector=Pilot())
    for part in ("3001", "3003", "3029", "99773", "4519", "2780", "32017"):
        vocab.register_file(LIB / "parts" / (part + ".dat"), part, [LIB])
    return Creator2AssemblyEngine(model, vocab)


def test_unbounded_centered_cache(engine):
    part = engine.vocab.get("3029")
    assert len(part.ports) == 96
    assert part.anchor_feat.shape == (16, 64)
    assert part.e_part.shape == (448,)
    world = np.stack([q["point"] for q in part.ports if q["role"] == 1]) + part.centroid_mm
    assert np.max(abs(world[:,1])) < .1


def test_step_uses_detected_port_indices_and_child_width(engine):
    from creator_base.train.omr_steps import LocalStep, step_batch, make_hard_negative_step_batch
    p, c = engine.vocab.get("3001"), engine.vocab.get("3029")
    parent = engine._make_part_state(p, 0, [0., 20., 0.], [0, 0, 0, 1], 0, "grey", 0, True, "a")
    pos, rot, _ = engine.connector_pose(parent, c)
    child = engine._make_part_state(c, 1, pos, rot, 0, "grey", 1, False, "a")
    cache = {}
    for e, idx in ((p, 2), (c, 65)):
        cache[e.part_id] = dict(anchor_valid=np.array([True]),
                                anchor_type=np.array([e.ports[idx]["role"] - 1]),
                                anchor_pos_mm=e.port_pos_mm[[idx]].numpy(),
                                anchor_normal=e.port_normal[[idx]].numpy())
    step = LocalStep("test", [parent], 0, child, (0, 0))
    batch = step_batch(step, cache, engine)
    assert batch["target_pair_flat_idx"].item() == 2 * 96 + 65
    for kind in ("wrong_anchor", "wrong_part"):
        neg = make_hard_negative_step_batch(step, cache, engine, kind=kind, verify=False)
        width = neg["child_anchors"]["pos_mm"].shape[1]
        assert divmod(neg["target_pair_flat_idx"].item(), width) == (
            neg["parent_anchor_idx"].item(), neg["child_anchor_idx"].item())


def test_actual_pose_and_obstruction(engine):
    from creator_base.verifier.physics_verifier import PhysicsVerifier
    from creator_base.geometry.kinematics import quat_to_rotmat_np
    a, b = engine.vocab.get("3001"), engine.vocab.get("3003")
    quat = [0., np.sin(.32), 0., np.cos(.32)]
    parent = engine._make_part_state(a, 0, [2., 20., 6.], quat, 0, "grey", 0, True, "a")
    pos, rot, approach = engine.connector_pose(parent, b)
    child = engine._make_part_state(b, 1, pos, rot, 0, "grey", 1, False, "a")
    check = engine.verifier.check_placement
    assert not PhysicsVerifier().check_placement(child, [parent]).valid
    assert check(child, [parent]).support_indices == [0]
    assert check(child, [parent]).valid
    assert engine.verifier.build_contact_graph([parent,child])[0] == [(1,1)]
    assert engine.verifier.evaluate_assembly([parent,child]).zero_penetration
    assert not check(replace(child, pos_mm=pos + approach*.5), [parent]).valid
    assert not check(replace(child, pos_mm=pos + quat_to_rotmat_np(parent.quat_xyzw)[:,0]*1.5), [parent]).valid
    assert check(child, [parent, replace(child, instance_id=2)]).colliding_indices == [1]


def test_profile_subtypes(engine):
    from creator_base.connectors import shaft_compatible
    parts = engine.vocab
    beam = parts.get("99773").ports
    counts = Counter(r["kind"] for r in beam)
    assert counts["round_bore"] == 10 and counts["cross_bore"] == 4
    pin, axle = parts.get("2780").ports[0], parts.get("4519").ports[0]
    round_hole = parts.get("32017").ports[0]
    cross = next(r for r in beam if r["kind"] == "cross_bore")
    assert shaft_compatible(pin, round_hole) and shaft_compatible(axle, cross)
    assert not shaft_compatible(pin, cross)
    assert not shaft_compatible(axle, round_hole)
    assert not shaft_compatible(dict(pin, width=5.8), round_hole)


def test_synthetic_cap_and_blind_bore(engine):
    import trimesh
    detect = engine.vocab.connector.ports
    tube = trimesh.creation.annulus(2.4, 5, height=6, sections=32)
    cap = trimesh.creation.cylinder(5, 1.2, sections=32).apply_translation([0,0,-3.6])
    closed = trimesh.util.concatenate([tube, cap])
    assert len([r for r in detect(tube.vertices,tube.faces) if r["kind"] == "round_bore"]) == 2
    assert not detect(closed.vertices,closed.faces)


def test_stage3_real_verified_group(engine, monkeypatch):
    """Control only the draw, leaving angle decoding, collision checks and backward real."""
    from copy import deepcopy
    from creator_base.train.stage3 import Target, run_group
    from creator_base.train.stages import Stage3RLVRGRPOTrainer
    from creator_base.vision.renderer import make_lookat_camera

    trainer = Stage3RLVRGRPOTrainer(deepcopy(engine.model))
    env = Creator2AssemblyEngine(trainer.model, engine.vocab, verifier=trainer.verifier)
    a, b = env.vocab.get("3001"), env.vocab.get("3003")
    y = env._collision_body_height_and_y_offset(a)[1]
    seed = env._make_part_state(a, 0, [0., y, 0.], [0, 0, 0, 1], 0, "grey", 0, True, "a")
    camera = make_lookat_camera([40, 40, 50], [0, 10, 0], width=128, height=128)
    target = Target(seed, torch.zeros(1, 1, 3, 128, 128),
                    torch.tensor(camera.params_16d())[None, None], np.ones((1, 128, 128)), 2)
    pi = next(i for i, p in enumerate(a.ports) if p["role"] == 1)
    ci = next(i for i, p in enumerate(b.ports) if p["role"] == 2)
    wrong = next(i for i, p in enumerate(b.ports) if p["role"] == 1)
    draws = iter([x for j in (ci, wrong) for x in (0, b.vocab_index, 0, pi * len(b.ports) + j, 0, 1)])
    monkeypatch.setattr(torch, "multinomial", lambda probs, n: torch.tensor([next(draws)]))
    before = trainer.model.heads.contact_manifold.angle_mode_head.weight.detach().clone()
    report = run_group(trainer, env, target, 2, 1, 1, update=True)
    assert report["reasons"] == {"accepted": 1, "incompatible": 1}
    assert report["reward_std"] > 0 and report["replay_error"] < 1e-4
    assert not torch.equal(before, trainer.model.heads.contact_manifold.angle_mode_head.weight)
