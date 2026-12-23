"""Tests for arbitrary-angle contact kinematics, 0.05mm PhysicsVerifier, Action IR, and Engine."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.geometry.kinematics import (
    contact_manifold_to_world_pose,
    quat_to_rotmat_np,
)
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.ir.action_ir import AsyncAssemblyQueue
from creator_base.models.creator2 import Creator2Model
from creator_base.verifier.physics_verifier import PhysicsVerifier
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def test_arbitrary_angle_contact_manifold_pose_synthesis() -> None:
    # Connect child's -Y bottom anchor onto parent's +Y top anchor at arbitrary 37 degrees!
    theta = math.radians(37.0)
    pos, quat, approach = contact_manifold_to_world_pose(
        parent_pos_mm=np.array([0.0, 4.8, 0.0]),
        parent_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        parent_anchor_pos_mm=np.array([0.0, 4.8, 0.0]),
        parent_anchor_normal=np.array([0.0, 1.0, 0.0]),
        child_anchor_pos_mm=np.array([0.0, -4.8, 0.0]),
        child_anchor_normal=np.array([0.0, -1.0, 0.0]),
        cos_theta=math.cos(theta),
        sin_theta=math.sin(theta),
        delta_mm=np.array([0.0, 0.0, 0.0]),
    )
    # Child center should sit exactly at y = 4.8 + 4.8 + 4.8 = 14.4 mm
    assert np.allclose(pos, [0.0, 14.4, 0.0], atol=1e-4)
    assert np.allclose(approach, [0.0, -1.0, 0.0], atol=1e-4)

    # Child's local Y axis remains aligned with world +Y, while X/Z rotated by 37 deg
    R_child = quat_to_rotmat_np(quat)
    assert np.allclose(R_child[:, 1], [0.0, 1.0, 0.0], atol=1e-4)
    # Trace of 3D rotation by theta around axis is 1 + 2 cos(theta)
    expected_trace = 1.0 + 2.0 * math.cos(theta)
    assert np.isclose(np.trace(R_child), expected_trace, atol=1e-4)


def test_physics_verifier_0_05mm_tolerance_and_rotated_collision() -> None:
    verifier = PhysicsVerifier()
    base = AssemblyPartState(
        instance_id=1,
        part_id="brick_2x4",
        vocab_index=0,
        pos_mm=np.array([0.0, 4.8, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=np.array([15.8, 9.6, 31.8], dtype=np.float32),
        grounded=True,
    )

    # 1. Exact flush contact on top (rotated 37 degrees around Y): must be VALID!
    theta = math.radians(37.0)
    quat_37 = np.array([0.0, math.sin(theta / 2.0), 0.0, math.cos(theta / 2.0)], dtype=np.float32)
    top_ok = AssemblyPartState(
        instance_id=2,
        part_id="brick_2x2",
        vocab_index=1,
        pos_mm=np.array([0.0, 14.4, 0.0], dtype=np.float32),
        quat_xyzw=quat_37,
        bbox_size_mm=np.array([15.8, 9.6, 15.8], dtype=np.float32),
    )
    res_ok = verifier.check_placement(top_ok, [base])
    assert res_ok.valid
    assert res_ok.support_indices == [0]

    # 2. 0.03 mm micro-overlap (within 0.05 mm tolerance): must still be VALID
    top_micro = AssemblyPartState(
        instance_id=3,
        part_id="brick_2x2",
        vocab_index=1,
        pos_mm=np.array([0.0, 14.37, 0.0], dtype=np.float32),
        quat_xyzw=quat_37,
        bbox_size_mm=np.array([15.8, 9.6, 15.8], dtype=np.float32),
    )
    assert verifier.check_placement(top_micro, [base]).valid

    # 3. 0.25 mm collision (> 0.05 mm tolerance): must be REJECTED!
    top_bad = AssemblyPartState(
        instance_id=4,
        part_id="brick_2x2",
        vocab_index=1,
        pos_mm=np.array([0.0, 14.15, 0.0], dtype=np.float32),
        quat_xyzw=quat_37,
        bbox_size_mm=np.array([15.8, 9.6, 15.8], dtype=np.float32),
    )
    res_bad = verifier.check_placement(top_bad, [base])
    assert not res_bad.valid
    assert res_bad.max_penetration_mm > 0.05

    # 4. Floating part far above base: must be REJECTED!
    floating = AssemblyPartState(
        instance_id=5,
        part_id="brick_2x2",
        vocab_index=1,
        pos_mm=np.array([0.0, 50.0, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=np.array([15.8, 9.6, 15.8], dtype=np.float32),
    )
    assert not verifier.check_placement(floating, [base]).valid

    # 5. Assembly metrics & RLVR reward
    metrics = verifier.evaluate_assembly([base, top_ok])
    assert metrics.zero_penetration
    assert metrics.single_connected
    reward = verifier.compute_rlvr_reward(metrics, visual_aesthetic_score=0.8)
    assert reward > 1.5


def test_end_to_end_assembly_engine_and_action_ir_jsonl(tmp_path: Path) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    vocab = DynamicPartVocab(model.mesh2token)
    vocab.register_mesh("3001_brick_2x4", make_brick_mesh(2, 4, 3))
    vocab.register_mesh("3003_brick_2x2", make_brick_mesh(2, 2, 3))

    engine = Creator2AssemblyEngine(model=model, vocab=vocab)
    result = engine.assemble(num_steps=4)

    assert len(result.parts) >= 2
    assert len(result.actions) >= 2

    # Verify exported JSONL matches docs/ARCHITECTURE.md schema
    jsonl_path = engine.action_queue.export_jsonl(tmp_path / "actions.jsonl")
    reloaded = AsyncAssemblyQueue.load_jsonl(jsonl_path)
    assert len(reloaded) == len(result.actions)
    first = reloaded[0].to_dict()
    for required_key in (
        "step_id",
        "subassembly_id",
        "op",
        "part_id",
        "color",
        "target_pose_mm_quat",
        "approach_vec",
        "n_support",
        "press_force_n",
        "grasp_hint",
        "depends_on",
    ):
        assert required_key in first
    assert len(first["target_pose_mm_quat"]) == 7
    assert len(first["approach_vec"]) == 3
