"""4-Stage Progressive Training Pipeline, Muon+AdamW, and Losses."""

from creator_base.train.losses import (
    LossBreakdown,
    align_contact_heatmap_targets,
    assembly_decision_loss,
    grpo_policy_loss,
    match_anchors_hungarian,
    stage0_mesh2token_loss,
)
from creator_base.train.muon import Muon, MuonAdamW, zeropower_via_newtonschulz5
from creator_base.train.omr_steps import (
    LocalStep,
    ldraw_color_to_semantic_role,
    make_hard_negative_step_batch,
    step_batch,
    verified_steps,
)
from creator_base.train.stage0b import (
    Stage0BConfig,
    Stage0BContactTrainer,
    Stage0BDataset,
    load_stage0a_heldout_parts,
    prepare_stage0b_dataset,
    repartition_stage0b_cache,
    sweep_contact_threshold,
)
from creator_base.train.stages import (
    AuxGPUWorker,
    Stage0Mesh2TokenTrainer,
    Stage1MicrostructureTrainer,
    Stage2VisionSFTTrainer,
    Stage3RLVRGRPOTrainer,
    StageTrainConfig,
    ZeroLeakageFilter,
)

__all__ = [
    "AuxGPUWorker",
    "LocalStep",
    "LossBreakdown",
    "Muon",
    "MuonAdamW",
    "Stage0BConfig",
    "Stage0BContactTrainer",
    "Stage0BDataset",
    "Stage0Mesh2TokenTrainer",
    "Stage1MicrostructureTrainer",
    "Stage2VisionSFTTrainer",
    "Stage3RLVRGRPOTrainer",
    "StageTrainConfig",
    "ZeroLeakageFilter",
    "align_contact_heatmap_targets",
    "assembly_decision_loss",
    "grpo_policy_loss",
    "ldraw_color_to_semantic_role",
    "load_stage0a_heldout_parts",
    "make_hard_negative_step_batch",
    "match_anchors_hungarian",
    "prepare_stage0b_dataset",
    "repartition_stage0b_cache",
    "stage0_mesh2token_loss",
    "step_batch",
    "sweep_contact_threshold",
    "verified_steps",
    "zeropower_via_newtonschulz5",
]
