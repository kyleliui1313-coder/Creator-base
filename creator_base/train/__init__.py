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
from creator_base.train.stage0b import (
    Stage0BConfig,
    Stage0BContactTrainer,
    Stage0BDataset,
    prepare_stage0b_dataset,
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
    "match_anchors_hungarian",
    "prepare_stage0b_dataset",
    "stage0_mesh2token_loss",
    "zeropower_via_newtonschulz5",
]
