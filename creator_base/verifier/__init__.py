"""External deterministic 0.05 mm 3D Physics Verifier and RLVR rewards."""

from creator_base.verifier.physics_verifier import (
    AssemblyMetrics,
    OrientedBox,
    PhysicsVerifier,
    PlacementCheckResult,
    multi_obb_penetration_and_gap_mm,
    obb_penetration_and_gap_mm,
    part_to_obb,
    part_to_obbs,
)

__all__ = [
    "AssemblyMetrics",
    "OrientedBox",
    "PhysicsVerifier",
    "PlacementCheckResult",
    "multi_obb_penetration_and_gap_mm",
    "obb_penetration_and_gap_mm",
    "part_to_obb",
    "part_to_obbs",
]
