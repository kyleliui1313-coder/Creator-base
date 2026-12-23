"""External deterministic 0.05 mm 3D Physics Verifier and RLVR rewards."""

from creator_base.verifier.physics_verifier import (
    AssemblyMetrics,
    OrientedBox,
    PhysicsVerifier,
    PlacementCheckResult,
    obb_penetration_and_gap_mm,
    part_to_obb,
)

__all__ = [
    "AssemblyMetrics",
    "OrientedBox",
    "PhysicsVerifier",
    "PlacementCheckResult",
    "obb_penetration_and_gap_mm",
    "part_to_obb",
]
