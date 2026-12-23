"""3D geometry utilities: mesh I/O, surface sampling, and rigid kinematics."""

from creator_base.geometry.kinematics import (
    contact_manifold_to_world_pose,
    mirror_quat_np,
    mirror_rotation_matrix_np,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
)
from creator_base.geometry.mesh_io import (
    LDU_TO_MM,
    SampledPartSurface,
    TriangleMesh,
    load_mesh,
    make_box_mesh,
    make_brick_mesh,
    make_cylinder_mesh,
    merge_meshes,
    sample_part_surface,
)
from creator_base.geometry.stage0_labels import (
    Stage0GeometryLabels,
    compute_calibrated_occupancy_metrics,
    exact_point_to_mesh_distance_mm,
    flood_fill_voxel_occupancy,
    sample_stage0_geometry_queries,
)
from creator_base.geometry.stage0b_anchors import (
    ROLE_TO_ID,
    PartAnchors,
    extract_ldraw_part_anchors,
    extract_mesh_geometric_anchors,
)
from creator_base.geometry.stage0b_contacts import (
    COMPATIBLE_ROLE_PAIRS,
    ContactPairRecord,
    PlacedPartInstance,
    anchors_to_world,
    compute_pairwise_contact_matrix,
    extract_omr_contact_pairs,
    generate_synthetic_contact_pair,
    ldraw_matrix_to_creator_pose,
    parse_ldraw_assembly,
)

__all__ = [
    "COMPATIBLE_ROLE_PAIRS",
    "ContactPairRecord",
    "LDU_TO_MM",
    "PartAnchors",
    "PlacedPartInstance",
    "ROLE_TO_ID",
    "SampledPartSurface",
    "Stage0GeometryLabels",
    "TriangleMesh",
    "anchors_to_world",
    "compute_calibrated_occupancy_metrics",
    "compute_pairwise_contact_matrix",
    "contact_manifold_to_world_pose",
    "exact_point_to_mesh_distance_mm",
    "extract_ldraw_part_anchors",
    "extract_mesh_geometric_anchors",
    "extract_omr_contact_pairs",
    "flood_fill_voxel_occupancy",
    "generate_synthetic_contact_pair",
    "ldraw_matrix_to_creator_pose",
    "load_mesh",
    "make_box_mesh",
    "make_brick_mesh",
    "make_cylinder_mesh",
    "merge_meshes",
    "mirror_quat_np",
    "mirror_rotation_matrix_np",
    "parse_ldraw_assembly",
    "quat_to_rotmat_np",
    "rotmat_to_quat_np",
    "sample_part_surface",
    "sample_stage0_geometry_queries",
]
