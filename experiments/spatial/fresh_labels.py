"""Prepare independent training queries, never include the original validation bank."""
from pathlib import Path
import numpy as np
import igl
from pilot import names, root, load_mesh
import creator_base.geometry.stage0_labels as labels


def accelerated(mesh, xyz):
    sq, _, _ = igl.point_mesh_squared_distance(
        np.ascontiguousarray(xyz,dtype=np.float64),
        np.ascontiguousarray(mesh.vertices,dtype=np.float64),
        np.ascontiguousarray(mesh.faces,dtype=np.int64))
    return np.sqrt(np.maximum(sq,0)).astype(np.float32)


if __name__=='__main__':
    folder = Path('fresh')
    folder.mkdir(exist_ok=True)
    baseline=labels.exact_point_to_mesh_distance_mm
    labels.exact_point_to_mesh_distance_mm=accelerated
    for i,name in enumerate(names):
        mesh=load_mesh(root/'parts'/(name+'.dat'),[root],strict=True)
        pts=np.random.default_rng(100+i).uniform(*mesh.bounds,(64,3))
        diff=np.max(np.abs(baseline(mesh,pts)-accelerated(mesh,pts)))
        if diff>1e-3:
            raise ValueError((name,diff))
        q=labels.sample_stage0_geometry_queries(mesh,num_queries=120*512,seed=8420+i)
        data=dict(xyz=q.query_xyz_scaled,labels=q.occupancy,udf=q.udf_norm)
        assert all(np.isfinite(a).all() for a in data.values())
        np.savez(folder/(name+'.npz'),**data)
        print(i,name,diff,q.pos_ratio)
