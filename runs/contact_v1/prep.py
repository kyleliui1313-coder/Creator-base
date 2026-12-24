from pathlib import Path
import numpy as np, torch, json, igl
import creator_base.geometry.stage0_labels as labels
from creator_base.train.stage0b import prepare_stage0b_dataset
def distance(mesh,xyz):
    a=igl.point_mesh_squared_distance(np.ascontiguousarray(xyz,dtype=np.float64),np.ascontiguousarray(mesh.vertices,dtype=np.float64),np.ascontiguousarray(mesh.faces,dtype=np.int64))[0]
    return np.sqrt(np.maximum(a,0)).astype(np.float32)
labels.exact_point_to_mesh_distance_mm=distance
torch.set_num_threads(2)
d=Path(__file__).parent
meta=prepare_stage0b_dataset('data/raw/ldraw',d/'omr',d/'pairs',d/'expanded_lock.json',num_replay_queries=256,max_pairs_per_set=64,neg_ratio=1.0)
print(json.dumps({k:v for k,v in meta.items() if k not in ('set_ids','skipped_reasons')},indent=2))
