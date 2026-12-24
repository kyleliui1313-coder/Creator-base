from pathlib import Path
import json
import numpy as np
from creator_base.geometry.mesh_io import load_mesh,sample_part_surface
from creator_base.geometry.stage0_labels import sample_stage0_geometry_queries
root=Path('../../data/raw/ldraw')
names=list(dict.fromkeys(['3001','32017','4519','5405','3044a','18654']+[r['part'] for r in json.loads(Path('../../data/flood64/pilot.json').read_text())]))[:32]
if __name__=='__main__':
    Path('spatial_data').mkdir(exist_ok=True)
    for i,n in enumerate(names):
        m=load_mesh(root/'parts'/(n+'.dat'),[root],strict=True)
        s=sample_part_surface(m,seed=i)
        q=sample_stage0_geometry_queries(m,seed=i)
        np.savez('spatial_data/'+n,points=s.points,features=s.global_feat,xyz=q.query_xyz_scaled,labels=q.occupancy,udf=q.udf_norm)
        print(i,n,q.pos_ratio)
