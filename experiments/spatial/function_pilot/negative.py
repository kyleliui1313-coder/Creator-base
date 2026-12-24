"""Non-mating solids and procedural profile examples for training only."""
import numpy as np
import trimesh
from .geometry import project


def generate():
    rng=np.random.default_rng(619)
    for i in range(50):
        size=rng.uniform([12,11,2],[29,23,10])
        rows=[]
        if i%5==0:
            obj=trimesh.creation.cylinder(rng.uniform(3.5,9),rng.uniform(2,18),sections=24)
        elif i%5==1:
            obj=trimesh.creation.box(size)
        elif i%5==2:
            r=rng.uniform(2.25,2.55)
            obj=trimesh.creation.annulus(r,rng.uniform(3.8,8),size[2],sections=24)
            if i%2:
                rows=[[0,0,z*size[2]/2,0,0,z,3] for z in (-1,1)]
            else:
                cap=trimesh.creation.cylinder(8,2,sections=24)
                obj=trimesh.util.concatenate([obj,cap.apply_translation([0,0,-size[2]/2-1])])
        elif i%5==3:
            base=trimesh.creation.box(size)
            x,y=rng.uniform(-.14,.14,2)*size[:2]
            stud=trimesh.creation.cylinder(rng.uniform(2.2,2.55),1.6,sections=24)
            obj=trimesh.util.concatenate([base,stud.apply_translation([x,y,size[2]/2+.8])])
            rows=[[x,y,size[2]/2,0,0,1,1]]
        else:
            obj=trimesh.creation.icosphere(subdivisions=2,radius=rng.uniform(3,7))
        yield project(obj.vertices,obj.faces),np.array(rows,dtype=float).reshape(-1,7)
