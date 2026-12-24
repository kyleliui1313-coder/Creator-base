"""Independent challenges: local registration, unseen layouts, through/blind controls."""
import itertools
import json
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from .data import D,TEST,make
from .model import detect
from .assess import load_model,match
from .align import propose


def challenge(k,seed=8111):
    # Non-LDraw spacings, triangular layouts, arbitrary rotations and translations.
    rng=np.random.default_rng(seed+k)
    shapes=[]
    y=[]
    if k<20:
        extent=rng.uniform([28,23,3],[41,34,9])
        shapes.append(trimesh.creation.box(extent))
        for uv in ((-.27,-.21),(.25,-.24),(.05,.24)):
            x,z=extent[:2]*uv+rng.uniform(-1,1,2)
            h=rng.uniform(1.38,1.8)
            radius=rng.uniform(2.24,2.54)
            s=trimesh.creation.cylinder(radius,h,sections=28)
            shapes.append(s.apply_translation([x,z,extent[2]/2+h/2]))
            y.append([x,z,extent[2]/2,0,0,1,1])
    else:
        depth=rng.uniform(4,8)
        outer=rng.uniform(4.4,7.4)
        shapes.append(trimesh.creation.annulus(2.4,outer,height=depth,sections=32))
        if k<40:
            y=[[0,0,depth/2,0,0,1,3],[0,0,-depth/2,0,0,-1,3]]
        else:
            # Cap one end: same entrance, no through path.
            cap=trimesh.creation.cylinder(outer,1.2,sections=32)
            shapes.append(cap.apply_translation([0,0,-depth/2-.6]))
    mesh=trimesh.util.concatenate(shapes)
    R=Rotation.random(random_state=rng).as_matrix()
    t=rng.uniform(-20,20,3)
    y=np.asarray(y,dtype=float).reshape(-1,7)
    y[:,:3]=y[:,:3]@R.T+t
    y[:,3:6]=y[:,3:6]@R.T
    return mesh.vertices@R.T+t,mesh.faces,y


def run(refine,seed=8111):
    model=load_model(refine)
    metrics=json.loads((D/('extended.json' if refine=='extended' else 'refined.json' if refine else 'scores.json')).read_text())
    threshold=metrics['test']['threshold']
    print('refined',refine,threshold)
    totals=np.zeros((3,4),int)
    for i in range(60):
        v,f,y=challenge(i,seed)
        p=detect(model,v,f,threshold)
        m=match(p,y) if len(y) else {}
        totals[i//20]+=[len(m),len(p),len(y),any(a['role']==3 for a in p)]
    print('stress: matched, reported, reference, pieces with predicted bore',totals)
    # All 9 held-out plain bricks/plates, regenerated under independent rotations.
    items={}
    for i,(n,s) in enumerate(TEST.items()):
        if s[0] not in 'bp':
            continue
        v,f,y=make(n,s,93100+i+seed-8111)
        items[n]=(detect(model,v,f,threshold),y)
    pairs=[]
    for a,b in itertools.permutations(items,2):
        pa,ya=items[a]
        pb,yb=items[b]
        result=propose(model,pa,pb)
        if result is None:
            pairs.append(dict(a=a,b=b,matches=0))
            continue
        rank,R,t=result
        ta=ya[ya[:,6]==1]
        tb=yb[yb[:,6]==2]
        dist=cdist(ta[:,:3],tb[:,:3]@R.T+t)
        angle_ok=float(ta[0,3:6]@R@tb[0,3:6])<-np.cos(np.deg2rad(1))
        aligned=dist.min(0)
        pairs.append(dict(a=a,b=b,matches=int((aligned<.2).sum()) if angle_ok else 0,
                          matches_01=int((aligned<.1).sum()) if angle_ok else 0,
                          estimated=rank[0],angle_ok=bool(angle_ok),R=R.tolist(),t=t.tolist()))
    print('pairs',len(pairs),'at least one within .2',sum(p['matches']>0 for p in pairs),
        'two or more',sum(p['matches']>=2 for p in pairs),'one within .1',sum(p.get('matches_01',0)>0 for p in pairs))
    (D/f'stress_{seed}_{refine}.json').write_text(json.dumps(dict(stress=totals.tolist(),pairs=pairs),indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    import sys
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 8111
    for refine in (False,'extended'):
        run(refine,seed)
