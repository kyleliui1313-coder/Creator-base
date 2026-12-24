"""Re-run the dimensional gate with distinct poses and no preselection by ground truth."""
from itertools import permutations
import json
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import trimesh
from .data import D,TEST,make
from .inference import Pilot
from .align import propose


def main():
    torch.set_num_threads(2)
    pilot=Pilot()
    items={}
    for i,(name,spec) in enumerate(TEST.items()):
        # Labels are used only after inference for scoring.
        v,f,y=make(name,spec,622500+i)
        detected=pilot.ports(v,f)
        if spec[0] in 'bp':
            items[name]=(detected,y)
    results=[]
    for a,b in permutations(items,2):
        pa,ya=items[a]
        pb,yb=items[b]
        row=dict(a=a,b=b,matched=0)
        result=propose(pilot.model,pa,pb,pilot.metric)
        if result is not None:
            rank,R,t=result
            ta=ya[ya[:,6]==1]
            tb=yb[yb[:,6]==2]
            d=cdist(ta[:,:3],tb[:,:3]@R.T+t).min(0)
            angular=float(ta[0,3:6]@R@tb[0,3:6])<-np.cos(np.deg2rad(1))
            row.update(matched=int((d<.2).sum()) if angular else 0,
                       within_01=int((d<.1).sum()) if angular else 0,
                       expected_votes=rank[0],R=R.tolist(),t=t.tolist())
        results.append(row)
    print('two aligned',sum(r['matched']>=2 for r in results),len(results))
    print('two within .1',sum(r.get('within_01',0)>=2 for r in results))
    # Test all detections against an actual receiver. Do not remove spurious peaks.
    rng=np.random.default_rng(8903)
    challenge=[]
    for diam in (4.4,4.6,4.8,5.,5.2):
        total=0
        for i in range(20):
            bottom=trimesh.creation.box([18,17,4])
            x,y=rng.uniform(-2,2,2)
            s=trimesh.creation.cylinder(diam/2,1.6,sections=32).apply_translation([x,y,2.8])
            mesh=trimesh.util.concatenate([bottom,s])
            R=Rotation.random(random_state=rng).as_matrix()
            t=rng.uniform(-30,30,3)
            detected=pilot.ports(mesh.vertices@R.T+t,mesh.faces)
            total+=int(propose(pilot.model,detected,items['3003'][0],pilot.metric) is not None)
        challenge.append(dict(diameter=diam,proposed=total))
        print('diameter',diam,'proposed',total,'/20')
    (D/'assembly.json').write_text(json.dumps(dict(placements=results,widths=challenge),indent=2))

if __name__=='__main__':
    main()
