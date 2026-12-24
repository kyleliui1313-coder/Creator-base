"""Challenge a type-only compatibility prediction with near-miss geometry."""
from .model import detect
from .profile import profiles, fit_metric
from .assess import load_model
from .data import D,make
import torch, json
import trimesh
import numpy as np
from scipy.spatial.transform import Rotation


@torch.no_grad()
def evaluate():
    torch.set_num_threads(2)
    model=load_model('extended')
    threshold=json.loads((D/'extended.json').read_text())['test']['threshold']
    v,f,y=make('3003','b22',1453)
    sockets=[r for r in detect(model,v,f,threshold) if r['role']==2]
    rng=np.random.default_rng(761)
    with torch.enable_grad():
        metric=fit_metric()
    torch.save(metric.state_dict(),D/'nominal.pt')
    widths=torch.tensor(profiles(v,f,sockets),dtype=torch.float32)
    print('receiver widths',widths)
    results=[]
    for diam in (3.2,4.0,4.4,4.6,4.8,5.0,5.2,5.6,6.4):
        count=aligned=passed=0
        measured=[]
        for i in range(20):
            base=trimesh.creation.box([18,17,4])
            x,y=rng.uniform(-2,2,2)
            stud=trimesh.creation.cylinder(diam/2,1.6,sections=32).apply_translation([x,y,2.8])
            obj=trimesh.util.concatenate([base,stud])
            R=Rotation.random(random_state=rng).as_matrix()
            t=rng.uniform(-20,20,3)
            pred=detect(model,obj.vertices@R.T+t,obj.faces,threshold)
            center=np.array([x,y,2])@R.T+t
            candidates=[r for r in pred if r['role']==1 and np.linalg.norm(r['point']-center)<.5]
            if candidates:
                count+=1
                best=max(model.affinity(r['feature'],q['feature']).item() for r in candidates for q in sockets)
                aligned+=int(best>=0)
                ww=profiles(obj.vertices@R.T+t,obj.faces,candidates)
                measured.append(ww[0])
                passed+=int(any(model.affinity(r['feature'],q['feature']).item()>=0 and
                    metric(torch.tensor(float(w)),widths[j]).item()>=0
                    for r,w in zip(candidates,ww) for j,q in enumerate(sockets)))
        print(diam,count,aligned,passed,np.mean(measured) if measured else None)
        results.append(dict(diameter_mm=diam,detected=count,type_compatible=aligned,nominal_fit=passed,trials=20))
    (D/'diameter.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    evaluate()
