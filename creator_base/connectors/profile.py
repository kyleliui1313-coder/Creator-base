"""Local metric query on triangles. No identifiers, annotations or stud pitch."""
import numpy as np
import torch
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector


def profiles(vertices,faces,ports,layer=.8):
    """Probe a single slice near the predicted mating plane. Units: mm.
    Role 1: measure the outer span. Role 2: estimate free circular diameter.
    Role 3: estimate bore diameter. Missing rays produce no evidence.
    """
    if not ports:
        return np.empty(0)
    intersector=RayMeshIntersector(trimesh.Trimesh(vertices,faces,process=False))
    angle=np.arange(128)*np.pi/64
    starts=[]
    directions=[]
    for p in ports:
        n,u=p['normal'],p['tangent']
        v=np.cross(n,u)
        dirs=np.cos(angle[:,None])*u+np.sin(angle[:,None])*v
        center=p['point']+layer*n*(1 if p['role']==1 else -1)
        starts.append(np.tile(center,(128,1)))
        directions.append(dirs)
    start=np.concatenate(starts)
    _,ix,hit=intersector.intersects_id(start,np.concatenate(directions),multiple_hits=False,return_locations=True)
    ranges=np.full(len(start),np.inf)
    ranges[ix]=np.linalg.norm(hit-start[ix],axis=1)
    widths=[]
    for p,r in zip(ports,ranges.reshape(-1,128)):
        if p['role']==2:
            # Require multiple supporting directions for a receiving site.
            width=2*np.partition(r,2)[2] if np.isfinite(r).sum()>=12 else np.nan
        else:
            width=np.max(r[:64]+r[64:])
        widths.append(float(width) if np.isfinite(width) else np.nan)
    return np.array(widths)


class MetricHead(torch.nn.Module):
    """Predict a nominal dimensional match, conditional on compatible role."""
    def __init__(self):
        super().__init__()
        self.readout=torch.nn.Linear(1,1)

    def forward(self,a,b):
        return self.readout((a-b).abs().unsqueeze(-1)).squeeze(-1)


def fit_metric(limit=.1):
    # Deliberately simple, synthetic nominal-width task, not a physical fit model.
    rng=torch.Generator().manual_seed(912)
    a=2+6*torch.rand(8192,generator=rng)
    b=a+.6*(torch.rand(len(a),generator=rng)-.5)
    target=((a-b).abs()<=limit).float()
    model=MetricHead()
    opt=torch.optim.LBFGS(model.parameters(),line_search_fn='strong_wolfe',max_iter=55)
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(a,b),target)
        loss=loss+.000001*model.readout.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return model.eval()
