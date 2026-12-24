"""Local mating proposal. No snap tables, object IDs or labels here."""
import numpy as np
import torch
from scipy.spatial import cKDTree


def groups(rows,role):
    faces=[]
    for r in rows:
        if r['role']!=role:
            continue
        for face in faces:
            if face[0]['normal']@r['normal']>.999:
                face.append(r)
                break
        else:
            faces.append([r])
    return faces


def frame(r):
    u,n=r['tangent'],r['normal']
    return np.column_stack([u,np.cross(n,u),n])


@torch.no_grad()
def propose(model,base,child,metric=None):
    """Map child onto base. Assumes axis-aligned rectangular mating grids in their local frames."""
    best=None
    for a in groups(base,1):
        for b in groups(child,2):
            A=np.stack([r['point'] for r in a])
            B=np.stack([r['point'] for r in b])
            qa,qb=torch.stack([r['feature'] for r in a]),torch.stack([r['feature'] for r in b])
            good=(model.affinity(qa[:,None],qb[None,:]).sigmoid()>.5).numpy()
            if metric is not None:
                da=torch.tensor([r['width'] for r in a],dtype=torch.float32)
                db=torch.tensor([r['width'] for r in b],dtype=torch.float32)
                good &= (metric(da[:,None],db[None,:])>=0).numpy()
            if not good.any():
                continue
            for u,v in [(1,0),(0,1),(-1,0),(0,-1)]:
                R=frame(a[0])@np.array([[u,v,0],[v,-u,0],[0,0,-1]])@frame(b[0]).T
                votes=(A[:,None]-B[None,:]@R.T)[good]
                tree=cKDTree(votes)
                counts=tree.query_ball_point(votes,.36,return_length=True)
                for k in np.argsort(-counts)[:4]:
                    h=votes[tree.query_ball_point(votes[k],.36)]
                    t=h.mean(0)
                    err=float(np.linalg.norm(h-t,axis=1).mean())
                    rank=(len(h),-err)
                    if best is None or rank>best[0]:
                        best=(rank,R,t)
    return best
