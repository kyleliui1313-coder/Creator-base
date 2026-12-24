"""Local projection field and variable-length detector. Only triangles at inference."""
import torch
from torch import nn
import numpy as np
from scipy.ndimage import maximum_filter
from .geometry import PITCH,project


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        c=3
        for r in (1,1,2,3,4,1):
            layers.extend([nn.Conv2d(c,24,3,padding=r,dilation=r),nn.SiLU()])
            c=24
        self.trunk=nn.Sequential(*layers)
        self.head=nn.Conv2d(24,7,1)
        self.pair=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x):
        f=self.trunk(x)
        return self.head(f),f

    def affinity(self,a,b):
        return self.pair(torch.cat([torch.abs(a-b),a*b],dim=-1)).squeeze(-1)


@torch.no_grad()
def candidates(model,views,threshold=.5):
    rows=[]
    for grid,R,start in views:
        pred,f=model(torch.from_numpy(grid[None]))
        prob=pred[0,:4].softmax(0).numpy()
        fg=1-prob[0]
        idx=np.argwhere((fg==maximum_filter(fg,size=9)) & (fg>=threshold))
        for i,j in idx:
            role=int(prob[1:,i,j].argmax()+1)
            crop=(slice(max(0,i-1),i+2),slice(max(0,j-1),j+2))
            weight=prob[role][crop]**2
            ii,jj=np.mgrid[crop]
            offsets=pred[0,4:].numpy()[:,crop[0],crop[1]]
            pixels=np.stack([jj*PITCH,ii*PITCH,ii*0.])
            center=((pixels+offsets)*weight).sum((1,2))/weight.sum()
            rows.append(dict(point=(center+start)@R,normal=R[2],tangent=R[0],
                             role=role,score=float(fg[i,j]),feature=f[0,:,i,j]))
    # Suppress adjacent peaks from the same face; no upper bound on the port count.
    kept=[]
    for r in sorted(rows,key=lambda t:-t['score']):
        if not any(k['normal']@r['normal']>.99 and np.linalg.norm(k['point']-r['point'])<3 for k in kept):
            kept.append(r)
    return kept


def detect(model,vertices,faces,threshold=.5):
    return candidates(model,project(vertices,faces),threshold)
