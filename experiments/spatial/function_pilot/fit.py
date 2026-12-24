import pickle
import random
import torch
import numpy as np
from torch.nn import functional as F
from .data import TRAIN,D,PITCH,DATASET
from .model import Field


def tensors(extra=False):
    ds=pickle.loads(DATASET.read_bytes())
    views=[]
    centers=[]
    records=[ds[name] for name in TRAIN]
    if extra:
        from .negative import generate
        records.extend(generate())
    for scans,y in records:
        for grid,R,start in scans:
            h,w=grid.shape[1:]
            xy=np.mgrid[:h,:w][::-1]*PITCH
            target=np.zeros((4,h,w),dtype='f')
            for v in y:
                if R[2]@v[3:6]<.999:
                    continue
                p=v[:3]@R.T-start
                delta=p[:2,None,None]-xy
                fg=(delta**2).sum(0)<1.25**2
                target[0,fg]=v[6]
                target[1:3,fg]=delta[:,fg]
                target[3,fg]=p[2]
                centers.append((len(views),int(round(p[1]/PITCH)),int(round(p[0]/PITCH))))
            views.append(torch.from_numpy(np.pad(np.concatenate([grid,target]),((0,0),(20,20),(20,20)))))
    return views,centers


def batch(views,centers,hard=()):
    rows=[]
    for k in range(12):
        if k>=8 and hard:
            a,i,j=random.choice(hard)
            i+=random.randint(-3,3)
            j+=random.randint(-3,3)
        elif k<8:
            a,i,j=random.choice(centers)
            i+=random.randint(-5,5)
            j+=random.randint(-5,5)
        else:
            a=random.randrange(len(views))
            h,w=views[a].shape[1:]
            i,j=random.randrange(h-40),random.randrange(w-40)
        patch=views[a][:,i+5:i+36,j+5:j+36]
        rows.append(patch)
    data=torch.stack(rows)
    return data[:,:3],data[:,3,10:21,10:21].long(),data[:,4:,10:21,10:21]


@torch.no_grad()
def mine(model,views):
    # Mine only training parts, including edges and end faces of beams.
    hard=[]
    for a,t in enumerate(views):
        x=t[:3,20:-20,20:-20]
        p=model(x[None])[0][0,:4].softmax(0)
        conf,kind=p.max(0)
        peak=F.max_pool2d((1-p[0])[None],9,stride=1,padding=4)[0]
        bad=(kind>0)&(kind!=t[3,20:-20,20:-20])&(1-p[0]>=peak)
        hard.extend((a,i,j) for i,j in torch.nonzero(bad).tolist())
    return hard


def train(refine=False, extra=False):
    torch.set_num_threads(3)
    torch.manual_seed(18)
    random.seed(18)
    data=tensors(extra)
    m=Field()
    if refine:
        m.load_state_dict(torch.load(D/'field.pt',weights_only=True))
    hard=mine(m,data[0]) if refine else []
    print('hard negatives',len(hard))
    steps=800 if extra else 400 if refine else 1200
    opt=torch.optim.AdamW(m.parameters(),lr=.00035 if refine else .002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00003 if refine else .00012)
    print(len(TRAIN),len(data[1]),sum(p.numel() for p in m.parameters()))
    for step in range(steps):
        if extra and step%200==0 and step:
            hard=mine(m,data[0])
        x,y,off=batch(*data,hard if not extra or step%3 else ())
        pred,feat=m(x)
        pred=pred[:,:,10:21,10:21]
        loss=F.cross_entropy(pred[:,:4],y,weight=torch.tensor([1.,2.,2.,2.]))
        fg=y>0
        if fg.any():
            loss=loss+2*F.smooth_l1_loss(pred[:,4:].movedim(1,-1)[fg],off.movedim(1,-1)[fg],beta=.15)
        # Binary local compatibility for external studs and underside sites only.
        ok=(y>0)&(y<3)&(off[:,:2].square().sum(1)<.65**2)
        a=feat[:,:,10:21,10:21].movedim(1,-1)[ok]
        if len(a)>1:
            idx=torch.randperm(len(a))
            logits=m.affinity(a,a[idx])
            loss=loss+.1*F.binary_cross_entropy_with_logits(logits,(y[ok]!=y[ok][idx]).float())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step%200==199:
            print(step+1,loss.item())
    torch.save(m.state_dict(),D/('extended.pt' if extra else 'refined.pt' if refine else 'field.pt'))

if __name__=='__main__':
    import sys
    train('--refine' in sys.argv or '--extra' in sys.argv,'--extra' in sys.argv)
