"""Role-aware, directed, one-to-one localization and local pair checks."""
import json
import pickle
from itertools import combinations
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from .data import D,VAL,TEST,DATASET
from .model import Field,candidates


def match(pred,y):
    if not pred:
        return {}
    points=np.stack([p['point'] for p in pred])
    dist=np.linalg.norm(points[:,None]-y[None,:,:3],axis=2)
    agree=(np.stack([p['normal'] for p in pred])@y[:,3:6].T>np.cos(np.deg2rad(5)))
    agree &= (np.array([p['role'] for p in pred])[:,None]==y[None,:,6])
    valid=agree&(dist<=.5)
    a,b=linear_sum_assignment(np.where(valid,dist,1e5))
    return {int(i):(int(j),float(dist[i,j])) for i,j in zip(a,b) if valid[i,j]}


@torch.no_grad()
def evaluate(model,data,ids,threshold,verbose=True):
    stats=[]
    found={}
    details={}
    errors=[]
    for name in ids:
        scans,y=data[name]
        p=candidates(model,scans,threshold)
        matched=match(p,y)
        err=[v[1] for v in matched.values()]
        errors.extend(err)
        counts=[]
        for role in (1,2,3):
            gt=int((y[:,6]==role).sum())
            guessed=sum(r['role']==role for r in p)
            tp=sum(p[i]['role']==role for i in matched)
            counts.append([tp,guessed,gt])
        stats.append(counts)
        if verbose:
            print(name,counts,'err', round(float(np.mean(err)),4) if err else None)
        found[name]=[(p[i]['feature'],int(y[j,6])) for i,(j,e) in matched.items() if y[j,6]<3]
        details[name]=dict(target=y.tolist(),predicted=[dict(point=r['point'].tolist(),normal=r['normal'].tolist(),
                    role=r['role'],score=r['score'],match=matched.get(i)) for i,r in enumerate(p)])
    counts=np.sum(stats,axis=0)
    tp,guessed,gt=counts.sum(0).tolist()
    result=dict(threshold=threshold,counts=counts.tolist(),tp=tp,predicted=guessed,total=gt,
          precision=tp/max(guessed,1),recall=tp/gt,f1=2*tp/(guessed+gt),
          median=float(np.median(errors)),p95=float(np.percentile(errors,95)),
          within_01=sum(e<=.1 for e in errors)/gt)
    if verbose:
        # All unordered part pairs with at least one site of each class. Each
        # class pair contributes one example. Skip parts with no matched sites.
        labels=[]
        for n,m in combinations(ids,2):
            a=dict((role,feat) for feat,role in found[n])
            b=dict((role,feat) for feat,role in found[m])
            if len(a)<2 or len(b)<2:
                continue
            for i in (1,2):
                for j in (1,2):
                    labels.append((i!=j,model.affinity(a[i],b[j]).item()>=0))
        result['local_pair_cases']=len(labels)
        result['local_pair_correct']=sum(a==b for a,b in labels)
        print(result)
    return result,details


def load_model(refine=False):
    m=Field()
    m.load_state_dict(torch.load(D/('extended.pt' if refine=='extended' else 'refined.pt' if refine else 'field.pt'),weights_only=True))
    return m.eval()


if __name__=='__main__':
    torch.set_num_threads(2)
    import sys
    refine='extended' if '--extra' in sys.argv else '--refine' in sys.argv
    model=load_model(refine)
    ds=pickle.loads(DATASET.read_bytes())
    choices=[evaluate(model,ds,VAL,t,False)[0] for t in (.5,.7,.85,.95)]
    best=max(choices,key=lambda s:s['f1'])
    print('validation',best)
    result,details=evaluate(model,ds,TEST,best['threshold'])
    (D/('extended.json' if refine=='extended' else 'refined.json' if refine else 'scores.json')).write_text(json.dumps(dict(val=choices,test=result,parts=details),indent=2))
