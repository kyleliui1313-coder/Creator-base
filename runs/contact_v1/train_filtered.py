"""Full Stage 0A experiment. Launch in the spatial worktree after prepare_spatial."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from creator_base.models.mesh2token import Mesh2Token, Mesh2TokenStage0AuxHeads
from creator_base.train.stages import Stage0Mesh2TokenTrainer
DATA = Path('data/spatial_v1')
EPOCHS = 20

OUT = Path('runs/contact_v1/clean0a')


def batch(names, epoch=None):
    samples=[]
    for name in names:
        with np.load(DATA/(name+'.npz')) as f:
            pts, q = f['p'],f['q']
            i = 0 if epoch is None else epoch
            # Use the last draw and first query set for training diagnostics.
            if epoch is not None and not (len(pts)==len(q)==EPOCHS):
                raise ValueError('invalid training cache: '+name)
            j = -1 if epoch is None and len(pts)>1 else i
            samples.append((pts[j],f['g'],q[i,:,:3],q[i,:,3],q[i,:,4]))
    keys = ('points_a','global_feat_a','occ_query_xyz','occ_targets','udf_targets')
    return {k:torch.from_numpy(np.stack(arrays)) for k,arrays in zip(keys,zip(*samples))}


@torch.no_grad()
def evaluate(t,names):
    t.encoder.eval()
    t.aux_heads.eval()
    inter=union=absolute=total=0
    for i in range(0,len(names),4):
        b=batch(names[i:i+4])
        z=t.encoder(b['points_a'],b['global_feat_a'])
        l,d=t.aux_heads.decode_part(z,b['occ_query_xyz'])
        a,y=l>=0,b['occ_targets'].bool()
        inter+=(a&y).sum().item()
        union+=(a|y).sum().item()
        absolute+=(d-b['udf_targets']).abs().sum().item()
        total+=d.numel()
    return dict(iou=inter/max(union,1),udf_mae_mm=3*absolute/total)


def save(path, state):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if args.smoke:
        t=Stage0Mesh2TokenTrainer(Mesh2Token(),Mesh2TokenStage0AuxHeads())
        ids=['3001','2453a','66965','61054']
        print('smoke loss', t.train_step(batch(ids,0)).total.item(),evaluate(t,ids))
        return
    OUT.mkdir(exist_ok=True)
    ready=OUT.parent / 'clean_split.json'
    excluded=set(json.loads((OUT.parent/'expanded_lock.json').read_text())['excluded_ldraw_part_ids'])
    split=json.loads(ready.read_text())
    all_names=sum(split.values(),[])
    assert len(all_names)==len(set(all_names))==6205
    assert all(n+".dat" not in excluded for n in all_names)
    assert all((DATA/(n+'.npz')).is_file() for n in all_names)
    print('ready', {k:len(v) for k,v in split.items()})
    t=Stage0Mesh2TokenTrainer(Mesh2Token(),Mesh2TokenStage0AuxHeads(),lr=.0003)
    start,best=0,-1
    last=OUT/'last.pt'
    if args.resume:
        state=torch.load(last,weights_only=True)
        if state['split']!=split:
            raise ValueError('split changed')
        for k in ('encoder','aux_heads','optimizer'):
            getattr(t,k).load_state_dict(state[k])
        start,best=state['epoch'],state['best']
        torch.set_rng_state(state['rng'])
    elif last.exists() or (OUT/'best.pt').exists():
        raise FileExistsError('Use --resume')
    (OUT/'split.json').write_text(json.dumps(split,indent=2))
    train=split['train']
    probe=np.random.default_rng(85).choice(train,128,replace=False)
    for epoch in range(start,EPOCHS):
        order=np.random.default_rng(epoch+1000).permutation(train)
        sums=[]
        for i in range(0,len(train),4):
            progress=(epoch+i/len(train))/EPOCHS
            lr=.0003*(.2+.8*progress/.05) if progress<.05 else .00002+.00014*(1+math.cos(math.pi*(progress-.05)/.95))
            t.optimizer.param_groups[0]['lr']=lr
            loss=t.train_step(batch(order[i:i+4],epoch)).total.item()
            if not math.isfinite(loss):
                raise FloatingPointError((epoch,i,loss))
            sums.append(loss)
            if i%1000==0:
                print('epoch',epoch+1,'offset',i,'loss',loss,'lr',lr,flush=True)
        metrics=evaluate(t,split['val'])
        print('epoch',epoch+1,'train_loss',np.mean(sums),'train_probe',evaluate(t,probe),'val',metrics)
        state=dict(epoch=epoch+1,encoder=t.encoder.state_dict(),aux_heads=t.aux_heads.state_dict(),freq=6.)
        if metrics['iou']>best:
            best=metrics['iou']
            save(OUT/'best.pt',state)
        save(last,dict(**state,optimizer=t.optimizer.state_dict(),best=best,rng=torch.get_rng_state(),split=split))
    state=torch.load(OUT/'best.pt',weights_only=True)
    t.encoder.load_state_dict(state['encoder'])
    t.aux_heads.load_state_dict(state['aux_heads'])
    print('best epoch',state['epoch'],'train',evaluate(t,train),'test',evaluate(t,split['test']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    main(parser.parse_args())
