"""Fixed-query memorization vs disjoint queries on the same parts."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from train_ldraw import Mesh2Token, Mesh2TokenStage0AuxHeads, Stage0Mesh2TokenTrainer


def run(tag, steps=1000):
    torch.set_num_threads(3)
    torch.manual_seed(42)
    root = Path('data/flood64')
    names = [r['part'] for r in json.loads((root/'pilot.json').read_text()) if 'pos_ratio' in r]
    names = [tag] if tag in ('3001','2453a') else names[:int(tag)]
    n = len(names)
    rng = np.random.default_rng(42)
    rows = []
    for name in names:
        with np.load(root/(name+'.npz')) as a:
            ids = rng.permutation(4096)
            rows.append([a['points'][rng.choice(2048,512,replace=False)],a['features'],
                         a['xyz'][ids],a['labels'][ids],a['udf'][ids]])
    pts, gf, xyz, occ, udf = [torch.from_numpy(np.stack(col)) for col in zip(*rows)]
    t = Stage0Mesh2TokenTrainer(Mesh2Token(),Mesh2TokenStage0AuxHeads(),lr=.0003)

    @torch.no_grad()
    def score(q):
        t.encoder.eval()
        t.aux_heads.eval()
        inter = union = err = count = 0
        for i in range(0,n,2):
            b = slice(i,i+2)
            out = t.encoder(pts[b],gf[b])
            x,d = t.aux_heads.decode_part(out,xyz[b,q])
            p,y = x>=0,occ[b,q].bool()
            inter += (p & y).sum().item()
            union += (p | y).sum().item()
            err += (d-udf[b,q]).abs().sum().item()
            count += d.numel()
        return round(inter/max(union,1),5), round(5*err/count,5)

    print(tag, n, 'IoU, clipped UDF MAE mm')
    for step in range(steps+1):
        if step in (0,100,500,steps):
            print(step,'train',score(slice(512)),'held',score(slice(512,1024 if n>1 else None)))
        if step==steps:
            break
        if step % max(n//2,1)==0:
            order = rng.permutation(n).reshape(-1,min(2,n))
        b = order[step%len(order)]
        loss = t.train_step(dict(points_a=pts[b],global_feat_a=gf[b],occ_query_xyz=xyz[b,:512],
                                 occ_targets=occ[b,:512],udf_targets=udf[b,:512]))
        if not torch.isfinite(loss.total):
            raise FloatingPointError(step)
        if step==0:
            grad = t.encoder.part_proj[0].weight.grad.norm().item()
            print('part_proj gradient',grad)
            assert 0<grad<float('inf')


if __name__=='__main__':
    for tag in sys.argv[1:]:
        run(tag)
