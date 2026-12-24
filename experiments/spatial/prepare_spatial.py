"""Build a disk-backed, versioned 20-epoch Stage 0A bank using the original library."""
from pathlib import Path
import os
import json
from concurrent.futures import ProcessPoolExecutor

DATA=Path('../../data/spatial_v1')
LIB=Path('../../data/raw/ldraw')
MANIFEST=Path('../../data/flood64/manifest.json')
EPOCHS=20

def build(item):
    import numpy as np
    from creator_base.geometry.mesh_io import load_mesh,sample_part_surface
    from creator_base.geometry import stage0_labels as labels
    from fresh_labels import accelerated

    name,seed,train=item
    path=DATA/(name+'.npz')
    if path.exists():
        return name
    m=load_mesh(LIB/'parts'/(name+'.dat'),[LIB],strict=True)
    rng=np.random.default_rng(seed)
    n=EPOCHS if train else 1
    samples=[sample_part_surface(m,seed=int(rng.integers(2**31))) for j in range(n)]
    points=np.stack([s.points for s in samples])
    labels.exact_point_to_mesh_distance_mm=accelerated
    count=384 if train else 1024
    geo=labels.sample_stage0_geometry_queries(m,num_queries=count*n,seed=seed)
    base=np.column_stack((geo.query_xyz_scaled,geo.occupancy,geo.udf_norm))
    bank=base[rng.permutation(len(base))].reshape(n,count,5)
    if train:
        rows=points.reshape(-1,7)
        w=1.+2.*rows[:,6].astype(float)
        r=rows[rng.choice(len(rows),96*n,p=w/w.sum())]
        edge=r[:,:3]*50+m.centroid+r[:,3:6]*rng.uniform(-1.8,1.8,(n*96,1))+rng.normal(0,.24,(n*96,3))
        lo,hi=m.bounds
        pad=np.maximum(3.,.12*(hi-lo))
        u=rng.uniform(lo-pad,hi+pad,(n*256,3))
        outer=u[((u<lo)|(u>hi)).any(1)][:32*n]
        q=np.vstack([edge,outer])
        d=accelerated(m,q)
        y=labels.flood_fill_voxel_occupancy(m,q,udf_mm=d)
        extra=np.column_stack(((q-m.centroid)/50,y,np.clip(d/3.,0,1)))
        bank=np.concatenate([bank,extra[rng.permutation(len(extra))].reshape(n,128,5)],axis=1)
    if not np.isfinite(points).all() or not np.isfinite(bank).all():
        raise ValueError(name)
    tmp=path.with_suffix('.part.npz')
    np.savez(tmp,p=points,g=samples[0].global_feat,q=bank.astype('f'))
    tmp.replace(path)
    return name


def main():
    from pilot import names
    DATA.mkdir(parents=True,exist_ok=True)
    rows=json.loads(MANIFEST.read_text())
    groups=json.loads(Path('../flood64/split.json').read_text())
    fam={r['part']:r['family'] for r in rows}
    # Do not reuse development families in the final evaluation.
    import numpy as np
    with np.load('new_parts.npz') as f:
        used={fam[n] for n in names+f['names'].tolist()}
    for key in ('val','test'):
        groups['train'].extend(n for n in groups[key] if fam[n] in used)
        groups[key]=[n for n in groups[key] if fam[n] not in used]
    all_ids=sum(groups.values(),[])
    assert len(all_ids)==len(set(all_ids))==len(rows)==6220
    assert set(all_ids)==set(fam)
    assert len({fam[n] for n in all_ids})==sum(len({fam[n] for n in group}) for group in groups.values())
    print({k:len(v) for k,v in groups.items()},flush=True)
    train=set(groups['train'])
    jobs=[(r['part'],int(r['geometry'][:8],16),r['part'] in train) for r in rows]
    with ProcessPoolExecutor(4) as pool:
        for i,n in enumerate(pool.map(build,jobs),1):
            if i%100==0 or i<=5:
                print('ready',i,n,flush=True)
    (DATA/'split.json').write_text(json.dumps(groups,indent=2))
    print('complete',len(jobs),flush=True)


if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
    main()
