"""Re-label the deduplicated full0a candidates, including parity rejects."""
from pathlib import Path
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

DATA = Path('data/flood64')
ROOT = Path('data/raw/ldraw')


def build(row):
    from creator_base.geometry.mesh_io import load_mesh, sample_part_surface
    from creator_base.geometry.stage0_labels import sample_stage0_geometry_queries
    import numpy as np
    name = row['part']
    dst = DATA / (name+'.npz')
    try:
        if not dst.exists():
            m = load_mesh(ROOT/'parts'/(name+'.dat'), [ROOT], strict=True)
            seed = int(row['geometry'][:8], 16)
            s = sample_part_surface(m, num_points=2048, seed=seed)
            q = sample_stage0_geometry_queries(m, num_queries=4096, seed=seed)
            tmp = dst.with_suffix('.tmp.npz')
            np.savez(tmp, points=s.points, features=s.global_feat, xyz=q.query_xyz_scaled,
                     labels=q.occupancy, udf=q.udf_norm)
            tmp.replace(dst)
        with np.load(dst) as f:
            if not all(np.isfinite(f[k]).all() for k in f.files):
                raise ValueError('non-finite')
            pos = float(f['labels'].mean())
            if not .02 < pos < .98:
                raise ValueError(f'positive ratio {pos}')
            row['pos_ratio'] = pos
    except (ValueError, IndexError, RuntimeError, ArithmeticError) as e:
        row['error'] = str(e)
    return row


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    old = json.loads(Path('data/full0a/manifest.json').read_text())
    train = set(json.loads(Path('runs/full0a/split.json').read_text())['train'])
    items = [r for r in old if 'geometry' in r]
    random.Random(42).shuffle(items)
    items.sort(key=lambda r: (['3001','2453a'].index(r['part']) if r['part'] in ('3001','2453a')
                              else 2 if r['part'] in train else 3))
    unique = {}
    for r in items:
        unique.setdefault(r['geometry'], {k:r[k] for k in ('part','geometry','family')})
    pilot = '--pilot' in sys.argv
    rows = list(unique.values())[:128 if pilot else None]
    print('candidates',len(rows))
    result = []
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(build, rows):
            result.append(row)
            if len(result)<=2 or len(result)%25==0:
                print(len(result),row)
    (DATA/('pilot.json' if pilot else 'manifest.json')).write_text(json.dumps(result,indent=2))
    print('valid',sum('pos_ratio' in r for r in result))


if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
    main()
