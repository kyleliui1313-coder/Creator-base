from pathlib import Path
import json, numpy as np, torch
from itertools import permutations
from creator_base.models.creator2 import Creator2Model
from creator_base.connectors import Pilot
from creator_base.vocab.dynamic_vocab import DynamicPartVocab
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.geometry.kinematics import quat_to_rotmat_np
from creator_base.geometry.mesh_io import load_mesh
from collections import Counter
D=Path(__file__).parent
torch.set_num_threads(2)
lib=Path('data/raw/ldraw')
model=Creator2Model()
model.mesh2token.load_state_dict(torch.load('checkpoints/stage0a_v1/best.pt',weights_only=True)['encoder'])
vocab=DynamicPartVocab(model.mesh2token,connector=Pilot())
engine=Creator2AssemblyEngine(model,vocab)
def entity(entry,idx,pos,quat):
    return engine._make_part_state(entry,idx,pos,quat,0,"#000",idx,idx==0,"root")
ids=['3001','3003','3006','3029','3032','3033','3035','3036','4477']
for n in ids+['99773','4519','2780','32017','3708','11955','6558','3700']:
    entry=vocab.register_file(lib/'parts'/(n+'.dat'),part_id=n,ldraw_search_dirs=[lib])
    print(n,Counter(r['kind'] for r in entry.ports), [np.round(r['point'],2).tolist() for r in entry.ports][:3] if n not in ids else '',flush=True)
rows=[]
for a,b in permutations(ids,2):
    parent=entity(vocab.get(a),0,[0,20,0],[0,0,0,1])
    pose=engine.connector_pose(parent,vocab.get(b))
    if pose is None:
        rows.append(dict(a=a,b=b,valid=False,reason='no_pose'))
        continue
    pos,quat,app=pose
    child=entity(vocab.get(b),1,pos,quat)
    check=engine.verifier.check_placement(child,[parent])
    rows.append(dict(a=a,b=b,valid=check.valid,depth=check.max_penetration_mm,reason=check.reason))
    if len(rows)<=6: print(rows[-1],flush=True)
print('passed',sum(x['valid'] for x in rows),len(rows))
(D/'placement_v3.json').write_text(json.dumps(rows,indent=2))
