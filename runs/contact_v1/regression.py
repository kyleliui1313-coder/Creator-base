"""Regression for the integrated detector. Run from creator-base."""
from pathlib import Path
import json
import numpy as np
import torch
from creator_base.connectors import Pilot
from creator_base.geometry.mesh_io import load_mesh
from experiments.spatial.function_pilot import data, end_to_end
from experiments.spatial.function_pilot.assess import match
from experiments.spatial.function_pilot.stress import challenge
torch.set_num_threads(2)
pilot=Pilot()
d=Path(__file__).parent
data.LIB=Path('data/raw/ldraw')
summary={}
for seed in [None,622500,13240,88312,420]:
    errs=[]
    total=0
    for i,(name,spec) in enumerate(data.TEST.items()):
        if seed is None:
            m=load_mesh(data.LIB/'parts'/(name+'.dat'),[data.LIB],strict=True)
            v,f=m.vertices,m.faces
            y=data.teacher(spec,v)
        else:
            v,f,y=data.make(name,spec,seed+i)
        ports=pilot.ports(v,f)
        total+=len(ports)
        errs.extend(e for _,e in match(ports,y).values())
    summary[str(seed)]=dict(total=total,matched=len(errs),p95=np.percentile(errs,95),within_01=sum(e<=.1 for e in errs))
    print(seed,summary[str(seed)],flush=True)
end_to_end.D=d
end_to_end.Pilot=Pilot
end_to_end.main()
totals=np.zeros((3,4),int)
for i in range(60):
    v,f,y=challenge(i,150171)
    ports=pilot.ports(v,f)
    totals[i//20]+=[len(match(ports,y)) if len(y) else 0,len(ports),len(y),any(q['role']==3 for q in ports)]
summary['stress']=totals.tolist()
print(totals)
(d/'regression.json').write_text(json.dumps(summary,indent=2))
