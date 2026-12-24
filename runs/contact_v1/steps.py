from pathlib import Path
import json, torch, sys
from creator_base.models.creator2 import Creator2Model
from creator_base.connectors import Pilot
from creator_base.vocab.dynamic_vocab import DynamicPartVocab
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.train.stages import Stage1MicrostructureTrainer,StageTrainConfig,ZeroLeakageFilter
from creator_base.train.omr_steps import verified_steps,step_batch
d=Path(__file__).parent
clean='--filtered' in sys.argv
label='filtered' if clean else 'development'
target=24
torch.manual_seed(315)
torch.set_num_threads(2)
model=Creator2Model()
init=d/'clean0b'/'best_stage0b.pt' if clean else d/'distance0b.pt'
ck=torch.load(init,weights_only=True,map_location='cpu')
model.mesh2token.load_state_dict(ck['mesh2token'])
vocab=DynamicPartVocab(model.mesh2token,connector=Pilot())
engine=Creator2AssemblyEngine(model,vocab)
cache=torch.load(d/'pairs'/'parts_cache.pt',weights_only=False)
ids=json.loads((d/'pairs'/'metadata.json').read_text())['set_ids']['train']
lock=ZeroLeakageFilter.from_lock_file(d/'expanded_lock.json')
assert all(lock.is_omr_set_allowed(n) for n in ids) and all(lock.is_part_allowed(n) for n in cache)
steps=[]
for name in ids:
    path=d/'omr'/(name+'.mpd')
    for s in verified_steps(path,cache,engine,Path('data/raw/ldraw'),limit=2):
        print('verified',name,s.prior[s.focus].part_id,s.child.part_id,s.child.step_placed,flush=True)
        steps.append(s)
        if len(steps)>=target:break
    if len(steps)>=target:break
if not steps: raise ValueError('No verified OMR STEP labels')
trainer=Stage1MicrostructureTrainer(model,StageTrainConfig(device='cpu',muon_lr=.001,adamw_lr=.00005,fp16=False,grad_accum_steps=1))
model.mesh2token.requires_grad_(False)
history=[]
for i,s in enumerate(steps):
    batch=step_batch(s,cache,engine)
    bd=trainer.train_step(batch,num_loops=2)
    assert torch.isfinite(bd.total).item()
    history.append(dict(set_id=s.set_id,step=s.child.step_placed,parent=s.prior[s.focus].part_id,part=s.child.part_id,loss=bd.terms))
    print('step',i+1,bd.total.item(),flush=True)
(d/(label+'_stage1.json')).write_text(json.dumps(history,indent=2))
torch.save(dict(model=model.state_dict(),source=str(init),steps=len(history),vocabulary=vocab.part_ids),d/(label+'_stage1.pt'))
