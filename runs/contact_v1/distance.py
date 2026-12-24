"""Development-only real OMR training check with pre-audit epoch 19."""
import torch, numpy as np, json, time
from pathlib import Path
from torch.utils.data import DataLoader,Subset
from creator_base.train.stage0b import Stage0BDataset,Stage0BContactTrainer,Stage0BConfig
from creator_base.models.mesh2token import Mesh2Token,Mesh2TokenStage0AuxHeads
from creator_base.train.stages import ZeroLeakageFilter
torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)
d=Path(__file__).parent
folder=d/'pairs'
lock=ZeroLeakageFilter.from_lock_file(d/'expanded_lock.json')
seen=set()
for split in ['train','val','test']:
    records=torch.load(folder/('pairs_'+split+'.pt'),weights_only=False)
    sets={r['set_id'] for r in records}
    assert sets and seen.isdisjoint(sets) and all(lock.is_omr_set_allowed(n) for n in sets)
    assert all(lock.is_part_allowed(r[k]) for r in records for k in ['part_a_id','part_b_id'])
    seen.update(sets)
    print(split,len(sets),len(records),sum(r['is_positive'] for r in records))
train=Stage0BDataset(folder,'train')
val=Stage0BDataset(folder,'val')
assert all(lock.is_part_allowed(pid) and part['points_v1'].shape==(1024,7) for pid,part in train.parts.items())
t=Stage0BContactTrainer(Mesh2Token(),Mesh2TokenStage0AuxHeads(),Stage0BConfig(lr=8e-5,contact_pos_weight=64.,contact_distance_scale_mm=5.))
report=t.load_stage0a_checkpoint('checkpoints/stage0a_v1/best.pt')
print(report)
assert report['loaded_encoder'] and report['loaded_aux'] and not any(report[k] for k in ('encoder_missing','encoder_unexpected','aux_missing','aux_unexpected'))
rng=np.random.default_rng(236)
def sample(ds,size):
    return DataLoader(Subset(ds,rng.choice(len(ds),size,replace=False).tolist()),batch_size=4)
test_batches=list(sample(val,32))
def metrics():
    summary={}
    for b in test_batches:
        for k,v in t.evaluate_batch(b).items():
            summary.setdefault(k,[]).append(v)
    return {k:float(np.mean(v)) for k,v in summary.items()}
a=metrics()
print('initial',a)
losses=[]
for step,b in enumerate(sample(train,256),1):
    loss=t.train_step(b).total.item()
    assert np.isfinite(loss)
    losses.append(loss)
    if step==1 or step%8==0: print('step',step,'loss',np.mean(losses[-8:]),flush=True)
b=metrics()
print('after',b)
t.save_checkpoint(d/'distance0b.pt',metrics=b)
(d/'distance0b.json').write_text(json.dumps(dict(benchmark_eligible=False,initial=a,after=b,loss=losses),indent=2))
