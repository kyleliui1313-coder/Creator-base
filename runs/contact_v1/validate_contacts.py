"""Score real validation pairs only. Cache each unique encoder output."""
from pathlib import Path
import torch, json,numpy as np
from types import SimpleNamespace
from creator_base.train.stage0b import Stage0BContactTrainer,Stage0BConfig,Stage0BDataset,summarize_validation
from creator_base.models.mesh2token import Mesh2Token,Mesh2TokenStage0AuxHeads
from creator_base.train.losses import match_anchors_hungarian,align_contact_heatmap_targets
torch.set_num_threads(2)
torch.set_grad_enabled(False)
d=Path(__file__).parent
ds=Stage0BDataset(d/'pairs',split='val')
ids=sorted({r[k] for r in ds.pairs for k in ('part_a_id','part_b_id')})
index={k:i for i,k in enumerate(ids)}
def field(key):
    return torch.from_numpy(np.stack([ds.parts[k][key] for k in ids]))
def check(name,scale):
    ck=torch.load(d/(name+'.pt'),map_location='cpu',weights_only=True)
    t=Stage0BContactTrainer(Mesh2Token(),Mesh2TokenStage0AuxHeads(),Stage0BConfig(**ck['stage0b_cfg']))
    t.cfg.contact_distance_scale_mm=scale
    t.encoder.load_state_dict(ck['mesh2token'])
    t.aux_heads.load_state_dict(ck['aux_heads'])
    t.encoder.eval()
    t.aux_heads.eval()
    pts,g=field('points_v1'),field('global_feat')
    enc=[t.encoder(a,b) for a,b in zip(pts.split(8),g.split(8))]
    cat=lambda k:torch.cat([getattr(e,k) for e in enc])
    ms=match_anchors_hungarian(cat('anchor_pos_mm'),cat('anchor_normal'),cat('anchor_type_logits'),field('anchor_pos_mm'),field('anchor_normal'),field('anchor_type'),field('anchor_valid'))
    def side(key):
        indices=[index[r[key]] for r in ds.pairs]
        return SimpleNamespace(**{k:cat(k)[indices] for k in ('anchor_pos_mm','anchor_normal','anchor_feat')}),[ms[i] for i in indices]
    a,ma=side('part_a_id')
    b,mb=side('part_b_id')
    stack=lambda k:torch.from_numpy(np.stack([r[k] for r in ds.pairs]))
    y=align_contact_heatmap_targets(stack('contact_matrix'),ma,mb).flatten(1)>.5
    logits=t._contact_logits(a,b,stack('rel_pos_mm'),stack('rel_rot')).flatten(1)
    z=logits>=0
    metrics=summarize_validation(dict(contact_tp=[(y&z).sum().item()],contact_fp=[(~y&z).sum().item()],contact_fn=[(y&~z).sum().item()],positive_pairs=[y.any(1).sum().item()],top1_hits=[y.gather(1,logits.argmax(1,keepdim=True)).sum().item()]))
    print(name,scale,metrics,flush=True)
    return metrics
results={f'{n}_{s}':check(n,s) for n,s in [('dev0b',0.),('distance0b',0.),('distance0b',5.)]}
(d/'contacts_val.json').write_text(json.dumps(results,indent=2))
