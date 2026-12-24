"""Single-part memorization probe, isolated from production checkpoints."""
import sys
from pathlib import Path
import numpy as np
import torch
# Historical probe requires the original pre-PR3 decoder.
sys.path.insert(0, str(Path('runs/pre-pr3').resolve()))
from train_ldraw import Mesh2Token, Mesh2TokenStage0AuxHeads, Stage0Mesh2TokenTrainer
from prepare_ldraw import load_mesh, trimesh, occupancy, sample_part_surface, PHYSICAL_SCALE_MM

torch.set_num_threads(3)
torch.manual_seed(42)
rng = np.random.default_rng(42)
name = sys.argv[1]
root = Path('data/raw/ldraw')
m = load_mesh(root/'parts'/f'{name}.dat', [root], strict=True)
mesh = trimesh.Trimesh(m.vertices, m.faces)
s = sample_part_surface(m, num_points=512, seed=42)
xyz = rng.uniform(*mesh.bounds, size=(16384, 3))
y, keep = occupancy(mesh, xyz)
print(name, 'agreement', keep.mean(), 'valid', keep.sum())
x = torch.tensor((xyz[keep]-s.centroid_mm)/PHYSICAL_SCALE_MM, dtype=torch.float32)[None]
y = torch.tensor(y[keep], dtype=torch.float32)[None]
ids = torch.cat([torch.where(y[0] == k)[0][:256] for k in (0,1)])
assert len(ids)==512 and ids.max()<4096
b = dict(points_a=torch.tensor(s.points)[None], global_feat_a=torch.tensor(s.global_feat)[None],
         occ_query_xyz=x[:,ids], occ_targets=y[:,ids])
t = Stage0Mesh2TokenTrainer(Mesh2Token(), Mesh2TokenStage0AuxHeads(), lr=.0003)
ck = torch.load('runs/full0a/best.pt', weights_only=True)
for key in ('encoder','aux_heads'):
    getattr(t,key).load_state_dict(ck[key])
@torch.no_grad()
def score():
    t.encoder.eval()
    t.aux_heads.eval()
    e = t.encoder(b['points_a'],b['global_feat_a']).e_part
    def iou(q):
        p = t.aux_heads.predict_occupancy(e,x[:,q]) >= 0
        a = y[:,q].bool()
        return ((p & a).sum()/(p | a).sum()).item()
    print(step,'train',iou(ids),'unseen',iou(slice(4096,8192)), 'unseen_positive',y[:,4096:8192].mean().item())
    assert x.shape[1]>=8192
for step in range(1001):
    if step in (0,10,25,50) or step%100==0:
        score()
    if step<1000:
        t.train_step(b)
