from train_ldraw import *
from creator_base.geometry.mesh_io import load_mesh
from creator_base.geometry.stage0_labels import flood_fill_voxel_occupancy,exact_point_to_mesh_distance_mm
from PIL import Image, ImageDraw, ImageFont
import sys
torch.set_num_threads(3)
root=Path('data/raw/ldraw')
out=Path(sys.argv[1])
ck=torch.load(out/'best.pt',weights_only=True)
enc,aux=Mesh2Token(),Mesh2TokenStage0AuxHeads()
for k,v in [('encoder',enc),('aux_heads',aux)]:
 v.load_state_dict(ck[k]);v.eval()
im=Image.new('RGB',(1120,1050),'#f3f6fa')
d=ImageDraw.Draw(im)
def label(x,y,t,size=19,col='#17304b'):
 d.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size),fill=col)
label(24,15,'Stage 0A    /    Occupancy sections     +     epoch '+str(ck['epoch']),26)
for i,s in enumerate(['Flood64 label','Prediction (p >= 0.5)','Missing / extra']):
 label(226+295*i,63,s)
for j,(n,title,a,b,c) in enumerate([('3001','Brick / studs',0,1,4),('3001','Brick / tubes',0,2,-5),('32017','Beam',2,0,0),('4519','Axle',2,1,0),('5405','Knob gear',0,1,0),('3044a','Slope',2,1,0)]):
 m=load_mesh(root/'parts'/(n+'.dat'),[root],strict=True)
 lo,hi=m.bounds
 yy,xx=np.mgrid[:138,:280]
 q=np.full((138,280,3),float(c))
 scale=max(m.extents[a]/263,m.extents[b]/123)
 q[:,:,a]=(xx-139.5)*scale+(lo[a]+hi[a])/2
 q[:,:,b]=(68.5-yy)*scale+(lo[b]+hi[b])/2
 q=q.reshape(-1,3)
 dist=exact_point_to_mesh_distance_mm(m,q)
 y=flood_fill_voxel_occupancy(m,q,udf_mm=dist).astype(bool)
 with torch.no_grad(),np.load('data/flood64/'+n+'.npz') as f:
  p=f['points'][np.random.default_rng(123).choice(2048,512,replace=False)]
  e=enc(torch.tensor(p)[None],torch.tensor(f['features'])[None])
  x=torch.tensor((q-m.centroid)/50,dtype=torch.float32)
  pred=torch.cat([aux.decode_part(e,z[None])[0][0] for z in x.split(2048)]).numpy()>=0
 top=98+j*151
 label(22,top+21,n+'  /  '+('train' if n=='3001' else 'test'),16)
 label(22,top+47,title,21)
 label(22,top+80,'Slice IoU  %.1f%%'%(100*(y&pred).sum()/(y|pred).sum()),16)
 for i,mask in enumerate([y*3,pred*3,y.astype(int)+2*pred]):
  arr=np.array([[255,255,255],[222,77,47],[38,129,222],[28,55,78]],np.uint8)[mask]
  im.paste(Image.fromarray(arr.reshape(138,280,3)),(225+i*295,top))
label(24,1012,'Orange = missed material     /     Blue = extra material     /     Dark = overlap     /     Scale varies by row',17)
im.save(out/'sections.png')
im.thumbnail((620,600));im.save(out/'preview.png')
