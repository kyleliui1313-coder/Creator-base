"""Draw actual predictions, transformed back to the original part frame for display."""
import json
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
from .data import TRAIN, VAL, TEST,LIB,D,load_mesh

data=json.loads((D/'extended.json').read_text())
im=Image.new('RGB',(1440,1120),'#eef3f6')
draw=ImageDraw.Draw(im)
def text(x,y,s,size=24,bold=False,fill='#18314a'):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
    draw.text((x,y),s,font=font,fill=fill)

text(54,29,'从三角网格定位连接区域',42,True)
text(56,100,'圆环标出预测中心，黑点是参考位置。各图单独缩放并转回零件坐标系。',23)
def pane(n,ax,sgn,x,y,w,h,role,title):
    draw.rounded_rectangle((x,y,x+w,y+h),18,fill='white')
    m=load_mesh(LIB/'parts'/(n+'.dat'),[LIB],strict=True)
    lo,hi=m.bounds
    a,b=[j for j in range(3) if j!=ax]
    if m.extents[a]<m.extents[b]:
        a,b=b,a
    scale=min((w-90)/m.extents[a],(h-120)/m.extents[b])
    W,H=int(np.ceil(scale*m.extents[a]))+14,int(np.ceil(scale*m.extents[b]))+14
    row,col=np.mgrid[:H,:W]
    origin=np.zeros((W*H,3))
    mid=(lo+hi)/2
    origin[:,a]=(col.ravel()-(W-1)/2)/scale+mid[a]
    origin[:,b]=((H-1)/2-row.ravel())/scale+mid[b]
    origin[:,ax]=hi[ax]+2 if sgn==1 else lo[ax]-2
    dirs=np.zeros_like(origin)
    dirs[:,ax]=-sgn
    ray=RayMeshIntersector(trimesh.Trimesh(m.vertices,m.faces,process=False))
    _,idx,hit=ray.intersects_id(origin,dirs,multiple_hits=False,return_locations=True)
    z=np.zeros(W*H)
    z[idx]=np.abs(hit[:,ax]-origin[idx,ax])-2
    mask=np.zeros(W*H,bool)
    mask[idx]=True
    z=z.reshape(H,W)
    u,v=np.gradient(z)
    t=np.clip(.86-.47*z/max(1,z.max())+.2*np.tanh(scale*(v+u)),.2,1)
    pix=np.array([55,83,110])+t[:,:,None]*[160,149,132]
    pix[~mask.reshape(H,W)]=255
    x0=x+(w-W)//2
    y0=y+69+(h-69-H)//2
    im.paste(Image.fromarray(pix.astype('uint8')),(x0,y0))
    rng=np.random.default_rng(420+list(TRAIN|VAL|TEST).index(n))
    R=Rotation.random(random_state=rng).as_matrix()
    t=rng.uniform(-50,50,3)
    def locate(p):
        pt=(np.array(p)-t)@R
        return x0+(W-1)/2+scale*(pt[a]-mid[a]),y0+(H-1)/2-scale*(pt[b]-mid[b])
    def dot(p,r,c,solid=False):
        i,j=locate(p)
        draw.ellipse((i-r,j-r,i+r,j+r),outline=c,width=3,fill=c if solid else None)
    part=data['parts'][n]
    shown=[r for r in part['predicted'] if r['role']==role and (r['normal']@R)[ax]*sgn>.999]
    c=['','#005cdb','#c2420a','#007e69'][role]
    for r in shown:
        dot(r['point'],10,c)
    for r in part['target']:
        if r[6]==role and (r[3:6]@R)[ax]*sgn>.999:
            dot(r[:3],3,'#132337',True)
    text(x+25,y+18,n+'    '+title,26,True)
    text(x+w-120,y+21,str(len(shown))+' 个',24,True,c)

pane('3001',1,1,50,160,655,342,1,'顶部凸点')
pane('3001',1,-1,735,160,655,342,2,'底部配合位')
pane('3029',1,1,50,525,1340,349,1,'4 × 12 板 · 顶部凸点')
pane('32017',1,1,50,895,1340,190,3,'梁 · 单侧孔口')
im.save(D/'connections.png')
im.thumbnail((800,720))
im.save(D/'small.png')
