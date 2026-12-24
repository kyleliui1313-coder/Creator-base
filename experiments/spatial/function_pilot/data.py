"""Teacher labels for isolated calibration families. Never imported by inference."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from creator_base.geometry.mesh_io import load_mesh
from .geometry import project,PITCH

D=Path(__file__).parent
# Pixel labels and depth maps depend on the sampling origin.
DATASET = D / 'dataset_half_pixel_v2.pkl'
LIB=Path('../../data/raw/ldraw')
# Explicit templates in LDraw datum. Bottom labels are grid locations that accept a
# stud, NOT centers of underside reinforcing tubes.
# b=brick, p=plate, h=beam (#bores), t=side-bored brick.
TRAIN={'3002':'b23','3004':'b12','3005':'b11','3007':'b28','3009':'b16','3010':'b14',
 '3020':'p24','3022':'p22','3023b':'p12','3024':'p11','3031':'p44','3034':'p28',
 '3666':'p16','3710':'p14','32523':'h3','32524':'h7','40490':'h9','32316':'h5',
 '3700':'t2','3701':'t4','3894':'t6','6541':'t1'}
VAL={'3008':'b18','3021':'p23','32525':'h11','3702':'t8'}
TEST={'3001':'b24','3003':'b22','3006':'b2,10','3029':'p4,12','3032':'p46',
 '3033':'p6,10','3035':'p48','3036':'p68','4477':'p1,10','32017':'h5',
 '41239':'h13','32278':'h15','18654':'h1','3895':'t12','3703':'t16'}
def grid(n):
    return (np.arange(n)-(n-1)/2)*8


def teacher(spec,vertices):
    lo,hi=vertices.min(0),vertices.max(0)
    mid=(lo+hi)/2
    role=spec[0]
    rows=[]
    if role=='h':
        count=int(spec[1:])
        a=0 if (hi-lo)[0]>(hi-lo)[2] else 2
        for z in grid(count):
            for side in (1,-1):
                c=mid.copy()
                c[a]+=z
                c[1]=hi[1] if side>0 else lo[1]
                rows.append([*c,0,side,0,3])
    else:
        w,l=(1,int(spec[1:])) if role=='t' else map(int,spec[1:].split(',') if ',' in spec else spec[1:])
        L,W=(l,w) if (hi-lo)[0] >= (hi-lo)[2] else (w,l)
        assert np.allclose((hi-lo)[[0,2]],[8*L,8*W],atol=.5),(spec,lo,hi)
        for x in grid(L)+mid[0]:
            for z in grid(W)+mid[2]:
                rows.extend([[x,hi[1]-1.6,z,0,1,0,1],[x,lo[1],z,0,-1,0,2]])
        if role=='t':
            for x in grid(max(l-1,1))+mid[0]:
                for side in (1,-1):
                    rows.append([x,hi[1]-5.6,mid[2]+4*side,0,0,side,3])
    return np.asarray(rows,dtype=float)


def make(name,spec,seed):
    m=load_mesh(LIB/'parts'/(name+'.dat'),[LIB],strict=True)
    y=teacher(spec,m.vertices)
    rng=np.random.default_rng(seed)
    rot=Rotation.random(random_state=rng).as_matrix()
    t=rng.uniform(-50,50,3)
    v=m.vertices@rot.T+t
    y[:,:3]=y[:,:3]@rot.T+t
    y[:,3:6]=y[:,3:6]@rot.T
    return v,m.faces,y

if __name__=='__main__':
    import pickle
    cache={}
    for i,(name,spec) in enumerate((TRAIN|VAL|TEST).items()):
        v,f,y=make(name,spec,420+i)
        views=project(v,f)
        cache[name]=(views,y)
        print(name,spec,len(y),max(1-max(R[2]@r[3:6] for _,R,_ in views) for r in y))
    DATASET.write_bytes(pickle.dumps(cache))
