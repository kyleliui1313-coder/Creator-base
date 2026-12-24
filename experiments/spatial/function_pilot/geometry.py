"""Geometry-only front end. Coordinates in mm, no object identifiers or connector metadata."""
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

PITCH = 0.4
PAD = 14
# Measured in pixels. Keep ceil from changing grid parity due to roundoff
# after a rigid transform. A parity flip shifts every ray by half a pixel.
GRID_EPS_PX = 1e-7

def axes(mesh):
    # Area-weighted dominant plane normals, modulo sign. Complete an orthogonal frame.
    n, a = mesh.face_normals, mesh.area_faces
    keep = a > 1e-7
    n, a = n[keep], a[keep]
    canonical=n * np.where(n[np.arange(len(n)),np.argmax(np.abs(n),axis=1)]<0,-1.,1.)[:,None]
    _,idx,inv=np.unique(canonical.round(4),axis=0,return_index=True,return_inverse=True)
    mass=np.bincount(inv.ravel(),weights=a)
    candidates=canonical[idx]
    x = candidates[mass.argmax()]
    others = np.abs(candidates @ x)<.002
    if not others.any():
        y = np.eye(3)[np.argmin(np.abs(x))]
    else:
        y = candidates[others][mass[others].argmax()]
    z = np.cross(x,y)
    z /= np.linalg.norm(z)
    return np.stack([x,np.cross(z,x),z])

def project(vertices, faces, *, phase_px=(0.5, 0.5), ceil_eps_px=GRID_EPS_PX):
    """Cast six views in mm. Phase and rounding overrides are for ablations."""
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    frame=axes(mesh)
    ray=RayMeshIntersector(mesh)
    views=[]
    for k in range(3):
        for sign in (1,-1):
            R=np.stack([frame[(k+1)%3],sign*frame[(k+2)%3],sign*frame[k]])
            v=vertices@R.T
            lo,hi=v.min(0),v.max(0)
            w,h=np.ceil((hi-lo)[:2]/PITCH - ceil_eps_px).astype(int)+2*PAD+1
            start=(lo+hi)/2
            start[:2]-=PITCH*np.array([w-1,h-1])/2
            # Sample between grid lines. The very same origin must be returned
            # for label projection and for mapping predicted offsets back to 3D.
            start[:2] += PITCH * np.asarray(phase_px)
            start[2]=hi[2]
            j,i=np.mgrid[:h,:w]
            s=np.stack([i*PITCH,j*PITCH,np.ones_like(i)],-1).reshape(-1,3)
            origin=(s+start)@R
            dirs=np.broadcast_to(-R[2],origin.shape).copy()
            hit,idx,xyz=ray.intersects_id(origin,dirs,multiple_hits=False,return_locations=True)
            depth=np.zeros((3,w*h),np.float32)
            dz=np.clip(hi[2]-xyz@R[2],0,12)
            depth[0,idx]=1
            depth[1,idx]=np.exp(-dz/2.)
            depth[2,idx]=dz/12.
            views.append((depth.reshape(3,h,w),R,start))
    return views
