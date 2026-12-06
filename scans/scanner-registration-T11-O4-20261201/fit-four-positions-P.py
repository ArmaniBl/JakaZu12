import json,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.optimize import least_squares

root=Path("scans/scanner-registration-T11-O4-20261201")
names=("T11","T4","P4","P11")
xy=np.array([[r,c] for r in range(3,14) for c in range(14,22)],np.float32)
corner=np.array([[11,19],[4,19],[4,15],[11,15]],np.float32)
bases=np.array([[[1090,212],[971,760],[431,760],[273,211]],[[115,812],[405,276],[934,270],[945,822]]],np.float32)
rim=np.array([[[1109.9,381.5],[974.,879.],[427.2,877.5],[260.86,385.27]],[[89.1,639.5],[389.,154.],[928.5,139.],[917.94,640.97]]],float)
table_z=10.
def world(grid,z):
    return np.column_stack((grid[:,0]*50.-465.,110.-grid[:,1]*50.,np.full(len(grid),z)))
def hole(image, center):
    x,y=np.round(center).astype(int)
    width,height=39,29
    if not (width<x<image.shape[1]-width and height<y<image.shape[0]-height):
        return None
    patch=image[y-height:y+height+1,x-width:x+width+1]
    matches=[]
    for percent in (18,25,32):
        mask=(patch<np.percentile(patch,percent)).astype(np.uint8)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour)<14: continue
            (u,v),(a,b),_=cv2.fitEllipse(contour)
            area=cv2.contourArea(contour)
            if not (6<min(a,b)<35 and 18<max(a,b)<80 and area>90): continue
            displacement=np.hypot(u-width,v-height)
            if displacement>26 or area/(np.pi*a*b/4)<.65:continue
            if (contour[:,:,0].min()==0 or contour[:,:,0].max()==2*width or
                    contour[:,:,1].min()==0 or contour[:,:,1].max()==2*height): continue
            matches.append((displacement+abs(percent-25)*.35,np.array([u+x-width,v+y-height])))
    return min(matches,key=lambda item:item[0])[1] if matches else None

observations=[]
initial=[]
for c in (0,1):
    imgs=np.stack([np.asarray(Image.open(root/name/"boosted-capture"/f"camera-{c}-000.png"))[::2,::2] for name in names])
    median=np.median(imgs,axis=0).astype(np.uint8)
    H=cv2.getPerspectiveTransform(corner,bases[c])
    predicted=cv2.perspectiveTransform(xy[:,None,:],H)[:,0,:]
    found=[(coord,pixel) for coord,guess in zip(xy,predicted) if (pixel:=hole(median,guess)) is not None]
    grid,pixels=map(np.array,zip(*found))
    H,keep=cv2.findHomography(grid,pixels,cv2.RANSAC,4.0)
    keep=keep[:,0].astype(bool)
    grid,pixels=grid[keep],pixels[keep]
    xyz=world(grid,table_z)
    observations.append((xyz,pixels))
    K=np.array([[2300.,0.,648.],[0.,2300.,486.],[0.,0.,1.]])
    ok,r,t=cv2.solvePnP(xyz,pixels.astype(float),K,None)
    if not ok: raise ValueError("Cannot initialize grid pose")
    initial.append(np.r_[r.ravel(),t.ravel(),2300.,648.,486.,0.])
    print("grid",c,len(xyz))

def intrinsic(q):
    f,cx,cy=q[6:9]
    return np.array([[f,0.,cx],[0.,f,cy],[0.,0.,1.]])
def distortion(q):return np.array([q[-1],0.,0.,0.])
def project(q,xyz):
    return cv2.projectPoints(np.array(xyz,float),q[:3],q[3:6],intrinsic(q),distortion(q))[0].reshape(-1,2)
initial=np.concatenate([*initial,[44.]])
lower=np.tile(np.r_[[-np.inf]*6,1000,470,330,-.8],2)
upper=np.tile(np.r_[[np.inf]*6,4500,835,660,.8],2)
angles=np.arange(64)*2*np.pi/64
circle=9.*np.column_stack((np.cos(angles),np.sin(angles),np.zeros(len(angles))))
def ring_centers(q,height):
    return np.array([cv2.fitEllipse(project(q,point+circle).astype(np.float32))[0]
                     for point in world(corner,table_z+height)])
archive_pairs=[]
for name in names:
    with np.load(root/name/"boosted-capture/stereo-pairs.npz",allow_pickle=False) as data:
        indices=np.linspace(0,len(data["pixel0"])-1,250,dtype=int)
        archive_pairs.append([data[key][indices]/2. for key in ("pixel0","pixel1")])
stereo=np.concatenate(archive_pairs,axis=1)
def stereo_residual(p):
    camera=[p[:10],p[10:20]]
    rots=[cv2.Rodrigues(q[:3])[0] for q in camera]
    trans=camera[1][3:6]-rots[1]@rots[0].T@camera[0][3:6]
    rays=[]
    for q,uv in zip(camera,stereo):
        xy=cv2.undistortPoints(uv.reshape(-1,1,2),intrinsic(q),distortion(q)).reshape(-1,2)
        rays.append(np.c_[xy,np.ones(len(xy))])
    relative=rots[1]@rots[0].T
    line_one=np.cross(trans,rays[0]@relative.T)
    line_zero=np.cross(rays[1],trans)@relative
    length=np.sqrt(np.sum(line_one[:,:2]**2+line_zero[:,:2]**2,axis=1))
    return np.einsum("ij,ij->i",rays[1],line_one)*2200./np.maximum(length,1.e-8)
def solve(include):
    def residual(params):
        height=params[-1]
        result=[]
        for c,(xyz,uv) in enumerate(observations):
            q=params[c*10:(c+1)*10]
            result.extend(((project(q,xyz)-uv)/2.).ravel())
            result.extend(((ring_centers(q,height)-rim[c])[include]/2.).ravel())
            result.extend((q[7:9]-[648.,486.])/80.)
            result.append(q[9]/.25)
        result.extend(stereo_residual(params) / 3.)
        return np.array(result)
    return least_squares(residual,initial,bounds=(np.r_[lower,25.],np.r_[upper,65.]),
                         loss="soft_l1",max_nfev=400,x_scale="jac").x
def triangulate(p,uv):
    projections=[]; rays=[]
    for c,xy in enumerate(uv):
        q=p[c*10:(c+1)*10];R=cv2.Rodrigues(q[:3])[0]
        projections.append(np.c_[R,q[3:6]])
        rays.append(cv2.undistortPoints(np.asarray(xy).reshape(-1,1,2),intrinsic(q),distortion(q)).reshape(-1,2).T)
    h=cv2.triangulatePoints(*projections,*rays)
    return (h[:3]/h[3]).T
p=solve(np.ones(4,bool)); print("height",p[-1])
held_out=[]
for i,name in enumerate(names):
    use=np.arange(4)!=i
    q=solve(use)
    pos=triangulate(q,rim[:,i:i+1,:])[0]
    target=world(corner,table_z+q[-1])[i]
    errors=pos-target
    print(name,pos,np.round(errors,2),"norm",np.linalg.norm(errors))
    held_out.append(dict(address=name,xyz_error_mm=errors.tolist(),error_mm=float(np.linalg.norm(errors))))
models=[]
for c,(xyz,uv) in enumerate(observations):
    q=p[c*10:(c+1)*10]
    holes=np.linalg.norm(project(q,xyz)-uv,axis=1)
    rings=np.linalg.norm(ring_centers(q,p[-1])-rim[c],axis=1)
    print(c,"f",q[6],"hole median/p95",np.percentile(holes,[50,95]),"rings",rings)
    models.append(dict(K=intrinsic(q).tolist(),distortion=distortion(q).tolist(),rvec=q[:3].tolist(),
                       tvec_mm=q[3:6].tolist(),hole_count=len(holes),hole_reprojection_p95_px=float(np.percentile(holes,95)),
                       ring_reprojection_error_px=rings.tolist()))
report=dict(models=models,registered=False,visual_only=True,tabletop_z_m=table_z/1000.,cylinder_height_mm=float(p[-1]),
            reference_addresses=list(names),held_out=held_out,method="Table holes and four cylinder rims, leave-one-position-out")
(root/"new-table-stereo-P.json").write_text(json.dumps(report,indent=2)+"\n")