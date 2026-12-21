"""45G0. Reversible full-view padding and an independent derivation of Matrix3D's normalized rays."""
import os,sys,math,json,argparse,hashlib
from pathlib import Path
import numpy as np
from . import r45_matrixfiles as C
S=512
def canvas(K,h,w):
    assert w>0 and h>0 and K.shape==(3,3)
    a=min(S/w,S/h);H,W=round(h*a),round(w*a);l=(S-W)//2;b=(S-H)//2
    # k maps into OpenCV centre coordinates. 0.5 shifts to pixel-boundary coordinates before resizing.
    M=np.array([[W/w,0,l+.5*W/w],[0,H/h,b+.5*H/h],[0,0,1.]],"f8")
    return M@K,(b,l,H,W)
def image(x,box):
    import cv2
    b,l,h,w=box;y=np.zeros((S,S,3),dtype="u1")
    assert x.ndim==3 and x.dtype==np.uint8 and x.shape[2]==3
    y[b:b+h,l:l+w]=cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA)
    return y
def directions(K,E):
    K=np.array(K,dtype="f8");E=np.array(E,dtype="f8")
    assert len(K)==len(E) and K.shape[1:]==(3,3) and E.shape[1:]==(4,4)
    R=E[:,:3,:3];t=E[:,:3,3];centers=np.linalg.solve(R,-t[:,:,None])[:,:,0]
    assert np.max(abs(R.transpose(0,2,1)@R-np.eye(3)))<1.e-4 and np.linalg.det(R).min()>.9998
    axis=R[:,2]/np.linalg.norm(R[:,2],axis=-1,keepdims=True)
    M=np.eye(3)-axis[:,:,None]*axis[:,None,:]
    cond=float(np.linalg.cond(M.sum(0)));assert np.isfinite(cond) and cond<1.e6
    point=np.linalg.solve(M.sum(0),(M@centers[:,:,None]).sum(0))[:,0]
    D=float(np.linalg.norm(point-centers[0]));assert D>1.e-6
    sy,sx=np.mgrid[:32,:32];p=np.stack((sx*16.+8.,sy*16.+8.,np.ones_like(sx)),axis=-1).reshape(-1,3)
    F=np.diag([-1.,-1.,1.])@R[0]
    c=((centers-centers[:1])@F.T)/D-np.array([0.,0.,1.])
    local=np.einsum("nij,pj->npi",np.linalg.inv(K),p)
    raw=local@np.linalg.inv(R).transpose(0,2,1)@F.T
    u=raw/np.linalg.norm(raw,axis=-1,keepdims=True)
    mom=np.cross(c[:,None],u)
    assert abs((u*mom).sum(2)).max()<1.e-10
    X=(c[:,None]+u*.7+np.array([0.,0.,1.]))@np.linalg.inv(F.T)*D+centers[:1]
    q=(X@R.transpose(0,2,1)+t[:,None])@K.transpose(0,2,1)
    err=float(np.max(abs(q/q[:,:,2:]-p)))
    assert err<1.e-6
    values=np.concatenate((u,mom),axis=-1)
    return values.transpose(0,2,1).reshape(len(K),6,32,32).astype("f4"),D,c,err,cond
def known():
    rng=np.random.default_rng(459001)
    for case,(h,w) in enumerate([(1200,1600),(1333,1994),(977,654),(512,512)]):
        ks=[];es=[];boxes=[];roundtrip=0.
        xyz=np.array([.03,-.05,.1])
        for i in range(5):
            pos=np.array([-.42+.21*i,.06*np.sin(1.21*i),-1.2+.03*i])
            q=xyz-pos+rng.uniform(-.02,.02,3);q/=np.linalg.norm(q)
            right=np.cross([0.,1.,0.],q);right/=np.linalg.norm(right)
            r=np.stack([right,np.cross(q,right),q])
            t=-r@pos;E=np.eye(4);E[:3]=np.column_stack([r,t])
            k=np.array([[1.1*w,0,(w-1)*.46+1.2*i],[0,1.13*w,(h-1)*.54],[0,0,1.]])
            K,box=canvas(k,h,w)
            p=np.stack((rng.uniform(0,w-1,96),rng.uniform(0,h-1,96),np.ones(96)))
            r=K@np.linalg.inv(k)@p
            b,l,H,W=box
            delta=np.stack([(r[0]-l)*w/W-.5,(r[1]-b)*h/H-.5])-p[:2]
            roundtrip=max(roundtrip,float(abs(delta).max()))
            ks.append(K);es.append(E);boxes.append(box)
        assert roundtrip<1.e-7
        yield np.stack(ks),np.stack(es),boxes,h,w,roundtrip
def official(K,E):
    # Unmodified official camera operations, apart from omitting an unused interactive debugger.
    import ast,types,torch
    from pytorch3d.renderer import PerspectiveCameras,RayBundle
    import cv2
    def run(name,scope,keep=None,methods=None):
        p=C.CODE/name;tree=ast.parse(p.read_bytes(),filename=str(p));body=[]
        for n in tree.body:
            if isinstance(n,ast.Import) and n.names[0].name=="ipdb":continue
            if isinstance(n,ast.ImportFrom) and n.module=="model.utils.normalize":continue
            if keep:
                if isinstance(n,ast.FunctionDef) and n.name in keep:body.append(n)
                if isinstance(n,ast.ClassDef) and n.name=="Preprocessor":
                    body.extend(m for m in n.body if isinstance(m,ast.FunctionDef) and m.name in methods)
            else:body.append(n)
        tree.body=body
        if keep:
            for n in body:n.decorator_list=[]
        exec(compile(tree,str(p),"exec"),scope)
    scope=dict(np=np,torch=torch,PerspectiveCameras=PerspectiveCameras,RayBundle=RayBundle,cv2=cv2)
    run("model/utils/normalize.py",scope);run("model/utils/rays.py",scope)
    run("data/data_preprocessor.py",scope,["blender_to_pytorch3d"],["gen_raymap_from_camera","normalize_cameras_to_identity"])
    b=torch.tensor(E[:,:3],dtype=torch.float32);b[:,1:]*=-1
    m=scope["blender_to_pytorch3d"](torch.tensor(K,dtype=torch.float32),b[:,:,:3],b[:,:,3],torch.tensor([[512.,512.]]))
    m,_,s=scope["normalize_cameras"](m)
    m=scope["normalize_cameras_to_identity"](m)
    rays=scope["gen_raymap_from_camera"](pyt3d_camera=m,h=512,w=512)
    return rays.numpy(),float(1./s),m.get_camera_center().numpy()
def check():
    assert __debug__;C.source()
    out=[]
    for K,E,boxes,h,w,a in known():
        for n in (3,4,5):
            r,d,c,err,cond=directions(K[:n],E[:n])
            u,v,x=official(K[:n],E[:n])
            peak=float(np.max(np.abs(u-r)));dis=abs(v-d);pos=float(np.max(abs(c-x)))
            row=dict(height=h,width=w,count=n,aspect=boxes[0],pixel=a,project=err,ray=peak,distance=dis,origin=pos,cond=cond)
            print("MAT_CAM",h,w,n,peak,dis,pos,flush=True)
            assert max(peak,dis,pos)<1.e-4
            out.append(row)
    return out
if __name__=="__main__":
    info=check();print("MAT_CAMERA_OK",len(info),*[max(r[k] for r in info) for k in ("pixel","project","ray","distance","origin")])
