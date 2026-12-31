"""R189: 360-degree clay turntables of the frozen 20-input Pile meshes.

$MP -Bu r189_video.py Truck Caterpillar --preview
$MP -Bu r189_video.py Truck Caterpillar
$MP -Bu r189_video.py Barn Ignatius
$MP -Bu r189_video.py --quad
--output is relative to $R. Use a new folder or --tag for another framing.
Explicit --mesh and --manifest are allowed for a single scene.
--radius/--bottom/--top and --offset use median source camera distance as unit.
The optional display cylinder is fixed in world space. No vertex is altered,
no hole is filled, and the scored mesh is never overwritten or exported.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
import numpy as np

SCENES=('Truck','Caterpillar','Barn','Ignatius')
ALLOWED=(Path('/UNICOMFS/sysu_xdliang_5/VRLab'),
         Path('/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab'))

def need(ok,reason):
    if not ok:
        raise ValueError(str(reason))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()

def path(root,v):
    p=Path(v)
    if not p.is_absolute():
        p=root/p
    need(p.resolve()==p and root in p.parents,('outside root or symlink',p))
    return p

def safe_write(f,data):
    if f.exists():
        need(f.read_bytes()==data,('different file already exists; use --tag',f))
        return
    tmp=f.with_name(f.name+'.partial-'+str(os.getpid()))
    with tmp.open('xb') as h:
        h.write(data)
        h.flush()
        os.fsync(h.fileno())
    os.replace(tmp,f)

def dump(f,data):
    safe_write(f,(json.dumps(data,allow_nan=False,sort_keys=True,indent=2)+'\n').encode())

def unit(x):
    n=float(np.linalg.norm(x))
    need(np.isfinite(n) and n>1e-8,'degenerate frame')
    return x/n

def resolve(root,a,scene):
    if a.mesh:
        mesh=path(root,a.mesh)
    else:
        src=path(root,a.job)/scene
        options=sorted(src.glob('attempt-*/Pile/surface_world.ply'))
        need(options,('no 20-view output for',scene,src))
        complete=[m for m in options if (m.parents[1]/'complete.json').is_file()]
        mesh=path(root,(complete or options)[-1])
    p=mesh.parents[1]/'inputs.json'
    manifest=path(root,a.manifest or (p if p.exists() else root/'tnt20'/scene/'input.json'))
    data=json.loads(manifest.read_bytes())
    need(data.get('scene',scene)==scene,'scene mismatch')
    cams=data.get('cameras') or data.get('photos')
    need(cams and len(cams)==20,'expected all twenty original source cameras')
    poses=np.array([np.array(q.get('original_w2c',q.get('E',q.get('w2c'))),dtype='f8')[:3,:4] for q in cams])
    need(poses.shape==(20,3,4) and np.isfinite(poses).all(),'poses')
    rot=poses[:,:,:3]
    need(abs(rot@rot.transpose(0,2,1)-np.eye(3)).max()<1e-4 and np.linalg.det(rot).min()>.999,'extrinsics')
    if data.get('gauge'):
        c=-np.einsum('nji,nj->ni',rot,poses[:,:,3])
        g=data['gauge']
        if 'camera_centers_world' in g:
            np.testing.assert_allclose(c,np.array(g['camera_centers_world']),rtol=1.e-6,atol=1.e-6)
    ident=dict(mesh=str(mesh),mesh_sha256=sha(mesh),manifest=str(manifest),
               manifest_sha256=sha(manifest),camera_names=[q.get('name') for q in cams])
    return mesh,poses,ident

def frame(poses):
    rot=poses[:,:,:3]
    centers=-np.einsum('nji,nj->ni',rot,poses[:,:,3])
    axes=rot[:,2]
    J=np.eye(3)-axes[:,:,None]*axes[:,None,:]
    need(np.linalg.cond(J.sum(0))<1e8,'uncertain axis focus')
    focus=np.linalg.solve(J.sum(0),np.einsum('nij,nj->i',J,centers))
    scale=float(np.median(np.linalg.norm(centers-focus,axis=1)))
    need(np.isfinite(scale) and scale>0,'invalid gauge')
    up=unit(-rot[:,1].mean(0))
    # Camera centers usually follow a horizontal orbit. Reject a plane estimate
    # inconsistent with camera verticals, e.g. multiple capture levels.
    _,s,v=np.linalg.svd(centers-centers.mean(0),full_matrices=False)
    normal=v[-1]*np.sign(v[-1]@up)
    if s[2]<.25*s[1] and normal@up>.95:
        up=unit(.4*up+.6*normal)
    front=centers[0]-focus
    front=unit(front-up*(front@up))
    right=unit(np.cross(up,front))
    basis=np.stack([right,up,front])
    return focus,scale,basis

def framing(xyz,poses,scene,a):
    focus,scale,basis=frame(poses)
    center=focus+scale*(np.array(a.offset)@basis)
    sample=(xyz[::max(1,len(xyz)//250000)]-center)@basis.T/scale
    radial=np.hypot(sample[:,0],sample[:,2])
    rad=a.radius or dict(Truck=.59,Caterpillar=.59,Ignatius=.42,Barn=.85)[scene]
    # A display crop measured relative to the optical-axis intersection.
    # Estimate the ground mode in the lower central region; allow manual bounds.
    y=sample[(radial<rad)&(sample[:,1]<-.035)&(sample[:,1]>-.46),1]
    bottom=dict(Truck=-.235,Caterpillar=-.235,Ignatius=-.28,Barn=-.24)[scene]
    if len(y)>500:
        h,edges=np.histogram(y,bins=80,range=(-.465,-.035))
        i=np.convolve(h,[1,2,3,2,1],'same').argmax()
        ground=float((edges[i]+edges[i+1])*.5)
        if ground<-.065 and scene!='Ignatius':
            bottom=max(-.46,ground-.026)
    if a.bottom is not None: bottom=a.bottom
    top=a.top if a.top is not None else dict(Truck=.32,Caterpillar=.39,Ignatius=.49,Barn=.67)[scene]
    need(rad>0 and bottom<top,'invalid display crop')
    inside=(radial<=rad)&(sample[:,1]>=bottom)&(sample[:,1]<=top)
    need(inside.sum()>100,'empty camera-centered crop; inspect --offset')
    s=sample[inside]
    ymin,ymax=np.quantile(s[:,1],[.002,.998])
    # Keep one camera height, perspective, target and field of view for all frames.
    pivot=center+scale*((ymin+ymax)*.5+a.lift)*basis[1]
    return pivot,scale,basis,center,rad,bottom,top

def keep_faces(x,f,center,up,scale,radius,bottom,top):
    keep=np.empty(len(x),dtype=bool)
    for i in range(0,len(x),500000):
        p=(x[i:i+500000]-center)/scale
        h=p@up
        keep[i:i+len(h)]=(h>=bottom)&(h<=top)&((p*p).sum(1)-h*h<=radius**2)
    return keep[f[:,0]] & keep[f[:,1]] & keep[f[:,2]]

def pose(deg,elevation):
    angle=math.radians(deg)
    elev=math.radians(elevation)
    axis=np.array([math.sin(angle)*math.cos(elev),math.sin(elev),math.cos(angle)*math.cos(elev)])
    z=-axis
    x=unit(np.cross(z,[0.,1.,0.]))
    return np.stack([x,np.cross(z,x),z])

def orbit(sample,a):
    focal=.5*a.width/math.tan(math.radians(.5*a.fov))
    margin=1-2*a.margin
    fx=focal/(a.width*.5*margin)
    fy=focal/(a.height*.5*margin)
    radius=0.
    # Camera looks at the local origin. A single radius covers all azimuths.
    for ang in np.arange(0,360,6):
        p=sample@pose(ang,a.elev).T
        bounds=np.maximum(np.abs(p[:,0])*fx,np.abs(p[:,1])*fy)-p[:,2]
        radius=max(radius,float(np.quantile(bounds,.9995)))
    need(radius>0,'empty object extent')
    return focal,radius/a.zoom

# One packed depth/triangle-id atomic z buffer. No point splats or back-face
# culling. Inverse-depth interpolation also determines the shading weights.
CUDA=r"""
extern "C" __global__ void project(const float* x,const float* r,float* out,
                                  int n,int w,int h,float focal,float d) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 x+=3*i;out+=3*i;
 float xx=x[0]*r[0]+x[1]*r[1]+x[2]*r[2],yy=x[0]*r[3]+x[1]*r[4]+x[2]*r[5];
 float z=x[0]*r[6]+x[1]*r[7]+x[2]*r[8]+d;
 out[0]=xx*focal/fmaxf(.001f,z)+.5f*(w-1);out[1]=yy*focal/fmaxf(.001f,z)+.5f*(h-1);out[2]=z;
}
extern "C" __global__ void raster(const float* x,const int* f,unsigned long long* buf,
                                 int n,int w,int h) {
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;
 f+=3*j;
 const float *a=x+3*f[0],*b=x+3*f[1],*c=x+3*f[2];
 if(a[2]<.005f||b[2]<.005f||c[2]<.005f)return;
 int x0=max(0,(int)ceilf(fminf(a[0],fminf(b[0],c[0]))));
 int x1=min(w-1,(int)floorf(fmaxf(a[0],fmaxf(b[0],c[0]))));
 int y0=max(0,(int)ceilf(fminf(a[1],fminf(b[1],c[1]))));
 int y1=min(h-1,(int)floorf(fmaxf(a[1],fmaxf(b[1],c[1]))));
 if(x0>x1||y0>y1)return;
 float u=b[0]-a[0],v=b[1]-a[1],s=c[0]-a[0],t=c[1]-a[1],det=u*t-v*s;
 if(fabsf(det)<1.e-10f)return;
 for(int y=y0;y<=y1;++y)for(int i=x0;i<=x1;++i){
   float px=i-a[0],py=y-a[1],wb=(px*t-py*s)/det,wc=(u*py-v*px)/det,wa=1.f-wb-wc;
   if(fminf(wa,fminf(wb,wc)) < -1e-6f)continue;
   float z=1.f/(wa/a[2]+wb/b[2]+wc/c[2]);
   unsigned long long key=((unsigned long long)__float_as_uint(z)<<32)|(unsigned int)j;
   atomicMin(buf+y*w+i,key);
 }
}
__device__ float getz(unsigned long long key){return __uint_as_float((unsigned int)(key>>32));}
extern "C" __global__ void shade(const float* x,const int* f,const float* normals,
            const float* r,const unsigned long long* buf,unsigned char* out,
            int w,int h,int aa,int bg,float focal){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=w*h)return;
 unsigned long long key=buf[j];
 if(key==0x7fffffffffffffffULL){out[j]=(unsigned char)bg;return;}
 int i=j%w,y=j/w;
 f+=3*(unsigned int)key;
 const float *a=x+3*f[0],*b=x+3*f[1],*c=x+3*f[2];
 float u=b[0]-a[0],v=b[1]-a[1],s=c[0]-a[0],t=c[1]-a[1],det=u*t-v*s;
 float px=i-a[0],py=y-a[1],wb=(px*t-py*s)/det,wc=(u*py-v*px)/det,wa=1.f-wb-wc;
 wa/=a[2];wb/=b[2];wc/=c[2];
 float n[3];
 for(int q=0;q<3;q++)n[q]=wa*normals[3*f[0]+q]+wb*normals[3*f[1]+q]+wc*normals[3*f[2]+q];
 float nx=r[0]*n[0]+r[1]*n[1]+r[2]*n[2],ny=r[3]*n[0]+r[4]*n[1]+r[5]*n[2],nz=r[6]*n[0]+r[7]*n[1]+r[8]*n[2];
 float inv=rsqrtf(fmaxf(1.e-20f,nx*nx+ny*ny+nz*nz));
 if((i-.5f*(w-1))*nx+(y-.5f*(h-1))*ny+focal*nz>0.f)inv=-inv;
 nx*=inv;ny*=inv;nz*=inv;
 // Broad key, cool-side fill and sky bounce. Only light is smoothed.
 float keyL=fmaxf(0.f,(-.48f*nx-.65f*ny-.59f*nz+.23f)/1.23f);
 float fill=fmaxf(0.f,(.84f*nx-.18f*ny-.51f*nz+.3f)/1.3f);
 float shade=.22f+.49f*keyL+.21f*fill+.095f*(.5f-.5f*ny);
 float z=getz(key),occ=0.f;
 const int dx[8]={1,1,0,-1,-1,-1,0,1},dy[8]={0,1,1,1,0,-1,-1,-1};
 for(int k=0;k<8;k++){
   float q=0.f;
   for(int radius=2;radius<=14;radius+=6){
     int X=i+dx[k]*aa*radius,Y=y+dy[k]*aa*radius;
     if(X<0||X>=w||Y<0||Y>=h)continue;
     float dz=(z-getz(buf[Y*w+X]))/z;
     if(dz>0.f&&dz<.095f)q=fmaxf(q,fminf(1.f,dz*focal/(aa*radius))*(1.f-dz/.095f));
   }
   occ+=q;
 }
 out[j]=(unsigned char)fminf(247.f,255.f*shade*(1.f-.033f*occ)+.5f);
}
"""

def compile_ptx(torch):
    opts=['--gpu-architecture=compute_%d%d'%torch.cuda.get_device_capability()]
    options=(ct.c_char_p*len(opts))(*[s.encode() for s in opts])
    search=[]
    if os.environ.get('R2'):
        search.append(Path(os.environ['R2'])/'cuda118/lib')
    lib=Path(torch.__file__).resolve().parent
    search.extend([lib/'lib',lib.parent/'nvidia/cuda_nvrtc/lib'])
    paths=[os.environ.get('R189_NVRTC')]+[p for base in search for p in sorted(base.glob('libnvrtc.so*'))]+['libnvrtc.so','libnvrtc.so.12','libnvrtc.so.11.2']
    err=[]
    for p in paths:
        if not p:continue
        try:
            nv=ct.CDLL(str(p))
            program=ct.c_void_p()
            need(nv.nvrtcCreateProgram(ct.byref(program),CUDA.encode(),b'clay.cu',0,None,None)==0,'nvrtcCreateProgram')
            try:
                size=ct.c_size_t()
                if nv.nvrtcCompileProgram(program,len(opts),options):
                    nv.nvrtcGetProgramLogSize(program,ct.byref(size))
                    log=ct.create_string_buffer(size.value)
                    nv.nvrtcGetProgramLog(program,log)
                    raise RuntimeError(log.value.decode(errors='replace')[:700])
                need(nv.nvrtcGetPTXSize(program,ct.byref(size))==0,'PTX size')
                ptx=ct.create_string_buffer(size.value)
                need(nv.nvrtcGetPTX(program,ptx)==0,'PTX')
                return ptx.raw,str(p)
            finally:
                nv.nvrtcDestroyProgram(ct.byref(program))
        except (OSError,RuntimeError,ValueError) as ex:
            err.append((str(p),str(ex)))
    raise RuntimeError(('NVRTC unavailable',err))

class CudaRenderer:
    def __init__(self,x,f,normals,a):
        import torch
        self.t=torch
        self.a=a
        torch.set_num_threads(2)
        torch.cuda.init()
        self.x=torch.as_tensor(x,device='cuda',dtype=torch.float32).contiguous()
        self.f=torch.as_tensor(f,device='cuda',dtype=torch.int32).contiguous()
        self.n=torch.as_tensor(normals,device='cuda',dtype=torch.float32).contiguous()
        self.driver=ct.CDLL('libcuda.so.1')
        self.module=ct.c_void_p()
        self.fn={}
        ptx,lib=compile_ptx(torch)
        self.info=dict(renderer='cuda',gpu=torch.cuda.get_device_name(),library=lib,ptx_sha256=hashlib.sha256(ptx).hexdigest())
        self.check(self.driver.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(ptx)))
        for name in ('project','raster','shade'):
            p=ct.c_void_p()
            self.check(self.driver.cuModuleGetFunction(ct.byref(p),self.module,name.encode()))
            self.fn[name]=p
        v=torch.tensor([[0.,0.,1.],[8.,0.,2.],[0.,8.,1.]],device='cuda')
        ff=torch.tensor([[0,1,2]],dtype=torch.int32,device='cuda')
        buf=torch.full((10,10),2**63-1,dtype=torch.int64,device='cuda')
        self.launch('raster',1,v,ff,buf,1,10,10)
        z=(buf>>32).int().view(torch.float32).cpu().numpy()
        need(int(np.isfinite(z).sum())==45 and abs(float(z[2,2])-1/.875)<1e-5,'depth self-test')
    def check(self,s):
        if s: raise RuntimeError(('CUDA driver',s))
    def launch(self,name,total,*args):
        values=[ct.c_void_p(x.data_ptr()) if self.t.is_tensor(x) else ct.c_int(x) if isinstance(x,int) else ct.c_float(x) for x in args]
        params=(ct.c_void_p*len(args))(*[ct.addressof(x) for x in values])
        self.check(self.driver.cuLaunchKernel(self.fn[name],(int(total)+255)//256,1,1,256,1,1,0,
                    ct.c_void_p(self.t.cuda.current_stream().cuda_stream),params,None))
    def render(self,r,focal,dist,w,h,aa):
        t=self.t
        w,h=w*aa,h*aa
        r=t.as_tensor(r,dtype=t.float32,device='cuda').contiguous()
        p=t.empty_like(self.x)
        buf=t.full((h,w),2**63-1,dtype=t.int64,device='cuda')
        out=t.empty((h,w),dtype=t.uint8,device='cuda')
        self.launch('project',len(self.x),self.x,r,p,len(self.x),w,h,float(focal*aa),float(dist))
        self.launch('raster',len(self.f),p,self.f,buf,len(self.f),w,h)
        self.launch('shade',w*h,p,self.f,self.n,r,buf,out,w,h,aa,self.a.bg,float(focal*aa))
        cover=float((buf!=2**63-1).float().mean())
        if aa>1:out=t.nn.functional.avg_pool2d(out[None,None].float(),aa)[0,0].round().byte()
        return out.cpu().numpy(),cover

class CpuRenderer:
    """Fallback ray/triangle intersections when torch lacks the NVRTC runtime."""
    def __init__(self,x,f,normals,a):
        import open3d as o
        self.o=o
        self.a=a
        self.ray=o.t.geometry.RaycastingScene(nthreads=4)
        self.ray.add_triangles(o.core.Tensor(x.astype('f4')),o.core.Tensor(f.astype('uint32')))
        self.normals=normals.astype('f4')
        self.f=f
        self.info=dict(renderer='open3d-cpu',open3d=o.__version__)
    def render(self,r,focal,dist,w,h,aa):
        import cv2
        w,h=w*aa,h*aa
        out=np.full((h,w),self.a.bg,'uint8')
        eye=-r[2]*dist
        cnt=0
        for start in range(0,h,96):
            y,x=np.mgrid[start:min(start+96,h),:w]
            v=np.stack([(x-(w-1)/2)/(focal*aa),(y-(h-1)/2)/(focal*aa),np.ones_like(x)],-1)
            d=v@r
            rays=np.concatenate([np.broadcast_to(eye,d.shape),d],-1).astype('f4')
            ans=self.ray.cast_rays(self.o.core.Tensor(rays),nthreads=4)
            ok=np.isfinite(ans['t_hit'].numpy())
            cnt+=int(ok.sum())
            ids=ans['primitive_ids'].numpy()[ok]
            u,vv=ans['primitive_uvs'].numpy()[ok].T
            n=(self.normals[self.f[ids]]*np.stack([1-u-vv,u,vv],1)[:,:,None]).sum(1)@r.T
            n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
            n[(n*v[ok]).sum(1)>0]*=-1
            nx,ny,nz=n.T
            shade=.22+.49*np.maximum(0,(-.48*nx-.65*ny-.59*nz+.23)/1.23)+.21*np.maximum(0,(.84*nx-.18*ny-.51*nz+.3)/1.3)+.095*(.5-.5*ny)
            out[start:start+len(y)][ok]=np.minimum(247,np.rint(shade*255)).astype('uint8')
        return cv2.resize(out,(w//aa,h//aa),interpolation=cv2.INTER_AREA),cnt/(w*h)

def write_movie(dest,frames,w,h,fps,num):
    import cv2
    need(not dest.exists(),('use another tag',dest))
    tmp=dest.with_name(dest.stem+'.partial-'+str(os.getpid())+'.mp4')
    need(not tmp.exists(),tmp)
    try:
        import imageio_ffmpeg as ico
    except ImportError:
        ico=None
    if ico is not None:
        writer=ico.write_frames(str(tmp),(w,h),fps=fps,codec='libx264',pix_fmt_in='gray',pix_fmt_out='yuv420p',
            quality=None,macro_block_size=1,output_params=['-crf','16','-preset','fast','-threads','3','-movflags','+faststart'])
        writer.send(None)
        send=lambda im:writer.send(im.tobytes())
        close=writer.close
        codec='libx264'
    else:
        writer=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        need(writer.isOpened(),'install imageio-ffmpeg or use OpenCV with video output')
        send=lambda im:writer.write(cv2.cvtColor(im,cv2.COLOR_GRAY2BGR))
        close=writer.release
        codec='mp4v'
    thumbs=[]
    try:
        for frame in frames:
            need(frame.shape==(h,w) and frame.dtype==np.uint8,'frame shape')
            thumbs.append(cv2.resize(frame,(48,30),interpolation=cv2.INTER_AREA))
            send(np.ascontiguousarray(frame))
    finally:
        close()
    need(len(thumbs)==num and tmp.stat().st_size>1000,'incomplete encoding')
    verification=verify_movie(tmp,w,h,num,fps,thumbs)
    os.replace(tmp,dest)
    return dict(codec=codec,bytes=dest.stat().st_size,sha256=sha(dest),frames=num,fps=fps,size=[w,h],**verification)

def verify_movie(f,w,h,num,fps,source=None):
    import cv2
    cap=cv2.VideoCapture(str(f))
    need(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.001,'decode or fps')
    ma=[];thumb=[]
    try:
        while True:
            ok,img=cap.read()
            if not ok:break
            need(img.shape==(h,w,3),'wrong frame size')
            t=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(48,30),interpolation=cv2.INTER_AREA).astype('f4')
            if source is not None:ma.append(float(np.abs(t-source[len(thumb)]).mean()))
            thumb.append(t)
    finally:cap.release()
    need(len(thumb)==num and (not ma or max(ma)<9),('decoder check',len(thumb),num,max(ma or [0])))
    diff=np.abs(np.diff(np.stack(thumb),axis=0)).mean((1,2))
    seam=float(np.abs(thumb[0]-thumb[-1]).mean())
    need(float(np.max(diff))>.02,'no motion')
    return dict(decoded=len(thumb),max_thumb_mae=max(ma) if ma else None,seam=seam,temporal95=float(np.percentile(diff,95)))

def jpeg(path,im):
    import cv2
    ok,b=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,96])
    need(ok,'JPEG')
    safe_write(path,b.tobytes())

def run_scene(root,out,scene,a):
    import open3d as o
    import cv2
    base=path(root,out/scene)
    base.mkdir(exist_ok=True,parents=True)
    mesh,E,src=resolve(root,a,scene)
    token=dict(scene=scene,source=src,script=sha(Path(__file__)),params={k:v for k,v in vars(a).items() if k not in ('scenes','preview','quad')})
    dst=path(root,base/(scene+'.mp4'))
    rec=path(root,base/('preview.json' if a.preview else 'complete.json'))
    if rec.exists():
        saved=json.loads(rec.read_bytes())
        need(token==saved['identity'],('use --tag for a different run',scene))
        need(saved['preview_sha256']==sha(base/'preview.jpg'),'preview hash')
        if not a.preview:need(sha(dst)==saved['video']['sha256'],'video hash')
        print('REUSED',scene,rec,flush=True)
        return
    m=o.io.read_triangle_mesh(str(mesh))
    x=np.asarray(m.vertices)
    f=np.asarray(m.triangles)
    need(len(x)>100 and len(f)>100 and np.isfinite(x).all() and f.min()>=0 and f.max()<len(x),'bad mesh')
    pivot,scale,basis,center,rad,lo,hi=framing(x,E,scene,a)
    selection=np.ones(len(f),bool) if a.uncropped else keep_faces(x,f,center,basis[1],scale,rad,lo,hi)
    nfaces=int(selection.sum())
    need(nfaces>100,'empty display region')
    print('MESH',scene,len(x),len(f),nfaces,'focus_scale',scale,'display',rad,lo,hi,flush=True)
    m.compute_vertex_normals()
    # Smoothing normals affects lighting alone. Do not weld the overlapping
    # source surfaces or create triangles across their depth discontinuities.
    n=np.asarray(m.vertex_normals)
    faces=f[selection].copy()
    used=np.zeros(len(x),bool)
    used[faces]=True
    vertices=(((x[used]-pivot)@basis.T)/scale).astype('f4')
    normals=(n[used]@basis.T).astype('f4')
    faces=(np.cumsum(used,dtype='i4')-1)[faces]
    old_faces=len(f);old_verts=len(x)
    del m,n,f,x,selection,used
    sample=vertices[::max(1,len(vertices)//55000)].astype('f8')
    if a.uncropped:
        sample=sample[np.linalg.norm(sample,axis=1)<1.15*rad]
        need(len(sample)>50,'no centered object')
    focal,dist=orbit(sample,a)
    r0=pose(a.azimuth,a.elev)
    np.testing.assert_allclose(r0,pose(a.azimuth+360,a.elev),atol=1e-10)
    if a.backend=='cpu':
        renderer=CpuRenderer(vertices,faces,normals,a)
    else:
        try:
            renderer=CudaRenderer(vertices,faces,normals,a)
        except Exception as exc:
            print('CUDA_UNAVAILABLE',repr(exc),flush=True)
            if a.backend=='cuda':raise
            renderer=CpuRenderer(vertices,faces,normals,a)
    print('RENDERER',renderer.info,'focal',focal,'distance',dist,flush=True)
    count=a.frames
    angles=[a.azimuth+a.sign*360*i/count for i in range(count)]
    extr=[]
    for angle in angles:
        rt=pose(angle,a.elev)@basis
        t=np.array([0.,0.,dist*scale])-rt@pivot
        extr.append(np.column_stack([rt,t]).tolist())
    metadata=dict(identity=token,renderer=renderer.info,source_triangles=old_faces,source_vertices=old_verts,
        display_triangles=nfaces,display_vertices=len(vertices),display_selection='all' if a.uncropped else 'fixed world cylinder, all 3 vertices inside',
        display_center=center.tolist(),display_radius=rad*scale,vertical_interval=[lo*scale,hi*scale],
        pivot=pivot.tolist(),world_up=basis[1].tolist(),world_units_per_camera_distance=scale,
        display_face_ids_sha256=hashlib.sha256(faces.tobytes()).hexdigest(),focal_px=focal,
        K=[[focal,0,(a.width-1)/2],[0,focal,(a.height-1)/2],[0,0,1]],world_to_camera=extr,
        note='Display-only source-camera framing and interpolated normals. No ground truth, no geometry editing. No synthetic filling.')
    thumbs=[];cover=[]
    tw=480;th=round(tw*a.height/a.width)
    for i in range(12):
        im,ratio=renderer.render(pose(a.azimuth+a.sign*30*i,a.elev),focal*tw/a.width,dist,tw,th,min(2,a.aa))
        thumbs.append(im);cover.append(ratio)
    sheet=np.vstack([np.hstack(thumbs[j:j+4]) for j in range(0,12,4)])
    preview=path(root,base/'preview.jpg')
    if preview.exists():
        prior=json.loads((base/'preview.json').read_bytes())
        need(token==prior['identity'] and sha(preview)==prior['preview_sha256'],'different preview; use --tag')
    else:jpeg(preview,sheet)
    metadata.update(preview_sha256=sha(preview),preview_coverage=cover)
    print('PREVIEW',scene,str(preview),[round(i,3) for i in cover],flush=True)
    if not (base/'preview.json').exists():
        dump(path(root,base/'preview.json'),metadata)
    if a.preview:return
    need(min(cover)>.005,'review framing in preview.jpg')
    fractions=[]
    start=time.monotonic()
    def sequence():
        for i,theta in enumerate(angles):
            img,frac=renderer.render(pose(theta,a.elev),focal,dist,a.width,a.height,a.aa)
            fractions.append(frac)
            if i%(max(1,count//4))==0:
                k=path(root,base/('frame%04d.jpg'%i))
                if not k.exists():jpeg(k,img)
            if i%30==0:print('FRAME',scene,i,count,round(frac,4),round(time.monotonic()-start,2),flush=True)
            yield img
    metadata['video']=write_movie(dst,sequence(),a.width,a.height,a.fps,count)
    metadata['coverage']=fractions
    need(sha(mesh)==src['mesh_sha256'],'input changed')
    dump(rec,metadata)
    print('COMPLETE',scene,dst,metadata['video'],flush=True)

def quad(root,out,a):
    import cv2
    inputs=[]
    for scene in SCENES:
        base=path(root,out/scene)
        meta=json.loads(path(root,base/'complete.json').read_bytes())
        p=path(root,base/(scene+'.mp4'))
        r=meta['video']
        need(sha(p)==r['sha256'],('bad hash',scene))
        if inputs:
            for k in ('frames','fps','size'):
                need(r[k]==inputs[0][1][k],('different protocols',scene,k))
        inputs.append((p,r))
    fps,num=map(int,(r['fps'],r['frames']))
    w,h=r['size']
    dst=path(root,out/'quad.mp4')
    caps=[cv2.VideoCapture(str(p)) for p,_ in inputs]
    try:
        need(all(c.isOpened() for c in caps),'could not open the four videos')
        def frames():
            for i in range(num):
                panels=[]
                for cap in caps:
                    ok,im=cap.read()
                    need(ok and im.shape==(h,w,3),'video decode error')
                    panels.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
                im=np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])])
                if i==0:
                    jpeg(path(root,out/'quad-preview.jpg'),cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA))
                yield im
        r=write_movie(dst,frames(),2*w,2*h,fps,num)
    finally:
        for c in caps:c.release()
    dump(path(root,out/'quad.json'),dict(sources=[dict(file=str(p),sha256=q['sha256']) for p,q in inputs],video=r))
    print('QUAD',dst,r,flush=True)

def test(a):
    target=np.array([1.1,-.54,3.2])
    poses=[]
    for deg in range(0,360,18):
        r=pose(deg,16)
        poses.append(np.column_stack([r,[0.,0.,7.]-r@target]))
    E=np.stack(poses)
    center,scale,basis=frame(E)
    np.testing.assert_allclose(center,target,atol=1e-10)
    np.testing.assert_allclose(scale,7.,atol=1e-10)
    np.testing.assert_allclose(basis,np.eye(3),atol=1e-10)
    rng=np.random.default_rng(137)
    x=rng.uniform(-1,1,(20000,3))*np.array([.32,.08,.14])
    x=x*scale+center
    saved=x.copy()
    pivot,s,b,c,r,lo,hi=framing(x,E,'Truck',a)
    x2=np.vstack([x,center+scale*b[0]*4])
    faces=np.array([[0,1,2],[0,1,len(x)]])
    need(keep_faces(x2,faces,c,b[1],s,r,lo,hi).tolist()==[True,False],'display crop')
    sample=(x-pivot)@b.T/s
    f,d=orbit(sample,a)
    for angle in (0.,75.,172.,290.,360.):
        R=pose(angle,a.elev)
        np.testing.assert_allclose(R,pose(angle+360,a.elev),atol=1e-9)
        np.testing.assert_allclose(R@R.T,np.eye(3),atol=1e-9)
        need(abs(np.linalg.det(R)-1)<1e-9,'bad handedness')
        projected=sample@R.T+[0.,0.,d]
        need(projected[:,2].min()>0,'behind camera')
        xy=projected[:,:2]/projected[:,2:]*f
        need(np.all(np.abs(xy)<[a.width/2,a.height/2]),'bounds')
    np.testing.assert_array_equal(x,saved)
    print('PASS: synthetic 20-camera focus, scale, handedness, crop, projected extent, loop and immutable inputs')

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('scenes',nargs='*')
    p.add_argument('--root',default=os.environ.get('R'))
    p.add_argument('--job',default='out/R189')
    p.add_argument('--output',default='video189')
    p.add_argument('--tag',default='')
    p.add_argument('--mesh')
    p.add_argument('--manifest')
    p.add_argument('--backend',choices=['auto','cuda','cpu'],default='auto')
    for name in ('uncropped','preview','quad','self-test'):
        p.add_argument('--'+name,action='store_true')
    for name,val in dict(width=1600,height=1200,aa=2,fps=30,frames=300,sign=1,bg=212).items():
        p.add_argument('--'+name,type=int,default=val)
    for name,val in dict(elev=12.,azimuth=30.,margin=.075,fov=34.,zoom=1.,lift=0.,bottom=None,top=None,radius=None).items():
        p.add_argument('--'+name,type=float,default=val)
    p.add_argument('--offset',nargs=3,type=float,default=[0.,0.,0.],metavar=('RIGHT','UP','FRONT'))
    a=p.parse_args()
    if a.self_test:
        test(a)
        return
    need(a.root,'export R or set --root')
    root=Path(a.root)
    need(root.resolve()==root and root.is_dir() and any(b==root or b in root.parents for b in ALLOWED),'unsafe R')
    need(a.scenes or a.quad,'specify scene(s) or --quad')
    need(set(a.scenes).issubset(SCENES) and len(set(a.scenes))==len(a.scenes),'scene')
    need(not (a.mesh or a.manifest) or len(a.scenes)==1,'custom source requires a single scene')
    need(not (a.preview and a.quad),'preview or quad')
    need(a.sign in (1,-1) and 0<=a.bg<=255 and 0<a.fps<=120 and a.frames>=12,'video params')
    need(a.aa in (1,2,3,4) and all(i%2==0 and 128<=i<=4096 for i in (a.width,a.height)),'even dimensions')
    need(0<a.fov<120 and abs(a.elev)<89 and 0<a.zoom<=4 and 0<=a.margin<.45,'camera')
    need(a.tag=='' or (Path(a.tag).name==a.tag and a.tag not in ('.','..')),'tag')
    out=path(root,path(root,a.output)/a.tag)
    cache=path(root,out/'cache189')
    cache.mkdir(parents=True,exist_ok=True)
    for key in ('TMPDIR','HOME','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCH_HOME','XDG_CACHE_HOME','IMAGEIO_USERDIR'):
        os.environ[key]=str(cache)
    os.environ['OPENCV_FFMPEG_THREADS']='2'
    import cv2
    cv2.setNumThreads(2)
    for scene in a.scenes:
        run_scene(root,out,scene,a)
    if a.quad:quad(root,out,a)

if __name__=='__main__':
    main()
