"""Post-seal mesh evaluation, 25 held DTU cameras. Flat geometry-only shading.
Every face is two-sided and uses perspective-correct axial depth. A separate
Open3D CPU ray tracer checks a deterministic grid of rays on each validation image.
"""
import os,sys,time,math,json,gc
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import fmean
from unittest.mock import patch
import numpy as np,torch,cv2
from experiments import r43_record as R,r33_order as O
from experiments.r43_record import sha,read,match
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
P=sha(Path(__file__).resolve())
H,W=1200,1600
HOLD=[1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47]
DRAW=(23,11)
KERNEL=r"""
extern "C" __global__ void mesh171(const float *px,const int *faces,float *result,int *owner,int *duplicate,
                   int n,int h,int w,int pass){
    int face=blockIdx.x*blockDim.x+threadIdx.x;
    if(face>=n)return;
    const float* p=px+3*faces[3*face];
    const float* q=px+3*faces[3*face+1];
    const float* r=px+3*faces[3*face+2];
    if(p[2]<=.01f||q[2]<=.01f||r[2]<=.01f)return;
    int x0=max(0,(int)ceilf(fminf(p[0],fminf(q[0],r[0]))));
    int x1=min(w-1,(int)floorf(fmaxf(p[0],fmaxf(q[0],r[0]))));
    int y0=max(0,(int)ceilf(fminf(p[1],fminf(q[1],r[1]))));
    int y1=min(h-1,(int)floorf(fmaxf(p[1],fmaxf(q[1],r[1]))));
    if(x1<x0||y1<y0)return;
    float u=q[0]-p[0],v=q[1]-p[1],a=r[0]-p[0],b=r[1]-p[1],area=u*b-a*v;
    if(fabsf(area)<1.e-10f)return;
    for(int j=y0;j<=y1;j++){
        for(int i=x0;i<=x1;i++){
            float x=(float)i-p[0],y=(float)j-p[1];
            float l=(x*b-y*a)/area,m=(u*y-v*x)/area,d=1.f-l-m;
            if(l< -1.e-6f||m< -1.e-6f||d< -1.e-6f)continue;
            float z=1.f/(d/p[2]+l/q[2]+m/r[2]);
            int k=j*w+i;
            if(pass==0)atomicMin((unsigned int*)(result+k),__float_as_uint(z));
            else{
               float delta=z-result[k];
               if(delta==0.f)atomicMin(owner+k,face);
               else if(delta>.00020f&&delta<=.002f)atomicExch(duplicate+k,1);
            }
        }
    }
}
"""
def T(v,t=torch.float32):return torch.as_tensor(v,dtype=t,device='cuda').contiguous()
def arr(t):return t.detach().cpu().numpy()
def now():
    torch.cuda.synchronize();return time.monotonic()
def raster(eng,p,f,h,w):
    n=len(f)
    z=torch.full((h,w),float('inf'),device='cuda')
    owner=torch.full((h,w),2147483647,device='cuda',dtype=torch.int32)
    other=torch.zeros_like(owner)
    for i in range(2):
        eng('mesh171',n,p.contiguous(),f,z,owner,other,n,h,w,i)
    valid=torch.isfinite(z)
    assert torch.equal(valid,owner<n) and torch.all(z>0)
    return z,owner,other
def engine(w):
    eng=O.Device(w,KERNEL,('mesh171',))
    # Unequal z, overlapping layers, reversed face orientation, shared edge.
    v=T([[0.,0.,1.],[8.,0.,2.],[0.,8.,1.]])
    f=T([[0,1,2],[3,5,4]],torch.int32)
    z,owner,double=raster(eng,torch.cat([v,v*T([[1.,1.,1.001]])]),f,10,10)
    assert int(torch.isfinite(z).sum())==45 and owner[2,2]==0 and double[2,2]==1
    assert abs(float(z[2,2])-1/.875)<1.e-6
    print('RASTER171_TEST',eng.sha,flush=True)
    return eng

def metrics(x,f):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    nv=len(x);nt=len(f)
    assert x.shape==(nv,3) and f.shape==(nt,3) and np.isfinite(x).all() and f.min()>=0 and f.max()<nv
    x=x.astype('f8')*1000.
    face_edges=np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]])
    area=.5*np.linalg.norm(face_edges,axis=1)
    aa=area.sum();assert np.isfinite(aa) and aa>0
    deg=int((area<=1.e-10).sum());del face_edges
    # Vertex-sharing does not join otherwise disjoint components. Only a shared edge does.
    src=f.reshape(-1);dst=f[:,[1,2,0]].reshape(-1)
    unused=int((np.bincount(src,minlength=nv)==0).sum())
    keys=np.minimum(src,dst).astype(np.int64)*nv+np.maximum(src,dst)
    order=np.argsort(keys);same=keys[order][1:]==keys[order][:-1]
    first=np.flatnonzero(np.r_[True,~same]);length=np.diff(np.r_[first,len(keys)])
    bd=order[first[length==1]]
    boundary=np.linalg.norm(x[src[bd]]-x[dst[bd]],axis=1).sum()
    rogue=int((length>2).sum())
    i=order[:-1][same];j=order[1:][same]
    flip=int((src[i]==src[j]).sum())
    graph=csr_matrix((np.ones(len(i),'u1'),(i//3,j//3)),shape=(nt,nt))
    nc,labels=connected_components(graph,directed=False)
    mass=np.bincount(labels,weights=area,minlength=nc)
    assert np.isclose(mass.sum(),aa)
    ed=order[first]
    edgelens=np.linalg.norm(x[src[ed]]-x[dst[ed]],axis=1)
    return dict(vertices=nv,faces=nt,unreferenced=unused,area_mm2=float(aa),components=int(nc),largest=100*float(mass.max()/aa),
        tiny=100*float(mass[mass<aa*1.e-4].sum()/aa),minor=100*float(mass[mass<aa*.001].sum()/aa),
        edges=len(first),boundary=len(bd),boundary_mm=float(boundary),bdensity=1000*float(boundary/aa),
        nonmanifold=rogue,nonmanifold_ppm=1.e6*rogue/len(first),orientation_conflicts=flip,degenerate=deg,
        edge50=float(np.median(edgelens)),edge99=float(np.percentile(edgelens,99)))
def check_image(x,f):
    import open3d as o
    sc=o.t.geometry.RaycastingScene(nthreads=4)
    sc.add_triangles(o.core.Tensor(np.asarray(x,dtype='f4')),o.core.Tensor(np.asarray(f,dtype='u4')))
    return sc
def reference(scene,k,e,depth):
    import open3d as o
    j,i=np.mgrid[12:H:23,17:W:23]
    u=np.stack((i.ravel(),j.ravel(),np.ones(i.size)),1)
    k=k.astype('f8');e=e.astype('f8')
    origin=-e[:3,3]@e[:3,:3]
    direction=u@np.linalg.inv(k).T@e[:3,:3]
    rays=np.concatenate((np.broadcast_to(origin,direction.shape),direction),1)
    cast=scene.cast_rays(o.core.Tensor(rays.astype('f4')),nthreads=4)['t_hit'].numpy()
    other=arr(depth)[j,i].reshape(-1)
    select=np.isfinite(cast)&np.isfinite(other)
    disagree=np.isfinite(cast)!=np.isfinite(other)
    off=1000.*np.abs(cast[select]-other[select])
    misses=int(disagree.sum())
    bad=int((off>.050).sum())+misses
    assert len(off)>0
    return dict(N=len(other),hit=len(off),vis_diff=misses,off_005=bad,median=float(np.median(off)),p99=float(np.percentile(off,99)),max=float(off.max()))
def light(x,f,owner,dst):
    # Face geometry only. No smoothing, textures, filled pixels or target tint.
    out={}
    ok=owner<len(f);faces=owner[ok].long()
    a=x[f[faces,0].long()]
    b=x[f[faces,1].long()]
    c=x[f[faces,2].long()]
    y=torch.nn.functional.normalize(torch.cross(b-a,c-a,dim=1),dim=1)
    n=torch.where((y*a).sum(1,keepdim=True)>0,-y,y)
    ka=torch.nn.functional.normalize(T([-.46,-.61,-.79]),dim=0)
    kb=torch.nn.functional.normalize(T([.85,.35,-.45]),dim=0)
    shading=.18+.63*(n@ka).clamp_min(0)+.12*(n@kb).clamp_min(0)+.07*(1+n[:,2]).square()
    gray=torch.full((H,W),250,device='cuda',dtype=torch.uint8)
    gray[ok]=(shading.clamp(0,1)*235.+.5).byte()
    rgb=torch.full((H,W,3),250,device='cuda',dtype=torch.uint8)
    rgb[ok]=((n*T([1.,-1.,-1.])*.5+.5)*255.).round().byte()
    for key,a in [('clay',arr(gray)),('normal',arr(rgb)[:,:,::-1])]:
        ok0,buf=cv2.imencode('.png',a,[cv2.IMWRITE_PNG_COMPRESSION,4]);assert ok0
        p=dst/(key+'.png')
        with R.produce(p) as h:h.write(buf.tobytes())
        out[key]=p
    return out

def bank(n):
    from experiments import r46_fifteen_eval as E
    root=J/'reports/168/c955a419a7c7/Pile'
    claim=read(root/'scores.json');assert set(claim['request']['cameras'])==set(HOLD)
    f=root/f'views/scan{n}/verified.json'
    import csv
    with match(root/f'joint-{n}.csv',claim['items'][str(n)]).open() as fp:row,=csv.DictReader(fp)
    v=read(f,row['retained'])
    with patch.object(E.L,'BASE',E.TRUTH.parent):b,proof=E.bank(n)
    assert sorted(i for i,*_ in b)==HOLD and set(v['request']['test'])==set(HOLD)
    # Normalize JSON scalars/lists before comparing all 25 K, E and data hashes.
    assert json.loads(json.dumps(proof))==v['request']['truth']
    return b,dict(hash=sha(f),proof=proof)
def readgeo(mesh):
    import open3d as o
    g=o.io.read_triangle_mesh(str(R.checked(mesh)))
    return np.array(g.vertices),np.array(g.triangles)
def reference_image(n,v,im,mask,src):
    for label,data in [('photo',(arr(im).clip(0,1)*255+.5).astype('u1')[:,:,::-1]),('evalmask',arr(mask).astype('u1')*255)]:
        p=src/f'scan{n}/v{v}/{label}.png'
        ok,buf=cv2.imencode('.png',data,[cv2.IMWRITE_PNG_COMPRESSION,3]);assert ok
        with R.produce(p) as out:out.write(buf.tobytes())
@torch.no_grad()
def observe(tag,n,x,f,b,proof,d,draw,src):
    from experiments.r32_fair import stats
    from experiments.r33_eval import depths
    start=now()
    if (d/'verified.json').is_file():
        a=R.verify(d)
        assert a['request']['program']==P and a['request']['n']==n and a['request']['tag']==tag and a['request']['bank']==proof['hash']
        return read(d/'mean.json')
    rows=[];sanity=[];files=[]
    cpu=check_image(x,f)
    with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='cast171-') as tmp:
        eng=engine(Path(tmp));X=T(x);F=T(f,torch.int32)
        for v,k,e,im,y,areas in b:
            E=T(e);K=T(k)
            h=X@E[:3,:3].T+E[:3,3]
            pix=h@K.T
            pix[:,:2]/=pix[:,2:].clamp_min(.001)
            z,idmap,dup=raster(eng,pix,F,H,W)
            units=depths(z)
            assert units.shape==y.shape==(H,W)
            for label,(mask,valid) in areas.items():
                m=mask&(y>0)
                r=stats(n,tag,label,m,y.double(),units)
                r.update(camera=v,back2=int((dup[m]>0).sum()),coverage=float((z[mask].isfinite()).float().mean()))
                for k0,key in [('within1','h1'),('within5','h5'),('miss','miss_pct'),('early','early_pct'),('late','late_pct'),('back2','overlap_pct')]:r[key]=100.*r[k0]/r['n']
                rows.append(r)
            if v in DRAW:
                r=dict(view=v,**reference(cpu,k,e,z));sanity.append(r)
                print('CHECKCAST171',tag,n,r,flush=True)
                if draw:
                    dst=d/f'v{v}'
                    files+=list(light(h,F,idmap,dst).values())
                    reference_image(n,v,im,areas['fg'][0],src)
    assert len(rows)==50 and len(sanity)==len(DRAW)
    R.table(d/'sanity.csv',sanity)
    assert all(r['median']<.005 and r['off_005']<.005*r['N'] for r in sanity)
    mean={}
    for name in ('fg','whole'):
        seq=[r for r in rows if r['part']==name]
        assert sorted(r['camera'] for r in seq)==HOLD
        for k in ('L5','L20','L200','h1','h5','miss_pct','early_pct','late_pct','overlap_pct','coverage'):
            mean[name+'_'+k]=fmean(row[k] for row in seq)
    assert all(math.isfinite(x) for x in mean.values())
    R.table(d/'cameras.csv',rows)
    R.put(d/'mean.json',mean)
    req=dict(n=n,tag=tag,program=P,views=HOLD,visual=list(DRAW) if draw else [],bank=proof['hash'],compiler=eng.sha)
    R.seal(d,req,files+[d/a for a in ('sanity.csv','cameras.csv','mean.json')],seconds=now()-start)
    R.verify(d,req)
    print('VIEWS171',tag,n,*['%.5f'%mean['fg_'+k] for k in ('L200','h1','h5','miss_pct','overlap_pct')],flush=True)
    return mean
