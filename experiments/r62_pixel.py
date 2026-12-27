"""Robustness check: first-hit depth over an entire sensor pixel.
Use an 8x8 stratified quadrature. No new ground truth at subpixels:
compare visible fraction and stability against one measured centre only.
Checks CPU and CUDA on the same rays before accepting any estimates."""
from pathlib import Path
import sys,gc,torch,numpy as np,open3d as o,time
import r52_ms_rays as Y
from r52_ms_rays import S,eng,E,D
from r53_build import B,J,R,k,T,sha,read
P=sha(Path(__file__).resolve())
CUDA=r"""
extern "C" __global__ void project_tri(const double *xyz,const int *tris,int *z,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 const double *a=xyz+3*tris[3*i], *b=xyz+3*tris[3*i+1], *c=xyz+3*tris[3*i+2];
 int left=max(0,(int)ceil(fmin(a[0],fmin(b[0],c[0]))));
 int right=min(12799,(int)floor(fmax(a[0],fmax(b[0],c[0]))));
 int top=max(0,(int)ceil(fmin(a[1],fmin(b[1],c[1]))));
 int bot=min(9599,(int)floor(fmax(a[1],fmax(b[1],c[1]))));
 if(left>right || top>bot)return;
 double u=b[0]-a[0],v=b[1]-a[1],s=c[0]-a[0],t=c[1]-a[1];
 double det=u*t-v*s;if(fabs(det)<1.e-16)return;
 for(int r=top;r<=bot;r++)for(int x=left;x<=right;++x){
   double px=x-a[0],py=r-a[1];
   double p=(px*t-py*s)/det,q=(py*u-px*v)/det,m=1.-p-q;
   if(p>=0. && q>=0. && m>=0.){
     double w=m*a[2]+p*b[2]+q*c[2];
     float dist=(float)(1000./w);
     if(dist>0.)atomicMin(z+r*12800+x,__float_as_int(dist));
   }
 }
}
"""
def raster(engine,X,F,K,e):
    # D.rays defines world points as c + z * (uv @ inv(K).T @ R).
    K=T(K,torch.float64);E0=T(e,torch.float64)
    c=-E0[:3,3]@E0[:3,:3]
    v=((X-c)@torch.linalg.inv(E0[:3,:3]))@K.T
    assert v[:,2].min()>.01 and v.isfinite().all()
    projected=torch.cat((8.*(v[:,:2]/v[:,2:]+.5)-.5,v[:,2:].reciprocal()),1).contiguous()
    z=torch.full((9600*12800,),torch.inf,dtype=torch.float32,device=X.device)
    engine('project_tri',len(F),projected.view(torch.int32),F,z.view(torch.int32),len(F))
    return z
def validate(n,v,tag,scene,z,K,e):
    rand=np.random.default_rng(620800+n*100+int(v))
    idx=torch.as_tensor(rand.choice(9600*12800,4096,replace=False),device=z.device)
    a=idx%12800;b=idx//12800
    pix=torch.stack([(a.double()+.5)/8.-.5,(b.double()+.5)/8.-.5,torch.ones_like(a).double()],1)
    mat=T(K,torch.float64);ext=T(e,torch.float64)
    d=pix@torch.linalg.inv(mat).T@ext[:3,:3]
    c=-ext[:3,3]@ext[:3,:3]
    rays=torch.cat((c.expand_as(d),d),dim=1).float().cpu().numpy()
    ref=scene.cast_rays(o.core.Tensor.from_numpy(rays),nthreads=2)['t_hit'].numpy().astype('f8')*1000.
    a=z[idx].double().cpu().numpy()
    yes=np.isfinite(a);expected=np.isfinite(ref);both=yes&expected
    absval=abs(a[both]-ref[both]);status=int((yes!=expected).sum());bad=int((absval>.02).sum())
    return dict(scan=n,camera=v,tag=tag,n=len(a),both=int(both.sum()),status=status,bad=bad,
        p50=float(np.median(absval)),p99=float(np.quantile(absval,.99)),worst=float(absval.max()))
def scan(n,d,req,engine,pack):
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    bank,_=E.A.E.bank(n);assert len(bank)==25
    base={};rows=[];proof=[]
    for tag in pack:
        info,f=pack[tag][n];path=R.match(f/'surface.ply',info['mesh'])
        mesh=o.io.read_triangle_mesh(str(path))
        x=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
        assert np.isfinite(x).all() and faces.min()>=0 and faces.max()<len(x)
        X=T(np.ascontiguousarray(x),torch.float64);F=T(np.ascontiguousarray(faces),torch.int32)
        scene=o.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh))
        for v,K,e,_,y,meta in bank:
            z=raster(engine,X,F,K,e)
            valid=(y.reshape(-1)>0)
            check=validate(n,v,tag,scene,z,K,e);proof.append(check)
            u=z.view(1200,8,1600,8).permute(0,2,1,3).reshape(-1,64)[valid]
            ref=y.reshape(-1)[valid,None].float()
            # One footprint per pixel. Centre-depth tolerance for stability,
            # keep all 64 sub-rays, including misses, in the denominator.
            r=(u-ref).abs()
            cov=torch.isfinite(u).sum(1)
            h1=(r<=1.).sum(1);h5=(r<=5.).sum(1)
            total=r.clamp_max(200.).mean(1)
            a=u.amin(1);b=torch.where(u.isfinite(),u,0.).amax(1)
            multi=(b-a>2.5)&(cov>=2)
            rate=lambda p:100.*float(p.double().mean())
            if tag=='Fine':
                base[v]=(total,h1,h5,cov)
            orig,prev1,prev5,before=base[v]
            rows.append(dict(scan=n,camera=v,tag=tag,n=len(total),mean=float(total.double().mean()),
                gain=float((orig-total).double().mean()),cover=rate(cov)/64.,mixed=rate((cov>0)&(cov<64)),
                spread=rate(multi),fragile=rate((h1>0)&(h1<64)),away=rate(cov==0),covered=rate(cov==64),
                hit1=rate(h1)/64.,hit5=rate(h5)/64.,stable1=rate(h1==64),stable5=rate(h5==64),
                delta1=rate(h1-prev1)/64.,delta5=rate(h5-prev5)/64.,
                stablegain=rate(h1==64)-rate(prev1==64),drop=rate((cov<64)&(before==64)),
                fill=rate((cov==64)&(before<64)),median5=rate(h5>=33),deltaMajor=rate(h1>=33)-rate(prev1>=33)))
            del r,u,z
            if len(rows)%5==0:print('VIEW',n,tag,len(rows),rows[-1]['mean'],flush=True)
        sub=proof[-25:];num=sum(t['status']+t['bad'] for t in sub);count=sum(t['n'] for t in sub)
        print('MESH',n,tag,'validation',num,count,round(np.mean([t['mean'] for t in rows[-25:]]),6),flush=True)
        assert num/count<.002
        del mesh,scene,x,faces,F,X;gc.collect()
    R.table(d/'rays.csv',rows);R.table(d/'validation.csv',proof)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def run(task):
    assert task.isalnum() and task.startswith('R') and __debug__
    eng.setup();k.precise();torch.set_num_threads(2)
    cache=J/'cache'/('62pixel-'+P[:12]+'-'+task);cache.mkdir(parents=True,exist_ok=True)
    engine=k.Device(cache,CUDA,('project_tri',))
    tags=read(J/'results'/task/'dev.json')['tags']
    plans=[('R54C',{'Fine':'Fine'}),(task,{t:t for t in tags})]
    pin,pack,_=Y.Y.extract(plans,'dev')
    assert next(iter(pack))=='Fine'
    out=J/'reports/62Pixel'/P[:12]/task
    locks={};rows=[];checks=[]
    for n in S.DEV:
        d=out/f'scan{n}'
        scan(n,d,dict(pin=pin,scan=n,code=P,task=task,ref=sha(Path(D.__file__)),samples=4096),engine,pack)
        rows+=S.A.table(d/'rays.csv');checks+=S.A.table(d/'validation.csv');locks[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    keys=[a for a in rows[0] if a not in ('tag','scan','camera')]
    avg=S.summaries(rows,['tag'],keys);detail=S.summaries(rows,['tag','scan'],keys)
    total=dict(sample=sum(int(t['n']) for t in checks),status=sum(int(t['status']) for t in checks),
         bad=sum(int(t['bad']) for t in checks),max_p99=max(float(t['p99']) for t in checks))
    dest=out/'summary'
    S.compact(dest/'short','mesh',list(avg[0]),avg,7)
    S.compact(dest/'short','scenes',list(detail[0]),detail,7)
    print('VALIDATION',total,flush=True)
    S.record(dest,dict(pin=pin,code=P,proofs=locks,metric='8x8 first hits per reference pixel compared to measured centre only. Diagnostic robustness, equal camera weight.',validation=total),dict(avg=avg,detail=detail,series=rows,tests=checks))
if __name__=='__main__':run(sys.argv[1])
