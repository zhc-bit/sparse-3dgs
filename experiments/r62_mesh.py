"""Post-freeze mesh-only visibility. Project the actual exported triangles,
take the first positive axial intersection and validate against sampled CPU rays.
The original Gaussian renderer and DTU metric remain unchanged."""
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
 int right=min(1599,(int)floor(fmax(a[0],fmax(b[0],c[0]))));
 int top=max(0,(int)ceil(fmin(a[1],fmin(b[1],c[1]))));
 int bot=min(1199,(int)floor(fmax(a[1],fmax(b[1],c[1]))));
 if(left>right || top>bot)return;
 double u=b[0]-a[0],v=b[1]-a[1],s=c[0]-a[0],t=c[1]-a[1];
 double det=u*t-v*s;if(fabs(det)<1.e-16)return;
 for(int r=top;r<=bot;r++)for(int x=left;x<=right;++x){
   double px=x-a[0],py=r-a[1];
   double p=(px*t-py*s)/det,q=(py*u-px*v)/det,m=1.-p-q;
   if(p>=0. && q>=0. && m>=0.){
     double w=m*a[2]+p*b[2]+q*c[2];
     float dist=(float)(1000./w);
     if(dist>0.)atomicMin(z+r*1600+x,__float_as_int(dist));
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
    projected=torch.cat((v[:,:2]/v[:,2:],v[:,2:].reciprocal()),1).contiguous()
    z=torch.full((1200*1600,),torch.inf,dtype=torch.float32,device=X.device)
    engine('project_tri',len(F),projected.view(torch.int32),F,z.view(torch.int32),len(F))
    return z
def validate(n,v,tag,scene,z,K,e):
    rand=np.random.default_rng(620300+n*100+int(v))
    idx=torch.as_tensor(rand.choice(1920000,4096,replace=False),device=z.device)
    c,d=D.rays(K,e,idx)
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
            res=z[valid].double()-y.reshape(-1)[valid].double()
            if tag=='Fine':base[v]=res
            a=base[v]
            c=validate(n,v,tag,scene,z,K,e);proof.append(c)
            r=res.abs().clamp_max(200.);q=a.abs().clamp_max(200.)
            good=res.isfinite();prev=a.isfinite()
            common=good&prev;miss=~good&prev;add=good&~prev
            delta=q-r
            gain=lambda m:float((delta*m).mean())
            pct=lambda v:100.*float(v.double().mean())
            g1=gain(miss);g2=gain(add);g3=gain(common)
            assert abs(g1+g2+g3-float(delta.mean()))<1.e-8
            rows.append(dict(scan=n,camera=v,tag=tag,n=int(valid.sum()),L200=float(r.mean()),gain=float(delta.mean()),
                loss=g1,recovery=g2,common=g3,miss=pct(~good),holes=pct(miss),recovered=pct(add),
                hit1=pct(r<=1.),hit5=pct(r<=5.),d1=pct(r<=1.)-pct(q<=1.),d5=pct(r<=5.)-pct(q<=5.),
                new1=pct((r<=1.)&(q>1.)),lost1=pct((r>1.)&(q<=1.)),early=pct(res< -5.),late=pct((res>5.)&good)))
        sub=proof[-25:];num=sum(t['status']+t['bad'] for t in sub);count=sum(t['n'] for t in sub)
        print('MESH',n,tag,'validation',num,count,round(np.mean([t['L200'] for t in rows[-25:]]),6),flush=True)
        assert num/count<.002
        del mesh,scene,x,faces,F,X;gc.collect()
    R.table(d/'rays.csv',rows);R.table(d/'validation.csv',proof)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def run(task):
    assert task.isalnum() and task.startswith('R') and __debug__
    eng.setup();k.precise();torch.set_num_threads(2)
    cache=J/'cache'/('62mesh-'+P[:12]+'-'+task);cache.mkdir(parents=True,exist_ok=True)
    engine=k.Device(cache,CUDA,('project_tri',))
    tags=read(J/'results'/task/'dev.json')['tags']
    plans=[('R54C',{'Fine':'Fine'}),(task,{t:t for t in tags})]
    pin,pack,_=Y.Y.extract(plans,'dev')
    assert next(iter(pack))=='Fine'
    out=J/'reports/62Mesh'/P[:12]/task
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
    S.record(dest,dict(pin=pin,code=P,proofs=locks,metric='First positive mesh hit in held cameras at integer centers. All valid reference pixels. Equal camera weight.',validation=total),dict(avg=avg,detail=detail,series=rows,tests=checks))
if __name__=='__main__':run(sys.argv[1])
