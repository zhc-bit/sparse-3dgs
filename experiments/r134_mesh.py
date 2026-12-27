"""134. Factor topology, axial position and face acceptance on the same source lattice."""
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
from experiments import r7_mesh as grid
from itertools import permutations
def geometry(w,f,h):
    R.verify(f);z=Y.load(f/'median.npz')['z'];assert z.shape==(3,504,672)
    X=[];C=[];jump=[];diag=[]
    for i,zz in enumerate(z):
        view=dict(K=w['K'][i],w2c=w['E'][i])
        X.append(grid.points(view,zz))
        v=np.arange(zz.size,dtype=np.int32).reshape(zz.shape)+i*zz.size
        a,b,c,d=[t.flatten() for t in (v[:-1,:-1],v[:-1,1:],v[1:,:-1],v[1:,1:])]
        Z=z.flatten()
        dist=lambda x,y:np.where((Z[x]>0)&(Z[y]>0),abs(Z[x]-Z[y]),np.inf)
        mask=dist(a,d)<=dist(b,c)
        for j,u in enumerate(((a,c,d),(a,d,b),(a,c,b),(b,c,d))):
            q=np.stack(u,1);dep=Z[q]
            C.append(q);diag.append(mask if j<2 else ~mask)
            jump.append(np.isfinite(dep).all(1)&(dep.min(1)>0)&(np.ptp(dep,1)<=.006*(512/504)))
    x=np.concatenate(X);tri=np.concatenate(C);choose=np.concatenate(diag);ok=np.concatenate(jump)
    mesh=o.io.read_triangle_mesh(str(R.match(f/'surface.ply',h)))
    m=tri[ok&choose];used=np.zeros(z.size,bool);used[m]=True;idx=np.cumsum(used,dtype=np.int32)-1
    assert np.array_equal(x[used],np.asarray(mesh.vertices)) and np.array_equal(idx[m],np.asarray(mesh.triangles))
    valid=np.isfinite(z.ravel())&(z.ravel()>0.)
    return x,tri,choose,ok,valid
def score(r):
    a=r.abs()
    return torch.stack([-a.clamp_max(200).mean(),-a.clamp_max(20).mean()]+[v.double().mean()*100. for v in (a<=1.,a<=5.,a.isfinite())])
def project(E0,x,t,bank):
    used=np.zeros(len(x),bool);used[t]=True;idx=np.cumsum(used,dtype=np.int32)-1
    X=T(np.ascontiguousarray(x[used]),torch.float64);F=T(np.ascontiguousarray(idx[t]),torch.int32)
    return [raster(E0,X,F,K,e)[ids].double()-u for K,e,ids,u in bank]
def scan(n,d,req,engine,pack):
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,_=B.inputs(n);obs,_=E.A.E.bank(n);assert len(obs)==25
    bank=[]
    for v,K,e,_,y,meta in obs:
        idx=(y.reshape(-1)>0).nonzero().flatten();bank.append((K,e,idx,y.reshape(-1)[idx].double()))
    def model(tag):
        q,f=pack[tag][n];return geometry(w,f,q['mesh'])
    a=model('Fine');base=project(engine,a[0],a[1][a[2]&a[3]],bank)
    summary=[];parts=[];scores=['g200','g20','h1','h5','cover']
    for name in list(pack)[1:]:
        b=model(name);assert np.array_equal(a[1],b[1])
        shared=(a[4]&b[4])[a[1]].all(1);z=[a,b];traces=[]
        full=project(engine,b[0],b[1][b[2]&b[3]],bank)
        for code in range(8):
            keep=shared&z[(code>>1)&1][2]&z[(code>>2)&1][3]
            values=project(engine,z[code&1][0],a[1][keep],bank)
            traces.append(torch.stack([score(v) for v in values]))
            print('FACES',n,name,code,int(keep.sum()),flush=True)
        sheet=torch.stack(traces);gain=torch.zeros_like(sheet[:3])
        for order in permutations(range(3)):
            k0=0
            for j in order:
                k1=k0|(1<<j);gain[j]+=(sheet[k1]-sheet[k0])/6.;k0=k1
        assert (gain.sum(0)-sheet[7]+sheet[0]).abs().max()<1.e-7
        for j,(r0,r1) in enumerate(zip(base,full)):
            fields=dict(scan=n,tag=name,camera=int(obs[j][0]))
            total=score(r1)-score(r0);other=total-gain[:,j].sum(0)
            for factor,t in zip(['Total','Position','Diagonal','Accept','Missing'],[total,*gain[:,j],other]):
                summary.append(dict(**fields,factor=factor,**dict(zip(scores,t.tolist()))))
            for kind,valid,r in [('new',~r0.isfinite()&r1.isfinite(),r1),('lost',~r1.isfinite()&r0.isfinite(),r0)]:
                e=r.abs();pct=lambda mask:float((valid&mask).double().mean()*100.)
                dist=dict(mass=pct(valid),h1=pct(e<=1.),h5=pct(e<=5.),h20=pct(e<=20.),early=pct(r< -20.),late=pct(r>20.))
                assert abs(dist['mass']-dist['h20']-dist['early']-dist['late'])<1.e-7
                parts.append(dict(**fields,kind=kind,**dist))
        print('CROSS',n,name,len(parts),flush=True)
        del full,b,values;gc.collect()
    R.table(d/'items.csv',summary);R.table(d/'parts.csv',parts)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def run():
    assert __debug__ and int((J/'logs/132limitA.log').read_text().split()[0])+1920000000+560000000+68000000<=1024000000000
    eng.setup();k.precise();torch.set_num_threads(2)
    cache=J/'cache'/('134-'+P[:12]);cache.mkdir(parents=True,exist_ok=True)
    engine=k.Device(cache,CUDA,('project_tri',))
    plans=[(r,{q:q for q in names.split()}) for r,names in [('R54C','Fine'),('R120A','Pile Layer'),('R115A','SensorBand'),('R127A','ProjectAll MeanJoint')]]
    pin,pack,_=Y.Y.extract(plans,'dev');assert next(iter(pack))=='Fine'
    out=J/'reports/134Faces'/P[:12];locks={};rows=[];refs=[]
    for n in S.DEV:
        d=out/f'scan{n}';scan(n,d,dict(pin=pin,scan=n,code=P,ref=sha(Path(grid.__file__))),engine,pack)
        rows+=S.A.table(d/'items.csv');refs+=S.A.table(d/'parts.csv');locks[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    assert len(rows)==2500 and len(refs)==1000
    dest=out/'summary';payload=dict(rows=rows,coverage=refs)
    for kind,tag,data in [('scores','factor',rows),('parts','kind',refs)]:
        cols=['tag',tag];ks=[t for t in data[0] if t not in cols+['camera','scan']]
        detail=S.summaries(data,['scan']+cols,ks);avg=S.summaries(detail,cols,ks)
        payload[kind]=avg;payload[kind+'Detail']=detail
        S.compact(dest/'short',kind,list(avg[0]),avg,7)
    S.record(dest,dict(pin=pin,code=P,proofs=locks),payload)
if __name__=='__main__':run()
