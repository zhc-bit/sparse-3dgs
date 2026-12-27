"""131A. Verify and compare source, held field and exported first-hit depths after seal."""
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
def loss(d):
    assert not torch.isnan(d).any()
    return d.abs().clamp_max(200.)
def metrics(d):
    a=loss(d)
    return dict(L200=float(a.mean()),L20=float(a.clamp_max(20.).mean()),h1=float((a<=1).double().mean()*100.),miss=float((~d.isfinite()).double().mean()*100.))
def scan(n,d,req,engine,pack,src):
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    bank,_=E.A.E.bank(n);assert len(bank)==25
    _,w,_=B.inputs(n);truth=T(Y.X.profiles(n,w)[0],torch.float64)
    hashed,vals=Y.audit(n,src);base={};rows=[];proof=[];data=[]
    for tag in pack:
        info,f=pack[tag][n];path=R.match(f/'surface.ply',info['mesh'])
        R.verify(f)
        pred=T(Y.load(f/'median.npz')['z']).double()
        assert truth.shape==pred.shape and len(pred)==3
        diff=torch.where((pred>.01)&pred.isfinite(),pred*1000.-truth,torch.inf)
        for j in range(3):
            data.append(dict(scan=n,camera=j,tag=tag,kind='source',**metrics(diff[j][truth[j]>0.])))
        model=Y.M.fetched(f,info['model'])
        mesh=o.io.read_triangle_mesh(str(path));x=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
        assert np.isfinite(x).all() and faces.min()>=0 and faces.max()<len(x)
        X=T(np.ascontiguousarray(x),torch.float64);F=T(np.ascontiguousarray(faces),torch.int32)
        scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh))
        for v,K,e,_,y,meta in bank:
            z=raster(engine,X,F,K,e)
            proof.append(validate(n,v,tag,scene,z,K,e))
            idx=(y.reshape(-1)>0).nonzero().flatten();u=y.reshape(-1)[idx].double()
            view=eng.P.View('score',K,e,1200,1600,'readout',-1)
            r=D.render(model,view)
            assert all(Y.V.msha(r[a])==hashed[tag][v][a] for a in ('z','id','rgb','alpha'))
            h=D.states(r,idx)-u;m=z[idx].double()-u
            for kind,res in [('field',h),('mesh',m)]:
                t=metrics(res)
                if kind=='field':assert abs(t['L200']-float(vals[tag][v,'whole']['L200']))<1.e-5
                data.append(dict(scan=n,camera=v,tag=tag,kind=kind,**t))
            if tag=='Fine':base[v]=(h,m)
            h0,m0=base[v]
            gain=loss(m0)-loss(m);delta=loss(h0)-loss(h)
            yes=m.isfinite();prev=m0.isfinite();avg=lambda mask:float((mask*gain).mean())
            rate=lambda mask:float(mask.double().mean()*100.)
            x1=avg(yes&~prev);x2=avg(~yes&prev);x3=avg(yes&prev)
            win=avg(delta>0);tie=avg(delta==0);defeat=avg(delta<0)
            assert max(abs(x1+x2+x3-float(gain.mean())),abs(win+tie+defeat-float(gain.mean())))<1.e-7
            rows.append(dict(scan=n,tag=tag,camera=v,gain=float(gain.mean()),recover=x1,lost=x2,common=x3,
                fieldwin=win,fieldtie=tie,fieldloss=defeat,both=rate((delta>0)&(gain>0)),
                onlymesh=rate((delta<0)&(gain>0)),onlyfield=rate((delta>0)&(gain<0)),worse=rate((delta<0)&(gain<0))))
            del r
        sub=proof[-25:];num=sum(t['status']+t['bad'] for t in sub);assert num<.002*102400
        print('JOIN131',n,tag,num,len(rows),flush=True)
        del mesh,scene,x,faces,F,X,model;gc.collect()
    R.table(d/'rays.csv',rows);R.table(d/'validation.csv',proof);R.table(d/'stages.csv',data)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main():
    assert __debug__ and int((J/'logs/127duA.log').read_text().split()[0])+560000000+320000000+65000000+150000000<1024000000000
    eng.setup();k.precise();torch.set_num_threads(2)
    cache=J/'cache'/('131-'+P[:12]);cache.mkdir(parents=True,exist_ok=True)
    engine=k.Device(cache,CUDA,('project_tri',))
    plans=[(name,{t:t for t in tags.split()}) for name,tags in [('R54C','Fine'),('R115A','SensorBand SensorBare SensorAll'),
        ('R120A','Layer Pile Flat Permute'),('R127A','ProjectAll MeanJoint SwapJoint')]]
    pin,pack,src=Y.Y.extract(plans,'dev');assert next(iter(pack))=='Fine'
    out=J/'reports/131Stages'/P[:12];locks={};rows=[];checks=[];data=[]
    for n in S.DEV:
        d=out/f'scan{n}'
        scan(n,d,dict(pin=pin,scan=n,code=P,ref=sha(Path(D.__file__)),samples=4096),engine,pack,src)
        rows+=S.A.table(d/'rays.csv');checks+=S.A.table(d/'validation.csv');data+=S.A.table(d/'stages.csv');locks[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    assert len(rows)==1100 and len(data)==2332
    total=dict(sample=sum(int(t['n']) for t in checks),status=sum(int(t['status']) for t in checks),
         bad=sum(int(t['bad']) for t in checks),max_p99=max(float(t['p99']) for t in checks))
    dest=out/'summary';payload=dict(rays=rows,stages=data,validation=checks)
    for name,v,groups in [('cross',rows,['tag']),('score',data,['tag','kind'])]:
        keys=[a for a in v[0] if a not in groups+['scan','camera']]
        detail=S.summaries(v,['scan']+groups,keys);avg=S.summaries(detail,groups,keys)
        S.compact(dest/'short',name,list(avg[0]),avg,7)
        payload[name]=avg;payload[name+'Detail']=detail
    print('VALIDATION',total,flush=True)
    S.record(dest,dict(pin=pin,code=P,proofs=locks,validation=total),payload)
if __name__=='__main__':main()
