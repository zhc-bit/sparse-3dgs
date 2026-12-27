"""142A. Split depth slack between adjacent first returns before extracting any triangles."""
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
from r53_build import load
ROOT=J/'reports/142Slack'/P[:12]
TAGS=[('R120A','Pile'),('R132A','MeanPile'),('R115A','SensorBand')]
NAMES=['Raw','Slack','Full','Half','Dose','Swap','Reverse','SymmetricS']
def propose(n,task,tag):
    _,w,h=B.inputs(n)
    r=J/f'results/{task}/scan{n}';seal=read(r/'sealed.json',read(r.parent/'dev-sealed.json')[str(n)])
    d=r/tag;u=seal['cells'][tag];R.match(d/'verified.json',u);cell=R.verify(d)
    v=load(R.match(r/(tag+'-state.npz'),seal['tables'][tag+'-state.npz']))
    raw=load(d/'median.npz');obj=Y.M.fetched(d,cell['field']['sha'])
    assert all(np.array_equal(raw[a],w[a]) for a in ['K','E'])
    z=T(raw['z']);m=T(v['mask']).bool();dest=T(v['target']);s=T(v['z'])
    assert dest[m].min()>10 and s.min()>.01 and s.max()<10
    # state stores target in mm
    y0=torch.where(m,dest*.001,s)
    valid=(z>.01)&z.isfinite();proposals=[];stats=[]
    for i in range(3):
        def sample(dx,dy):
            K=w['K'][i].copy();K[0,2]-=dx;K[1,2]-=dy
            cam=eng.P.View('score',K,w['E'][i],504,672,'readout',-1)
            ray=D.render(obj,cam);dep=ray['z'].reshape(504,672)
            flag=ray['alpha'].reshape(504,672)>=.5
            assert torch.isfinite(dep[flag]).all() and dep[flag].min()>.01 and dep[flag].max()<10
            return torch.where(flag,dep,0.)
        c=sample(0.,0.)
        common=(c>0)&valid[i]
        n0=int(((c>0)!=valid[i]).sum());err=(c[common]-z[i][common]).abs()
        print('CENTRE',n,tag,i,n0,float(err.max()),int((err>1.e-6).sum()),flush=True)
        assert not n0 and float(err.max())<=1.e-6
        seq=[]
        for dx,dy in [(.25,0.),(0.,.25),(.25,.25),(-.25,.25)]:
            p=sample(dx,dy);q=sample(-dx,-dy);tr=torch.stack([z[i],p,q])
            use=(tr.min(0).values>.01)&((tr.max(0).values-tr.min(0).values)<=.006*512/504)
            pair=2.*p.double()*q.double()/(p.double()+q.double()).clamp_min(.001)
            seq.append(torch.where(use,pair.float(),torch.inf))
        each=torch.stack(seq).sort(0).values;cnt=each.isfinite().sum(0)
        med=torch.where(cnt==2,.5*(each[0]+each[1]),torch.where(cnt==3,each[1],.5*(each[1]+each[2])))
        proposals.append(torch.where(cnt>=2,med,z[i]))
        stats.append(dict(used=int((cnt>=2).sum()),err=float(err.max())))
    proposal=torch.stack(proposals);step=torch.where(valid,proposal-z,0.)
    def restrict(t):
        residual=t-z
        return torch.where(step*residual>0,residual.sign()*torch.minimum(step.abs(),residual.abs()),0.)
    B0=.006*(512/504)
    zd=torch.where(valid,z.double(),0.)
    u0=torch.where(valid,(s.double()-zd).clamp(-B0,B0),0.)
    edges=[]
    for a,b in [(0,1),(1,0),(1,1),(1,-1)]:
        p=(slice(None),slice(0,504-a),slice(max(-b,0),672-max(b,0)))
        q=(slice(None),slice(a,504),slice(max(b,0),672-max(-b,0)))
        ok=valid[p]&valid[q]&((z[p]-z[q]).abs()<=B0)
        edges.append((p,q,ok))
    def constrain(u,half=False):
        f=torch.ones_like(u)
        for x,y,ok in edges:
            for p,q in [(x,y),(y,x)]:
                a=u[p].clamp_min(0);b=(-u[q]).clamp_min(0)
                den=2*torch.maximum(a,b) if half else a+b
                budget=(B0-2.e-7-(zd[p]-zd[q])).clamp_min(0)
                cap=(budget/den.clamp_min(1.e-20)).clamp_max(1)
                for h,g in [(p,a),(q,b)]:
                    f[h]=torch.minimum(f[h],torch.where(ok&(g>0),cap,1.))
        good=torch.where(valid,(zd+f*u).float(),z)
        for p,q,ok in edges:assert not (((good[p]-good[q]).abs()>B0)&ok).any()
        return good,f
    chosen,factor=constrain(u0)
    dose=z.clone();swap=z.clone()
    for i in range(3):
        ok=valid[i]
        gen=torch.Generator(device='cuda').manual_seed(142000+n*100+i)
        vals=factor[i][ok]
        alt=vals[torch.randperm(len(vals),device=z.device,generator=gen)]
        swap[i][ok]=(zd[i][ok]+alt*u0[i][ok]).float()
        amt=(chosen[i][ok]-z[i][ok]).double().abs().sum()/u0[i][ok].abs().sum()
        dose[i][ok]=(zd[i][ok]+amt*u0[i][ok]).float()
        assert 0.<float(amt)<1.0001
        assert abs(float((dose[i][ok]-z[i][ok]).abs().double().mean()-(chosen[i][ok]-z[i][ok]).abs().double().mean()))<1.e-7
        stats[i].update(dose=float(amt),limited=int((vals<1).sum()),valid=int(ok.sum()))
    hist=read(J/'reports/137Symmetry/d608e39905b1/frozen.json')[str(n)][tag]
    sym=z+restrict(s)
    assert hist['model']==u and hist['hashes']['Solver']==k.rawsha(k.arr(sym))
    pred=[z,chosen,torch.where(valid,(zd+u0).float(),z),constrain(u0,True)[0],dose,swap,constrain(-u0)[0],sym]
    for t in pred:assert torch.equal(valid,(t>.01)&t.isfinite())
    values={k0:k.arr(t) for k0,t in zip(NAMES,pred)}
    stamp=dict(front=h,model=u,code=P,tag=tag,probe=stats,hashes={name:k.rawsha(x) for name,x in values.items()})
    return w,values,stamp
def evaluate(n,task,tag,engine):
    w,values,stamp=propose(n,task,tag)
    assert stamp==read(ROOT/'frozen.json')[str(n)][tag]
    d=ROOT/tag/f'scan{n}';req=dict(code=P,pin=sha(ROOT/'frozen.json'),source=stamp)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    obs,_=E.A.E.bank(n);assert len(obs)==25
    y0=T(Y.X.profiles(n,w)[0],torch.float64);mask=y0>0.
    rows=[];audit=[];bank=[]
    for v,K,e,_,y,meta in obs:
        idx=(y.reshape(-1)>0).nonzero().flatten();bank.append((v,K,e,idx,y.reshape(-1)[idx].double()))
    for key,t in values.items():
        src=torch.where(T(t)>.01,T(t).double()*1000.,torch.inf)
        er=(src-y0).abs()[mask];d20=float(er.clamp_max(20).mean())
        x,f=grid.merge(k.grid(w,t))
        X=T(np.ascontiguousarray(x),torch.float64);F=T(np.ascontiguousarray(f),torch.int32)
        if key=='Raw':
            mesh=o.io.read_triangle_mesh(str(J/f'results/{task}/scan{n}/{tag}/surface.ply'))
            assert np.array_equal(np.asarray(mesh.vertices),x) and np.array_equal(np.asarray(mesh.triangles),f)
        for v,K,e,idx,y in bank:
            out=raster(engine,X,F,K,e);err=(out[idx].double()-y).abs()
            rows.append(dict(scan=n,base=tag,tag=key,camera=int(v),L20=float(err.clamp_max(20).mean()),L200=float(err.clamp_max(200).mean()),
                             h1=float((err<=1.).double().mean()*100.),h5=float((err<=5.).double().mean()*100.),
                             miss=float((~err.isfinite()).double().mean()*100.),source=d20,faces=len(f)))
        print('MEASURE',n,tag,key,len(f),d20,flush=True)
    R.table(d/'reads.csv',rows);R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main():
    assert __debug__ and int((J/'logs/136duCold.log').read_text().split()[0])+550000000+560000000+180000000+320000000<1024000000000
    eng.setup();k.precise();torch.set_num_threads(2)
    locks={};index=ROOT/'frozen.json'
    for n in S.DEV:
        locks[str(n)]={}
        for stage,tag in TAGS:
            locks[str(n)][tag]=propose(n,stage,tag)[2]
            print('READY',n,tag,flush=True)
    R.put(index,locks);assert read(index)==locks
    cache=J/'cache'/('142-'+P[:12]);cache.mkdir(parents=True,exist_ok=True)
    engine=k.Device(cache,CUDA,('project_tri',))
    pins={};rows=[]
    for n in S.DEV:
        for stage,tag in TAGS:
            evaluate(n,stage,tag,engine);d=ROOT/tag/f'scan{n}';pins[str(n)+tag]=sha(d/'verified.json')
            rows+=S.A.table(d/'reads.csv');gc.collect();torch.cuda.empty_cache()
    keys=['L20','L200','h1','h5','miss','source','faces']
    assert len(rows)==2400
    detail=S.summaries(rows,['base','tag','scan'],keys);avg=S.summaries(detail,['base','tag'],keys)
    tests=[]
    for _,b in TAGS:
        def group(a):
            return np.array([[r[q] for q in keys] for r in sorted(detail,key=lambda t:t['scan']) if r['tag']==a and r['base']==b])
        for t in NAMES:
            if t=='Slack':continue
            delta=(group(t)-group('Slack'))*np.array([1,1,-1,-1,1,1,1])
            gains=delta[:,0]
            tests.append(dict(base=b,other=t,**dict(zip(keys,delta.mean(0).tolist())),wins=int((gains>0).sum()),loo=float((gains.sum()-gains.max())/3)))
    dest=ROOT/'summary';payload=dict(rows=rows,detail=detail,avg=avg,tests=tests)
    for name,v in [('avg',avg),('tests',tests)]:S.compact(dest/'short',name,list(v[0]),v,7)
    S.record(dest,dict(code=P,pins=pins),payload)
if __name__=='__main__':main()
