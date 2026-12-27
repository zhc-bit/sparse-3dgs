"""148A. Foreground, source visibility and same-layer stratification on sealed surfaces."""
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
ROOT=J/'reports/140Spectral'/P[:12]
TAGS=[('R120A','Pile'),('R132A','MeanPile'),('R115A','SensorBand')]
NAMES=['Raw','Bracket','High','Mid','Solver','Dose','Swap','SymmetricS']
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
    valid=(z>.01)&z.isfinite();proposals=[];stats=[];zoom=[]
    for i in range(3):
        def sample(dx,dy):
            K=w['K'][i].copy();K[0,2]-=dx;K[1,2]-=dy
            cam=eng.P.View('score',K,w['E'][i],504,672,'readout',-1)
            ray=D.render(obj,cam);dep=ray['z'].reshape(504,672)
            flag=ray['alpha'].reshape(504,672)>=.5
            assert torch.isfinite(dep[flag]).all() and dep[flag].min()>.01 and dep[flag].max()<10
            return torch.where(flag,dep,0.)
        c=sample(0.,0.)
        K=w['K'][i].copy()
        wide=K.copy();wide[:2]*=3;wide[:2,2]+=1
        assert np.allclose(np.linalg.inv(wide.astype(float))@np.array([[3.,0,1],[0,3.,1],[0,0,1]]),np.linalg.inv(K.astype(float)),rtol=1.e-5,atol=1.e-7)
        cam=eng.P.View('score',wide,w['E'][i],1512,2016,'readout',-1)
        r=D.render(obj,cam);dep=r['z'].reshape(1512,2016)[1::3,1::3]
        flag=r['alpha'].reshape(1512,2016)[1::3,1::3]>=.5
        assert torch.isfinite(dep[flag]).all() and dep[flag].min()>.01 and dep[flag].max()<10
        zoom.append(torch.where(flag,dep,0.))
        del r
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
    hi=torch.stack(zoom);ok=valid&(hi>.01)&((hi-z).abs()<=.006*512/504)
    shift=torch.where(ok,hi-z,0.)
    safe=lambda q:torch.where(ok,torch.minimum(torch.maximum(s,torch.minimum(z,z+q)),torch.maximum(z,z+q)),z)
    selected=safe(shift)
    target=torch.where(ok,z+(s-z).clamp(-.006*512/504,.006*512/504),z)
    assert ((selected-z).abs()[valid]<=(target-z).abs()[valid]+1.e-7).all()
    dose=z.clone();swap=shift.clone()
    for i in range(3):
        gen=torch.Generator(device='cuda').manual_seed(140000+100*n+i)
        a=shift[i][ok[i]];swap[i][ok[i]]=a[torch.randperm(len(a),generator=gen,device=a.device)]
        val=(selected[i]-z[i]).abs()[ok[i]].double().mean()
        den=(target[i]-z[i]).abs()[ok[i]].double().mean()
        assert 0.<val<=den+1.e-8
        dose[i]=torch.lerp(z[i],target[i],float(val/den))
        assert abs(float((dose[i]-z[i]).abs()[ok[i]].double().mean()-val))<1.e-7
        stats[i].update(valid=int(ok[i].sum()),shift=float(val),dose=float(val/den))
    hist=read(J/'reports/137Symmetry/d608e39905b1/frozen.json')[str(n)][tag]
    sym=z+restrict(s)
    assert hist['model']==u and hist['hashes']['Solver']==k.rawsha(k.arr(sym))
    pred=[z,selected,z+shift,z+.5*shift,target,dose,safe(swap),sym]
    for t in pred:assert torch.equal(valid,(t>.01)&t.isfinite())
    assert ((selected-s).abs()[valid]<=(z-s).abs()[valid]+1.e-7).all()
    values={k0:k.arr(t) for k0,t in zip(NAMES,pred)}
    stamp=dict(front=h,model=u,code=P,tag=tag,probe=stats,hashes={name:k.rawsha(x) for name,x in values.items()})
    return w,values,stamp

REF=ROOT
ROOT=J/'reports/148Regions'/P[:12]
FROZEN=J/'results/R144A/2e5e1851ff5f/frozen.json'
PIN='e181072c202b0e7218615d3c8d1c14b05670b9919ddbf41ed6f015c3c3f77b8b'
REF=J/'reports/140Spectral/e32b63745997'
KEEP=['Raw','Mid','High','Solver','Dose']
def chart(a):
    x,f=a
    return T(np.ascontiguousarray(x),torch.float64),T(np.ascontiguousarray(f),torch.int32)
NAMES_REG=['All','FG','BG','Interior','Edge','Multi','Single','Other','FGMulti']
METRICS=['L20','L200','H1','H5','early','late','miss']
def score(z,y):
    diff=z-y;err=diff.abs()
    return torch.stack([err.clamp_max(20.),err.clamp_max(200.)]+[u.double()*100. for u in (err<=1.,err<=5.,diff< -5.,(diff>5.)&diff.isfinite(),~diff.isfinite())])
def region_masks(meta,idx,K,e,target,zones):
    fg=meta['fg'][0].reshape(-1)[idx].bool()
    inner=torch.nn.functional.pad(meta['fg'][1].bool(),(5,5,5,5),value=False).flatten()[idx]&fg
    c,d=D.rays(K,e,idx);v,_=D.visibility(zones,c*1000.+d*target[:,None])
    assert v.max()<=4
    return torch.stack([torch.ones_like(fg),fg,~fg,inner,fg&~inner,v==4,v==3,v<=2,fg&(v==4)]).double()
def evaluate(n,task,tag,engine):
    d=ROOT/tag/f'scan{n}';req=dict(code=P,pin=PIN,base=tag,n=n)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    table=read(FROZEN,PIN)['results']
    w,values,stamp=propose(n,task,tag)
    src=REF/tag/f'scan{n}';R.verify(src)
    ref={(q['tag'],int(q['camera'])):q for q in S.A.table(src/'reads.csv')}
    subjects={}
    for name in KEEP:
        line=table[f'{tag}/{n}/{name}']
        assert line['depth']==k.rawsha(values[name]) and line['model']==stamp['model']
        mesh=o.io.read_triangle_mesh(str(R.match(J/line['path']/'surface.ply',line['mesh'])))
        parts=list(k.grid(w,values[name]));assert len(parts)==3
        x,f=grid.merge(parts)
        assert np.array_equal(x,np.asarray(mesh.vertices)) and np.array_equal(f,np.asarray(mesh.triangles))
        subjects[name]=[chart(a) for a in parts]+[chart((x,f))]
    obs,_=E.A.E.bank(n);assert len(obs)==25
    rows=[];groups=[];zones=D.geo.Zones(n)
    for v,K,e,_,y,meta in obs:
        idx=(y.reshape(-1)>0).nonzero().flatten()
        target=y.reshape(-1)[idx].double()
        masks=region_masks(meta,idx,K,e,target,zones);bucket={}
        same=torch.ones_like(target,dtype=torch.bool)
        for name in KEEP:
            layers=torch.stack([raster(engine,X,F,K,e) for X,F in subjects[name]])
            assert torch.equal(layers[:3].amin(0),layers[3])
            z=layers[:3,idx].double()
            bucket[name]=z
            same&=z.isfinite().all(0)&((z.amax(0)-z.amin(0))<=6.*512/504)
        for name,z in bucket.items():
            base=dict(scan=n,tag=tag,name=name,camera=int(v))
            v0=score(z.amin(0),target)
            each=score(z,target).mean(1)
            for kind,mask,vals in [('Front',masks,v0),('Each',masks,each),('Tight',masks*same[None],each)]:
                count=mask.sum(1)
                contrib=(mask@vals.T)/len(target)
                for block in ([1,2],[5,6,7]):
                    assert (contrib[block].sum(0)-contrib[0]).abs().max()<1.e-7
                assert (contrib[3]+contrib[4]-contrib[1]).abs().max()<1.e-7
                if kind=='Front':
                    exp=ref[name,int(v)]
                    for j,old in [(0,'L20'),(1,'L200'),(2,'h1'),(6,'miss')]:
                        assert abs(float(contrib[0,j])-float(exp[old]))<1.e-5
                arr=contrib.cpu().numpy()
                for i,r in enumerate(NAMES_REG):
                    frac=float(count[i])/len(target)
                    line=dict(**base,kind=kind,region=r,mass=100.*frac,**dict(zip(METRICS,arr[i].tolist())))
                    rows.append(line)
                    if frac>0.:
                        groups.append(dict(**base,kind=kind,region=r,mass=100.*frac,**dict(zip(METRICS,(arr[i]/frac).tolist()))))
        print('REGION148',n,tag,v,len(rows),flush=True)
    R.table(d/'reads.csv',rows);R.table(d/'groups.csv',groups)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main():
    assert __debug__ and int((J/'logs/144duA.log').read_text().split()[0])+3200000000+190000000+560000000+245000000+220000000+125000000<1024000000000
    eng.setup();k.precise();torch.set_num_threads(2)
    cache=J/'cache'/('148-'+P[:12]);cache.mkdir(parents=True,exist_ok=True)
    engine=k.Device(cache,CUDA,('project_tri',))
    pins={};rows=[];groups=[]
    for n in S.DEV:
        for stage,tag in TAGS:
            evaluate(n,stage,tag,engine);d=ROOT/tag/f'scan{n}';pins[str(n)+tag]=sha(d/'verified.json')
            rows+=S.A.table(d/'reads.csv');groups+=S.A.table(d/'groups.csv');gc.collect();torch.cuda.empty_cache()
    assert len(rows)==1500*3*len(NAMES_REG)
    dest=ROOT/'summary';payload={}
    for nm,tab in [('weighted',rows),('conditional',groups)]:
        cols=['tag','name','kind','region']
        ks=['mass']+METRICS
        detail=S.summaries(tab,['scan']+cols,ks);avg=S.summaries(detail,cols,ks)
        payload[nm]=avg;payload[nm+'Detail']=detail
        S.compact(dest/'short',nm,list(avg[0]),avg,7)
        idx={(a['tag'],a['kind'],a['region']):a for a in avg if a['name']=='Raw'}
        changes=[]
        for a in avg:
            if a['name']=='Raw':continue
            b=idx[a['tag'],a['kind'],a['region']]
            changes.append(dict(**{k:a[k] for k in cols},mass=a['mass'],**{m:(a[m]-b[m])*(1 if m in ('H1','H5') else -1) for m in METRICS}))
        payload[nm+'Delta']=changes
        S.compact(dest/'short',nm+'Delta',list(changes[0]),changes,7)
    S.record(dest,dict(code=P,pins=pins),payload)
if __name__=='__main__':main()
