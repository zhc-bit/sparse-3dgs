"""149A. Three-dimensional fixed-point, fixed-connectivity, and own-connectivity diagnostics. Frozen proposals only."""
from pathlib import Path
import sys,gc,torch,numpy as np,open3d as o,time
import r52_ms_rays as Y
from r52_ms_rays import S,eng,E,D
from r53_build import B,J,R,k,T,sha,read
P=sha(Path(__file__).resolve())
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
ROOT=J/'reports/149Paired'/P[:12]
FROZEN=J/'results/R144A/2e5e1851ff5f/frozen.json'
PIN='e181072c202b0e7218615d3c8d1c14b05670b9919ddbf41ed6f015c3c3f77b8b'
REF=J/'reports/140Spectral/e32b63745997'
KEEP=['Raw','Mid','High','Solver','Dose']

from scipy.io import loadmat
from scipy.spatial import cKDTree
import r48_eval as Q
def geometry(w,f,h,z):
    assert z.shape==(3,504,672)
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
    return x*1000.,m,used,valid

def bounds(x,obs):
    bb=obs['BB'].astype(np.float32)
    inside=((x>=bb[:1]-60)&(x<bb[1:]+120)).all(1)
    grid=np.around((x[inside]-bb[:1])/obs['Res']).astype('i4')
    mask=obs['ObsMask'];within=((grid>=0)&(grid<np.array(mask.shape)[None])).all(1)
    use=np.zeros_like(inside);use[np.flatnonzero(inside)[within]]=mask[tuple(grid[within].T)].astype(bool)
    return inside,use
def query(engine,ref,p):
    d=engine.fit(ref).kneighbors(p,n_neighbors=1,return_distance=True)[0].ravel()
    assert np.isfinite(d).all() and d.min()>=0
    return d
def audit_cpu(seed,ref,p,d):
    idx=np.random.default_rng(seed).choice(len(p),256,replace=False)
    ans=cKDTree(ref,leafsize=24).query(p[idx],eps=0.,k=1,workers=2)[0]
    err=float(np.max(abs(ans-d[idx])));assert err<1.e-7
    return err
def dist(engine,x,mask,stl,cropped,regions,validate=False):
    inner,vis=mask
    u=query(engine,stl,x[vis]);v=query(engine,x[inner],cropped)
    err=0.
    if validate:
        err=max(audit_cpu(149,stl,x[vis],u),audit_cpu(150,x[inner],cropped,v))
    hist=lambda d:[float(d[d<20].mean()),float(np.minimum(d,20.).mean()),float(100.*(d<=1.).mean())]
    a,b,c=hist(u);d,e,f=hist(v)
    multi=regions==5;single=regions==4
    return dict(cd=.5*(a+d),acc=a,comp=d,cap=.5*(b+e),F1=2.*c*f/max(c+f,1.e-9),precision=c,recall=f,n=int(len(u)),points=int(len(x)),
        multi=hist(v[multi])[1],single=hist(v[single])[1],rest=hist(v[~(single|multi)])[1],cpu=err)
def cloud(x,f,used,centres):
    if not centres:return x[used]
    return np.concatenate([x[used],x[f].mean(1)])
def one(n,engine):
    truth=E.A.E.ground(n);root=E.A.E.dataset(n)
    d=ROOT/f'scan{n}';req=dict(scan=n,pin=PIN,program=P,truth=truth)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    obs=loadmat(root/f'ObsMask/ObsMask{n}_10.mat');plane=loadmat(root/f'ObsMask/Plane{n}.mat')['P']
    stl=np.array(o.io.read_point_cloud(str(root/f'Points/stl/stl{n:03d}_total.ply')).points)
    keep=(plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0
    cropped=stl[keep];regions=D.geo.Zones(n).label(cropped)%8
    assert all((regions==i).any() for i in (4,5)) and (regions<4).any()
    table=read(FROZEN,PIN)['results'];rows=[]
    for stage,tag in TAGS:
        w,values,stamp=propose(n,stage,tag)
        for name in KEEP:
            line=table[f'{tag}/{n}/{name}']
            assert line['depth']==k.rawsha(values[name]) and line['model']==stamp['model']
            x,tri,used,valid=geometry(w,J/line['path'],line['mesh'],values[name])
            if name=='Raw':
                reftri,refused,refvalid=tri,used,valid
                masks={m:bounds(cloud(x,tri,used,m),obs) for m in (False,True)}
            assert np.array_equal(valid,refvalid)
            for mode in ['Vertex','Centre','Actual']:
                shape=mode=='Actual';sampling=mode!='Vertex'
                pts=cloud(x,tri if shape else reftri,used if shape else refused,sampling)
                use=bounds(pts,obs)
                row=dist(engine,pts,use,stl,cropped,regions,name=='Raw' and tag=='Pile' and mode!='Actual')
                test=dict(scan=n,base=tag,name=name,mode=mode)
                rows.append(dict(**test,volume='Own',**row))
                if not shape:
                    saved=masks[sampling]
                    if all(np.array_equal(r,t) for r,t in zip(saved,use)):alt=row
                    else:alt=dist(engine,pts,saved,stl,cropped,regions)
                    rows.append(dict(**test,volume='Fixed',**alt))
                print('PAIR149',n,tag,name,mode,row['cd'],row['cpu'],flush=True)
                del pts
    R.table(d/'pairs.csv',rows);R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main():
    assert __debug__ and int((J/'logs/144duA.log').read_text().split()[0])+3200000000+190000000+560000000+245000000+220000000+250000000<1024000000000
    eng.setup();k.precise();torch.set_num_threads(2)
    d=J/'cache'/('149-'+P[:12]);d.mkdir(parents=True,exist_ok=True)
    engine=Q.F.Engine('cuda',d)
    raw=[];pins={}
    for n in S.DEV:
        one(n,engine);src=ROOT/f'scan{n}';pins[str(n)]=sha(src/'verified.json')
        raw+=S.A.table(src/'pairs.csv');gc.collect();torch.cuda.empty_cache()
    assert len(raw)==300
    keys=['base','name','mode','volume'];metrics=[i for i in raw[0] if i not in keys+['scan']]
    avg=S.summaries(raw,keys,metrics)
    prior={(x['base'],x['mode'],x['volume']):x for x in avg if x['name']=='Raw'}
    gain=[]
    for v in avg:
        if v['name']=='Raw':continue
        a=prior[v['base'],v['mode'],v['volume']]
        gain.append(dict(**{key:v[key] for key in keys},**{m:(v[m]-a[m])*(1 if m in ['F1','precision','recall','n','points'] else -1) for m in metrics}))
    dest=ROOT/'summary';payload=dict(rows=raw,avg=avg,gain=gain)
    for name,tab in payload.items():S.compact(dest/'short',name,list(tab[0]),tab,7)
    S.record(dest,dict(program=P,pins=pins),payload)
if __name__=='__main__':main()
