"""159B. Only signed sealed measurements. Fixed vertex plus triangle centroid screen, distinct from seed-23 DTU."""
from pathlib import Path
import sys,gc,torch,numpy as np,open3d as o,time
import r52_ms_rays as Y
from r52_ms_rays import S,eng,E,D
from r53_build import B,J,R,k,T,sha,read
P=sha(Path(__file__).resolve())
from experiments import r7_mesh as grid
from r53_build import load
from scipy.io import loadmat
from scipy.spatial import cKDTree
import r48_eval as Q

SRC=J/'results/R159A'
PIN='b55251babf2ea5f91c950692afdeb72eed4174d02699531afed09144eff300e8'
ROOT=J/'reports/159Fixed'/P[:12]
NAMES=['Pile','Shared','Color','Depth','Moved','OnlyS','OnlyT']
PRIMARY='Shared'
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

def one(n,engine):
    path=SRC/f'scan{n}';v=read(SRC/'all.json')[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']==PIN
    full=load(path/'full.npz')['hit']
    assert full.shape==(len(NAMES),3,504,672) and np.isfinite(full).all()
    idx=load(path/'index.npz')['id']
    assert np.array_equal(full.reshape(len(NAMES),-1)[:,idx],load(path/'U012.npz')['hit'])
    _,w,h=B.inputs(n);assert h==r['request']['front']
    truth=E.A.E.ground(n);root=E.A.E.dataset(n)
    d=ROOT/f'scan{n}';req=dict(scan=n,pin=v,program=P,truth=truth)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    obs=loadmat(root/f'ObsMask/ObsMask{n}_10.mat');plane=loadmat(root/f'ObsMask/Plane{n}.mat')['P']
    stl=np.array(o.io.read_point_cloud(str(root/f'Points/stl/stl{n:03d}_total.ply')).points)
    keep=(plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0
    cropped=stl[keep];regions=D.geo.Zones(n).label(cropped)%8
    assert all((regions==i).any() for i in (4,5)) and (regions<4).any()

    rows=[]
    for key,distances in zip(NAMES,full):
        assert 10.<distances[distances>0].min() and distances.max()<10000.
        z=distances*.001
        x,tri=grid.merge(k.grid(w,z))
        assert 100000<len(x)<=1016064 and len(tri)>100000
        pts=np.concatenate([x*1000.,(x*1000.)[tri].mean(1)])
        use=bounds(pts,obs)
        row=dist(engine,pts,use,stl,cropped,regions,key=='Pile')
        rows.append(dict(scan=n,name=key,faces=len(tri),**row))
        print('FIXED159',n,key,len(tri),row['cd'],row['F1'],flush=True)
    R.table(d/'fixed.csv',rows);R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main():
    assert __debug__ and (SRC/'all.json').is_file()
    eng.setup();k.precise();torch.set_num_threads(2)
    d=J/'cache'/('159b-'+P[:12]);d.mkdir(parents=True,exist_ok=True)
    engine=Q.F.Engine('cuda',d)
    raw=[];pins={}
    for n in S.DEV:
        one(n,engine);src=ROOT/f'scan{n}';pins[str(n)]=sha(src/'verified.json')
        raw+=S.A.table(src/'fixed.csv');gc.collect();torch.cuda.empty_cache()
    assert len(raw)==len(NAMES)*4
    old=J/'reports/155Fixed/0e2a0d33be10'
    for n in S.DEV:
        parent=old/f'scan{n}'
        v=R.verify(parent)
        assert v['request']['program']=='0e2a0d33be100d87951e032a41675e1dfa8fe619a74117cf8f761cd493332aa4'
        prev=S.A.table(parent/'fixed.csv')
        row,=[x for x in prev if x['name']=='Gray']
        raw.append({k:('Gray155' if k=='name' else int(a) if k in ['scan','faces'] else float(a)) for k,a in row.items()})
    allnames=NAMES+['Gray155']
    keys=['cd','acc','comp','cap','F1','precision','recall','multi','single','rest']
    avg=S.summaries(raw,['name'],keys+['cpu','faces'])
    get=lambda name:np.array([[float(x[i]) for i in keys] for x in raw if x['name']==name])
    tests=[]
    for name in allnames:
        if name==PRIMARY:continue
        effect=(get(name)-get(PRIMARY))*np.array([1,1,1,1,-1,-1,-1,1,1,1])
        cd=effect[:,0]
        tests.append(dict(other=name,**dict(zip(keys,effect.mean(0).tolist())),wins=int((cd>0).sum()),loo=float((cd.sum()-cd.max())/3),worst=float(cd.min())))
    dest=ROOT/'summary';payload=dict(rows=raw,avg=avg,tests=tests)
    for name,tab in payload.items():S.compact(dest/'short',name,list(tab[0]),tab,7)
    S.record(dest,dict(program=P,pins=pins),payload)
if __name__=='__main__':main()
