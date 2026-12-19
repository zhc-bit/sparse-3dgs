"""New real K test locations. Disjoint within the same scenes, not new scenes."""
from . import r45_pairdepth as H
from .r45_pairdepth import G,A,J,B,rec,P,R,meta,np,argparse,time,SOURCES
from .r45_weakgate import W
from unittest.mock import patch
from scipy.spatial import cKDTree
import gc,torch,cv2
from pathlib import Path
COUNT=256
LOCK='5d56d55c7a546041182d1069d4e77fe908216cbf9587faa06d8f8e13924f816e'
def where(n,t):return B.path(n,t,'45C-newpoints')
def book(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45C-newpoints-lock'/t)
def seeds(n,b):return [459001+100*n+10*b+j for j in range(4)]
def run(n,t):
    start=R.now();d=where(n,t)
    prev=G.get(n);base,k,e,pics=W.A.load(n)
    excluded=np.concatenate((base,prev['x']),0)
    with patch.object(W,'NUM',COUNT):
        pts,source=W.choose(n,k,e,excluded)
    distance=cKDTree(excluded).query(pts['x'])[0]
    mindist=cKDTree(pts['x']).query(pts['x'],k=2)[0][:,1]
    assert distance.min()>.008 and mindist.min()>=.004-1.e-9
    assert set(map(tuple,pts['uv'])).isdisjoint(set(map(tuple,prev['uv'])))
    assert max(source['drawn'])<=COUNT and min(source['drawn'][:2])>0
    req=dict(scan=n,tag=t,prior=G.LOCK,old=W.A.PINS[str(n)],cap=COUNT,noise=[seeds(n,b) for b in range(3)],
        photos=[B.M.sha(x) for x in pics],**source,**meta(__file__,G.__file__,W.__file__,W.A.__file__,B.M.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    photo=W.photometry(pts,k,e,pics)
    assert np.isfinite(photo['rgb']).all() and np.isfinite(photo['texture']).all()
    rows=[]
    for i,x in enumerate(pts['x']):
        rows.append(dict(scan=n,task=i,cls=int(pts['label'][i]),uid=int(pts['facets'][i]),u=int(pts['uv'][i,0]),
          v=int(pts['uv'][i,1]),x=float(x[0]),y=float(x[1]),z=float(x[2]),clearance=float(distance[i]),neighbour=float(mindist[i])))
    rec.table(d/'points.csv',rows)
    with rec.produce(d/'frozen.npz') as f:np.savez_compressed(f,**pts,**photo)
    rec.seal(d,req,[d/x for x in ('request.json','points.csv','frozen.npz')],n=len(rows),
        clearance=float(distance.min()),neighbour=float(mindist.min()),peak=torch.cuda.max_memory_allocated(),seconds=R.now()-start)
    print('FRESH',n,source['drawn'],distance.min(),mindist.min(),round(R.now()-start,2),flush=True)
def seal(t):
    d=book(t);pins={};counts=[];noise=set();rows=[]
    for n in rec.DEV:
        p=where(n,t);q=rec.verify(p);u=q['request']
        assert u['prior']==G.LOCK and u['commit']==meta()['commit'] and q['n']==sum(u['drawn'])
        assert q['clearance']>.008 and q['neighbour']>=.004-1.e-9
        pins[str(n)]=rec.sha(p/'verified.json');counts.append(u['drawn'])
        noise.update(e for v in u['noise'] for e in v)
        rows.append(dict(scan=n,**{str(k):w for k,w in zip(W.NAMES,u['drawn'])},
           seconds=q['seconds'],peak=q['peak'],clearance=q['clearance'],neighbour=q['neighbour'],digest=pins[str(n)]))
    assert len(noise)==48 and noise.isdisjoint({j for n in rec.DEV for b in range(3) for j in B.seeds(n,b)})
    req=dict(tag=t,book=pins,drawn=counts,prior=G.LOCK,**meta(__file__))
    rec.put(d/'request.json',req);rec.table(d/'summary.csv',rows)
    rec.seal(d,req,[d/'request.json',d/'summary.csv']);rec.verify(d,req)
    print('FRESH_LOCK',rec.sha(d/'verified.json'),np.sum(counts,0),flush=True)
def get(n,t,h):
    d=book(t);rec.match(d/'verified.json',h);q=rec.verify(d)['request'];p=where(n,t)
    rec.match(p/'verified.json',q['book'][str(n)])
    v=rec.verify(p);req=v['request'];assert req['scan']==n and req['prior']==G.LOCK
    for name,digest in req['code'].items():rec.match(Path(__file__).parent/name,digest)
    with np.load(p/'frozen.npz',allow_pickle=False) as f:r={k:f[k] for k in f.files}
    assert np.bincount(r['label'],minlength=4).tolist()==req['drawn'] and len(r['x'])==v['n']
    return r,req
if __name__=='__main__':
    pp=argparse.ArgumentParser();pp.add_argument('--tag',required=True);pp.add_argument('--seal',action='store_true')
    pp.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);a=pp.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup()
        for n in a.scan:
            torch.cuda.reset_peak_memory_stats();run(n,a.tag);gc.collect();torch.cuda.empty_cache()
