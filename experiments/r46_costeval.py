"""Score stage B2 independently sealed cost controls and meshes against the R42E replay."""
import argparse,os,sys,csv,time,subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np,cv2,torch
from . import r46_lock as L,r46_reallocate as B
from .r46_front import SIX,PIN,rec,meta,k
from . import r42_geo as geo,r42_index as fast,r42_cache as pack,r42_views as V,r42_serve as serve,r39_formal as legacy
from .r32_sources import folder,io,SOURCES
from .r32_motion import T,precise
HERE=Path(__file__)
PREVIOUS='a72736d172b7c18fecedccc1d97c5ab4f9471ad6f62b9003f2787f12333117b6'
def save(p,q):
    rec.put(p,q);return rec.sha(p)
class Zones(geo.Zones):
    def __init__(self,n):
        assert n in SIX
        self.n=n
        E=rec.base(42)/'results/42E'
        tag=rec.read(E/'transfer-inputs.json',PIN)['scenes'][str(n)]
        d=E/f'42B/calibration/scan{n}'
        q=rec.match(d/'aperture.npz',rec.read(d/'check.json',tag)['aperture'])
        with np.load(q,allow_pickle=False) as a:
            self.K,self.E,self.A=[T(a[k],torch.float64) for k in ('K','E','A')]
        self.refs=[];self.hashes={}
        for src in SOURCES:
            z,h=geo.referee(n,src)
            self.refs.append(T(z,torch.float64));self.hashes[str(src)]=h
        self.hashes['projection']=io.sha(q)

def limits(x):
    # disjoint, exact boundaries, including the official 20 mm rejection.
    assert x.ndim==1 and len(x)>0 and np.all(np.isfinite(x)) and x.min()>=0
    out=[]
    for label,mask in [('le1',x<=1),('1to5',(x>1)&(x<=5)),('5to20',(x>5)&(x<20)),('ge20',x>=20)]:
        y=x[mask]
        out.append(dict(label=label,n=int(len(y)),total_mm=float(y.sum()),cap20_mm=float(np.minimum(y,20).sum()),
          maximum_mm=float(y.max()) if len(y) else None))
    assert sum(k['n'] for k in out)==len(x)
    np.testing.assert_allclose(sum(k['total_mm'] for k in out),x.sum(),rtol=1.e-12,atol=1.e-9)
    return out

class Bins(fast.Indexed):
    def kneighbors(self,X,**kw):
        k='d2s' if not self.parts else 's2d'
        raw=super().kneighbors(X,**kw)
        x=raw[0].ravel();bins=limits(x)
        save(self.d/(k+'-bins.json'),dict(direction=k,n=len(x),bins=bins,dist=pack.fingerprint(raw[0]),
          code=io.sha(HERE)))
        return raw
class TransferDataset:
    # Used by exactly the R3/.. lookup in r7_audit.risk and r42_cache.verify.
    def __init__(self,n):
        assert n in SIX
        self.n=n
    def __truediv__(self,p):
        prefix='data/dtu_mesh_eval'
        assert p in (prefix,prefix+f'/Points/stl/stl{self.n:03d}_total.ply')
        ds=geo.formal.dataset(self.n)
        return ds if p==prefix else ds/p[len(prefix)+1:]


def root(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(46)/'results/46B-geo'/tag)
def branch(n,key,tag,h):
    q=L.lookup(tag,h,n)[key];d=B.target(n,tag,key)
    return rec.match(d/'surface.ply',q['mesh']),root(tag)/f'scan{n}'/key/'output'
def direct(n,key,tag,h):
    mesh,out=branch(n,key,tag,h)
    assert rec.checked(out)==out and root(tag) in out.parents
    assert geo.formal.dataset(n)==legacy.dataset(n)==folder('R2')/'eval-dtu'
    assert geo.ev.score is legacy.ev.score
    with patch.object(legacy,'home',lambda:root(tag)):legacy.score(n,mesh,out,23)
    q=rec.read(out/'dtueval-trace.json')
    assert q['inputs']['mesh']==rec.sha(mesh) and q['inputs']['scan']==n and q['inputs']['seed']==23
def score(n,tag,h):
    models=L.lookup(tag,h,n)
    def loc(s,key):
        assert s==n
        return branch(s,key,tag,h)
    def folders(s):
        if s=='R3':return TransferDataset(n)
        if s=='W':return rec.base(46)
        return folder(s)
    zones=Zones(n)
    for s,key in ((24,'K'),(37,'M0-grid')):
        v=rec.read(rec.base(42)/f'results/42D/index/scan{s}/{key}/ok.json')
        assert v['byte_equal'] and v['program']==rec.sha(Path(fast.__file__))
    with patch.object(geo,'root',lambda:root(tag)),patch.object(geo,'branch',loc),patch.object(geo,'Regional',Bins),\
         patch.object(serve,'extended',loc),patch.object(pack,'root',lambda:root(tag)),patch.object(pack,'DEV',SIX),\
         patch.object(geo.audit,'folder',folders),patch.object(pack,'folder',folders):
        for key in B.CONFIG:
            m,out=loc(n,key);d=out.parent;d.mkdir(exist_ok=True,parents=True)
            request=dict(scan=n,key=key,lock=h,model=models[key],sources=zones.hashes,**meta(__file__,geo.__file__,geo.audit.__file__,geo.ev.__file__,legacy.__file__,pack.__file__,fast.__file__))
            req=save(d/'lock.json',request)
            if not (out/'dtueval-trace.json').exists():
                cmd=[sys.executable,'-B','-u','-m','experiments.r46_costeval','direct','--tag',tag,'--seal',h,'--scan',str(n),'--arm',key]
                save(d/'invoke.json',dict(command=cmd,receipt=req))
                log=d/('eval-'+str(time.time_ns())+'.log')
                with log.open('xb') as f:res=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
                if res.returncode:
                    print(log.read_text(errors='replace')[-900:],flush=True);raise RuntimeError((n,key))
            assert (out/'dtueval-trace.json').exists()
            geo.evaluate(n,key,zones)
            stat=rec.read(d/'verified.json')['row']
            for x in ['d2s','s2d']:
                a=rec.read(d/(x+'-bins.json'));assert a['n']==stat[x+'_n']
                assert a['bins'][3]['n']==stat[x+'_d20'] and a['code']==rec.sha(HERE)
                assert abs(sum(b['total_mm'] for b in a['bins'])/a['n']-stat[x+'_mean'])<1.e-8
            pack.pack(n,key)
            files={p:rec.sha(d/p) for p in ('lock.json','index-checked.json','region.json','scratch-pack.json','d2s-bins.json','s2d-bins.json','verified.json','output/metrics.json','output/dtueval-trace.json')}
            save(d/'ok.json',dict(stamp=req,files=files,scan=n,key=key,lock=h))
            print('GEO46',n,key,round(stat['keep'],7),round(stat['mean'],7),round(stat['F1'],7),round(stat['F5'],7),flush=True)

def views(n,tag,h):
    models=L.lookup(tag,h,n);previous=rec.base(42)/'results/42E'
    hist=rec.read(previous/'predictions.json',PREVIOUS)['scenes'][str(n)]['models']['K']
    def load(key,f,sha):
        obj=k.points.cuda(k.points.read(rec.match(f,sha)));assert len(obj['xyz'])==1016064
        return (key,obj,sha,len(obj['xyz']))
    K=load('K',rec.ROOT/hist['path'],hist['sha'])
    old=previous/f'views/scan{n}/K';prior=rec.read(old/'verified.json')
    with rec.match(old/'hash.csv',prior['files']['hash.csv']).open() as fl:checks={int(r['view']):r for r in csv.DictReader(fl)}
    assert len(checks)==25
    material={key:load(key,B.target(n,tag,key)/'field.npz',q['field']) for key,q in models.items()}
    rt=V.target(SIX);assert V.ready(SIX)==io.read(rt/'eligibility.json')
    bank,proof,_,hh=V.bank34(n,SIX,rt)
    assert len(bank)==25 and set(v for v,*_ in bank)==set(checks)
    zones=Zones(n);d=rec.checked(rec.base(46)/'results/46B-views'/tag/f'scan{n}')
    req=dict(scan=n,lock=h,K=hist['sha'],previous=PREVIOUS,source=zones.hashes,manifest=hh,**meta(__file__,V.__file__,serve.__file__,geo.__file__))
    save(d/'camera-evidence.json',dict(proof=proof,request=req))
    jobs={key:dict(**req,arm=key,model=m[2],count=m[3]) for key,m in material.items()}
    history={key:[] for key in jobs};audit=[]
    for j,(v,ka,e,im,y,sets) in enumerate(bank):
        fg=sets['fg'][0];valid=fg&(y>0);labels=zones.camera(ka,e,y.double(),valid)
        common=V.add_domain(sets,labels,valid)
        ref=serve.image(K,ka,e)
        dig={x:V.msha(ref[x]) for x in ('z','rgb','alpha','id')}
        assert all(checks[v][x]==a for x,a in dig.items()),(n,v,'replay')
        audit.append(dict(scan=n,view=v,**dig))
        for key in B.CONFIG:
            history[key].append(V.commit_view(n,key,v,d/key/f'v{v:02d}',jobs[key],ka,e,im,y,common,labels,ref,material[key]))
        if (j+1)%5==0:print('CAM46',n,j+1,torch.cuda.max_memory_allocated(),flush=True)
    rec.table(d/'replay.csv',audit);files={}
    for key in B.CONFIG:
        a=d/key
        if not (a/'verified.json').exists():V.finish(n,key,a,jobs[key],history[key])
        q=rec.verify(a,jobs[key]);assert q['views']==25
        files[key]=rec.sha(a/'verified.json')
    save(d/'readback.json',dict(lock=h,files=files,replay=rec.sha(d/'replay.csv'),count=len(jobs)*25))
    print('VIEWS46',n,len(jobs)*25,len(audit),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['direct','views','geo']);p.add_argument('--tag',required=True)
    p.add_argument('--seal',required=True);p.add_argument('--scan',nargs='+',type=int,choices=SIX,required=True);p.add_argument('--arm',choices=B.CONFIG)
    a=p.parse_args();assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1)
    assert a.tag=='reallocate1' and rec.read(L.folder(a.tag)/'predictions.json',a.seal)['previous']==B.PREVIOUS
    L.B.CONFIG=dict(B.CONFIG)
    if a.mode=='direct':
        assert len(a.scan)==1 and a.arm
        direct(a.scan[0],a.arm,a.tag,a.seal)
    else:
        precise()
        for n in a.scan:(views if a.mode=='views' else score)(n,a.tag,a.seal)
