"""46P. Score native and common meshes through the same verified K5 DTU protocol."""
from . import r46_dplock as D,r46_score as A
from .r46_score import SIX,rec,meta,k,geo,fast,pack,serve,legacy,folder,io,precise,Path,save,Zones,TransferDataset
import argparse,torch,cv2,sys,time,subprocess
from unittest.mock import patch
HERE=Path(__file__)
class Bins(fast.Indexed):
    def kneighbors(self,X,**kw):
        k='d2s' if not self.parts else 's2d'
        raw=super().kneighbors(X,**kw)
        x=raw[0].ravel();bins=A.limits(x)
        save(self.d/(k+'-bins.json'),dict(direction=k,n=len(x),bins=bins,dist=pack.fingerprint(raw[0]),code=io.sha(HERE)))
        return raw
def root(tag):return D.home(tag)/"geo"
def entries(n,tag,h):
    g=D.locked(tag,h)[str(n)]
    return {key:dict(arm=a,kind=kind,model=g[a]["model"],seal=g[a][kind+"Hash"],source=g[a]["artifacts"][kind]["sha"]) for key,(a,kind) in D.MESH.items() if D.good(g[a])}
def branch(n,key,tag,h):
    a,kind=D.MESH[key];v=D.locked(tag,h)[str(n)][a]
    s=v["artifacts"][kind]
    p=D.N.folder(n,a,v[kind]) if kind=="native" else D.V.where(n,a,v[kind])
    rec.match(p/"verified.json",v[kind+"Hash"])
    m=rec.match(p/"surface.ply",s["sha"]);assert str(m)==s["path"]
    return m,root(tag)/f"scan{n}"/key/"output"
def direct(n,key,tag,h):
    mesh,out=branch(n,key,tag,h)
    assert rec.checked(out)==out and root(tag) in out.parents
    assert geo.formal.dataset(n)==legacy.dataset(n)==folder('R2')/'eval-dtu'
    assert geo.ev.score is legacy.ev.score
    with patch.object(legacy,'home',lambda:root(tag)):legacy.score(n,mesh,out,23)
    q=rec.read(out/'dtueval-trace.json')
    assert q['inputs']['mesh']==rec.sha(mesh) and q['inputs']['scan']==n and q['inputs']['seed']==23
def score(n,tag,h):
    models=entries(n,tag,h)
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
        for key in models:
            m,out=loc(n,key);d=out.parent;d.mkdir(exist_ok=True,parents=True)
            request=dict(scan=n,key=key,lock=h,model=models[key],sources=zones.hashes,**meta(__file__,D.__file__,A.__file__,geo.__file__,geo.audit.__file__,geo.ev.__file__,legacy.__file__,pack.__file__,fast.__file__))
            req=save(d/'lock.json',request)
            if not (out/'dtueval-trace.json').exists():
                cmd=[sys.executable,'-B','-u','-m','experiments.r46_dpgeo','direct','--tag',tag,'--seal',h,'--scan',str(n),'--arm',key]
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
            print('DP_CD',n,key,round(stat['keep'],7),round(stat['mean'],7),round(stat['F1'],7),round(stat['F5'],7),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['direct','score'])
    p.add_argument('--scan',nargs='+',type=int,choices=SIX,required=True);p.add_argument('--tag',required=True)
    p.add_argument('--arm',choices=D.MESH);p.add_argument('--seal',required=True)
    a=p.parse_args();assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1)
    if a.mode=='direct':
        assert a.arm and len(a.scan)==1;direct(a.scan[0],a.arm,a.tag,a.seal)
    else:
        precise()
        for n in a.scan:score(n,a.tag,a.seal)
