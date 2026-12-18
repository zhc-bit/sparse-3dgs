"""Frozen R42E DTU and region readout. No training imports from this module.
Require an explicit SHA256 of the all-scene lock. Six seen scenes only.
"""
import argparse,os,sys,re,csv,time,subprocess,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2,torch
from . import r42_sixseal as seal,r42_sixinputs as S,r42_sixfit as F
from . import r42_cache as pack,r42_serve as serve,r42_geo as geo,r42_index as fast
from . import r39_formal as legacy
from .r42_sixinputs import E,io,save,SIX,folder,verified,scoped,SOURCES,W
from .r32_motion import T,precise
STANDARDS=['K','Krebuild','Native','M0-prior','M1-prior','M0-chart','M1-chart','M0-grid','M1-grid','M0-official','M1-official']
EXTRA=['Historical-grid','Historical-official']
HERE=Path(__file__)
def geoarms(row):return STANDARDS+([] if row['alias'] else EXTRA)
def viewarms(row):return ['K','Krebuild','Native','M0','M1']+([] if row['alias'] else ['Historical'])
def read(h,n,device=True):
    assert re.fullmatch('[a-f0-9]{64}',h) and n in SIX
    v=seal.read(h)['scenes'][str(n)]
    if device:assert n in F.PLACEMENT[os.environ['CUDA_VISIBLE_DEVICES']]
    assert set(STANDARDS+EXTRA)==set(v['meshes']) and len(v['models'])==6
    F.plan(n,False)
    return v

class Zones(geo.Zones):
    # R42's world() and camera() are inherited byte for byte. Redirect the
    # calibration path only. referee() retains its original transfer routing.
    def __init__(self,n):
        assert n in SIX
        self.n=n
        q=verified(S.config(n)/'aperture.npz',S.locked(n)['aperture'])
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
def root():
    path=E/'score';assert path.resolve()==path
    return path
def cell(n,key):
    assert n in SIX and key in STANDARDS+EXTRA
    d=root()/f'scan{n}'/key
    assert d.resolve()==d and d.parent.resolve()==d.parent
    return d
def paths(row,k):
    assert k in geoarms(row)
    m=seal.resolve(row['meshes'][k])
    return m,cell(row['scan'],k)/'output'

def direct(h,n,key):
    # Same command target as R39 reference for transfer. Its default CLI would
    # put results in the historical tree. Redirect the output root alone.
    row=read(h,n);mesh,out=paths(row,key)
    assert out.resolve()==out and root() in out.parents
    assert geo.formal.dataset(n)==scoped(folder('R2')/'eval-dtu')
    assert legacy.dataset(n)==geo.formal.dataset(n)
    assert geo.ev.score is legacy.ev.score
    with patch.object(legacy,'home',root):legacy.score(n,mesh,out,23)
    q=io.read(out/'dtueval-trace.json')
    assert q['inputs']['mesh']==io.sha(mesh) and q['inputs']['scan']==n and q['inputs']['seed']==23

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

def score(h,n,only=None,undo=False):
    r=read(h,n);keys=only if only else geoarms(r)
    assert len(keys)==len(set(keys)) and set(keys)<=set(geoarms(r))
    def branch(k,arm):
        assert k==n
        return paths(r,arm)
    def folders(s):return TransferDataset(n) if s=='R3' else folder(s)
    zones=Zones(n)
    for s,key in ((24,'K'),(37,'M0-grid')):
        v=io.read(W/f'results/42D/index/scan{s}/{key}/ok.json')
        assert v['byte_equal'] and v['program']==io.sha(Path(fast.__file__))
    with patch.object(geo,'root',root),patch.object(geo,'branch',branch),patch.object(geo,'Regional',Bins),\
         patch.object(serve,'extended',branch),patch.object(pack,'root',root),patch.object(pack,'DEV',SIX),\
         patch.object(geo.audit,'folder',folders),patch.object(pack,'folder',folders):
        for k in keys:
            d=cell(n,k);m,out=paths(r,k);d.mkdir(exist_ok=True,parents=True)
            request=dict(scan=n,key=k,lock=h,code=io.sha(HERE),model=r['meshes'][k],sources=zones.hashes,
                pinned={mod.__name__:io.sha(Path(mod.__file__)) for mod in (geo,geo.audit,geo.ev,legacy,pack,fast)})
            req=save(d/'lock.json',request)
            if not (out/'dtueval-trace.json').exists():
                cmd=[sys.executable,'-B','-u','-m','experiments.r42_sixgeo','direct','--seal',h,
                    '--scan',str(n),'--arms',k]
                save(d/'invoke.json',dict(command=cmd,receipt=req))
                log=d/('eval-'+str(time.time_ns())+'.log')
                with log.open('xb') as f:res=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
                if res.returncode:
                    print(log.read_text(errors='replace')[-900:],flush=True);raise RuntimeError((n,k))
            assert (out/'dtueval-trace.json').exists()
            geo.evaluate(n,k,zones)
            r0=io.read(d/'region.json');assert r0['request']['mesh']==r['meshes'][k]['sha']
            stat=io.read(d/'verified.json')['row']
            for key2 in ['d2s','s2d']:
                b=io.read(d/(key2+'-bins.json'));assert b['n']==stat[key2+'_n']
                assert b['bins'][3]['n']==stat[key2+'_d20'] and b['code']==io.sha(HERE)
                mean=sum(a['total_mm'] for a in b['bins'])/b['n']
                assert abs(mean-stat[key2+'_mean'])<1.e-8
            pack.pack(n,k,undo)
            files={p:io.sha(d/p) for p in ('lock.json','index-checked.json','region.json','scratch-pack.json',
                   'd2s-bins.json','s2d-bins.json','verified.json','output/metrics.json','output/dtueval-trace.json')}
            save(d/'ok.json',dict(stamp=req,files=files,scan=n,key=k,lock=h))
            print('GEO42E',n,k,round(stat['keep'],7),round(stat['mean'],7),
                round(stat['F1'],7),round(stat['F5'],7),flush=True)

def validate():
    S.git_preflight()
    assert geo.ev.score is legacy.ev.score and Zones.world is geo.Zones.world and Zones.camera is geo.Zones.camera
    for n in SIX:
        ds=TransferDataset(n)
        assert ds/'data/dtu_mesh_eval'==geo.formal.dataset(n)==legacy.dataset(n)
        assert ds/f'data/dtu_mesh_eval/Points/stl/stl{n:03d}_total.ply'==geo.formal.dataset(n)/f'Points/stl/stl{n:03d}_total.ply'
        assert len(geoarms({'alias':False}))==13 and len(geoarms({'alias':True}))==11
        assert len(viewarms({'alias':True}))==5 and len(viewarms({'alias':False}))==6
    x=np.array([0.,1.,1.1,5.,5.1,19.999,20.,20.1,55.],np.float64)
    assert [a['n'] for a in limits(x)]==[2,2,2,3]
    for n in (24,0,105):
        try:cell(n,'K')
        except AssertionError:continue
        raise AssertionError('out-of-set scan accepted')
    try:read('0'*64,55,False)
    except (AssertionError,ValueError,FileNotFoundError,RuntimeError):pass
    else:raise AssertionError('fake prediction lock accepted')
    print('GEO_PRE42E',len(SIX),[a['n'] for a in limits(x)],'wrong lock and off-list scans denied',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['direct','score','unpack','check'])
    p.add_argument('--scan',nargs='+',type=int,choices=SIX)
    p.add_argument('--seal');p.add_argument('--arms',nargs='+',choices=STANDARDS+EXTRA)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    if a.action=='check':return validate()
    assert a.scan and a.seal and len(set(a.scan))==len(a.scan)
    if a.action=='direct':
        assert len(a.scan)==len(a.arms)==1
        return direct(a.seal,a.scan[0],a.arms[0])
    precise()
    for n in a.scan:score(a.seal,n,a.arms,a.action=='unpack')
if __name__=='__main__':main()
