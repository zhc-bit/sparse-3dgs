"""Uniform three-view R44 grid and losslessly packed seed-23 DTU audit.
This does not substitute for an independent all-layer readout.
"""
from unittest.mock import patch
import argparse,time
from pathlib import Path
import torch,cv2,numpy as np
from . import r44_submit as sub,r44_real as R,r43_record as rec
from . import r42_cache as comp,r42_geo as geo,r42_index as fast,r42_serve as serve
from . import r32_fit as tools,r7_mesh as maker
from .r32_motion import arr

def folder44(tag,n,key):
    assert key.isalnum()
    return rec.checked(R.location(n,tag,'44A-grid')/key)

@torch.no_grad()
def export(b,n,cols):
    r=b['request'];tag=r['tag']
    sc=b['scenes'][str(n)];cands=sc['candidates']
    s=sub.base(b,n)
    d0,q0,h,K,E,Z=R.eq.state(n,'K')
    assert h==sc['parent']['source']['parent']
    baseline=R.gpu(s)
    def median(obj):
        out=np.stack([arr(R.sh.rays(obj,k,e,504,672)['z']) for k,e in zip(K,E)])
        assert out.shape==(3,504,672) and np.isfinite(out).all()
        return out
    np.testing.assert_array_equal(median(baseline),Z)
    for key in cols:
        d=folder44(tag,n,key)
        req=dict(scan=n,arm=key,seal=b['stamp'],receipt=cands[key]['receipt'],mesh=q0['mesh']['sha'],
            **R.meta(__file__,tools.__file__,maker.__file__,sub.__file__))
        if (d/'verified.json').exists():
            rec.verify(d,req);print('REUSE44GRID',n,key,flush=True);continue
        t=R.now()
        rec.put(d/'request.json',req)
        z=sub.recover(b,n,key,s)
        new=median(R.gpu(z));diff=int(np.sum(new!=Z))
        if cands[key].get('depth_static',not cands[key]['net']):assert not diff
        with rec.produce(d/'median.npz') as f:np.savez_compressed(f,K=K,E=E,z=new)
        with np.load(d/'median.npz',allow_pickle=False) as f:np.testing.assert_array_equal(new,f['z'])
        path=d/'surface.ply'
        if path.exists():raise ValueError('partial mesh retained '+str(path))
        summary=maker.write_mesh(path,tools.grid(dict(K=K,E=E),new))
        if not diff:assert summary['sha']==req['mesh']
        rec.seal(d,req,[path,d/'median.npz',d/'request.json'],geometry=summary,diff=diff,seconds=R.now()-t)
        rec.verify(d,req)
        print('GRID44',n,key,diff,summary['faces'],summary['sha'],flush=True)

def score(book,n,cols,undo=False):
    assert n in rec.DEV
    tag=book['request']['tag']
    base=rec.base(44)/'results'/('score44-'+tag)
    def root():return rec.checked(base)
    sel={}
    for key in cols:
        p=folder44(tag,n,key)
        v=rec.verify(p);r=v['request']
        assert r['seal']==book['stamp'] and r['scan']==n and r['arm']==key
        assert r['receipt']==book['scenes'][str(n)]['candidates'][key]['receipt']
        assert v['geometry']['sha']==v['files']['surface.ply']
        sel[key]=dict(mesh_sha=v['geometry']['sha'],file=p/'surface.ply')
    def branch(scan,arm):
        assert scan==n and arm in sel
        q=sel[arm]
        return rec.match(q['file'],q['mesh_sha']),rec.checked(base/f'scan{n}'/arm/'output')
    def folder(k):
        return rec.base(44) if k=='W' else geo.folder(k)
    for s,key in ((24,'K'),(37,'M0-grid')):
        v=rec.read(rec.base(42)/f'results/42D/index/scan{s}/{key}/ok.json')
        assert v['byte_equal'] and v['program']==rec.sha(Path(fast.__file__))
    zones=geo.Zones(n)
    # Zones still reads the fixed R42 calibration. Redirect only evaluation writes.
    with patch.object(geo,'branch',branch),patch.object(geo,'root',root),patch.object(geo,'Regional',fast.Indexed),\
         patch.object(serve,'extended',branch),patch.object(comp,'root',root),patch.object(comp,'folder',folder):
        for k in cols:
            assert k.replace('-','').isalnum()
            d=root()/f'scan{n}'/k
            meta=dict(scan=n,arm=k,book=book['stamp'],mesh=sel[k]['mesh_sha'],
                seed=23,**R.meta(tools.__file__,__file__,fast.__file__,comp.__file__,geo.__file__))
            rec.put(d/'r44-plan.json',meta)
            tic=time.monotonic()
            if not undo:geo.evaluate(n,k,zones)
            comp.pack(n,k,undo)
            g=rec.read(d/'region.json')
            h=rec.read(d/'scratch-pack.json')
            assert g['request']['mesh']==h['input']==sel[k]['mesh_sha']
            assert h['region']==rec.sha(d/'region.json')
            r,=[x for x in g['rows'] if x['zone']=='all']
            q,=[x for x in g['rows'] if x['zone']=='common']
            rec.put(d/'done44.json',dict(request=meta,region=h['region'],
                trace=g['trace'],receipt=rec.sha(d/'scratch-pack.json')))
            print('CD44',n,k,r['cd'],r['mean'],r['F1'],r['F5'],q['cd'],next(x['F5'] for x in g['rows'] if x['zone']=='blocked'),round(time.monotonic()-tic,3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('tag','pin'):p.add_argument('--'+k,required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    p.add_argument('--arms',nargs='+')
    p.add_argument('--action',choices=['grid','score','both','unpack'],required=True)
    a=p.parse_args();R.setup();cv2.setNumThreads(1)
    book=sub.read(a.tag,a.pin);available=book['request']['arms']
    cols=a.arms or available;assert set(cols)<=set(available) and len(set(cols))==len(cols)
    for n in a.scan:
        if a.action in ('grid','both'):export(book,n,cols)
        if a.action in ('score','both','unpack'):score(book,n,cols,a.action=='unpack')
