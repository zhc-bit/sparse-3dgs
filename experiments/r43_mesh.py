"""R43 positions. Same three-camera mesh and seed-23 DTU + zone audit as R42.
Can only pack regenerated evaluation scratch below the new per-arm directory.
"""
import os,sys,time,argparse
from pathlib import Path
from unittest.mock import patch
import torch,cv2
from . import r43_record as rec,r43_submit as sub
from . import r42_cache as comp,r42_geo as geo,r42_index as fast,r42_serve as serve

def score(book,n,keys,undo=False):
    assert n in rec.DEV
    tag=book['request']['tag']
    sel=book['scenes'][str(n)]['candidates']
    cols=keys or list(sel)
    assert len(cols)==len(set(cols)) and set(cols).issubset(sel)
    base=rec.base()/'results'/('score43-'+tag)
    def root():return rec.checked(base)
    def branch(scan,arm):
        assert scan==n and arm in sel
        q=sel[arm];assert q['mode']=='full'
        rec.match(sub.resolve(q['proof']),q['receipt'])
        return rec.match(sub.resolve(q['mesh']),q['mesh_sha']),rec.checked(base/f'scan{n}'/arm/'output')
    def folder(k):
        return rec.base() if k=='W' else geo.folder(k)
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
                seed=23,**rec.metadata(__file__,fast.__file__,comp.__file__,geo.__file__))
            rec.put(d/'r43-plan.json',meta)
            tic=time.monotonic()
            if not undo:geo.evaluate(n,k,zones)
            comp.pack(n,k,undo)
            g=rec.read(d/'region.json')
            h=rec.read(d/'scratch-pack.json')
            assert g['request']['mesh']==h['input']==sel[k]['mesh_sha']
            assert h['region']==rec.sha(d/'region.json')
            r,=[x for x in g['rows'] if x['zone']=='all']
            q,=[x for x in g['rows'] if x['zone']=='common']
            rec.put(d/'done43.json',dict(request=meta,region=h['region'],
                trace=g['trace'],receipt=rec.sha(d/'scratch-pack.json')))
            print('CD43',n,k,r['cd'],r['mean'],r['F1'],r['F5'],q['cd'],round(time.monotonic()-tic,3),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--tag',default='position');a.add_argument('--scan',nargs='+',type=int,required=True,choices=rec.DEV)
    a.add_argument('--arms',nargs='+');a.add_argument('--undo',action='store_true')
    q=a.parse_args();geo.precise();cv2.setNumThreads(1)
    book=sub.book_read(q.tag)
    for n in q.scan:score(book,n,q.arms,q.undo)
