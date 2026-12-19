"""R44D1b readout. Inject only the new action decoder into the original two render paths.
All check images and all donor pixels are inaccessible to this loading step.
"""
from unittest.mock import patch
import argparse, gc, torch, cv2, numpy as np
from . import r44_surfacebank as S, r44_volumewrite as A
from .r44_surfacebank import W, R, B, rec, sh, L, rk, N
from .r44_volumecheck import D,FPIN,NAMES
VPIN='33c714774e2a364f325a1f15c2da81a9678193bcd9d385206b8e3afc9d965d0f'
protocol0=W.protocol
def evidence(*extra):
    return protocol0(__file__,A.__file__,D.__file__,A.C.__file__,*extra)
def read_layers(n,packs,out):
    ctx=W.common(n,out+'read')
    X,stable,pin,_,dev=ctx
    items={};hashes={};deletes=set()
    for tag,b in packs.items():
        assert b['pin']==dict(fit=FPIN,check=VPIN) and b['arms']==list(NAMES)
        for key in b['arms']:
            assert key not in items
            d=W.dest(n,key,tag)
            g=rec.verify(d);r=g['request'];src=r['input']
            assert src=='donor1'
            o,h,z=A.inputs(n,src,b)
            assert r['actions']==o['hash'] and r['parent']==pin
            a,digest=W.restore(d,'layer.npz',X,stable,dev,h,z)
            assert digest==g['identity'] and len(a['ix'])==g['summary']['live']
            deletes.add(tuple(g['delete']))
            ids=B.table(len(X.s.ids['uid']),sh.numpy(a['row'])).ids
            ll=sh.numpy(a['ix']);tasks=h['task'][ll].copy()
            assert (tasks>=0).all() and (tasks<24).all()
            if key=='OutPool':assert (h['near'][ll]>5.).all()
            assert np.isin(ll,A.C.selected(n,src)[key]).all()
            items[key]=((X.obj,a,'CapLive','Local'),ids,tasks,ll)
            hashes[key]=b['sets'][f'{n}-{key}']
            del z,h
    assert len(deletes)==1
    return X,items,hashes
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='nativeD3')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=rec.DEV)
    p.add_argument('--pin',required=True)
    p.add_argument('--which',required=True,choices=('native','bank'))
    a=p.parse_args();cv2.setNumThreads(1);R.setup();N.renderer.check_id()
    A.C.locked('donor1','fit',FPIN);A.C.locked('donor1','check',VPIN)
    packs=N.all_locks({'depth1':a.pin})
    with patch.object(N,'read_layers',read_layers),patch.object(W,'protocol',evidence),torch.no_grad():
        for n in a.scan:
            if a.which=='bank':S.replay(n,a.tag,packs)
            else:N.score(n,packs,a)
            gc.collect();torch.cuda.empty_cache()
