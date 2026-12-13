"""Raw DTU inputs for the tri-view and leave-one-camera-out protocols.
No reference renderer, side camera, measured geometry or historical scene is needed.
All arrays use integer pixel centers, OpenCV w2c and metric camera z.
"""
from pathlib import Path
import argparse,hashlib,time,os
import cv2
import numpy as np
import torch
from e1.prepare import _calibration,_read
from .dtu import HASHES,VIEWS
from .r7_mesh import scoped,io,folder
from .r6_weak_fast import table
DEV=(24,37,40,106)
TRANSFER=(55,63,65,69,83,97)
SPLIT=DEV+TRANSFER
SOURCES=tuple(VIEWS)
assert SOURCES==(22,25,28)
def home():return folder('R32')
def scene(n,tag):
    assert n in SPLIT and tag.replace('_','').isalnum()
    return scoped(home()/tag/f'scan{n}')
def out(n,tag):
    d=scene(n,tag)
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def receipt(n,tag):
    d=scene(n,tag);f=d/'sealed.json'
    q=io.read(f);assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(f)
def sealed(n,tag,name):
    d,q,h=receipt(n,tag)
    return io.verified(scoped(d/name),q['files'][name])
def get(n,tag,name):
    with np.load(sealed(n,tag,name+'.npz'),allow_pickle=False) as f:return {k:f[k] for k in f}
def archive(d,files,key,**a):
    f=key+'.npz'
    io.npz_atomic(d/f,**a)
    files[f]=io.sha(d/f)
def finish(n,tag,d,files,code,**meta):
    assert d==scene(n,tag) and not (d/'sealed.json').exists()
    for f in d.glob('*.csv'):files[f.name]=io.sha(f)
    io.put(d/'sealed.json',dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),**meta))
def freeze(tag,ns):
    ns=list(ns);proof={str(n):receipt(n,tag)[2] for n in ns}
    p=home()/tag/('lock-'+'-'.join(map(str,ns))+'.json')
    if p.exists():assert io.read(p)==proof
    else:io.put(p,proof)
    return proof
def openroot(n):
    assert n in SPLIT
    if 'TRIVIEW_DATA' in os.environ:return folder('TRIVIEW_DATA')
    return (folder('R1') if n in DEV else folder('R2')/'e2')/'data'
def camera(n,ids):
    assert len(ids)==len(set(ids)) and set(ids)<=set(SOURCES)
    K=[];E=[];h=HASHES[n][0]
    with np.load(io.verified(scoped(openroot(n)/f'scan{n}/cameras.npz'),h),allow_pickle=False) as a:
        for v in ids:
            k,e,_,_=_calibration(dict(camera_id=v,size=[1600,1200]),a)
            e[:3,3]*=.001;K.append(k);E.append(e)
    return np.stack(K),np.stack(E)
def raw(n,ids,box=False):
    K,E=camera(n,ids);a=[];hashes=[HASHES[n][0]]
    for v in ids:
        h=HASHES[n][1+SOURCES.index(v)]
        file=io.verified(scoped(openroot(n)/f'scan{n}/image/{v:06d}.png'),h)
        if box:
            rgb=_read(file,3)
            assert rgb.shape==(1200,1600,3) and rgb.dtype==np.uint8
            a.append(np.ascontiguousarray(rgb[:,200:1400]))
        else:a.append(str(file))
        hashes.append(h)
    if box:K[:,0,2]-=200
    return K,E,a,hashes
def check(n,tag):
    d=out(n,tag);files={}
    K,E,a,h=raw(n,SOURCES);k,e,b,h2=raw(n,SOURCES,True)
    assert h==h2 and np.array_equal(e,E)
    np.testing.assert_allclose(k,np.array([[1,0,-200],[0,1,0],[0,0,1]])@K)
    poseerr=0.;pixelerr=0;checks={}
    if n in TRANSFER:
        p=folder('R2')/f'matcha/scan{n}/input'
        w=io.read(p/'input.json');assert w['coordinate_unit']=='metres'
        for x,dig in w['outputs'].items():io.verified(scoped(p/x),dig)
        for j,v in enumerate(SOURCES):
            z=w['views'][j];assert z['view']==v and z['crop']==[200,0,1200]
            for src,dst in ((z['K_input'],k[j]),(z['world_to_camera_m'],e[j])):
                poseerr=max(poseerr,float(np.abs(np.array(src)-dst).max()))
            im=_read(p/'images'/z['filename'],3)
            pixelerr=max(pixelerr,int(np.abs(im.astype(np.int16)-b[j]).max()))
        assert poseerr<1.e-5 and pixelerr==0
        checks=dict(matcha=io.sha(p/'input.json'),poseerr=poseerr,pixelerr=pixelerr)
    finish(n,tag,d,files,__file__,hashes=h,ids=SOURCES,checks=checks)
    print('INPUT',n,len(a),h[0][:8],checks,flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in SPLIT:check(n,'32A0')
    freeze('32A0',SPLIT)
