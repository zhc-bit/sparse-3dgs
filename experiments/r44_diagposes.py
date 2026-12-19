"""44D geometry of the diagnostic cameras. CPU, calibration matrices only.
Separated from the source-only branch. No RGB, depth, masks, scan or predictions.
"""
import argparse
from pathlib import Path
import numpy as np
from . import r32_sources as S, r43_record as rec, r44_probe as P
SRC=(22,25,28)
SIDE=(23,24,26,27)
AVAILABLE=(1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47)
assert set(SRC).isdisjoint(AVAILABLE) and len(set(AVAILABLE))==25
def where(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(44)/'results'/'44D-poses'/tag)
def calibration(n,ids):
    assert n in rec.DEV and len(ids)==len(set(ids)) and set(ids)<=set(SRC+AVAILABLE)
    h=S.HASHES[n][0]
    f=S.io.verified(S.scoped(S.openroot(n)/f'scan{n}/cameras.npz'),h)
    assert rec.checked(f)==f
    K=[];E=[]
    with np.load(f,allow_pickle=False) as data:
        for v in ids:
            k,e,_,_=S._calibration(dict(camera_id=v,size=[1600,1200]),data)
            e[:3,3]*=.001
            P.check_cam(k,e)
            K.append(k);E.append(e)
    return np.stack(K),np.stack(E),h
def describe(n,K,E):
    cam=SRC+AVAILABLE
    C=np.stack([P.center(e) for e in E])
    R=E[1,:3,:3]
    span=float(np.linalg.norm(C[0]-C[2]))
    delta=(C-C[1])@R.T/span
    horizontal=delta[2,:2]-delta[0,:2]
    horizontal/=np.linalg.norm(horizontal)
    if horizontal[0]<0:horizontal*=-1
    vertical=np.array([-horizontal[1],horizontal[0]])
    rows=[]
    for j,v in enumerate(cam):
        d=delta[j];look=float(np.rad2deg(np.arccos(np.clip(E[j,2,:3]@R[2],-1.,1.))))
        rows.append(dict(scan=n,camera=v,original=int(v in SRC),span_mm=1000*span,
                    x=float(d[:2]@horizontal),y=float(d[:2]@vertical),z=float(d[2]),
                    cam_x=float(d[0]),cam_y=float(d[1]),norm=float(np.linalg.norm(d)),
                    nearest=float(np.linalg.norm(d[None]-delta[:3],axis=1).min()),optical_angle=look,
                    f=float(K[j,0,0]),g=float(K[j,1,1])))
    assert rows[0]['x']*rows[2]['x']<0 and rows[1]['norm']==0
    return rows
def inventory(tag):
    d=where(tag)
    ids=SRC+AVAILABLE
    rows=[];hashes={};files=[]
    for n in rec.DEV:
        K,E,h=calibration(n,ids)
        k,e=S.camera(n,SRC)
        np.testing.assert_array_equal(K[:3],k);np.testing.assert_array_equal(E[:3],e)
        rows+=describe(n,K,E);hashes[str(n)]=h
        f=d/f'scan{n}.npz'
        with rec.produce(f) as z:np.savez(z,camera=np.array(ids),K=K,E=E)
        files.append(f)
    q=dict(diagnostic=True,source=list(SRC),available=list(AVAILABLE),scans=list(rec.DEV),
           matrices=hashes,code={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,S.__file__,P.__file__)})
    rec.table(d/'poses.csv',rows)
    rec.seal(d,q,[*files,d/'poses.csv'])
    rec.verify(d,q)
    for v in ids:
        pts=[x for x in rows if x['camera']==v]
        X=np.array([[x[k] for k in ('x','y','z','norm','nearest','optical_angle')] for x in pts])
        print('CAL44',v,*(round(u,4) for u in X.mean(0)),round(float(np.ptp(X,axis=0).max()),6),flush=True)
    print('CAL_SET44',len(rows),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    inventory(p.parse_args().tag)
