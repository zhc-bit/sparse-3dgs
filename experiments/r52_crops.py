"""Matched aperture for K5. Only scan source cameras and their three RGB files are read.
Do not include author MASt3R, normals, other views, or a fitted rectification.
"""
import os,sys,hashlib,json,time,struct,subprocess,argparse
from pathlib import Path
from unittest.mock import patch
from experiments import r46_fifteen as K
from experiments.r46_fifteen import W,read,sha
J=Path(os.environ['J']);D=J/'results/52';L=D/'selection/protocol.json'
LOCK='e20c43bc0bec4a02624940d0c03f585ea11679219b88e58c259e6ef0977e37ab'
assert __debug__ and K.ROOT in J.parents and J.resolve()==J and sha(L)==LOCK
Q=read(L);script=Path(__file__).resolve()
assert J in script.parents and sha(K.HERE)==Q['model']['launch'] and W.code()==Q['model']['files']
BASE=J/'data/52/centered'
NATIVE=K.SRC
K.BASE=J;K.IN=BASE;K.SRC=BASE/'handoff/inputs';K.PART={'0':K.ALL}
ID='centered-v1'
def dp_source(n):
    assert n in K.ALL
    if n in K.SIX:
        b=K.AUTH.parent
        r=b/'release-seal.json';assert sha(r)=='f9da241012556a0ab0706c1cd1110bb2339ed1d32a81b79d2fedba70f11c628a'
        u=read(r)['files'];pre=f'small_overlap/scan{n}/'
        return b/'release'/pre,{k[len(pre):]:v[1] for k,v in u.items() if k.startswith(pre)}
    b=J/'data/52/author';r=b/'release.json'
    assert sha(r)=='aeb9b05d3ac53432d5c1a57803e0e0181ff6ad59f1028ff02494499ab85cd252'
    return b/f'small_overlap/scan{n}',{k:v[1] for k,v in read(r)['scans'][str(n)]['files'].items()}
def load_scaled(n):
    import numpy as np
    from scipy.spatial.transform import Rotation
    p,h=dp_source(n)
    def get(k):
        f=p/k;assert f.resolve()==f and K.ROOT in f.parents and sha(f)==h[k]
        return f
    cameras=get('sparse/0/cameras.bin').read_bytes()
    assert struct.unpack_from('<Q',cameras)[0]==3 and len(cameras)==176
    lenses={}
    for i in range(3):
        cid,typ,w,y,fx,fy,cx,cy=struct.unpack_from('<iiQQ4d',cameras,8+56*i)
        assert typ==1 and (w,y)==(1554,1162) and (cx,cy)==(777.,581.) and cid not in lenses
        lenses[cid]=np.array([[fx,0,cx-.5],[0,fy,cy-.5],[0,0,1.]])
    data=get('sparse/0/images.bin').read_bytes();o=8
    assert struct.unpack_from('<Q',data)[0]==3
    pose={}
    for _ in range(3):
        idx,qw,qx,qy,qz,tx,ty,tz,ci=struct.unpack_from('<i7di',data,o);o+=64
        e=data.index(b'\0',o);nm=data[o:e].decode();o=e+1
        count=struct.unpack_from('<Q',data,o)[0];o+=8+24*count
        v=int(Path(nm).stem);assert nm==f'{v:04d}.png' and v in K.VIEWS and v not in pose
        a=np.eye(4);a[:3,:3]=Rotation.from_quat([qx,qy,qz,qw]).as_matrix();a[:3,-1]=[tx,ty,tz]
        pose[v]=(lenses[ci],a,ci)
    assert len(data)==o and len(pose)==3
    with np.load(get('cameras.npz'),allow_pickle=False) as t:
        scale=np.stack([t[f'scale_mat_{v}'].astype(float) for v in K.VIEWS])
    assert np.allclose(scale,scale[0],rtol=0,atol=1e-6)
    unit=float(scale[0,0,0])/1000.;origin=scale[0,:3,3]/1000.
    assert np.array_equal(scale[0,:3,:3],np.eye(3)*scale[0,0,0]) and 0<unit<3
    return pose,unit,origin,get
def selected(n):
    import numpy as np,cv2
    t=time.monotonic()
    f=NATIVE/f'scan{n}.json';assert sha(f)==Q['manifest'][str(n)]
    obs=read(f);pose,unit,origin,get=load_scaled(n)
    assert obs['units']=='m' and len(obs['photos'])==3
    target=K.SRC/f'scan{n}.json';views=[];log=[]
    for idx,z in zip(K.VIEWS,obs['photos']):
        K0=np.array(z['K']);E=np.array(z['w2c']);h,w=1162,1554
        raw=Path(z['file']);assert raw.resolve()==raw and K.ROOT in raw.parents and sha(raw)==z['sha256']
        a=cv2.imread(str(raw),cv2.IMREAD_UNCHANGED);assert a.shape==(1200,1600,3)
        src=get(f'images/{idx:04d}.png')
        with src.open('rb') as head:assert head.read(26)[24:]==b'\x08\x06'
        # Match process_image(), which uses only RGB for training. Never consume alpha for K5.
        b=cv2.imread(str(src),cv2.IMREAD_COLOR);assert b.shape==(h,w,3)
        off=np.rint(K0[:2,2]-[777.,581.]).astype(int)
        x,y=map(int,off)
        assert (x,y)==(46,38) and np.array_equal(a[y:y+h,x:x+w],b),(n,idx)
        A,V,ci=pose[idx]
        dp=E.copy();dp[:3,3]=(E[:3,:3]@origin+E[:3,3])/unit
        err=float(np.max(np.abs(V-dp)))
        assert err<1.e-5 and abs((np.diag(A)-np.diag(K0))[:2]).max()<.003,(n,idx,err)
        # Author rasterizer maps normalized zero to W/2-.5,H/2-.5.
        # Resize in the pixel-centre convention to fit K5's fixed 4:3 input.
        sx=1600/w;sy=1200/h
        transform=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
        C=transform@A
        assert np.max(abs(C[:2,2]-[799.5,599.5]))<1e-8
        corners=np.array([[-.5,-.5,1.],[w-.5,h-.5,1.],[776.5,580.5,1.]])
        rayerr=float(np.max(abs((np.linalg.inv(C)@transform@corners.T)-(np.linalg.inv(A)@corners.T))))
        assert rayerr<1e-12
        rgb=cv2.resize(b,(1600,1200),interpolation=cv2.INTER_LINEAR)
        dest=K.safe(BASE/f'photos/scan{n}/{idx:06d}.png');dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.is_file():
            ok,buf=cv2.imencode('.png',rgb,[cv2.IMWRITE_PNG_COMPRESSION,1]);assert ok
            with dest.open('xb') as h1:h1.write(buf)
        assert np.array_equal(cv2.imread(str(dest),cv2.IMREAD_UNCHANGED),rgb)
        views.append(dict(file=str(dest),sha256=sha(dest),K=C.tolist(),w2c=E.tolist()))
        log.append(dict(camera=idx,release_camera=ci,hash=sha(src),original=sha(raw),crop=[x,y,w,h],same_pixels=True,alpha_used=False,
          pinhole=A.tolist(),pose_error=err,ray_error=rayerr,offset_exact_minus_center=(K0[:2,2]-off-A[:2,2]).tolist()))
    K.put(target,dict(name=obs['name'],units='m',aperture='rectified',photos=views))
    receipt=dict(manifest=sha(target),images=[a['sha256'] for a in views],scan=n,source=sha(f),views=log,unit=unit,
        origin=origin.tolist(),script=sha(script),protocol=LOCK,
        note='Same 1554x1162 full crop as the released branch. Camera as implemented in the centered rasterizer, in integer-center convention. Bilinear resampling to 1600x1200 and pixel-center K update. No ground truth.')
    K.put(K.SRC/f'scan{n}.checks.json',receipt)
    tm=time.monotonic()-t
    if not (BASE/f'prepare{n}.json').exists():K.put(BASE/f'prepare{n}.json',dict(s=tm,scan=n))
    print('APERTURE',n,round(max(a['pose_error'] for a in log),9),round(max(a['ray_error'] for a in log),15),round(tm,4),receipt['manifest'],flush=True)
def check(n):
    f=K.SRC/f'scan{n}.checks.json';r=read(f)
    assert r['source']==Q['manifest'][str(n)] and r['script']==sha(script)
    assert r['manifest']==sha(K.SRC/f'scan{n}.json') and r['protocol']==LOCK
    return sha(f)
def source_adapter(n,arm,d):
    import numpy as np
    from experiments import r41_triplet as T
    assert arm=='Native';check(n)
    f=K.SRC/f'scan{n}.json';j=read(f)
    K.put(d/'triplet.json',j)
    name,trip,meta=T.read_inputs(d/'triplet.json')
    assert name==f'scan{n}' and all(x.shape==(1200,1600,3) for x in trip[2])
    masks={a:np.ones((3,h,w),bool) for a,h,w in [('full',1200,1600),('std',504,672),('fine',756,1008)]}
    return name,trip,masks,dict(input=meta,aperture=check(n),matched=ID),trip[0]
def trial(n):
    check(n);K.setup(n)
    pop=subprocess.Popen
    def planned(cmd,*a,**kw):
        if isinstance(cmd,list) and 'experiments.r46_kclock' in cmd:
            assert cmd[4]=='experiments.r46_kclock' and int(cmd[5])==n
            cmd=cmd[:3]+[str(script),'worker',str(n),cmd[6],cmd[-1]]
        return pop(cmd,*a,**kw)
    with patch.object(W,'BASE',K.OUT),patch.object(W,'PART',K.PART),patch.object(subprocess,'Popen',planned):
        W.run(K.TAG,n,1)
    v=K.inspect(n);assert v['input']==read(K.SRC/f'scan{n}.checks.json')['manifest']
    K.put(K.OUT/f'seal-{n}.json',v)
    print('MATCHED52',n,v['seconds'],v['field'],v['mesh'],flush=True)
def main():
    a=sys.argv[1]
    if a=='prepare':
        import cv2
        assert K.GPU==''
        cv2.setNumThreads(1)
        for n in K.ALL:selected(n)
        K.put(BASE/'sealed.json',dict(script=sha(script),checks={str(n):check(n) for n in K.ALL}))
        print('APERTURE_SEAL',sha(BASE/'sealed.json'),flush=True)
        return
    assert K.GPU=='0' and read(BASE/'sealed.json')==dict(script=sha(script),checks={str(n):check(n) for n in K.ALL})
    K.OUT=D/'build/K5Center/r1';K.OUT.mkdir(exist_ok=True,parents=True)
    if a=='worker':
        from experiments import r42_camera as cal
        with patch.object(cal,'input42',source_adapter):
            K.worker(argparse.Namespace(scan=int(sys.argv[2]),tag=sys.argv[3],warm=0,start=float(sys.argv[4])))
        return
    assert a=='trial'
    for n in (K.ALL if len(sys.argv)==2 else map(int,sys.argv[2:])):trial(n)
if __name__=='__main__':main()
