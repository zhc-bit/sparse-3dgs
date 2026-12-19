"""Sealed Mip-NeRF 360 full-frame held-out RGB readout.
Never fits pose, exposure, background, masks, crop or any further parameters.
One ground truth decode; two different, redundant reductions of the float scores.
"""
import os,sys,math,gc,time,json,argparse,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np,cv2,torch
from . import r43_record as rec,r43_points as sh,r44_mipfront as Q,r44_mipmatch as M,r44_mipdata as data
from .r4_c6_gaussian_readout import calibrated_camera,model_config,projection
from .r22_surfel import calibration
from .r32_motion import precise,arr
N=data.N
ARM=('M0','SH1','SH3','SH1world','SH3world')
def folder(n,t):
    assert n in data.SCENES and t.isalnum()
    return rec.checked(data.base()/'score'/n/t)
def proof(a):
    m=M.path(a.scene);k=Q.folder(a.scene,a.colors)
    rec.match(m/'verified.json',a.match);rec.match(k/'verified.json',a.sh)
    mv=rec.verify(m);kv=rec.verify(k)
    assert mv['request']['lock']==a.pin==kv['request']['pin']
    assert mv['request']['upstream']==M.up.OFFICIAL_SHA
    assert kv['request']['orders']==[1,3]
    b=rec.read(data.base()/'input'/a.scene/'input.json')
    assert b['train']==kv['request']['source']['train']
    h=kv['request']['geometry']
    for f in kv['fits']:
        assert f['degree'] in [1,3] and f['step']==24 and f['geometry']==h
        assert f['selected'] in kv['request']['probes']
        assert (f['selected']==24)==(f['bestfile']==f['file'])
        if N==5:assert f['selected']==24
        cv=rec.verify(k/('L'+str(f['degree'])))
        assert cv['fit']==f
    return m,mv,k,kv
def models(a):
    m,mv,k,kv=proof(a)
    sys.path.insert(0,str(M.REPO/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    import gaussian_renderer
    assert M.REPO in Path(gaussian_renderer.__file__).resolve().parents
    cfg=model_config(m/'model/cfg_args')
    assert cfg.sh_degree==3 and not cfg.white_background
    pc=GaussianModel(3);pc.load_ply(str(m/'model'/M.PLY))
    assert len(pc.get_xyz)==mv['vertices'] and pc.active_sh_degree==3 and pc.use_mip_filter
    unit=kv['request']['source']['unit'];geo=kv['request']['geometry']
    bank=dict(M0=pc)
    for L in (1,3):
        s='SH'+str(L);b=sh.read(k/f'L{L}'/(s+'.npz'))
        assert sh.geo_digest(b)==geo and sh.inspect(b)==(N*448*672,L)
        bank[s]=sh.tensors(b)
        scale=unit['scale'];u=bank[s]
        bank[s+'world']=dict(u,xyz=(u['xyz'].double()*scale+u['xyz'].new_tensor(unit['origin'],dtype=torch.float64)).float(),
           scale=u['scale']*scale,reference=u['reference']/scale)
    assert set(bank)==set(ARM)
    for name in ('','world'):
        assert all(torch.equal(bank['SH1'+name][k],bank['SH3'+name][k]) for k in sh.GEOMETRY)
    return bank,unit
def testviews(a):
    d=data.dest(a.scene)/'test'
    q=rec.verify(d)['request'];p=data.posed(a.scene,a.pin)
    assert q['lock']==a.pin and q['scene']==a.scene and q['part']=='test'
    assert q['views']==p['views'][N:] and len(q['views'])==10
    assert len(set(v['name'] for v in p['views']))==N+10
    return d,q
def camera(v,w,h):
    k0=Q.convert(v['K']);E=np.array(v['E'],dtype='f8')
    k=Q.cal.resize(k0,(v['height'],v['width']),(h,w))
    delta=np.array([v['width']/w,v['height']/h])
    pts=np.array([[0,0,1],[w-1,h-1,1],[w//2,h//2,1]],dtype='f8')
    raw=pts.copy();raw[:,:2]=(pts[:,:2]+.5)*delta-.5
    np.testing.assert_allclose(raw@np.linalg.inv(k0).T,pts@np.linalg.inv(k).T,atol=2.e-12,rtol=0)
    return k,E
def draw(tag,obj,k,E,w,h):
    if tag=='M0':
        from gaussian_renderer import render
        view=calibrated_camera(dict(K=k,w2c=E),torch,w,h)
        ref=calibration(k,E,h,w).raster_settings
        assert torch.equal(view.full_proj_transform,ref.projmatrix)
        assert torch.equal(view.world_view_transform,ref.viewmatrix)
        opts=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=.5,debug=False)
        out=render(view,obj,opts,torch.zeros(3,device='cuda'))
        return out['render'].permute(1,2,0),out['rend_alpha'][0]
    r=sh.rays(obj,k,E,h,w)
    return r['rgb'],r['alpha']
def u8(t):return np.rint(np.clip(t,0.,1.)*255.).astype('u1')
def imgread(p):
    return cv2.cvtColor(cv2.imread(str(p),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION),cv2.COLOR_BGR2RGB)
def sha(t):return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()
def scores(path,x,gt):
    assert x.shape==gt.shape and x.dtype==np.float32 and gt.dtype==np.uint8 and np.isfinite(x).all()
    assert x.min()>=0 and x.max()<=1
    target=gt.astype('f8')/255.
    b=u8(x);diff=x.astype('f8')-target
    raw=(diff*diff).sum(axis=(0,1));sq=float((diff*diff).sum())
    assert abs(raw.sum()-sq)<1.e-8*max(1,sq)
    uint=int(((b.astype('i4')-gt.astype('i4'))**2).sum(dtype='i8'))
    mse=sq/x.size
    assert 0<mse<=1. and uint>0
    with rec.produce(path.with_suffix('.npy')) as f:np.save(f,x,allow_pickle=False)
    ok,png=cv2.imencode('.png',b[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2]);assert ok
    with rec.produce(path.with_suffix('.png')) as f:f.write(png.tobytes())
    y=np.load(path.with_suffix('.npy'),allow_pickle=False)
    assert np.array_equal(y,x) and np.array_equal(imgread(path.with_suffix('.png')),b)
    scale=255.**2
    res=(y.astype('f8')*255.-gt.astype('f8'))
    perrow=np.einsum('ijk,ijk->i',res,res)/scale
    check=math.fsum(perrow)/gt.size
    assert abs(check-mse)<1.e-12
    return dict(width=x.shape[1],height=x.shape[0],samples=x.size,sse=sq,sse_r=raw[0],sse_g=raw[1],sse_b=raw[2],
        mse=mse,psnr=-10.*math.log10(mse),sse_integer=uint,psnr8=10.*math.log10(x.size*scale/uint),
        image_sha=sha(x),ref_sha=sha(gt))
def summary(rows):
    out=[]
    assert len(rows)==10*len(ARM)
    for role in ['all','near','wide']:
        base=None
        for tag in ARM:
            sub=[r for r in rows if (role=='all' or r['part']==role) and r['method']==tag]
            assert len(sub)==(10 if role=='all' else 5) and len(set(r['name'] for r in sub))==len(sub)
            x=np.array([float(r['psnr']) for r in sub]);u=np.array([float(r['psnr8']) for r in sub])
            if tag=='M0':base=x
            out.append(dict(group=role,method=tag,views=len(x),average=float(x.mean()),delta=float((x-base).mean()),
                wins=int((x>base).sum()),min=float(x.min()),max=float(x.max()),quantized=float(u.mean())))
    return out
@torch.no_grad()
def evaluate(a):
    M.configure();precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    path=folder(a.scene,a.tag)
    bank,unit=models(a)
    d,test=testviews(a)
    req=dict(scene=a.scene,pin=a.pin,match=a.match,colors=a.sh,code=rec.sha(Path(__file__).resolve()),
        test=rec.sha(d/'verified.json'),unit=unit,order=list(ARM),float='RGB [0,1] full frame, mean of per-view dB')
    if (path/'verified.json').exists():rec.verify(path,req);return
    rec.put(path/'request.json',req);rows=[];camlog=[];files=[];audit=[]
    for no,(v,hw) in enumerate(zip(test['views'],test['sizes'])):
        gt=imgread(d/v['name']);height,width=hw
        assert gt.shape==(height,width,3)
        k,E=camera(v,width,height);normalized=Q.invert_unit(E,unit)
        camlog.append(dict(name=v['name'],K=k.tolist(),w2c=E.tolist(),w2cK=normalized.tolist(),hw=hw))
        C=np.linalg.inv(E)[:3,3];C1=np.linalg.inv(normalized)[:3,3]
        np.testing.assert_allclose(C1*unit['scale']+unit['origin'],C,rtol=0,atol=1.e-9)
        refs={}
        for tag in ARM:
            obj=bank[tag];ee=normalized if tag in ('SH1','SH3') else E
            im,opacity=draw(tag,obj,k,ee,width,height)
            assert torch.isfinite(im).all() and torch.isfinite(opacity).all()
            x=arr(im.clamp(0,1))
            p=path/'frames'/f'{no:02d}-{tag}'
            stat=scores(p,x,gt)
            a_hash=sha(arr(opacity))
            if tag.startswith('SH'):
                frame='world' if tag.endswith('world') else 'native'
                assert refs.setdefault(frame,a_hash)==a_hash
            rows.append(dict(scene=a.scene,method=tag,index=no,idx=v['idx'],name=v['name'],part=v['part'],distance=v['distance'],
                            **stat,alpha_sha=a_hash,mean_alpha=float(opacity.mean()),alpha_hit=float((opacity>=.5).float().mean())))
            files.extend([p.with_suffix('.npy'),p.with_suffix('.png')])
        print('FRAME5',v['part'],v['name'],[round(s['psnr'],6) for s in rows[-len(ARM):]],flush=True)
    avg=summary(rows)
    rec.table(path/'per-view.csv',rows);rec.table(path/'average.csv',avg);rec.put(path/'cameras.json',camlog)
    files.extend([path/s for s in ('request.json','cameras.json','per-view.csv','average.csv')])
    rec.seal(path,req,files,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(path,req)
    for r in avg:print('MEAN5',r['group'],r['method'],r['average'],r['delta'],r['wins'],flush=True)
    print('FULL5',a.scene,rec.sha(path/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('scene','pin','match','sh'):p.add_argument('--'+arg,required=True)
    p.add_argument('--colors',default='rgb1');p.add_argument('--tag',default='full1')
    evaluate(p.parse_args())
