"""R33E2. Render the actual calibrated 1600x1200 held-out photos.
One immutable model per scene. No rescaling of intensities or target-guided parameters.
"""
from .r33_official import *
from .r33_scale import scaled
from .r32_audit import SIDES,SIDE_HASH,referee,metrics
from .r32_sources import _calibration,_read
from .dtu import REVISION
from torch.nn import functional as fn
import hashlib,os
def test_inputs(n,side_file):
    assert not set(SIDES).intersection(SOURCES)
    cam=io.verified(scoped(openroot(n)/f'scan{n}/cameras.npz'),HASHES[n][0])
    rows=io.read(side_file);data=[];proof={}
    with np.load(cam,allow_pickle=False) as a:
        for j,v in enumerate(SIDES):
            if n in DEV:
                f=folder('R2')/f'heldout/side_inputs/scan{n}/{v:06d}.png'
                h=SIDE_HASH[n][j]
            else:
                f=folder('R32')/f'audit/scan{n}/{v:06d}.png'
                q=io.read(f.with_suffix('.json'));h=q['sha256'];assert q['view']==v and q['scan']==n
            im=_read(io.verified(scoped(f),h),3)
            assert im.shape==(1200,1600,3) and im.dtype==np.uint8
            k,e,_,_=_calibration(dict(camera_id=v,size=[1600,1200]),a);e[:3,3]*=.001
            z,digest=referee(n,v)
            r,=[x for x in rows if x['scan']==n and x['view']==v]
            assert r['path']==f'{REVISION}/scan{n}/mask/{v:03d}.png'
            maskpath=io.verified(scoped(side_file.parent/f'scan{n}/{v:03d}.png'),r['sha256'])
            mask=cv2.imread(str(maskpath),cv2.IMREAD_GRAYSCALE)>127
            assert mask.shape==z.shape==(1200,1600) and .01<mask.mean()<.999
            y,x=np.ogrid[:1200,:1600]
            focal=.5*(k[0,0]+k[1,1])
            u=(x-k[0,2])/k[0,0]*focal+580
            w=(y-k[1,2])/k[1,1]*focal+435
            inner=(u>=0)&(u<1160)&(w>=0)&(w<870)
            assert inner.sum()>950000
            sets=dict(whole=np.ones_like(mask),inner=inner,fg=mask,core=mask&inner)
            regions={}
            for label,b in sets.items():
                support=cv2.erode(b.astype('u1'),np.ones((11,11),'u1'))[5:-5,5:-5]
                regions[label]=(T(b,torch.bool),T(support,torch.bool))
            proof[str(v)]=dict(rgb=h,depth=digest,mask=r['sha256'],K=k.tolist(),w2c=e.tolist())
            data.append((v,k,e,T(im)/255.,T(z),regions))
    return data,proof
def structure(a,b):
    # Float32 separable Gaussian, valid windows only. Check vs independent float64 on CPU.
    K=T(cv2.getGaussianKernel(11,1.5)).view(1,1,11,1)
    q=torch.cat((a,b,a*a,b*b,a*b),-1).permute(2,0,1).contiguous()[:,None]
    r=fn.conv2d(fn.conv2d(q,K),K.transpose(2,3))
    x,y,s,t,u=r[:,0].chunk(5,0)
    z=((2*x*y+.0001)*(2*(u-x*y)+.0009))/((x*x+y*y+.0001)*(s-x*x+t-y*y+.0009))
    return z.mean(0)
def test_ssim():
    rng=np.random.default_rng(33)
    a=rng.random((61,49,3)).astype('f4')
    b=np.clip(.82*a+.17,0.,1.)
    ans=metrics(a,b)['ssim_rgb'];v=float(structure(T(a),T(b)).double().mean())
    assert abs(ans-v)<1.e-5
    return dict(float64=ans,cuda=v)
def official_model(info,arm,cls):
    key='native' if arm=='native' else 'shared_native'
    rec=info[key];p=scoped(Path(rec['path']).parents[2]/'models'/rec['name'])
    cfg=model_config(io.verified(p/'cfg_args',rec['config']))
    assert cfg.sh_degree==3 and not cfg.white_background
    pc=cls(cfg.sh_degree)
    pc.load_ply(str(io.verified(p/'point_cloud/iteration_7000/point_cloud.ply',rec['ckpt'])))
    assert len(pc.get_xyz)==rec['count']
    return pc
def save_preview(d,label,v,rgb,files):
    # RGB PNG lossless. Depth and alpha hashes refer to the full float32 tensors.
    name=f'{label}-{v}.png';target=d/name
    img=byte(rgb)[...,::-1].copy()
    if not target.exists():
        tmp=d/f'{label}-{v}.tmp.png'
        assert cv2.imwrite(str(tmp),img,[cv2.IMWRITE_PNG_COMPRESSION,1])
        os.replace(tmp,target)
    assert np.array_equal(cv2.imread(str(target)),img)
    files[name]=io.sha(target)
def msha(x):return hashlib.sha256(arr(x).tobytes()).hexdigest()
def measure(n,arm,v,dt,rgb,zz,alpha,truth,y,sets):
    alpha=alpha.squeeze();zz=zz.squeeze()
    assert zz.shape==alpha.shape==y.shape and rgb.shape==truth.shape
    assert torch.isfinite(rgb).all() and torch.isfinite(zz).all() and torch.isfinite(alpha).all()
    c=rgb.clamp(0.,1.)
    ssim=structure(truth,c);mse=(c-truth).square().mean(-1)
    pred=depths(zz);results=[]
    for k,(mask,valid) in sets.items():
        m=mask&(y>0)
        assert m.any() and valid.any()
        r=stats(n,arm,k,m,y.double(),pred)
        err=float(mse[mask].double().mean())
        r.update(camera=v,pixels=int(mask.sum()),mse=err,psnr=-10.*math.log10(err),
             ssim=float(ssim[valid].double().mean()),windows=int(valid.sum()),
             mean_alpha=float(alpha[mask].double().mean()),render_seconds=dt)
        results.append(r)
    return results
@torch.no_grad()
def run(n,dst,arms,lock,manifest):
    precise();torch.cuda.reset_peak_memory_stats()
    for src,h in lock.items():assert receipt(n,src)[2]==h[str(n)]
    if (scene(n,dst)/'sealed.json').exists():
        d,q,h=receipt(n,dst);assert q['lock']==lock and q['arms']==arms
        for p,h in q['files'].items():io.verified(d/p,h)
        return
    d=out(n,dst);files={};tic=time.monotonic();rows=[];renders=[]
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    bank,proof=test_inputs(n,manifest)
    print('CALIBRATED',n,sanity,flush=True)
    for label,(source_tag,key) in arms.items():
        f=d/(label+'-stage.json')
        ident=dict(lock=lock,pair=[source_tag,key],code=io.sha(Path(__file__)),proof=proof)
        if f.exists():
            q=io.read(f);assert q['ident']==ident
            for name,h in q['files'].items():io.verified(d/name,h)
        else:
            photos={};results=[];hashes=[]
            if key in ('native','shared') and source_tag.startswith('33MCheck'):
                info=origin33(n)[1];assert info==receipt(n,source_tag)[1]['models']
                model=official_model(info,key,GaussianModel);func=photometric
            else:
                _,model,ids=predict(n,source_tag,key);func=scaled
            for v,k,e,im,y,sets in bank:
                z,rgb,area,alpha,dt=func(k,e,1200,1600,model,1)
                assert torch.equal(rgb,area)
                results+=measure(n,label,v,dt,rgb,z,alpha,im,y,sets)
                save_preview(d,label,v,rgb.clamp(0,1),photos)
                hashes.append(dict(scan=n,arm=label,view=v,alpha=msha(alpha),median=msha(z),rgb=msha(rgb)))
            del model
            q=dict(ident=ident,files=photos,rows=results,hashes=hashes)
            io.put(f,q)
        files.update(q['files']);files[f.name]=io.sha(f)
        rows+=q['rows'];renders+=q['hashes']
        table(d/'full.csv',rows);table(d/'fingerprint.csv',renders)
        a=[r for r in q['rows'] if r['part']=='fg']
        print('FULL',n,label,*[round(float(np.mean([i[x] for i in a])),5) for x in ('psnr','ssim','L5','L200')],
              round(time.monotonic()-tic,2),flush=True)
    finish(n,dst,d,files,__file__,lock=lock,arms=arms,manifest=io.sha(manifest),sanity=sanity,proof=proof,
         seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--manifest',default='masks')
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    arms={};manifest=scoped(home()/'audit'/a.manifest/'source.json')
    assert manifest.parent.parent==home()/'audit'
    for arm in a.arms:
        label,s,k=arm.split('/')
        assert all(u.replace('_','').isalnum() for u in (label,s,k)) and label not in arms
        arms[label]=[s,k]
    lock={s:freeze(s,ns) for s in sorted({x[0] for x in arms.values()})}
    torch.set_num_threads(1);cv2.setNumThreads(1)
    for n in a.scan:run(n,a.out,arms,lock,manifest)
