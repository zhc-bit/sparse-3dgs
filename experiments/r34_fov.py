"""R34X. Paired calibrated readout on 25 cameras, after all declared arms are frozen.
Compare every overlapping tensor to its independent four-view readout.
"""
from .r34_read import *
from .r34_span import ALL,SIDE,OTHER,target,ready
from .r34_matcha import identification
from .r32_sources import _calibration,_read,camera
from .r33_full import measure,test_inputs,msha
import argparse,sys,csv,subprocess
def bank34(n,ns,root):
    manifest=scoped(folder('R33')/'audit'/('masks' if ns==DEV else 'transfermasks')/'source.json')
    bank,proof=test_inputs(n,manifest)
    assert tuple(u[0] for u in bank)==tuple(SIDE)
    for *_,areas in bank:
        for k in list(areas):
            if k not in ('whole','fg'):del areas[k]
    old=proof.copy();source=io.read(root/'image.json');d=root/f'scan{n}'
    desc,=[i for i in io.read(root/'depth.json') if i['scan']==n]
    assert desc==io.read(d/'depth/index.json')
    cam=io.verified(scoped(openroot(n)/f'scan{n}/cameras.npz'),HASHES[n][0])
    def image(k,v,name):
        rows=[r for r in source if r['scan']==n and r['view']==v and r['path']==f'{REVISION}/scan{n}/{k}/{name}']
        a,=rows
        f=scoped(d/k/name);assert a==io.read(f.with_suffix('.json'))
        return io.verified(f,a['sha256']),a['sha256']
    with np.load(cam,allow_pickle=False) as a:
        for v in OTHER:
            f,h=image('image',v,f'{v:06d}.png');m,g=image('mask',v,f'{v:03d}.png')
            im=_read(f,3);mask=cv2.imread(str(m),cv2.IMREAD_GRAYSCALE)>127
            assert im.dtype==np.uint8 and im.shape==(1200,1600,3) and .005<mask.mean()<.9999
            k,e,_,_=_calibration(dict(camera_id=v,size=[1600,1200]),a);e[:3,3]*=.001
            z=desc['members'][str(v)];assert z['file']==f'depth_map_{v:04d}.pfm'
            with io.verified(scoped(d/'depth'/z['file']),z['sha256']).open('rb') as fp:
                assert fp.readline().strip()==b'Pf' and fp.readline().split()==[b'1600',b'1200'] and float(fp.readline().strip())==-1.
                y=np.fromfile(fp,'<f4').reshape(1200,1600)[::-1].copy()
            assert np.isfinite(y).all() and mask.shape==y.shape
            areas={}
            for field,b in [('whole',np.ones_like(mask)),('fg',mask)]:
                support=cv2.erode(b.astype('u1'),np.ones((11,11),'u1'))[5:-5,5:-5]
                areas[field]=(T(b,torch.bool),T(support,torch.bool))
            bank.append((v,k,e,T(im)/255.,T(y),areas))
            proof[str(v)]=dict(rgb=h,depth=z['sha256'],mask=g,K=k.tolist(),w2c=e.tolist())
    assert sorted(v for v,*_ in bank)==list(ALL)
    return bank,proof,old,io.sha(manifest)

def span(es,e):
    c=lambda a:-a[:3,3].astype(float)@a[:3,:3]
    q=np.stack([c(u) for u in es])
    gap=np.linalg.norm(q-c(e),axis=1)
    ref=float(np.linalg.norm(q[:,None]-q[None],axis=2).max())
    z=np.stack([u[2,:3] for u in es]).astype(float)
    t=e[2,:3].astype(float)
    angles=np.degrees(np.arccos(((z@t)/(np.linalg.norm(z,axis=1)*np.linalg.norm(t))).clip(-1,1)))
    assert ref>.0001 and gap.min()>0
    return dict(ratio=float(gap.min()/ref),angle=float(angles.min()),nearest=SOURCES[int(gap.argmin())],
                axis=SOURCES[int(angles.argmin())],baseline=ref)

def load(n,tag,f):
    with sealed(n,tag,f+'.csv').open() as fp:return list(csv.DictReader(fp))
@torch.no_grad()
def evaluate(n,ns,dst,root,receipt0):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    labels=receipt0['arms'];stages=sorted({a[2] for a in labels.values()})
    lock={s:freeze(s,ns) for s in stages}
    code=io.sha(Path(__file__))
    data={t:io.sha(root/(t+'.json')) for t in ['eligibility','image','depth']}
    if (scene(n,dst)/'sealed.json').exists():
        d,q,h=receipt(n,dst)
        assert q['lock']==lock and q['data']==data and q['arms']==labels and q['code']==code
        for p,h in q['files'].items():io.verified(d/p,h)
        return
    d=out(n,dst);files={};rows=[];renders=[]
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    bank,proof,old,hh=bank34(n,ns,root)
    es=camera(n,SOURCES)[1];poses={v:span(es,e) for v,k,e,*_ in bank}
    print('PROOF',n,len(proof),len(old),hh,flush=True)
    for label,(tag,key,prev) in labels.items():
        p=receipt(n,prev)[1];assert p['manifest']==hh and p['proof']==old
        arm,=[k for k,v in p['arms'].items() if v==[tag,key]]
        assert receipt0['models'][tag][str(n)]==p['lock'][tag][str(n)]==receipt(n,tag)[2]
        ref={int(r['view']):r for r in load(n,prev,'fingerprint') if r['arm']==arm}
        vals={(int(r['camera']),r['part']):r for r in load(n,prev,'full') if r['arm']==arm}
        assert set(ref)==set(SIDE)
        ident=dict(data=data,locks=lock,code=code,proof=proof,arm=label)
        f=d/(label+'-stage.json')
        if f.exists():
            q=io.read(f);assert q['ident']==ident
        else:
            if tag.startswith('34M'):
                info=identification(n,tag)[1];assert info==receipt(n,tag)[1]['models']
                model=official_model(info,key,GaussianModel);func=photometric
            else:_,model,ids=predict(n,tag,key);func=scaled
            stats0=[];hs=[]
            for v,k,e,im,y,sets in bank:
                z,rgb,area,alpha,dt=func(k,e,1200,1600,model,1)
                assert torch.equal(rgb,area)
                fingerprints=dict(median=msha(z),alpha=msha(alpha),rgb=msha(rgb))
                if v in SIDE:
                    assert all(ref[v][k0]==h for k0,h in fingerprints.items()),(n,label,v)
                hs.append(dict(scan=n,arm=label,view=v,**fingerprints))
                for row in measure(n,label,v,dt,rgb,z,alpha,im,y,sets):
                    if v in SIDE:
                        u=vals[v,row['part']]
                        for name in ('n','pixels','hit','within5','miss','windows','psnr','ssim','L5','L200'):
                            assert abs(float(u[name])-row[name])<1.e-6,(n,label,v,name,u[name],row[name])
                    row.update(subset='side' if v in SIDE else 'other',**poses[v],
                               miss_rate=row['miss']/row['n'],good_rate=row['within5']/row['n'])
                    stats0.append(row)
            del model
            q=dict(ident=ident,rows=stats0,hashes=hs);io.put(f,q)
        assert len(q['rows'])==50 and len(q['hashes'])==25
        rows+=q['rows'];renders+=q['hashes'];files[f.name]=io.sha(f)
        table(d/'views.csv',rows);table(d/'view_hashes.csv',renders)
        rr=[r for r in q['rows'] if r['part']=='fg' and r['subset']=='other']
        print('OTHER',n,label,*[round(float(np.mean([x[k] for x in rr])),6) for k in
            ('L5','L200','psnr','ssim','miss_rate','good_rate')],round(time.monotonic()-tic,1),flush=True)
    finish(n,dst,d,files,__file__,lock=lock,arms=labels,data=data,proof=proof,replay=4*len(labels),
        sanity=sanity,seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',choices=('34X','34XT'),required=True)
    a=p.parse_args();ns=DEV if a.out=='34X' else TRANSFER
    assert set(a.scan)<=set(ns)
    root=target(ns);q=ready(ns);assert q==io.read(root/'eligibility.json')
    torch.set_num_threads(1);cv2.setNumThreads(1)
    for n in a.scan:evaluate(n,ns,a.out,root,q)