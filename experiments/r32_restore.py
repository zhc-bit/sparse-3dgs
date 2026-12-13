"""Internal re-observation and strictly post-seal geometric diagnosis.
Mode restore only sees the third RGB and a triplet depth estimate.
Mode physical is isolated and only emits aggregate events after restoration has closed.
"""
import csv
from .r32_paired import *
def referee(n,v):
    if n in DEV:
        d=folder('R2')/f'data/frozen-surface-truth/scan{n}'
        m=io.read(d/'truth.json')
        assert m['cameras_sha256']==HASHES[n][0]
        info=next(x for x in m['views'] if x['camera']==v)
        file=d/info['pfm']
    else:
        d=home()/f'audit/scan{n}'
        m=io.read(d/'depth.json');info=m['members'][str(v)];file=d/info['file']
    h=info['sha256']
    with io.verified(scoped(file),h).open('rb') as fp:
        assert fp.readline().strip()==b'Pf' and fp.readline().split()==[b'1600',b'1200'] and float(fp.readline().strip())==-1.
        a=np.fromfile(fp,'<f4').reshape(1200,1600)[::-1].copy()
    assert np.isfinite(a).all()
    return a,h
def cue(x,y):
    x,y=x.float()/255.,y.float()/255.
    dx,dy=0.,0.
    for axis in (0,1):
        dx=dx+(x-x.roll(1,axis)).abs().mean(-1)
        dy=dy+(y-y.roll(1,axis)).abs().mean(-1)
    return (x-y).abs().mean(-1),(x-y).square().mean(-1),(dx-dy).abs()
def truth_grid(n,v,k,e,h,b):
    y,d=referee(n,v);K,E=camera(n,[v])
    np.testing.assert_allclose(e,E[0],atol=1.e-6)
    p=uvgrid(h,b)@torch.linalg.inv(T(k)).T@T(K[0]).T
    ij=p[...,:2].round().long()
    assert ij.min()>=0 and ij[...,0].max()<1600 and ij[...,1].max()<1200
    return T(y)[ij[...,1],ij[...,0]],d
def decode(obj):
    return T(obj['z'])*1000,T(obj['rgb'])
@torch.no_grad()
def measure(n,src,stage,lock,restore):
    precise();d=out(n,stage);t0=time.monotonic();q=receipt(n,src)[1]
    assert receipt(n,src)[2]==lock[str(n)]
    w=receipt(n,q['source_stage'])[1];assert q['source']==receipt(n,q['source_stage'])[2]
    rr=list(csv.DictReader(open(sealed(n,src,'proposals.csv'))))
    assert len(rr)==117
    if restore:
        e,meta,h=receipt(n,restore)
        assert meta['lock']==lock and meta['mode']=='internal';side='metric'
    else:side='internal'
    rows=[];proof={}
    for j,v in enumerate(SOURCES):
        before=get(n,src,f'p{v}_hold');a,A=decode(before);h,b=a.shape
        if restore:
            Y,proof[str(v)]=truth_grid(n,v,before['K'],before['E'],h,b)
        else:
            teacher=get(n,w['inputs'],'full_std')
            proof[str(v)]=io.sha(sealed(n,w['inputs'],'full_std.npz'))
            np.testing.assert_allclose(teacher['K'][j],before['K'],atol=.0005)
            assert teacher['ids'][j]==v
            truth=T(teacher['rgb'][j]);Y=T(teacher['z'][j])*1000
            rgb0,mse0,edge0=cue(A,truth)
        live=Y>0;old=a>0;err0=torch.where(old,abs(a-Y),200.)
        for r in rr:
            if int(r['target'])!=v:continue
            y=get(n,src,r['tag']);z,B=decode(y)
            idx=y['ix'].astype('int64')
            assert hashlib.sha256(idx.tobytes()).hexdigest()==r['hash']
            active=z>0;fill=(~old)&active
            assert int(fill.sum())==int(r['filled'])
            err=torch.where(active,abs(z-Y),200.)
            if not restore:rgb,mse,edge=cue(B,truth)
            count=lambda x:int((x&live).sum())
            rec=dict(**r,signal=side,auditN=int(live.sum()),new=count(fill),
                     new5=count(fill&(err<=5)),new20=count(fill&(err<=20)),damaged=count((err0<=20)&(err>20)),
                     net5=count(err<=5)-count(err0<=5),rescued=count((err0>20)&(err<=20)),
                     loss5=count((err0<=5)&(err>5)),new50=count(fill&(err<=50)))
            for cap in (5,20,50,200):
                gain=err0.clamp_max(cap)-err.clamp_max(cap)
                rec[f'gain{cap}']=float(gain[live].double().mean())
                rec[f'fill{cap}']=float((gain*fill)[live].double().mean())
            if not restore:
                rec.update(rgb=float((rgb0-rgb).mean()),gradient=float((edge0-edge).mean()),
                           mse=float((mse0-mse).mean()),psnr=float(10*torch.log10(mse0.mean()/mse.mean())),
                           perfill=float((rgb0-rgb)[fill].sum()),colorfill=float(rgb[fill].sum()),
                           colorchange=int((abs(rgb0-rgb)>.001).sum()),colorhurt=int(((rgb0<.04)&(rgb>.08)).sum()))
            rows.append(rec)
        table(d/'events.csv',rows)
        print('RESTORE',n,v,len(rows),side,round(time.monotonic()-t0,2),flush=True)
    assert len(rows)==117
    finish(n,stage,d,{},__file__,mode=side,lock=lock,count=len(rows),proof=proof,
           predecessor=receipt(n,restore)[2] if restore else '',seconds=time.monotonic()-t0)
    print('DONE',n,len(rows),side,round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=DEV,required=True);p.add_argument('--after-internal')
    a=p.parse_args()
    lk={str(n):receipt(n,a.source)[2] for n in DEV}
    if a.after_internal:assert all(receipt(n,a.after_internal)[1]['lock']==lk for n in DEV)
    for n in a.scan:measure(n,a.source,a.out,lk,a.after_internal)
