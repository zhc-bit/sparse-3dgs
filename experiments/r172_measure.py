"""R172 scoring for sealed direct or fused geometry. Production inputs are never changed."""
import os,sys,time,csv,json,gc,hashlib,math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from statistics import fmean
import numpy as np,torch,cv2
from experiments import r43_record as R
from experiments.r43_record import match,read,sha
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
sys.path[:0]=[str(J/'src'/z) for z in ('7bf71e91ebfc6525acd7f366ebf48ca397a7f618','db5189a0e62a0679cc1e77f4db04a9deb4a91993')]
import r172_build as B,r171_observe as O,r48_eval as H
assert B.P=='8f34a30f45892e6481a647a0622f85ed2457f9f6b3811b7ef2ccebebe3d26865' and O.P=='ad2e15a42fd23f26290a4f19a921ebfb205dffa4cbc67afa649c6fc64b48cd65'
P=sha(Path(__file__).resolve())
D=J/'reports/171/chart'/P[:12];SCANS=B.SCANS
assert B.TAGS==('T','L','F','P')
G=('keep','d2s_keep','s2d_keep','F1','F5','cap20')
def geo(n,t,f,q,pin,out):
    E=H.A.E
    meta=dict(scan=n,mesh=q['mesh']['sha'])
    H.A.route(out,{n:(meta,f.parent)},pin)
    def predict(i,h):
        assert n==i and h==pin
        return meta,f.parent
    def query(i,h,arm):
        assert arm=='K5' and n==i and h==pin
        return match(f,meta['mesh'])
    with patch.object(E,'prediction',predict),patch.object(E,'query',query):a=H.measured(out,n,pin)
    proof=out/f'fixed23/scan{n}/K5/proof.json'
    req=read(proof.with_name('request.json'),read(proof)['request'])
    assert req['mesh']==a['mesh']==meta['mesh'] and req['seed']==23 and req['seal']==pin
    vals={k:a[k] for k in G}
    assert np.isfinite(list(vals.values())).all() and abs(a['keep']-.5*(a['d2s_keep']+a['s2d_keep']))<1.e-9
    assert 0<=a['F1']<=a['F5']<=100.
    if t=='A':
        src=J/f'reports/168/c955a419a7c7/Pile/joint-{n}.csv'
        r,=csv.DictReader(src.open())
        assert r['mesh']==a['mesh']
        z={k:a[k]-float(r[k]) for k in G}
        print('BASE172',n,z,flush=True)
        assert max(map(abs,z.values()))<1.e-4
    return vals,dict(proof=sha(proof),path=str(proof.relative_to(J)))
def verify(n,t,root=D):
    dst=root/t/f'summary/scan{n}'
    a=R.verify(dst)
    r=read(dst/'row.json')
    assert a['request']['scan']==n and a['request']['tag']==t and a['request']['program']==P
    f=match(J/r['path'],r['proof']);doc=read(f)
    p=f.parent
    match(p/'verified.json',doc['verified'])
    for k in ('metrics.json','dtueval-trace.json'):match(p/'output'/k,doc['out'][k])
    obs=dst/'views';match(obs/'verified.json',r['obs'])
    assert R.verify(obs)['request']['program']==O.P
    assert read(p/'request.json',doc['request'])['mesh']==r['mesh']==a['request']['mesh']
    assert all(math.isfinite(r[c]) for c in G)
    return r
def one(n,t,bank,proof,scratch,dst,req,root=D):
    tick=O.now();torch.cuda.reset_peak_memory_stats()
    f=scratch/'surface.ply'
    B.unpack(t,n,f)
    x,tri=O.readgeo(f);m=B.verify(t,n)['mesh']
    assert len(x)==m['vertices'] and len(tri)==m['faces'] and sha(f)==m['sha']==req['mesh']
    step=dst/'prediction.json';R.put(step,req)
    g,report=geo(n,t,f,dict(mesh=m),sha(step),root/t)
    tg=O.now()
    print('GEOM172',t,n,*[round(g[k],7) for k in G],flush=True)
    top=O.metrics(x,tri)
    for k in ('vertices','faces'):assert top[k]==m[k]
    R.put(dst/'topology.json',top)
    tt=O.now()
    print('TOPO172',t,n,top['components'],round(top['tiny'],5),round(top['bdensity'],5),top['nonmanifold'],flush=True)
    obs=O.observe(t,n,x,tri,bank,proof,dst/'views',n in SCANS[:4],root/'sources')
    tv=O.now()
    r=dict(n=n,tag=t,mesh=sha(f),obs=sha(dst/'views/verified.json'),**g,**top,**obs,**report)
    R.put(dst/'row.json',r)
    R.seal(dst,req,[step,dst/'row.json',dst/'topology.json'],periods=[tg-tick,tt-tg,tv-tt],peak=int(torch.cuda.max_memory_allocated()))
    verify(n,t,root)
    print('VALID172',t,n,sha(dst/'verified.json'),round(tv-tick,3),flush=True)
def main(group,slot,tasks):
    assert group in ('dev','more','all') and slot in (0,1) and slot==int(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(3);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tags=tasks.split(',') if tasks!='all' else list(B.TAGS)
    assert set(tags)<=set(B.TAGS) and len(set(tags))==len(tags)
    seq=SCANS[:4] if group=='dev' else SCANS[4:] if group=='more' else SCANS
    seq=seq[slot::2]
    locks={}
    for n in seq:
        for t in tags:B.verify(t,n)
    for t in tags:
        for n in seq:
            B.safequota()
            v=B.verify(t,n);loc=B.cell(t,n)
            dst=D/t/f'summary/scan{n}'
            req=dict(scan=n,tag=t,program=P,builder=B.P,views=O.P,seal=sha(loc/'verified.json'),mesh=v['mesh']['sha'],seed=23)
            if not (dst/'verified.json').is_file():
                bank,proof=O.bank(n)
                with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='test171-') as tmp:
                    one(n,t,bank,proof,Path(tmp),dst,req)
                del bank
                gc.collect();torch.cuda.empty_cache()
            assert R.verify(dst,req)
            a=verify(n,t)
            locks[t+str(n)]=sha(dst/'verified.json')
        print('GROUP172',t,slot,seq,flush=True)
    path=D/f'{group}-{slot}-{"_".join(tags)}.json';R.put(path,locks)
    print('COMPLETE172',slot,seq,tags,sha(path),flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
