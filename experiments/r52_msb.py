"""A separate diagnostic crossover. Reuse two sealed source proposals.
U70 is bitwise fixed off the reliable set. Score only after all 12 builds.
"""
from pathlib import Path
import torch,sys,gc
import r52_msa as A
from r52_msa import T,J,sha,R,read,B,P,k,load,save,N
HERE=Path(__file__).resolve()
VERSION=sha(HERE);DEST=J/'results/MSB'
TAGS=['Gate','Mix','Anchor']
PIN='cf4d1c348973af690c76c8ec9f5392181d306a73153b00449396ab5360040673'
def blend(b,f,r,lo,hi,mask):
    """All units are mm. r shape [camera,2,h,w]."""
    base=b[mask];fine=f[mask]
    refs=r.transpose(1,0)[:,mask]
    assert torch.isfinite(refs).all() and base.numel()>0
    # Compute the interval in relative coordinates to ensure base is feasible.
    h=2.*(refs-base)
    lb=torch.maximum(h.clamp_max(0).amax(0),lo[mask]-base)
    ub=torch.minimum(h.clamp_min(0).amin(0),hi[mask]-base)
    assert (lb<=0).all() and (ub>=0).all()
    def proj(x):return (base+(x-base).clamp(lb,ub)).clamp(lo[mask],hi[mask])
    gate=proj(fine);anchor=proj(torch.zeros_like(fine))
    total=lambda t:float(abs(t-base).double().sum())
    assert total(fine)>0 and total(gate)>0
    a=total(gate)/total(fine)
    assert 0<a<=1
    mix=(base+a*(fine-base)).clamp(lo[mask],hi[mask])
    assert abs(total(mix)/total(gate)-1)<.001
    values={};stats={}
    for t,y in zip(TAGS,[gate,mix,anchor]):
        z=b.clone();z[mask]=y
        assert torch.equal(z[~mask],b[~mask])
        assert torch.isfinite(z).all() and (lo<=z).all() and (hi>=z).all()
        penalty=abs(refs-y)-abs(refs-base)
        if t!='Mix':assert float(penalty.max())<=2.e-5
        if t=='Gate':assert (y>=torch.minimum(base,fine)-2.e-5).all() and (y<=torch.maximum(base,fine)+2.e-5).all()
        values[t]=z
        stats[t]=dict(tag=t,n=int(mask.sum()),alpha=a,moved=int((abs(y-base)>.001).sum()),outside=int((z[~mask]!=b[~mask]).sum()),
            moved_sum=total(y),gate_fraction=total(y)/total(fine),violations=int((penalty>2.e-5).any(dim=0).sum()),
            max_violation=float(penalty.max().clamp_min(0)),real_delta=float(penalty.double().mean()),
            direct_mm=float(abs(y-base).double().mean()),absolute_mm=float(y.abs().double().mean()))
    return values,stats
def bytes_now():
    return sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file())
@torch.no_grad()
def build(n,protocol):
    assert n in A.DEV
    trip,w,front=B.inputs(n)
    src=A.ROOT/f'scan{n}';seal=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])
    assert front==seal['request']['front']
    def parent(t):
        p=src/('move-'+t)
        R.match(p/'verified.json',seal['moves'][t]);v=R.verify(p)
        a=load(p/'motion.npz');assert v['output']==B.sig(a)
        return T(a['delta'])
    start=N.sync();u,f=parent('U70'),parent('F63')
    obs=P.evidence(n,w);z=obs['active']
    masks=load(R.match(src/'regions.npz',seal['tables']['regions.npz']))
    assert torch.equal(z,T(masks['reliable']).bool()) and not (z&T(masks['weak']).bool()).any()
    ready=N.sync()
    out,stats=blend(u,f,obs['ref'],T(w['low']),T(w['high']),z)
    tm=N.sync()-ready
    d=DEST/f'scan{n}'
    req=dict(program=VERSION,protocol=protocol,front=front,scan=n,source=sha(src/'sealed.json'),seed=601)
    if (d/'sealed.json').exists():
        v=read(d/'sealed.json');assert v['request']==req
        for folder,key in (('','cells'),('move-','moves'),('stereo-','stereo')):
            for t in TAGS:
                p=d/(folder+t);R.match(p/'verified.json',v[key][t]);R.verify(p)
        for a,h in v['tables'].items():R.match(d/a,h)
        return
    R.put(d/'request.json',req)
    cells={};stereo={};moves={};rows=[]
    for t,dx in out.items():
        gc.collect();torch.cuda.empty_cache()
        assert bytes_now()<2100000000
        a=dict(delta=k.arr(dx),z=k.arr(T(w['center'])+.001*dx))
        m=d/('move-'+t);q=dict(req,tag=t)
        if not (m/'verified.json').is_file():
            save(m/'motion.npz',**a);R.seal(m,q,B.allfiles(m),metrics=stats[t],hashes=B.sig(a))
        v=R.verify(m,q);assert v['hashes']==B.sig(a);moves[t]=sha(m/'verified.json')
        s=d/('stereo-'+t);upd,v=B.snapshot(trip,w,a,s,dict(q,motion=moves[t]))
        stereo[t]=sha(s/'verified.json')
        torch.cuda.empty_cache()
        proof=B.field(trip,w,upd,d/t,dict(q,motion=moves[t],stereo=stereo[t]));cells[t]=sha(d/t/'verified.json')
        rows.append(dict(scan=n,**stats[t],read_s=ready-start,blend_s=tm,measure_s=v['measure_s'],solve_s=v['solve_s'],
                         field_s=proof['time']['field'],rebuild_s=proof['time']['mesh'],peak=proof['peak']))
        print('MSB_BUILD',n,t,stats[t]['n'],stats[t]['moved'],stats[t]['violations'],stats[t]['outside'],stats[t]['direct_mm'],bytes_now(),flush=True)
    R.table(d/'diagnostic.csv',rows)
    R.put(d/'sealed.json',dict(request=req,cells=cells,stereo=stereo,moves=moves,tables={'diagnostic.csv':sha(d/'diagnostic.csv')}))
    print('MSB_SCAN',n,sha(d/'sealed.json'),flush=True)
def main():
    assert sys.argv[1:]==['build'] and __debug__
    before=int((J/'logs/MSBdu.log').read_text().split()[0])
    assert before+2300000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN)
    A.init();k.precise();k.reset39()
    spec=DEST/'dev.json'
    R.put(spec,dict(plan='https://chatgpt.com/space/page_e6c2087c40b08191af4b38689f3495fa',program=VERSION,base=PIN,
        tags=TAGS,scenes=list(A.DEV),source=A.VERSION,mask=P.VERSION,backend=B.PROGRAM,inputs=['U70','F63'],
        allowed_bytes=2300000000,workspace_bytes=before,rule='Interval projection relative to U70. Mix matches absolute residual; Anchor projects zero.'))
    for n in A.DEV:build(n,sha(spec));gc.collect();torch.cuda.empty_cache()
    p=DEST/'dev-sealed.json';R.put(p,{str(n):sha(DEST/f'scan{n}/sealed.json') for n in A.DEV})
    assert bytes_now()<2250000000
    print('MSB_SEALED',12,sha(p),bytes_now(),flush=True)
if __name__=='__main__':main()
