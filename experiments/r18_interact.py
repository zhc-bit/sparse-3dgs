"""18E: Factorial contrasts of sealed physical predictions. Aggregates only."""
from .r18_matcheval import *
from .r17_arc import to
def replay(n,stage):
    r=folder('R18');p=r/stage/f'scan{n}'/'actual'
    lock=p/'verified.json';a=io.read(lock)
    assert a['bank']==io.sha(r/('6F'+stage)/'frozen.json')
    with np.load(io.verified(p/'hits.npz',a['files']['hits.npz'])) as q:
        return {k:to(q[k]).double() for k in q.files},io.sha(lock)
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);t=time.monotonic();r=folder('R18');d=r/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test,y,weak,_,gt=rays(n);N=len(test);y=y.astype(float)
    ref,sha=cleanref(n,None);old=ref['x_pair_mix']
    np.testing.assert_array_equal(ref['gt'],y)
    subsets,meta=regions(n,d,test,y,weak,old)
    parts={k:to(v) for k,v in subsets.items()}
    Y=to(y);A=to(old).double()
    B,hb=replay(n,'18C2');B['x_pair_mix']=A
    D,hd=replay(n,'18D');arm=io.read(r/'18D'/d.name/'sealed.json')['arms']
    src=r/'18B4'/d.name;ref4=io.read(src/'sealed.json')
    assert ref4['reference']==sha and ref4['held']==gt
    with np.load(io.verified(src/'newdepth.npz',ref4['files']['newdepth.npz'])) as u:
        tails={k:to(u[k]).double() for k in set(x[1] for x in arm.values())}
    def loss(z):return (z-Y).abs().clamp(max=200.)
    e0=loss(A);ex=[];rows=[]
    for name,(front,key) in arm.items():
        p,k=name.split('_');Z=D[name];P=B[front];T=tails[key];H=torch.minimum(P,T)
        Q=D[p+'_quad'];W=D['pair_'+k]
        moved=P.isfinite()^A.isfinite()|((P-A).abs()>.1)
        use=(T<P);dual=moved&((T<A)|use)
        diff=(Z-H).abs();finite=Z.isfinite()&H.isfinite()
        wrong=(Z.isfinite()!=H.isfinite())|(finite&(diff>.1))
        j=(loss(P)-loss(Z))-(e0-loss(W))
        ex.append(dict(scan=n,arm=name,points=N,wrong=int(wrong.sum()),status=int((Z.isfinite()!=H.isfinite()).sum()),
              gross=float(diff[finite].max()) if finite.any() else 0.,mean_err=float((loss(Z)-loss(H)).abs().mean()),
              overlap=int(dual.sum()),cover=int((use&moved).sum()),snatch=int((use&(loss(P)<e0)&(loss(Z)>loss(P))).sum()),
              interaction=float(j.mean()),inside=float(j[dual].sum()/N),outside=float(j[~dual].sum()/N)))
        for baseline,U in [('original',A),('front',P),('quad',Q)]:
            e=loss(U);b=loss(Z);g=e-b
            vals=torch.stack([e,b,g,g.clamp(min=0.),(-g).clamp(min=0.),(e>5)&(b<=5),(e<=5)&(b>5),
                (e>20)&(b<=20),(e<=20)&(b>20),j,(Z.isfinite()&~U.isfinite()),(~Z.isfinite()&U.isfinite())],1)
            for part,v in dict(**parts,overlap=dual,moved=moved).items():
                m=int(v.sum())
                s=vals[v].sum(0).cpu().tolist()
                rows.append(dict(scan=n,arm=name,baseline=baseline,part=part,m=m,N=N,base=s[0]/m if m else None,
                    L=s[1]/m if m else None,gain=s[2]/N,rel=s[2]/s[0] if s[0] else None,gross=s[3]/N,cost=s[4]/N,
                    save5=int(s[5]),hurt5=int(s[6]),net5=int(s[5]-s[6]),save20=int(s[7]),hurt20=int(s[8]),
                    H=s[8]/m if m else None,interaction=s[9]/N,added=int(s[10]),lost=int(s[11])))
        table(d/'check.csv',ex);table(d/'contrast.csv',rows)
        print('CROSS',n,name,ex[-1]['wrong'],ex[-1]['overlap'],ex[-1]['snatch'],round(ex[-1]['interaction'],6),flush=True)
    assert len(ex)==15 and all(np.isfinite(x['mean_err']) for x in ex)
    io.put(d/'sealed.json',dict(scan=n,held=gt,reference=sha,source=[hb,hd,io.sha(src/'sealed.json')],checks=meta,
        code=io.sha(Path(__file__)),seconds=time.monotonic()-t,files={k:io.sha(d/k) for k in ['knn-cost.json','contrast.csv','check.csv']}))
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='18E');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)
