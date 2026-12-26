"""R53B. Reject an axial proposal when its original-image solve points
back toward the initialization. Four fixed source-only builds; then score."""
import sys,gc
from pathlib import Path
import torch
import r52_msa as A
from r52_msa import J,R,k,B,sha,read,load,save,T
P=sha(Path(__file__).resolve());ROOT=J/'results/R53B'
PIN='cf4d1c348973af690c76c8ec9f5392181d306a73153b00449396ab5360040673'
def parent(n,w,h):
    src=A.ROOT/f'scan{n}';s=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])
    assert s['request']['front']==h
    def state(key,t):
        p=src/('move-' if key=='moves' else 'stereo-');p=src/(p.name+t)
        R.match(p/'verified.json',s[key][t]);R.verify(p)
        return load(p/('motion.npz' if key=='moves' else 'update.npz'))
    u=state('moves','U70');c=state('moves','C');v=state('stereo','U70')
    assert torch.equal(T(u['delta']),T(c['delta'])*.7)
    return src,u,c,v
def size(d):
    return sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
def branch(n,trip,w,h,root,guard,names,maker,cap):
    d=root/f'scan{n}';r=dict(scan=n,front=h,protocol=guard,base=PIN,seed=601)
    if (d/'sealed.json').is_file():
        x=read(d/'sealed.json');assert x['request']==r and set(x['cells'])==set(names)
        for folder,key in [('','cells'),('move-','moves'),('stereo-','stereo')]:
            for t in names:
                p=d/(folder+t);R.match(p/'verified.json',x[key][t]);R.verify(p)
        return
    R.put(d/'request.json',r)
    cells={};stereo={};moves={};rows=[]
    src,u,c,v=parent(n,w,h)
    data=maker(n,w,src,u,c,v)
    assert set(data)==set(names)
    for t,(dx,info) in data.items():
        gc.collect();torch.cuda.empty_cache()
        assert size(root)<cap
        assert dx.shape==(3,504,672) and torch.isfinite(dx).all() and torch.equal(dx,dx.clamp(T(w['low']),T(w['high'])))
        a=dict(delta=k.arr(dx),z=k.arr(T(w['center'])+.001*dx))
        m=d/('move-'+t);q=dict(r,tag=t)
        if not (m/'verified.json').is_file():
            save(m/'motion.npz',**a);R.seal(m,q,B.allfiles(m),metrics=info,hashes=B.sig(a))
        v1=R.verify(m,q);assert v1['hashes']==B.sig(a);moves[t]=sha(m/'verified.json')
        s=d/('stereo-'+t);upd,v2=B.snapshot(trip,w,a,s,dict(q,motion=moves[t]))
        stereo[t]=sha(s/'verified.json')
        torch.cuda.empty_cache()
        proof=B.field(trip,w,upd,d/t,dict(q,motion=moves[t],stereo=stereo[t]));cells[t]=sha(d/t/'verified.json')
        rows.append(dict(scan=n,tag=t,**info,measure_s=v2['measure_s'],solve_s=v2['solve_s'],field_s=proof['time']['field'],rebuild_s=proof['time']['mesh'],peak=proof['peak']))
        print('BUILT',n,t,info,size(root),flush=True)
    R.table(d/'details.csv',rows)
    R.put(d/'sealed.json',dict(request=r,cells=cells,stereo=stereo,moves=moves,tables={'details.csv':sha(d/'details.csv')}))
def build(root,program,names,maker,policy,log,cap,scans=A.DEV,group='dev'):
    before=int((J/f'logs/{log}.log').read_text().split()[0])
    assert before+cap+560000000<=1024000000000 and (J/f'logs/{log}.rc').read_text().strip()=='0'
    read(A.ROOT/'dev-sealed.json',PIN)
    A.init();k.precise();k.reset39()
    spec=root/(group+'.json')
    R.put(spec,dict(program=program,implementation=P,base=PIN,tags=names,scenes=list(scans),source=A.VERSION,
      backend=B.PROGRAM,allocation=cap,prior=before,rule=policy,delta_mm=.005,compare=['U70','C'],seed=601,eval_seed=23))
    with torch.no_grad():
        for n in scans:
            branch(n,*B.inputs(n),root,sha(spec),names,maker,cap)
            gc.collect();torch.cuda.empty_cache()
    p=root/(group+'-sealed.json');R.put(p,{str(n):sha(root/f'scan{n}/sealed.json') for n in scans})
    assert size(root)<cap
    print('SEALED',root.name,len(names)*len(scans),sha(p),size(root),flush=True)
def restore(n,w,src,u,c,v):
    b=T(u['delta']);z=T(u['z']);delta=(T(c['z'])-z)*1000.;step=(T(v['z'])-z)*1000.
    revert=delta*step<0
    out=torch.where(revert,0.,b)
    assert torch.equal(T(w['center'])+.001*out,torch.where(revert,T(w['center']),z))
    return {'Restore':(out,dict(n=int(revert.sum()),avg=float(out.abs().double().mean()),orig=float(b.abs().double().mean())))}
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build(ROOT,P,['Restore'],restore,'U70 proposal against own subsequent solve: zero if opposed. Otherwise keep. Re-measure, re-solve and refit all. No labels.', '53duA',820000000)
