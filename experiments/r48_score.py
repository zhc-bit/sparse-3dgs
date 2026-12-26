"""Standalone post-seal evaluation for 48A; original seed-23 DTU, full-field two-pass replay."""
import os,sys,time,hashlib,json,csv,gc,statistics,math
from pathlib import Path
from unittest.mock import patch
from experiments import r46_fifteen_eval as E
from experiments.r46_fifteen import sha,read,ROOT
J=Path(os.environ['J'])
assert __debug__ and J.resolve()==J and ROOT in J.parents and E.GPU=='0'
DEV=E.DEV
K=E.L
OLD={24:.7034047907833202,37:1.6137029528660731,40:.7082397499711361,106:.6949636255482161}
def ensure(p):
    assert p.resolve()==p and J in p.parents
    return p
def put(p,m):
    ensure(p);p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        t=p.with_name(p.name+f'.{os.getpid()}')
        with t.open('x') as f:json.dump(m,f,sort_keys=True,indent=2,allow_nan=False)
        t.replace(p)
    assert m==read(p)
def verify(p,a):
    assert sha(p/'surface.ply')==a['mesh'] and sha(p/'field.json')==a['model']
    r=read(p/'field.json')
    assert r['count']==1016064 and r['degree']==3 and r['geometry']==a['geometry']
    for x in ['geometry.npz','angles.bin']:assert r['files'][x]==sha(p/x)
def prove(d):
    stamp=read(d/'proof.json')
    assert sha(d/'verified.json')==stamp['verified'] and sha(d/'request.json')==stamp['request']
    for f in ['metrics.json','dtueval-trace.json']:assert sha(d/'output'/f)==stamp['out'][f]
    return read(d/'verified.json')['row']
def release(d):
    r=prove(d);n=r['scan'];out=ensure(d/'output');q=read(d/'proof.json')
    assert read(d/'request.json')['seed']==23 and q['verified']==sha(d/'verified.json')
    files=['mesh-in-dtu-mm.ply',f'vis_{n:03d}_d2s.ply',f'vis_{n:03d}_s2d.ply']
    receipt=d/'replay.json'
    if not receipt.exists():
        stamp={}
        for k in files:
            p=ensure(out/k);s=p.stat();assert s.st_nlink==1 and sha(p)==q['out'][k]
            stamp[k]=[s.st_ino,s.st_size,q['out'][k]]
        put(receipt,dict(intermediates=stamp,proof=sha(d/'proof.json'),source=r['mesh'],scan=n,seed=23,runner=sha(Path(E.__file__))))
    z=read(receipt)
    assert z['proof']==sha(d/'proof.json') and z['source']==r['mesh']
    for k in files:
        p=ensure(out/k)
        if p.exists():
            s=p.stat();assert [s.st_ino,s.st_size,sha(p)]==z['intermediates'][k] and s.st_nlink==1 and p.is_file()
            p.unlink()
def route(root,records,pin):
    ensure(root)
    K.BASE=J;E.BASE=J;E.OUT=root;E.GEO=root/'fixed23';E.READ=root/'views';E.PART={'0':tuple(records)}
    def prediction(n,h):
        assert pin==h
        a,p=records[n];verify(p,a);return a,p
    E.prediction=prediction
def metrics(root,n,pin):
    d=root/f'fixed23/scan{n}/K5'
    if not (d/'proof.json').exists():E.direct(n,'K5',pin)
    r=prove(d);assert read(d/'request.json')['seal']==pin
    assert r['mesh']==E.prediction(n,pin)[0]['mesh']
    release(d)
    print('GEO',root.name,n,*[round(r[k],8) for k in ('keep','d2s_keep','s2d_keep','F1','F5','cap20')],flush=True)
    return r
def replay(n,pin):
    from experiments.r46_kviews import R,M,torch,V
    import numpy as np
    a,p=E.prediction(n,pin);R.setup()
    with np.load(p/'median.npz',allow_pickle=False) as bank:
        ref,Ks,Es=bank['z'],bank['K'],bank['E']
    assert ref.shape==(3,504,672)
    output=[]
    for i in range(2):
        with torch.no_grad():
            w=M.fetched(p,a['model']);z=[]
            for cam,e in zip(Ks,Es):
                v=M.rays(w,cam,e,504,672)
                z.append({k:V.msha(v[k]) for k in ('z','rgb','alpha','id') if k in v})
                assert np.array_equal(v['z'].cpu().numpy(),ref[len(z)-1])
            output.append(z)
            del w
    assert output[0]==output[1]
    put(E.OUT/f'load{n}.json',dict(model=a['model'],checksum=sha(p/'median.npz'),runs=output))
    print('REPLAY',n,output[0][0]['z'],flush=True)
def main():
    req=read(J/'reports/protocol48A.json');assert req['score_seed']==23 and req['pin']==sha(K.PLAN)
    roots=[J/f'results/48A-{i}' for i in range(1,4)]
    locks=[sha(root/'sealed.json') for root in roots]
    scores={n:[] for n in DEV}
    assert all(set(read(root/'sealed.json'))==set(map(str,DEV)) for root in roots)
    for i,root in enumerate(roots):
        records={n:(read(root/'sealed.json')[str(n)],root/f'fixed-{n}-c1/cold/products') for n in DEV}
        for n,(a,p) in records.items():
            assert a==read(root/f'seal-{n}.json') and a['scan']==n
            assert sha(p.parents[1]/'monitor.json')==a['monitor']
            verify(p,a)
        pin=locks[i];out=J/f'results/48A-score{i+1}';route(out,records,pin)
        for n in DEV:
            if i==0 and 'geo' not in sys.argv:
                replay(n,pin)
                E.views(n,pin)
            if 'views' not in sys.argv:
                r=metrics(out,n,pin);scores[n].append(r['keep'])
            gc.collect()
        print('BATCH',i+1,flush=True)
        if 'views' in sys.argv:return
    ranges=[max(x)-min(x) for x in scores.values()]
    r=statistics.median(ranges);delta=max(.005,2*r)
    report=dict(locks=locks,r=r,delta=delta,rows=[])
    for (n,x),span in zip(scores.items(),ranges):
        hist=OLD[n];diff=x[0]-hist
        report['rows'].append(dict(scan=n,cd=x,span=span,old=hist,diff=diff,pass47=abs(diff)<=max(.005,2*span)))
    put(J/'reports/48A-repeat.json',report)
    print('REPEAT',json.dumps(report),flush=True)
    if 'geo' not in sys.argv:
        root=roots[0];pin=locks[0];out=J/'results/48A-rescore'
        records={n:(read(root/'sealed.json')[str(n)],root/f'fixed-{n}-c1/cold/products') for n in DEV}
        route(out,records,pin)
        for n in DEV:
            x=metrics(out,n,pin)
            src=J/f'results/48A-score1/fixed23/scan{n}/K5'
            old=prove(src)
            diff={k:x[k]-old[k] for k in ['keep','d2s_keep','s2d_keep','F1','F5','mean','cap20']}
            put(out/f'check{n}.json',diff)
            print('SAME_SEED',n,diff,flush=True)
    print('DONE48A',r,delta,all(u['pass47'] for u in report['rows']),flush=True)
if __name__=='__main__':main()
