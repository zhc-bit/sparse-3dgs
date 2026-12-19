"""R44B 72-camera geometry score reuses the pre-existing K reference exactly."""
import argparse,gc,time,csv
import torch,numpy as np
from . import r44_virtualgrid as V, r44_breplay as B
from .r44_virtualgrid import R,L,gpu,rec,rk,geo,Engine,F,fast,Score,ad,cpu,collapse,test,SIZE
LOCKS={"24":"528589c4b753215c45bcb80fc0ba843972f918c8a71b23af2f79fd64bed13bf9","37":"80b262ad0ed3dba74fdd46cef4e93c4dd8910a6eb76edb6c21769788d340b27d","40":"7cd4d1fde53c25ac48c16ef7741a5afb8198508a36145c3343939f99b919e04f","106":"e9df483ef6c3aaf8da556a6811f7de686846d400b26e4336edad768278f3ccbe"}
def place(n,tag):
    return R.location(n,tag,'44B-vgrid')
def load_view(books,j):
    p,d=books
    x=rk.arr(p/f'f{j:02d}.npz')
    v=rk.arr(d/f'f{j:02d}.npz')
    x.update(v)
    x.update(Null_p=np.empty(0,'i4'),Null_z=np.empty(0,'f4'))
    return x
def load(n,books,keys):
    A=[];delta={k:[] for k in keys}
    for j in range(12,84):
        v=load_view(books,j);base=v['z'].ravel();idx=np.unique(np.concatenate([v[k+'_p'] for k in keys]))
        ok=base>.01;ok[idx]=False
        def add(a,p,z):
            a.append((ad(F.points(v,p,z)),ad((p+(j-12)*SIZE).astype('i4'))))
        ix=np.flatnonzero(ok)
        add(A,ix,base[ix])
        for k in keys:
            z=base[idx];z[np.searchsorted(idx,v[k+'_p'])]=v[k+'_z']
            good=z>.01
            add(delta[k],idx[good],z[good])
    def cat(pairs):
        return tuple(torch.cat(x) for x in zip(*pairs))
    return cat(A),{k:cat(v) for k,v in delta.items()}

@torch.no_grad()
def score(n,tag,spec):
    work=place(n,tag)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    p,pr=B.parent(n);d=B.folder(n);rec.match(d/'verified.json',LOCKS[str(n)])
    b=rec.verify(d);reg=b['request'];books=(p,d)
    assert reg['field']==pr['request']['field'] and reg['sets']==B.SEALS and reg['scan']==n
    assert reg['banks']==F.PINS[str(n)][0]
    keys=['Null']+reg['order'];assert len(set(keys))==len(keys)
    ref=V.place(n,'virtual1');u=rec.verify(ref)
    with (ref/'cost.csv').open() as f:
        original={r['grid']:r for r in csv.DictReader(f) if r['arm']=='Null'}
    assert len(original)==4 and u['request']['pins']==F.PINS[str(n)]
    init=Score(n,work)
    req=dict(scan=n,tag=tag,configs=spec,arms=keys,pins=[reg['banks'],LOCKS[str(n)]],baseline=rec.sha(ref/'verified.json'),truth=init.proof,
        **R.meta(__file__,B.__file__,V.__file__,F.__file__,geo.__file__,fast.__file__,gpu.__file__))
    if (work/'verified.json').exists():rec.verify(work,req);return
    rec.put(work/'request.json',req)
    (orig,rays),changes=load(n,books,keys)
    print('VGRIDBASE44B',n,len(rays),len(changes['Null'][1]),round(time.monotonic()-start,1),flush=True)
    files=[];rows=[];cost=[]
    for label in spec:
        pitch=int(label[0]);offset=.5 if label.endswith('h') else 0.
        cache={}
        T,I=collapse(orig,rays,pitch,offset)
        for arm in keys:
            d=work/label/arm
            x,r=changes[arm]
            P,J=collapse(torch.cat([T,x]),torch.cat([I,r]),pitch,offset)
            value=cpu(P);readout=cpu(J)
            assert len(value)==len(readout)>0 and readout.dtype==np.int32
            sig=L.digest({'xyz':value})
            if arm=='Null':assert sig==original[label]['signature'] and len(readout)==int(original[label]['points'])
            ident=dict(label=label,arm=arm,scan=n,pitch=pitch,offset=offset,signature=sig,parent=req['pins'],
                code=req['code'],commit=req['commit'])
            if (d/'verified.json').exists():
                receipt=rec.verify(d,ident)
                assert np.array_equal(rk.arr(d/'rays.npz')['ray'],readout)
            else:
                tick=time.monotonic()
                if sig in cache:
                    from_key,details,ca,cb=cache[sig]
                else:
                    details,ca,cb=init.measure(value);from_key=''
                metrics=geo.regional(details,dict(scan=n,arm=arm,grid=label,pitch=pitch,offset=offset))
                rk.pack(d/'rays.npz',ray=readout)
                assert np.array_equal(rk.arr(d/'rays.npz')['ray'],readout)
                rec.table(d/'metrics.csv',metrics)
                receipt=rec.seal(d,ident,[d/'rays.npz',d/'metrics.csv'],records=metrics,parts=details,
                      points=len(readout),cost=time.monotonic()-tick,reused=from_key,checkedA=ca,checkedB=cb)
                rec.verify(d,ident)
            cache.setdefault(sig,(arm,receipt['parts'],receipt['checkedA'],receipt['checkedB']))
            files.append(d/'verified.json');rows.extend(receipt['records'])
            cost.append(dict(arm=arm,scan=n,grid=label,seconds=receipt['cost'],same=receipt['reused'],
                points=len(readout),signature=sig,checkedA=receipt['checkedA'],checkedB=receipt['checkedB']))
            a,b=receipt['records'][:2]
            print('VGRID44B',n,label,arm,len(P),a['cd'],a['F5'],b['cd'],b['F5'],receipt['reused'],round(time.monotonic()-start,2),flush=True)
            del P,J
        del T,I
    rec.table(work/'summary.csv',rows);rec.table(work/'cost.csv',cost)
    rec.seal(work,req,files+[work/f for f in ['summary.csv','cost.csv','request.json']],seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(work,req);print('SEALVGRID44B',n,len(rows),rec.sha(work/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=rec.DEV)
    p.add_argument('--tag',default='virtualB1');p.add_argument('--grid',nargs='+',choices=['1c','2c','1h','2h'],default=['1c','2c','1h','2h'])
    a=p.parse_args();R.setup();test()
    for n in a.scan:score(n,a.tag,a.grid);gc.collect();torch.cuda.empty_cache()
