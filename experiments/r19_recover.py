"""19D3: evaluate the geometric difference made by recovering safe subtriangles."""
from .r19_parts import *
from .r19_score import score_one,replay,rays,cleanref,regions,summaries
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    tail,names,tag,h=recovery(n,src)
    B,hb=replay(n,'18C2');P=B['flat']
    R,y,weak,_,held=rays(n);y=y.astype(float);N=len(R)
    ref,sha=cleanref(n,None);old=ref['x_pair_mix'];A=to(old);Y=to(y)
    np.testing.assert_array_equal(ref['gt'],y)
    groups,meta=regions(n,d,R,y,weak,old);parts={k:to(f) for k,f in groups.items()}
    target=folder('R19')/'19C2'/d.name;anchor=io.read(target/'sealed.json')
    controls={}
    with np.load(io.verified(target/'flat.npz',anchor['files']['flat.npz'])) as v:
        for k in ROOTS:controls[k]=to(v[k+'_meet'])
    rows=[];audit=[];scores={}
    for key in names:
        root=key.split('_')[0];before=controls[root]
        x,f=tail(key);S=geometry(x,f);z=torch.minimum(P,to(cast(S,R)));del S
        valid=z.isfinite()&before.isfinite();delta=z[valid]-before[valid]
        nochange=int(((z.isfinite()!=before.isfinite()).sum())+(delta.abs()>.1).sum())
        if '_base_' in key:assert nochange==0
        scores[key]=z.cpu().numpy()
        a=score_one(n,key,'flat',z,Y,P,A,parts,rows)
        extra=summaries(n,key,z,Y,before,parts)
        for q in extra:q.update(parent='flat',ref='nocut',net5=q['save5']-q['hurt5'])
        rows.extend(extra);b=extra[0]
        audit.append(dict(scan=n,arm=key,faces=len(f),change=nochange,lost=int((before.isfinite()&~z.isfinite()).sum()),
            violation=int((delta>.1).sum()),benefit=b['gain'],hurt=b['hurt'],rescue=b['rescue'],net5=b['net5']))
        table(d/'check.csv',audit)
        if len(scores)%5==0:table(d/'paired.csv',rows)
        print('RESTORE',n,key,nochange,round(a['L'],6),b['net5'],b['hurt'],round(time.monotonic()-t,1),flush=True)
    table(d/'paired.csv',rows);io.npz_atomic(d/'flat.npz',**scores)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,baseline=io.sha(target/'sealed.json'),held=held,source=sha,checks=meta,
       parent=hb,files={f:io.sha(d/f) for f in ['check.csv','paired.csv','flat.npz','knn-cost.json']},
       code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19D3');p.add_argument('--source',default='19D2')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
