"""19D6. Verify final point contacts on new and known grids. Frozen union audit."""
from .r19_contact import *
from .r19_direct import summarize
from .r19_score import replay,rays,cleanref,regions,summaries
PHASES=SHIFTS+[(.413,.197),(.923,.741)]
def cut19(n,src):
    d=folder('R19')/src/f'scan{n}';q=io.read(d/'sealed.json')
    tail,names,tag,h=recovery(n);assert h==q['inputs'] and q['arms']==ARMS
    with np.load(io.verified(d/'masks.npz',q['files']['masks.npz'])) as v:
        masks={k:v[k] for k in v.files}
    def make(k):
        X,F=tail(k);keep=np.unpackbits(masks[k],count=len(F)).astype(bool)
        return X,F[keep]
    return make,tag['parents']['flat'],io.sha(d/'sealed.json')
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();r=folder('R19');d=r/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    make,p,h=cut19(n,src);body=original(p);ps=tri(p)[1];rows=[];test=[];saved={}
    D=r/'19D3'/d.name;s=io.read(D/'sealed.json')
    with np.load(io.verified(D/'flat.npz',s['files']['flat.npz'])) as v:
        prev={k:to(v[k]) for k in ARMS}
    R,y,weak,_,held=rays(n);y=y.astype(float);Y=to(y)
    ref,sha=cleanref(n,None);old=ref['x_pair_mix'];A=to(old)
    np.testing.assert_array_equal(y,ref['gt'])
    groups,meta=regions(n,d,R,y,weak,old);parts={k:to(b) for k,b in groups.items()}
    P=to(cast(ps,R));data=[]
    for g in SCALES:
        cams=cameras(n,g)
        for j,(u,v) in enumerate(PHASES):
            q=grid(g,u,v)
            for i,cam in enumerate(cams):
                B=io.raw_rays(cam,q);a=to(cast(ps,B))
                data.append((g,j,i,B,a,int(a.isfinite().sum())))
    print('READY',n,len(data),round(time.monotonic()-t,1),flush=True)
    for k in ARMS:
        extra=make(k);S=geometry(*extra);U=geometry(*merge([body,extra]))
        z=to(cast(U,R));sep=torch.minimum(P,to(cast(S,R)))
        check=int(((z.isfinite()!=sep.isfinite())|((z-sep).abs()>.1)).sum())
        saved[k]=z.cpu().numpy()
        for refname,z0 in [('original',A),('uncorrected',prev[k]),('nocut',prev[ARMS[0]])]:
            q=summaries(n,k,z,Y,z0,parts)
            for item in q:item.update(ref=refname,parent='flat',net5=item['save5']-item['hurt5'],mismatch=check)
            test.extend(q)
        table(d/'paired.csv',test)
        b=len(rows)
        for g,j,i,B,a,valid in data:
            separate=cast(S,B);both=cast(U,B)
            y1=torch.minimum(to(separate),a);y2=to(both)
            diff=(y1.isfinite()!=y2.isfinite())|((y1-y2).abs()>.1)
            stats=summarize(a,separate)
            u,v=PHASES[j]
            rows.append(dict(scan=n,arm=k,parent='flat',scale=g,phase_id=j,du=u,dv=v,cam=i,n=len(B),valid=valid,
                faces=len(extra[1]),merge5=int(((y2+5.<a)&a.isfinite()).sum()),merge20=int(((y2+20.<a)&a.isfinite()).sum()),
                merged_lost=int((a.isfinite()&~y2.isfinite()).sum()),merged_diff=int(diff.sum()),**stats))
        del S,U
        table(d/'direct.csv',rows)
        print('UNION',n,k,check,*[sum(x[key] for x in rows[b:]) for key in ['early5','merge5','merge20','merged_diff']],round(time.monotonic()-t,1),flush=True)
    assert len(rows)==108
    io.npz_atomic(d/'flat.npz',**saved)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,arms=ARMS,phases=PHASES,checks=meta,held=held,source=sha,baseline=io.sha(D/'sealed.json'),
        files={f:io.sha(d/f) for f in ['direct.csv','paired.csv','flat.npz','knn-cost.json']},code=io.sha(Path(__file__)),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),len(test),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19D6');p.add_argument('--source',default='19D5')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
