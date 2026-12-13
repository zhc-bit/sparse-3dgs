"""18B3. Replay deterministic candidate sets on both actual pixel lattices.
Keep pre- and post-veto versions separate. Input-only. Depth units are mm.
"""
from .r18_select import *
from .r9_connect import compact
EXTRA={'onlyfront':('combined',None,None),'onlyback':(None,'combined',None),
       'slope':('combined',None,'combined'),'allthree':('combined','combined','combined'),
       'protectback':('combined','cautious',None),'frontquad':('quad','combined',None),
       'backquad':('combined','quad',None)}
def sets(n,stage):
    dd=[choices(n,stage,x) for x in SOURCES]
    void=[np.zeros_like(q['quad']) for q in dd]
    options={k:(k,k,None) for k in ARMS};options.update(EXTRA)
    return {k:np.concatenate([dd[i][label] if label else void[i] for i,label in enumerate(labels)])
            for k,labels in options.items()}
def full(n):
    return merge([loadlib(n,x) for x in SOURCES])
def real(n):
    m,P=tri(parent(n)[0]);rr=[];zz=[];group=[]
    for g,k,cam,depth in camera_specs(n):
        if g not in ('work','native'):continue
        for rays,z in rayblocks(cam,depth,P):
            rr.append(rays);zz.append(z);group.append(np.full(len(z),g=='native'))
    R=np.vstack(rr);Z=np.concatenate(zz);lab=np.concatenate(group)
    assert lab.sum()==3*1200*1600 and (~lab).sum()==3*512*684
    return R,Z,lab
def replay(n,k,iteration,x,f,take,R,Z,lab,tol):
    if take.any():
        X,F=compact(x,f[take]);S=geometry(X,F)
        vals,ids,_=io.cast(S,R,2)
        a=np.where(np.isfinite(vals),vals*1000.,np.inf)
        del X,F,S
    else:a=np.full(len(R),np.inf);ids=np.full(len(R),-1)
    before=np.isfinite(Z);hit=np.isfinite(a)
    violation=before&(a+tol<Z)
    bad=np.unique(ids[violation]);assert not len(bad) or bad.min()>=0
    index=np.flatnonzero(take)[bad]
    rows=[]
    for label,flag in [('work',~lab),('native',lab)]:
        def count(t):return int((t&flag).sum())
        rows.append(dict(scan=n,arm=k,iteration=iteration,group=label,n=int(flag.sum()),faces=int(take.sum()),
           affected=count(a<Z),new=count(~before&hit),e025=count(before&(a+.25<Z)),e5=count(before&(a+5<Z)),
           e20=count(before&(a+20<Z)),bad=count(violation),bad_faces=len(bad),tol=tol))
    return index,rows
@torch.no_grad()
def run(n,src,out):
    t=time.monotonic();torch.set_num_threads(2)
    r=folder('R18');d=r/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    masks=sets(n,src);x,f=full(n);R,Z,lab=real(n)
    target=io.sha(r/src/d.name/'sealed.json')
    assert len(f)==len(masks['quad'])
    print('READY',n,len(f),len(R),round(time.monotonic()-t,1),flush=True)
    rows=[];extra={};final={};audit=[]
    for k,take in masks.items():
        tol=.25 if k=='strict' else 20. if k=='loose' else 5.
        enforce=k not in ('quad','qp','work','workray','native','nativeray','plain','frontquad','backquad')
        current=take.copy();iteration=0
        while True:
            idx,a=replay(n,k,iteration,x,f,current,R,Z,lab,tol)
            rows+=a;table(d/'training.csv',rows)
            print('CHECK',n,k,iteration,int(current.sum()),len(idx),a[0]['e5'],a[1]['e5'],round(time.monotonic()-t,1),flush=True)
            if not (len(idx) and enforce):break
            assert iteration<16
            current[idx]=False
            iteration+=1
        if iteration:
            key=k+'_safe';extra[key]=np.packbits(current)
            io.npz_atomic(d/'repairs.npz',**extra)
        else:key=k
        final[k]=key
        audit.append(dict(scan=n,arm=k,final=key,enforce=int(enforce),tol=tol,faces=int(take.sum()),after=int(current.sum()),
             removed=int(take.sum()-current.sum()),steps=iteration,final_bad=len(idx)))
        table(d/'verification.csv',audit)
    files={k:io.sha(d/k) for k in ['training.csv','verification.csv']}
    if extra:files['repairs.npz']=io.sha(d/'repairs.npz')
    io.put(d/'sealed.json',dict(scan=n,source=target,stage=src,code=io.sha(Path(__file__)),inputs=parent(n)[0],
       arms=list(masks),final=final,files=files,faces=len(f),seconds=time.monotonic()-t))
    print('DONE',n,len(masks),len(extra),round(time.monotonic()-t,1),flush=True)
def get(n,stage):
    r=folder('R18');d=r/stage/f'scan{n}';a=io.read(d/'sealed.json')
    assert a['source']==io.sha(r/a['stage']/d.name/'sealed.json')
    m=sets(n,a['stage'])
    if 'repairs.npz' in a['files']:
        with np.load(io.verified(d/'repairs.npz',a['files']['repairs.npz'])) as q:
            for k in q.files:
                k0=k[:-5]
                m[k]=np.unpackbits(q[k],count=a['faces']).astype(bool)
                assert not (m[k]&~m[k0]).any()
    return m,a,io.sha(d/'sealed.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    p.add_argument('--out',default='18B3');p.add_argument('--source',default='18B2')
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
