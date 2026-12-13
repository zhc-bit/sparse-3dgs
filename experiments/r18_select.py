"""18B2. Select faces using only input-derived intersections, no held cameras or labels."""
from .r18_exact import *
from .r17_proposal import order
from .r6_weak_fast import table
ARMS='quad qp pq pixel work native workray nativeray combined inter strict loose checked invisible cautious stable plain trim_area score_area prior_area'.split()
def data(n,source,src):
    r=folder('R18')/src/f'scan{n}';a=io.read(r/'sealed.json')
    old=folder('R17')/source/r.name
    assert a['source'][source]==io.sha(old/'sealed.json')
    assert a['fields']==FIELDS and a['sets']==SETS
    def take(g):
        name=source+'-'+g+'.npz'
        with np.load(io.verified(r/name,a['files'][name])) as q:
            x=q['data'].astype('i4')
        return {k:to(v) for k,v in zip(FIELDS,x)}
    M,area=loadlib(n,source,'features')
    return to(M.astype('i4')),area,[take(g) for g in SETS],a
@torch.no_grad()
def candidate(n,source,src):
    M,area,(w,r,p,u,v),a=data(n,source,src)
    four=M[:,2]==0;old=M[:,5]>0
    W=w['pre']==0;R=r['pre']==0
    seen=(w['hits']+r['hits'])>0
    clean=W&R
    pixel=p['new']>0
    q=old|pixel
    cand=clean&q
    arms=dict(quad=four&old,qp=four&pixel,pq=clean&old,pixel=clean&pixel,
        work=W&old,native=R&old,workray=W&pixel,nativeray=R&pixel,
        combined=cand,inter=clean&old&pixel,
        strict=(w['shift']==0)&(r['shift']==0)&q,loose=(w['far']==0)&(r['far']==0)&q,
        checked=cand&seen,invisible=cand&~seen,cautious=cand&(p['pre']==0),
        stable=cand&(p['pre']==0)&(u['pre']==0)&(v['pre']==0)&(u['new']>0)&(v['new']>0),
        plain=q)
    assert torch.all(~arms['strict']|cand) and torch.all(~cand|arms['loose'])
    # Identical cap per scene and physical source. Never pad with unrelated triangles.
    masks={k:m.cpu().numpy() for k,m in arms.items()}
    b=folder('R17')/source/f'scan{n}';tag=io.read(b/'sealed.json')
    with np.load(io.verified(b/'masks.npz',tag['files']['masks.npz'])) as z:
        assert np.array_equal(np.unpackbits(z['request'],count=len(area)),masks['quad'])
    cap=min(float(area[masks[k]].sum()) for k in ['quad','combined'])
    rank=(p['views']+.125*p['new']+.1*M[:,6]+.01*M[:,5]).float()
    offset=(u['views']+v['views'])*.5+.0625*(u['new']+v['new'])
    harm=p['pre']+.5*(u['pre']+v['pre'])+3*(p['far']+.5*(u['far']+v['far']))
    score=rank+.4*offset-.5*harm
    support=(r['close']+w['close']).float()/(r['hits']+w['hits']).clamp_min(1)
    for k,val in [('trim_area',rank),('score_area',score),('prior_area',support)]:
        masks[k]=order(area,masks['combined'],val.cpu().numpy(),cap)
        assert area[masks[k]].sum()<cap+.01
    assert sorted(masks)==sorted(ARMS)
    rows=[]
    for k,x in masks.items():
        idx=to(np.flatnonzero(x));size=float(area[x].sum())
        fields=dict(unsampled=~seen,conflict=~clean,conflict20=(w['far']+r['far'])>0,
            extra=~four,quad_missing=~old,pixel_missing=~pixel,arc_conflict=p['pre']>0,
            input_close=r['close']+w['close'],hits=p['hits'],new=p['new'],early=p['pre'],early20=p['far'])
        rows.append(dict(scan=n,source=source,arm=k,total=len(x),selected=int(x.sum()),area=size,budget=cap,
                **{name:int(field[idx].sum()) for name,field in fields.items()}))
    stats=[]
    for flag,mask in [('all',torch.ones_like(old)),('old_req',old),('px_req',pixel),('any',q)]:
        for mode,bit in [('kept',four&clean),('overreject',~four&clean),('missed',four&~clean),('both_fail',~four&~clean)]:
            index=mask&bit;stats.append(dict(scan=n,source=source,scope=flag,mode=mode,num=int(index.sum()),
                unsampled=int((index&~seen).sum()),area=float(area[index.cpu().numpy()].sum())))
    return masks,rows,stats
@torch.no_grad()
def run(n,out,src):
    t=time.monotonic();torch.set_num_threads(2);r=folder('R18');d=r/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    files={};rows=[];stats=[];length={}
    for stage in SOURCES:
        m,z,q=candidate(n,stage,src)
        length[stage]=len(m['quad']);name=stage+'.npz'
        io.npz_atomic(d/name,**{k:np.packbits(v) for k,v in m.items()})
        files[name]=io.sha(d/name);rows+=z;stats+=q
        table(d/'choices.csv',rows);table(d/'ablation.csv',stats)
        print('SELECT',n,stage,*[int(m[k].sum()) for k in ['quad','qp','pq','pixel','combined','checked','loose']],round(time.monotonic()-t,1),flush=True)
    for k in ['choices.csv','ablation.csv']:files[k]=io.sha(d/k)
    io.put(d/'sealed.json',dict(scan=n,arms=ARMS,parent=parent(n)[0],length=length,source=io.sha(r/src/d.name/'sealed.json'),
            files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),len(stats),round(time.monotonic()-t,1),flush=True)
def choices(n,stage,source):
    d=folder('R18')/stage/f'scan{n}';a=io.read(d/'sealed.json')
    name=source+'.npz'
    with np.load(io.verified(d/name,a['files'][name])) as q:
        return {k:np.unpackbits(q[k],count=a['length'][source]).astype(bool) for k in a['arms']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    p.add_argument('--out',default='18B2');p.add_argument('--source',default='18B1')
    a=p.parse_args()
    for n in a.scan:run(n,a.out,a.source)
