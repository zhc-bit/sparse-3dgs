"""17B3. First-hit, support and overdraw evaluation of frozen repair masks.
Each source's complete intersection list is reduced for each arm. No fitting.
"""
from .r17_arc import *
from .r7_score import rays
from .r8_blocks import hits
from .r8_recheck import cast
from .r10_strata import classify
import open3d as o

def scene(x,f):
    r=o.t.geometry.RaycastingScene(nthreads=2)
    r.add_triangles(o.core.Tensor(np.ascontiguousarray(x,np.float32)),o.core.Tensor(np.ascontiguousarray(f,np.uint32)))
    return r
def select(n,source='17B2'):
    d=folder('R17')/source/f'scan{n}'
    a=io.read(d/'sealed.json')
    nfaces=sum(q['faces'] for q in a['splits'])
    with np.load(io.verified(d/'masks.npz',a['files']['masks.npz'])) as m:
        masks={k:np.unpackbits(m[k],count=nfaces).astype(bool) for k in a['arms']}
    return d,a,masks
def evidence(n,source):
    d=folder('R17')/'17B1'/f'scan{n}'
    tag=io.read(io.verified(d/'sealed.json',source))
    with np.load(io.verified(d/'poses.npz',tag['files']['poses.npz'])) as c:
        uv=np.indices((H,W))[::-1].reshape(2,-1).T
        R=np.concatenate([io.raw_rays(dict(w2c=c['E'][i],K=c['K'][i]),uv) for i in range(3)])
        Z=c['depth'][:3].reshape(-1).astype(float)*1000.
    return R,Z
def references(n,par):
    k=f'scan{n}';root=folder('R11')
    lock=root/'6F11C2'/'frozen.json';old=root/'11C2'/k/'eval'
    doc=io.read(old/'complete.json')
    assert io.sha(lock)==doc['bank']
    if par is not None:assert io.read(lock)[k]['x_pair_mix']==par
    with np.load(io.verified(old/'all.npz',doc['arrays'])) as p:
        return {s:p[s] for s in ['x_pair_mix','x_raw_one','gt','weak']},doc['arrays']

def report(n,values,ref,Y,weak,inputz,mass,regions):
    Z=ref['x_pair_mix'];N=len(Y);old=abs(Z-Y);base=np.minimum(old,200)
    rows=[];splits=[]
    for arm,pred in values.items():
        x=pred[:N];face=pred[N:]
        t=np.minimum(Z,x);e=abs(t-Y);g=base-np.minimum(e,200)
        mask=(~np.isfinite(Z))&np.isfinite(t)
        assert not np.isnan(t).any() and np.isfinite(g).all()
        q=np.isfinite(inputz);f=face<inputz-5
        harm=(old<=20)&(e>20);rescue=(old>20)&(e<=20)
        row=dict(scan=n,arm=arm,n=N,area=float(mass[arm]),cost=float(base.mean()),L=float(np.minimum(e,200).mean()),
           gain=float(g.mean()),weak=float(g[weak].mean()),hurt=int(harm.sum()),rescue=int(rescue.sum()),
           hurt5=int(((old<=5)&(e>5)).sum()),save5=int(((old>5)&(e<=5)).sum()),changed=int((x<Z).sum()),
           filled=int(mask.sum()),goodfill=int((mask&(e<=20)).sum()),badfill=int((mask&(e>20)).sum()),
           trained=int((q&f).sum()),trained20=int((q&(face<inputz-20)).sum()),train_fill=int((~q&np.isfinite(face)).sum()),
           H=float(harm.mean()),rawH=float(((abs(ref['x_raw_one']-Y)<=20)&(e>20)).mean()))
        rows.append(row)
        for k,part in regions.items():
            splits.append(dict(scan=n,arm=arm,part=k,total=N,count=int(part.sum()),cost=float(base[part].sum()/N),
               gain=float(g[part].sum()/N),gross=float(g[part].clip(0).sum()/N),loss=float((-g[part]).clip(0).sum()/N),
               hurt=int(harm[part].sum()),rescue=int(rescue[part].sum()),fill=int(mask[part].sum())))
    return rows,splits
@torch.no_grad()
def run(n,source='17B2',destination='17B3'):
    t0=time.monotonic();torch.set_num_threads(2)
    root=folder('R17');d=root/destination/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    src,tag,M=select(n,source)
    train,inputz=evidence(n,tag['source']);ref,sha=references(n,tag['parent'])
    test,Y,weak,_,held=rays(n)
    np.testing.assert_array_equal(Y,ref['gt']);np.testing.assert_array_equal(weak,ref['weak'])
    R=np.vstack([test,train]);N=len(R)
    xyz=test[:,:3]+test[:,3:]*Y[:,None]*.001
    groups,checks=classify(n,xyz)
    for k in ['x_pair_mix','x_raw_one']:
        ref[k]=np.where(np.isfinite(ref[k]),ref[k],np.inf)
    Z=ref['x_pair_mix']
    sets={k:groups[k] for k in ['all','crop_visible','new_visible','full_occ','uncertain','full_out','robust_all3']}
    sets.update(missed=~np.isfinite(Z),late=np.isfinite(Z)&(Z>Y+20),correct=abs(Z-Y)<=20,weak=weak)
    assert not np.isnan(Z).any()
    mass={k:0. for k in ['parent',*M]}
    buffers={k:torch.full((N,),torch.inf,dtype=torch.float64,device='cuda') for k in mass}
    start=0;log=[]
    for q in tag['splits']:
        label=q['name'];fn=label+'.npz'
        with np.load(io.verified(src/fn,tag['files'][fn])) as a:
            x=a['X'];f=a['F'];area=a['area']
        assert len(f)==q['faces']
        S=scene(x,f);r,ids,z=hits(S,R)
        rid=to(r);zz=to(z);ix=to(ids)
        sl=slice(start,start+len(f));start=sl.stop
        for key,mask in M.items():
            sel=mask[sl]
            mass[key]+=float(area[sel].sum())
            take=to(sel)[ix]
            buffers[key].scatter_reduce_(0,rid[take],zz[take],'amin',include_self=True)
        # Direct first intersections of both dense and sparse candidates on an independent subset.
        sub=np.arange(0,N,127)
        for key in ['union','cautious']:
            if key not in M:continue
            sel=M[key][sl]
            if not sel.any():continue
            testS=S if sel.all() else scene(x,f[sel])
            expect=cast(testS,R[sub])[0]
            alt=np.full(N,np.inf);a=sel[ids];np.minimum.at(alt,r[a],z[a]);alt=alt[sub]
            changed=int((np.isfinite(expect)!=np.isfinite(alt)).sum())
            finite=np.isfinite(expect)&np.isfinite(alt)
            err=abs(expect[finite]-alt[finite])
            outliers=int((err>.1).sum())
            log.append(dict(scan=n,source=label,arm=key,count=len(sub),mismatch=changed,outliers=outliers,max_abs=float(err.max(initial=0.))))
            del testS
        del S
        print('BLOCK',n,label,len(z),round(time.monotonic()-t0,2),flush=True)
        table(d/'validation.csv',log)
    assert all(len(m)==start for m in M.values())
    values={k:q.cpu().numpy() for k,q in buffers.items()}
    results,parts=report(n,values,ref,Y.astype(float),weak,inputz,mass,sets)
    table(d/'metrics.csv',results);table(d/'regions.csv',parts)
    vfile=d/'hits.npz'
    io.npz_atomic(vfile,**{k:q[:len(Y)] for k,q in values.items()})
    for a in results:print('METRIC',n,a['arm'],*[round(a[k],6) for k in ['L','gain','hurt','rescue','filled','goodfill','trained20']],flush=True)
    checks0=sum(a['mismatch']+a['outliers'] for a in log)
    files={k:io.sha(d/k) for k in ['validation.csv','metrics.csv','regions.csv','hits.npz']}
    io.put(d/'sealed.json',dict(scan=n,source=io.sha(src/'sealed.json'),code=io.sha(Path(__file__)),files=files,
              reference=sha,rays=held,full=checks,crosscheck=checks0,seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,checks0,round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',nargs='+',choices=NS,required=True,type=int)
    a.add_argument('--source',default='17B2');a.add_argument('--out',default='17B3')
    args=a.parse_args()
    for n in args.scan:run(n,args.source,args.out)
