"""R34K. Only the integer final budgets of the official models enter this reconstruction.
Store an independently renderable field. Cameras and labels are excluded from the field.
"""
from .r34_scene import *
from . import r34_points as pts
from .r33_adapt import axes_digest

def indices(n,h,b,K,method,seed=34070):
    num=h*b;N=num*3;order=[]
    if not 3<=K<=N:raise ValueError((n,K,N))
    if method=='random':
        rng=np.random.default_rng(seed+n)
        return np.sort(rng.choice(N,K,replace=False))
    assert method=='strat'
    # Bit-reversed 2D interleaving. Every 2x2 block comes before a second visit
    # to another such block. Vary phase across different physical source cameras.
    y,x=np.mgrid[:h,:b]
    for j in range(3):
        count=(K+2-j)//3
        rank=np.zeros_like(y)
        for q in range(max(b,h).bit_length()):
            z=((x>>q)&1)^((j>>1)&1);v=((y>>q)&1)^(j&1)
            rank=rank*4+2*(v^z)+v
        take=np.argpartition(rank.ravel(),count-1)[:count]+num*j
        order.append(np.sort(take))
    idx=np.concatenate(order)
    assert len(idx)==K and np.min(np.diff(idx))>0
    return idx
def package(M):
    H=M['parent'];X,Q,S=H['base'][:3]
    data=dict(xyz=arr(X),quat=arr(Q),scale=arr(S),reference=arr(H['reference']),
        axis=arr(H['a'].T.contiguous()),color=arr(M['c']),coeff=arr(M['b']),origin=arr(M['origin']))
    pts.inspect_arrays(data)
    return data
def unpack(a):
    g=(a['xyz'],a['quat'],a['scale'],a['color'],a['axis'][:,1:].contiguous())
    return light(make(g,a['reference'],a['axis'].T.contiguous(),a['color']),a['color'],a['coeff'],a['origin'])
def restore(n,tag,k):
    d,q,h=receipt(n,tag)
    assert q['type']=='packed'
    blob=pts.read(sealed(n,tag,k+'.npz'));assert len(blob['xyz'])==q['states'][k]['count']
    # All camera-dependent quantities are recovered from this one archive.
    return None,unpack(pts.cuda(blob)),None
def verify_export(n,key,d,files,M,w,rows):
    a=package(M);archive(d,files,key,**a)
    f=io.verified(d/(key+'.npz'),files[key+'.npz'])
    b0=pts.read(f);assert all(np.array_equal(a[j],b0[j]) for j in a)
    a1=pts.cuda(b0);m=unpack(a1)
    h,b=w['z'].shape[-2:]
    for i,(k,v) in enumerate(zip(w['K'],w['E'])):
        st=time.monotonic();cam=calibration(k,v,h,b)
        A=query(cam,M);B=query(cam,m)
        assert all(torch.equal(x,y) for x,y in zip(A,B))
        image=render(cam,*A);torch.cuda.synchronize()
        t=time.monotonic();r=pts.rays(a1,k,v,h,b);torch.cuda.synchronize()
        dt=1000*(time.monotonic()-t)
        expected={'rgb':image['rgb'],'z':depth32(image),'alpha':image['alpha']}
        err={k:float((v-expected[k]).abs().max()) for k,v in r.items()}
        assert max(err.values())==0.,err
        rows.append(dict(scan=n,arm=key,camera=i,infer_ms=dt,**err))
    return dict(count=len(a['xyz']),nbytes=f.stat().st_size,raw=sum(q.nbytes for q in a.values()),
                digest=signature(M),sha=files[key+'.npz'])
def fit(n,w,G,idx,F,q,e,views,key,tr,paint,check):
    keep=G[0].new_zeros(len(G[0]));keep[idx]=1.
    x=seed34(G[0]);gate,best=impose(e,q,x,len(idx),n,key,tr,steps=48,forced=keep,accelerate=True)
    assert torch.equal(gate[2],keep)
    H=subset34(G,idx);axis=gate[:2,idx].contiguous()
    P=make(H,F[idx],axis,H[3])
    for view in q:check.append(verify_gate(e,n,key,P,axis,view,gate))
    c,b,o,it=radiance(n,key,prepare_light(views,P,'both'),H[3],24,.035,True,paint)
    return light(P,c,b,o),best,it
@torch.no_grad()
def measure(n,tag,base,photo,official,lock,keys):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    verify_stack(n,lock)
    if (scene(n,tag)/'sealed.json').exists():
        d,q,h=receipt(n,tag);assert q['lock']==lock and q['arms']==keys
        for k,v in q['files'].items():io.verified(d/k,v)
        return
    d=out(n,tag);files={};e=engine34(d);tests=test_device(e)
    audit=receipt(n,official)[1]
    target={a:int(audit['models'][b]['count']) for a,b in [('N','native'),('S','shared_native')]}
    print('BUDGET',n,target,flush=True)
    w,H,ids=optical_field(n,base);views,pixels=capture(n,w)
    assert pixels==receipt(n,source(n,base)[0])[1]['pixels']
    Y,mask=construct(n,photo,None)[-2]['combined']
    h,b=w['z'].shape[-2:];bank=[];T0=len(H[0])
    rows=[];checks=[];trace=[];paint=[];source_rows=[];exp=[];states={}
    archive(d,files,'camera',K=w['K'][0],w2c=w['E'][0],hw=np.array([h,b]))
    for prefix,K in target.items():
        use=[j for j in keys if j.startswith(prefix)]
        if not use:continue
        ratio=K/T0
        assert .06<ratio<=1.
        tk=time.monotonic();G=(*H[:2],H[2]/math.sqrt(ratio),*H[3:])
        F=reference_cam(w,G)
        bank=assemble(e,n,w,G,Y,mask,(1,-3,3))
        mix_mats(w,G,F,bank)
        for r in bank:r['mix']=r['mix'].contiguous()
        setup=time.monotonic()-tk
        for key in use:
            tic=time.monotonic();idx=T(indices(n,h,b,K,key[1:]),torch.long)
            assert len(idx)==K
            M,cost,it=fit(n,w,G,idx,F,bank,e,views,key,trace,paint,checks)
            c0=checks[-len(bank):]
            rate=dict(scan=n,arm=key,points=K,fraction=ratio,optical=cost,iteration=it,
                setup=setup,fit_s=time.monotonic()-tic,
                **{f:sum(v[f] for v in c0) for f in ['violation','leak','correct','hit']})
            source_rows+=replay_cam(w,M,ids[idx],n,key)[0]
            states[key]=verify_export(n,key,d,files,M,w,exp);assert states[key]['count']==K
            rows.append(dict(**rate,disk=states[key]['nbytes'],raw=states[key]['raw']))
            for name,r0 in [('rates',rows),('checks',checks),('trace',trace),('color',paint),
                            ('source',source_rows),('probe',exp)]:table(d/(name+'.csv'),r0)
            print('MATCH',n,key,K,rate['violation'],rate['leak'],states[key]['nbytes'],round(time.monotonic()-t,2),flush=True)
        del bank
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,type='packed',parent=base,lock=lock,photo=photo,official=official,arms=keys,states=states,
       budget=target,tests=tests,codec=io.sha(Path(pts.__file__)),violations=sum(v['violation']+v['leak'] for v in rows),
       seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True);p.add_argument('--photo',required=True)
    p.add_argument('--official',required=True);p.add_argument('--arms',nargs='+',required=True);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns) and set(a.arms)<={'Nstrat','Nrandom','Sstrat','Srandom'}
    lock={s:freeze(s,ns) for s in (a.src,a.photo,a.official)}
    for n in a.scan:measure(n,a.out,a.src,a.photo,a.official,lock,a.arms)
