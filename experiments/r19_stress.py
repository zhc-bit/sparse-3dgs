"""19C3. Fixed prediction replay on held-out subpixel phases of the input cameras.
Compare indexed minimum rays with re-built representative selection BVHs.
"""
from .r19_select import *
PHASES=[(.25,.75),(.75,.25),(.17,.39),(.63,.89)]
VALIDATE='combined_raw combined_phase combined_cont combined_matchphase combined_matchcont combined_meet allthree_cont quad_cont'.split()
COLS='hit new early early5 early20 early50 close late gain risk50'.split()
def verify(fresh,R,b,ref):
    ids=np.arange(0,len(b),193)
    risky=np.flatnonzero(np.isfinite(ref)&(b+5.<ref))
    if len(risky) and len(risky)<500:ids=np.union1d(ids,risky)
    exact=cast(fresh,R[ids]);x=b[ids];good=np.isfinite(exact)&np.isfinite(x)
    delta=np.abs(x[good]-exact[good])
    return np.array([len(ids),int((np.isfinite(x)!=np.isfinite(exact)).sum()),int((delta>.1).sum())])
@torch.no_grad()
def run(n,src,out):
    t=time.monotonic();torch.set_num_threads(2)
    d=folder('R19')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    v,M,tag,h=masks19(n,src)
    keys=list(M['pair']);idx=[keys.index(k) for k in VALIDATE]
    assert keys==list(M['flat'])
    X,F=v['X'],v['F'];S=geometry(X,F)
    bank={k:tri(tag['parents'][k])[1] for k in PARENTS}
    select={k:to(np.stack([M[k][key] for key in keys],1)) for k in PARENTS}
    fresh={k:{i:geometry(*compact(X,F[M[k][keys[i]]])) for i in idx} for k in PARENTS}
    rows=[];samples=[]
    for phase,(du,dv) in enumerate(PHASES):
        uv=grid('native',du,dv)
        for cam,source in enumerate(cameras(n,'native')):
            total={k:torch.zeros((len(keys),len(COLS)),dtype=torch.float64,device='cuda') for k in PARENTS}
            valid={k:0 for k in PARENTS};check={(k,i):np.zeros(3,dtype='i8') for k in PARENTS for i in idx}
            count=0
            for start in range(0,len(uv),200000):
                R=io.raw_rays(source,uv[start:start+200000]);m=len(R);count+=m
                u=S.list_intersections(o.core.Tensor(R),nthreads=2)
                ray=to(u['ray_ids'].numpy().astype('i8'))
                face=to(u['primitive_ids'].numpy().astype('i8'))
                z=to(u['t_hit'].numpy()).double().mul_(1000.)
                assert z.isfinite().all() and (z>0).all()
                for k in PARENTS:
                    root=cast(bank[k],R);valid[k]+=int(np.isfinite(root).sum())
                    A=to(root).view(-1,1)
                    B=A.new_full((m,len(keys)),torch.inf)
                    B.scatter_reduce_(0,ray[:,None].expand(-1,len(keys)),torch.where(select[k][face],z[:,None],torch.inf),reduce='amin')
                    hit=B.isfinite();good=A.isfinite()&hit
                    gap=torch.where(good,A-B,0.)
                    for i0,w in enumerate([hit,~A.isfinite()&hit,gap>.25,gap>5.,gap>20.,gap>50.,
                                 good&(gap.abs()<=5.),gap< -5.,gap.clamp(0.,200.),gap.clamp(0.,50.)]):
                        total[k][:,i0]+=w.sum(0,dtype=torch.float64)
                    part=B[:,idx].contiguous().cpu().numpy()
                    for l,i in enumerate(idx):check[k,i]+=verify(fresh[k][i],R,part[:,l],root)
                    del B,hit,good,gap
                del u,ray,face,z
            for k in PARENTS:
                a=total[k].cpu().numpy()
                for i,key in enumerate(keys):
                    row=dict(scan=n,parent=k,phase_id=phase,du=du,dv=dv,cam=cam,arm=key,n=count,valid=valid[k])
                    row.update({x:float(y) if x in ['gain','risk50'] else int(y) for x,y in zip(COLS,a[i])})
                    rows.append(row)
                for i in idx:
                    num,stat,err=check[k,i]
                    samples.append(dict(scan=n,parent=k,phase_id=phase,cam=cam,arm=keys[i],n=num,status=stat,wrong=err))
            table(d/'stress.csv',rows);table(d/'verify.csv',samples)
            print('PHASE',n,phase,cam,count,sum(x['wrong']+x['status'] for x in samples),
                  *[int(a[keys.index('combined_'+x),3]) for x in ['raw','phase','cont']],round(time.monotonic()-t,1),flush=True)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,phases=PHASES,tests=VALIDATE,files={k:io.sha(d/k) for k in ['stress.csv','verify.csv']},
       code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),len(samples),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19C3');p.add_argument('--source',default='19C1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
