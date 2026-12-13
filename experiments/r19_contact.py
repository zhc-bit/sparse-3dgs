"""19D5. Match the direct evaluator at the discrete contact set. No test cameras."""
from .r19_parts import *
ARMS=['allthree_base_none','allthree_trim_full','allthree_buffer_full']
def edge_distance(cam,X,F,ids,uv):
    # Screen distance from the nominal sample to the closest projected edge segment.
    q=project(cam,X[F[ids]].reshape(-1,3),np.arange(len(ids)*3).reshape(-1,3))[:,:,:2]
    v=np.roll(q,1,axis=1)-q;x=uv[:,None]-q
    t=((v*x).sum(2)/np.maximum((v*v).sum(2),1.e-30)).clip(0.,1.)
    return np.linalg.norm(x-t[...,None]*v,axis=2).min(1)
def inspect(n,k,rnd,group,j,i,ids,cam,R,A,Z,I,ps,S,body,extra,index,first,trace):
    u,v=SHIFTS[j];w=(684 if group=='work' else 1600)-int(u>0)
    uv=np.column_stack([ids%w+u,ids//w+v])
    ray=R[ids]
    assert np.array_equal(io.raw_rays(cam,uv),ray)
    f=index[I[ids]];a=A[ids];z=Z[ids]
    parent_z,ii,_=io.cast(ps,ray,2)
    if not np.isfinite(parent_z).all():
        raise ValueError('parent cast changed status when subsetting')
    diff=abs(parent_z*1000.-a)
    disP=edge_distance(cam,*body,ii,uv)
    disQ=edge_distance(cam,*extra,f,uv)
    change=[];front=[];parent=[]
    for dxy in np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])*.001:
        test=io.raw_rays(cam,uv+dxy)
        b,g,_=io.cast(S,test,2);p,t,_=io.cast(ps,test,2)
        change.append((p-b)*1000.>5.)
        front.append(g==I[ids]);parent.append(t==ii)
    stab=np.stack([np.sum(x,axis=0) for x in [change,front,parent]],axis=1)
    for l,t in enumerate(ids):
        trace.append(dict(scan=n,arm=k,iteration=rnd,scale=group,phase=j,cam=i,pixel=int(t),
            u=uv[l,0],v=uv[l,1],face=int(f[l]),child=int(f[l]>=first),parent=int(ii[l]),gap=a[l]-z[l],
            edgeParent=disP[l],edgeNew=disQ[l],error=diff[l],still=int(stab[l,0]),sameNew=int(stab[l,1]),sameParent=int(stab[l,2])))
    q=S.list_intersections(o.core.Tensor(np.ascontiguousarray(ray)),nthreads=2)
    rid=q['ray_ids'].numpy().astype('i8');fid=q['primitive_ids'].numpy().astype('i8')
    ok=q['t_hit'].numpy().astype(float)*1000.<a[rid]-5.
    return np.union1d(f,index[fid[ok]])
def inputs(n,ps):
    data=[]
    for g in SCALES:
        cams=cameras(n,g)
        for j,(u,v) in enumerate(SHIFTS):
            q=grid(g,u,v)
            for i,cam in enumerate(cams):
                R=io.raw_rays(cam,q);z=cast(ps,R)
                data.append((g,j,i,cam,R,z,to(z)))
    return data
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    tail,names,tag,h=recovery(n,src);p=tag['parents']['flat'];body=original(p);ps=tri(p)[1]
    first=len(tail(ARMS[0])[1]);data=inputs(n,ps)
    files={};trace=[];rows=[];masks={}
    for k in ARMS:
        X,F=tail(k);keep=np.ones(len(F),bool)
        for rnd in range(2):
            index=np.flatnonzero(keep);S=geometry(X,F[index]);remove=np.zeros_like(keep)
            off=len(trace)
            for g,j,i,cam,R,a,A in data:
                z,idx,_=io.cast(S,R,2);z*=1000.
                bad=torch.where(A.isfinite()&(to(z)+5.<A))[0].cpu().numpy()
                if len(bad):
                    f=inspect(n,k,rnd,g,j,i,bad,cam,R,a,z,idx,ps,S,body,(X,F),index,first,trace)
                    remove[f]=True
            assert not (remove&~keep).any()
            U=X[F[remove]];area=np.linalg.norm(np.cross(U[:,1]-U[:,0],U[:,2]-U[:,0]),axis=1).sum()*.5e6
            rows.append(dict(scan=n,arm=k,iteration=rnd,before=int(keep.sum()),issues=len(trace)-off,
                 original=int(remove[:first].sum()),children=int(remove[first:].sum()),area=float(area)))
            print('CONTACT',n,k,rnd,len(trace)-off,remove.sum(),area,round(time.monotonic()-t,1),flush=True)
            del S
            if not remove.any():break
            keep&=~remove
        masks[k]=np.packbits(keep)
        table(d/'count.csv',rows)
        if trace:table(d/'events.csv',trace)
    save19(d,'masks.npz',files,**masks)
    for f in ['count.csv','events.csv']:
        if (d/f).exists():files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,arms=ARMS,files=files,code=io.sha(Path(__file__)),
       seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),len(trace),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19D5');p.add_argument('--source',default='19D2')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)
