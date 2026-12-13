"""20D3. Attribution on immutable geometry. No per-ray labels leave this job."""
from .r20_contrast import *
from .r17_direct import score_groups,tri
from .r15_support import loadref,Engine,domain,cKDTree
import open3d as o
CHOICES=[('R20','20B',['x_pair_mix','one']),('R20','20C2',['both']),('R20','20C3',['front_free']),
         ('R19','19E1',['allthree_phase']),('R20','20D2',COMBOS)]
def diagnose(bank,R,X,Y,Z):
    m,S=tri(bank);I=np.flatnonzero(abs(Z-Y)>5.)
    A=S.list_intersections(o.core.Tensor(np.ascontiguousarray(R[I],'f4')),nthreads=2)
    j=A['ray_ids'].numpy().astype('i8');z=A['t_hit'].numpy().astype(float)*1000.
    first=np.full(len(I),np.inf);best=first.copy()
    np.minimum.at(first,j,z);np.minimum.at(best,j,abs(z-Y[I][j]))
    ok=np.isfinite(first)&np.isfinite(Z[I])
    audit=[len(I),len(z),int((np.isfinite(first)!=np.isfinite(Z[I])).sum()),int((abs(first[ok]-Z[I][ok])>.1).sum())]
    Q=S.compute_closest_points(o.core.Tensor(np.ascontiguousarray(X[I]*.001,'f4')),nthreads=2)
    delta=Q['points'].numpy().astype(float)*1000.-X[I];d=R[I,3:].astype(float)
    J=np.linalg.norm(delta,axis=1)
    U=np.linalg.norm(np.cross(d,delta),axis=1)/np.linalg.norm(d,axis=1)
    assert np.all(np.isfinite(J)) and np.all(U<=J+1.e-6)
    def full(x):
        v=np.full(len(Y),np.inf);v[I]=x;return v
    return full(best),full(J),full(U),audit
def rows_for(n,key,R,Y,X,Z,masks,bank):
    best,D,U,audit=diagnose(bank,R,X,Y,Z)
    e=abs(Z-Y);L=np.minimum(e,200.);N=len(L);finite=np.isfinite(Z)
    parts=dict(miss=~finite,early=Z<Y-20.,late=finite&(Z>Y+20.),mid=(e>5.)&(e<=20.),fine=e<=5.)
    assert np.all(np.stack(list(parts.values())).sum(0)==1)
    extra={'bad':e>5.,'severe':e>20.}
    rows=[]
    for group,M in masks.items():
        for cat,mask in {**parts,**extra}.items():
            i=np.flatnonzero(M&mask);w=L[i]/N
            r=dict(scan=n,arm=key,part=group,kind=cat,n=N,m=int(M.sum()),count=len(i),mass=float(w.sum()))
            for t in [1,2,5,10,20]:
                first=best[i]<=t;near=(~first)&(D[i]<=t)
                for s,v in [('layer',first),('near',near),('far',~(first|near)),('side',U[i]<=t)]:
                    r[s+str(t)]=int(v.sum()) if cat!='fine' else 0
                    r['w'+s+str(t)]=float(w[v].sum()) if cat!='fine' else 0.
            rows.append(r)
    c=sum(q['mass'] for q in rows if q['part']=='all' and q['kind'] in parts)
    assert abs(c-L.mean())<1.e-7
    return rows,dict(scan=n,arm=key,L=c,query=audit[0],intersections=audit[1],miss_disagree=audit[2],bad_first=audit[3])
def run(n,out,env='R20',choices=CHOICES):
    torch.set_num_threads(2);t=time.monotonic();d=folder(env)/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    R,Y,weak,_,held=rays(n);Y=Y.astype(float);ref,h=cleanref(n,None);old=ref['x_pair_mix']
    np.testing.assert_array_equal(Y,ref['gt'])
    sets,checks=score_groups(n,R,Y,weak,old)
    obs,plane,cloud,_,sig=loadref(n);X=R[:,:3].astype(float)*1000.+R[:,3:].astype(float)*Y[:,None]
    eng=Engine('cuda',d).fit(cloud);D=eng.kneighbors(X,1,True)[0][:,0]
    err=float(abs(cKDTree(cloud).query(X[::101])[0]-D[::101]).max());assert err<1.e-7
    valid,above=domain(X,obs,plane);obj=valid&above&(D<=5)
    masks=dict(all=sets['all'],object=obj,low=~above,out=above&~valid,off=above&valid&(D>5))
    assert np.all(np.stack(list(masks.values())[1:]).sum(0)==1)
    for k in ['crop_visible','new_visible','full_occ','full_out','uncertain','robust_all3','weak']:
        masks[k]=sets[k];masks['obj_'+k]=obj&sets[k]
    rows=[];hist={};audit=[]
    for source,stage,arms in choices:
        bank=io.read(folder(source)/('6F'+stage)/'frozen.json')[d.name]
        data,hist[stage]=saved(n,source,stage)
        for key in arms:
            Z=old if key=='x_pair_mix' else data[key].cpu().numpy()
            q,a=rows_for(n,key,R,Y,X,Z,masks,bank[key]);rows.extend(q);audit.append(a)
            table(d/'remainder.csv',rows);table(d/'audit.csv',audit)
            print('COST',n,key,round(a['L'],6),a['miss_disagree'],a['bad_first'],round(time.monotonic()-t,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,source=hist,held=held,reference=h,checks=checks,cpu_error=err,truth=sig,
        files={k:io.sha(d/k) for k in ['remainder.csv','audit.csv','knn-cost.json']},
        code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(audit),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='20D3');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)
