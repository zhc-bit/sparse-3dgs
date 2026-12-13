"""Post-freeze audit of proximity to actual open edges on each immutable mesh."""
from .r21_sample import *
from .r21_topology import topology,test_topology
from .r15_support import loadref,Engine,domain,cKDTree
from .r17_direct import score_groups
from .r20_graph import dot,unit,normal
import open3d as o
def near_open(T,F,edge,rim,ray,X,scene):
    q=scene.compute_closest_points(o.core.Tensor(np.ascontiguousarray(X*.001,'f4')),nthreads=2)
    idx=to(q['primitive_ids'].numpy().astype('i8'));P=to(q['points'].numpy()).double()*1000.
    a=T[F[idx]];b=a.roll(-1,1);v=b-a
    w=P[:,None,:]-a
    u=dot(v,w)/dot(v,v).clamp_min(1.e-15);p=w-u.clamp(0,1)[:,:,None]*v
    norm=lambda x:torch.linalg.norm(x,dim=-1)
    e=edge[idx];dist=norm(p);gap=norm(P-to(X));w0=norm(w)
    cos=dot(normal(a),unit(to(ray[:,3:]).double())).abs()
    direct=((dist<=.001)&e).any(1)
    vertex=((w0<=.001)&rim[F[idx]]).any(1)
    corner=~direct&vertex;near=direct|vertex;touch=e.any(1)
    assert bool((gap.isfinite()&cos.isfinite()).all())
    return dict(face=idx,gap=gap,touch=touch,direct=direct,corner=corner,open=near,adjacent=touch&~near,
                graze=cos<=.25,flat=cos>.25,in_graze=~near&(cos<=.25),interior=~near&(cos>.25))
def inspect(n,key,S,m,R,Y,Z,sets,obj,sample,M,M0):
    T=to(np.asarray(m.vertices)).double()*1000.;F=to(np.asarray(m.triangles)).long()
    edge,rim,extra=topology(F,len(T));N=len(Y)
    err=abs(Z-Y);bad=err>5.;idx=np.flatnonzero(bad);Y=Y[idx];Z=Z[idx];E=to(err[idx]);L=E.clamp_max(200.)/N
    X=R[idx,:3].astype(float)*1000.+R[idx,3:].astype(float)*Y[:,None]
    diag=near_open(T,F,edge,rim,R[idx],X,S)
    dd=diag.pop('gap');f=diag.pop('face');A=f<M;B=(f>=M)&(f<M0);C=f>=M0
    features=dict(**diag,center=A,prior_tail=B,addition=C,center_open=A&diag['open'],center_graze=A&diag['in_graze'],
             tail_open=B&diag['open'],add_open=C&diag['open'],near1=dd<=1.,near2=dd<=2.)
    groups=dict(all=np.ones(len(obj),bool),object=obj,background=~obj,visible=obj&sets['crop_visible'],hidden=obj&sets['robust_all3'])
    kinds=dict(miss=to(~np.isfinite(Z)),early=to(Z<Y-20.),late=to(np.isfinite(Z)&(Z>Y+20.)),mid=E<=20.,severe=E>20.,missing=to(Z>Y+20.))
    rows=[]
    for part,mask in groups.items():
        p=to(mask[idx]);count=int(mask.sum())
        for k,h in kinds.items():
            for thresh in [2.,5.,10.,1.e6]:
                w=p&h&(dd<=thresh)
                r=dict(scan=n,arm=key,sample=sample,part=part,kind=k,thresh=int(thresh),n=N,m=count,rays=int(w.sum()),mass=float(L[w].sum()))
                for name,v in features.items():
                    a=w&v;r[name]=int(a.sum());r['w_'+name]=float(L[a].sum())
                assert r['rays']==r['open']+r['in_graze']+r['interior']==r['center']+r['prior_tail']+r['addition']
                rows.append(r)
    return rows,dict(scan=n,arm=key,sample=sample,faces=len(F),open_edges=int(edge.sum()),open_vertices=int(rim.sum()),
                       nonmanifold_excess=extra,N=N,errors=len(E))
@torch.no_grad()
def run(n,out):
    test_topology();torch.set_num_threads(2);t=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    root=folder('R20');a=io.read(root/'20C1'/d.name/'sealed.json');M=a['faces']
    M0=io.read(root/'6F20B/frozen.json')[d.name]['x_pair_mix']['faces'];assert M<M0
    R0,y,weak,_,h0=rays(n);Y=y.astype(float);ref,sha=cleanref(n,None);obs,plane,cloud,_,sig=loadref(n)
    eng=Engine('cuda',d).fit(cloud);cpu=cKDTree(cloud)
    R1=np.concatenate([grids(n,j)[0]['exact'][0] for j in HELD])
    rows=[];audit=[];truth={};hist={};banks={};checks={}
    for sample,R in [('old',R0),('exact',R1)]:
        X=R[:,:3].astype(float)*1000.+R[:,3:].astype(float)*Y[:,None]
        D=eng.kneighbors(X,1,True)[0][:,0];err=float(abs(cpu.query(X[::101])[0]-D[::101]).max());assert err<1.e-7
        valid,above=domain(X,obs,plane);obj=valid&above&(D<=5.)
        sets,checks[sample]=score_groups(n,R,Y,weak,ref['x_pair_mix'])
        truth[sample]=dict(obj=int(obj.sum()),cpu_error=err)
        for env,stage,key in OLD:
            p=folder(env)/('6F'+stage)/'frozen.json';b=io.read(p)[d.name][key];banks[key]=[io.sha(p),b['sha']]
            m,S=tri(b);Z=cast(S,R);data,hist[stage]=saved(n,env,stage)
            if sample=='old':np.testing.assert_array_equal(Z,ref[key] if key=='x_pair_mix' else data[key].cpu().numpy())
            q,v=inspect(n,key,S,m,R,Y,Z,sets,obj,sample,M,M0);rows.extend(q);audit.append(v)
            table(d/'edges.csv',rows);table(d/'mesh.csv',audit);del m,S
            print('OPEN',n,sample,key,v['open_edges'],v['errors'],round(time.monotonic()-t,1),flush=True)
    io.put(d/'sealed.json',dict(scan=n,source=hist,banks=banks,held=h0,checks=checks,truth=truth,reference=sha,scan_hash=sig,
         files={k:io.sha(d/k) for k in ['edges.csv','mesh.csv','knn-cost.json']},code=io.sha(Path(__file__)),
         topology=io.sha(Path(__file__).with_name('r21_topology.py')),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(audit),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='21A2');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)
