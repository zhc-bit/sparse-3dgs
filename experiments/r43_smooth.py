"""R43D camera-path consistency on generated *camera poses*, with no generated
image content. Both paths use only the source matrices and frozen fields.
"""
import argparse,math,os,time
import torch,numpy as np
from . import r43_record as rec,r43_submit as sub,r43_points as sh

def pose(k0,e0,k1,e1,t):
    if t==0:return k0.copy(),e0.copy()
    if t==1:return k1.copy(),e1.copy()
    assert 0<t<1
    A,B=e0[:3,:3].astype('f8'),e1[:3,:3].astype('f8')
    assert np.max(abs(A@A.T-np.eye(3)))<1.e-4 and np.max(abs(B@B.T-np.eye(3)))<1.e-4
    U,D,V=np.linalg.svd(B@A.T);G=U@V
    assert np.linalg.det(G)>.999
    S=.5*(G-G.T)
    s=float(np.linalg.norm(S)/np.sqrt(2.));c=(np.trace(G)-1.)*.5
    angle=math.atan2(s,c)
    assert 0<=angle<math.pi*.95
    if s>1.e-12:
        J=S/s
        H=np.eye(3)+np.sin(t*angle)*J+(1.-np.cos(t*angle))*J@J
    else:H=np.eye(3)
    E=np.eye(4);E[:3,:3]=H@A
    center=-(1-t)*e0[:3,3]@A-t*e1[:3,3]@B
    E[:3,3]=-E[:3,:3]@center
    return (1.-t)*k0+t*k1,E
def trajectories(K,E):
    assert len(K)==len(E)==3
    return [[pose(K[j],E[j],K[j+1],E[j+1],i/16.) for i in range(17)] for j in (0,1)]
def lift(z,k,e):
    y,x=torch.where(z>.01)
    v=torch.stack((x,y,torch.ones_like(x)),1).to(k)
    X=((v@torch.linalg.inv(k).T)*z[y,x,None]-e[:3,3])@e[:3,:3]
    return y,x,X
def map_to(world,ids,f):
    K,E,img=f
    X=world@E[:3,:3].T+E[:3,3]
    p=X@K.T;z=X[:,2];h,w=img['z'].shape
    x,y=torch.round(p[:,:2]/p[:,2:3].clamp_min(.01)).long().T
    valid=(z>.01)&(x>=0)&(x<w)&(y>=0)&(y<h)
    x=x.clamp(0,w-1);y=y.clamp(0,h-1)
    valid&=(ids>=0)&(img['id'][y,x]==ids)&((img['z'][y,x]-z).abs()<=.001)
    return valid,y,x
def correspond(frames):
    a,b,c=frames
    K,E,m=b;yt,xt,P=lift(m['z'],K,E)
    ids=m['id'][yt,xt]
    u,ya,xa=map_to(P,ids,a);v,yc,xc=map_to(P,ids,c)
    ok=u&v
    at=[(y[ok],x[ok]) for y,x in [(ya,xa),(yt,xt),(yc,xc)]]
    return len(ids),at
def metric(images,at):
    x,y,z=[a[j,i] for a,(j,i) in zip(images,at)]
    err=(x-2*y+z).abs().mean(-1);n=err.numel()
    return dict(stable=n,total=float(err.double().sum()),above2=int((err>2/255).sum()),
                above8=int((err>8/255).sum()),mean=float(err.double().mean()) if n else None)
def check():
    K=np.array([[50.,0,5.],[0,50.,4.],[0,0,1.]])
    E=np.eye(4);M=E.copy();M[0,3]=-.04
    k,e=pose(K,E,K,M,.5)
    np.testing.assert_allclose(e[0,3],-.02)
    rot=np.eye(4);rot[:2,:2]=[[0,-1],[1,0]]
    for t in (0,.25,.5,.75,1):
        _,R=pose(K,E,K,rot,t)
        np.testing.assert_allclose(R[:3,:3]@R[:3,:3].T,np.eye(3),atol=1e-10)
        np.testing.assert_allclose(R[1,0],math.sin(t*math.pi/2),atol=1e-10)
    group=[];rgbs=[]
    for j in range(3):
        k,e=pose(K,E,K,M,j/2)
        ids=torch.arange(12*9).reshape(9,12)[:,j:j+10]
        group.append((torch.tensor(k),torch.tensor(e),dict(id=ids,z=torch.ones(9,10))))
        rgbs.append((ids.float()/120.)[...,None].expand(-1,-1,3))
    n,obs=correspond(group);r=metric(rgbs,obs)
    assert n==90 and r['stable']==72 and r['total']==0
    group[2][2]['z'][2,3]=1.002;group[0][2]['id'][7,4]=-1
    _,obs=correspond(group);r=metric(rgbs,obs)
    assert r['stable']==70
    rgbs[1]=rgbs[1]+.05
    a=metric(rgbs,obs)
    assert abs(a['mean']-.10)<1e-6 and a['above8']==70
    print('SMOOTH_FIXTURE43',n,r['stable'],a['mean'])
def location(tag,n,key):return rec.path('43Dpath-'+tag,n,key)
def compress(rows):
    s=sum(q['stable'] for q in rows);n=sum(q['middle'] for q in rows)
    return dict(total_pairs=len(rows),empty=sum(q['stable']==0 for q in rows),middle=n,stable=s,
        fraction=s/n if n else None,mean=sum(q['total'] for q in rows)/s if s else None,
        above2=sum(q['above2'] for q in rows)/s if s else None,above8=sum(q['above8'] for q in rows)/s if s else None)
@torch.no_grad()
def run(n,book,keys):
    from .r32_motion import T,precise
    from . import r42_serve as renderer
    precise();torch.cuda.reset_peak_memory_stats()
    tag=book['request']['tag'];a=book['request']['arm']
    parent,info=rec.parent(n,a)
    with np.load(rec.match(parent/'median.npz',info['files']['median.npz']),allow_pickle=False) as f:
        K,E=f['K'],f['E']
    scenes=book['scenes'][str(n)]
    candidates=scenes['candidates']
    orig,base,obs=sub.reference(book,n)
    frames=trajectories(K,E)
    proof=rec.metadata(__file__,sh.__file__,sub.__file__,renderer.__file__)
    for key in ['Parent',*(keys or list(candidates))]:
        d=location(tag,n,key);t0=time.monotonic()
        q=dict(tag=tag,scan=n,arm=key,book=book['stamp'],base=a,step_count=16,eps_mm=1.,
               camera=info['files']['median.npz'],**proof)
        if (d/'verified.json').exists():
            rec.verify(d,q);print('REUSE43',n,key,'path');continue
        rec.put(d/'request.json',q)
        obj=base if key=='Parent' else sub.candidate(candidates[key],orig,obs)
        zfixed=key=='Parent' or candidates[key]['mode']!='full'
        rows=[];hashes=[]
        for j,line in enumerate(frames):
            queue=[]
            for p,(k,e) in enumerate(line):
                y=renderer.capture(lambda:sh.rays(obj,k,e,504,672),504,672,len(obj['xyz']))
                hashes.append(dict(segment=j,step=p,**{k1:sub.tensor_sha(y[k1]) for k1 in ('z','id','alpha','rgb')}))
                queue.append((T(k,torch.float64),T(e,torch.float64),y))
                if len(queue)==3:
                    nmid,at=correspond(queue)
                    value=metric([f[2]['rgb'].clamp(0,1) for f in queue],at)
                    rows.append(dict(scan=n,arm=key,segment=j,frame=p-1,middle=nmid,**value))
                    queue.pop(0)
        assert len(rows)==30 and len(hashes)==34
        geometry=[{k:z[k] for k in ('id','z','alpha')} for z in hashes]
        if key!='Parent' and zfixed:
            assert geometry==rec.read(location(tag,n,'Parent')/'verified.json')['geometry']
        stats=compress(rows);sep=[compress([r for r in rows if r['segment']==j]) for j in range(2)]
        rec.table(d/'metrics.csv',rows);rec.table(d/'hashes.csv',hashes)
        rec.seal(d,q,[d/'metrics.csv',d/'hashes.csv',d/'request.json'],geometry=geometry,
           summary=stats,segments=sep,seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated())
        rec.verify(d,q)
        print('PATH43',n,key,stats['stable'],stats['fraction'],stats['mean'],stats['empty'],flush=True)
        del obj
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true');p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--tag');p.add_argument('--arms',nargs='+')
    args=p.parse_args();check()
    if not args.check:
        assert args.tag and args.scan
        book=sub.book_read(args.tag)
        for n in args.scan:run(n,book,args.arms)
