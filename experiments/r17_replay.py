"""17F Input-only numerical replay. All depths in mm; separate missed hits from advances."""
from .r17_evaluate import *
from .r17_export import ARMS
from .r9_connect import compact

def depths(S,R):
    z=cast(S,R)[0];return np.where(np.isfinite(z),z,np.inf)
def diff(a,b,eps=.1):
    x=np.isfinite(a);y=np.isfinite(b)
    return (x!=y)|(x&y&((a+eps<b)|(b+eps<a)))
def cmp(n,key,kind,a,b):
    x=np.isfinite(a);y=np.isfinite(b);both=x&y
    return dict(scan=n,arm=key,pair=kind,count=len(a),lost=int((x&~y).sum()),
        new=int((y&~x).sum()),different=int(diff(a,b).sum()),
        early5=int((both&(b+5<a)).sum()),early20=int((both&(b+20<a)).sum()),
        late5=int((both&(a+5<b)).sum()),late20=int((both&(a+20<b)).sum()))
def uv_rays(c,uv):
    xy=to(np.column_stack((uv,np.ones(len(uv)))))
    A=[]
    for cam in c:
        E=to(cam['w2c']);K=to(cam['K'])
        v=xy@torch.linalg.inv(K).T@E[:3,:3];o=-E[:3,:3].T@E[:3,3]
        A.append(torch.cat((o.expand_as(v),v),1).float().cpu().numpy())
    return np.vstack(A)
def neighbors(c,index):
    v=index//(H*W);xy=np.stack((index%W,(index//W)%H),axis=1)
    offsets=np.array([[1,0],[-1,0],[0,1],[0,-1]])*.001
    return np.vstack([io.raw_rays(cam,(xy[v==j,None]+offsets).reshape(-1,2)) for j,cam in enumerate(c)])
@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    root=folder('R17');d=root/'17F'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=root/'17B1'/d.name;tag=io.read(b/'sealed.json')
    R,Z=evidence(n,io.sha(b/'sealed.json'));Z=np.where(np.isfinite(Z),Z,np.inf)
    with np.load(io.verified(b/'poses.npz',tag['files']['poses.npz'])) as z:
        c=[dict(K=z['K'][i],w2c=z['E'][i]) for i in range(3)]
    xy=np.indices((H,W))[::-1].reshape(2,-1).T
    A=uv_rays(c,xy)
    bankpath=root/'6F17D3'/'frozen.json';bank=io.read(bankpath)[d.name]
    assert bank['x_pair_mix']==tag['parent']
    m,P=tri(bank['x_pair_mix']);X=np.asarray(m.vertices).copy();F=np.asarray(m.triangles).copy()
    ref=depths(P,R);again=depths(P,R);q=depths(P,A)
    m2,P2=tri(bank['x_pair_mix']);u=depths(P2,R);del m2,P2
    rows=[cmp(n,'parent',k,a,b) for k,a,b in [('cache_torch',Z,q),('torch_numpy',q,ref),
        ('cache_numpy',Z,ref),('rerun',ref,again),('reload',ref,u)]]
    check=dict(different_rays=int((R!=A).any(1).sum()),maxabs=float(np.max(abs(R-A))),rays=len(R))
    rec={}
    for key in ARMS:
        mesh,S=tri(bank[key]);x=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
        assert np.array_equal(X,x[:len(X)]) and np.array_equal(F,f[:len(F)])
        assert f[len(F):].min()>=len(X)
        G=scene(x[:len(X)],f[:len(F)]);D=scene(*compact(x,f[len(F):]))
        a=depths(S,R);p=depths(G,R);z=depths(D,R);combined=np.minimum(p,z)
        rows.extend(cmp(n,key,k,u,v) for k,u,v in [('prefix',ref,p),('cache_full',Z,a),('parent_full',ref,a),
              ('parent_split',ref,np.minimum(ref,z)),('split_full',combined,a),('full_repeat',a,depths(S,R))])
        flags=diff(combined,a)|diff(p,ref)|diff(Z,ref)
        idx=np.flatnonzero(flags)
        rec[key+'_idx']=idx;rec[key+'_depth']=np.column_stack((Z[idx],ref[idx],p[idx],z[idx],a[idx]))
        if len(idx):
            near=neighbors(c,idx)
            n0=depths(P,near);n1=depths(S,near);n2=np.minimum(n0,depths(D,near))
            rows.extend([cmp(n,key,'near_parent_full',n0,n1),cmp(n,key,'near_split_full',n2,n1)])
            rec[key+'_near']=np.column_stack((n0,n1,n2))
        print('MATCH',n,key,check['different_rays'],len(idx),int(diff(combined,a).sum()),int((np.isfinite(ref)&~np.isfinite(a)).sum()),round(time.monotonic()-t,1),flush=True)
        table(d/'pairs.csv',rows)
        del S,G,D,mesh,x,f
    io.npz_atomic(d/'exceptions.npz',**rec)
    io.put(d/'sealed.json',dict(scan=n,bank=io.sha(bankpath),source=io.sha(b/'sealed.json'),checks=check,
          files={k:io.sha(d/k) for k in ['pairs.csv','exceptions.npz']},code=io.sha(Path(__file__))))
    print('DONE',n,check,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,choices=NS,nargs='+',required=True)
    for n in p.parse_args().scan:run(n)
