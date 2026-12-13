"""31A1. Calibrated virtual cameras and input-only estimates of transportable visibility.
Only the three original cameras are used. Never consult the evaluation camera table.
"""
from .r30_whole import inputs30
from .r22_binding import reconstruct
from .r22_surfel import render,calibration,digest,form,fuse
from .r23_state import precision
from .r23_sweep import *
from .r20_close import rows
from scipy.spatial.transform import Rotation,Slerp
from scipy.ndimage import distance_transform_edt

def out31(n,name):
    assert name.isalnum() and name.startswith('31') and n in NS
    d=folder('R31')/name/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b31(n,stage):
    d=folder('R31')/stage/f'scan{n}';a=d/'sealed.json';q=io.read(a)
    assert q['scan']==n
    return d,q,io.sha(a)
def verified31(n,stage,f):
    d,q,h=b31(n,stage);return io.verified(d/f,q['files'][f])
def read31(n,stage,f):return rows(verified31(n,stage,f))
def lock31(s):
    locks={}
    for n in NS:
        d,q,h=b31(n,s)
        for f,g in q['files'].items():io.verified(d/f,g)
        locks[str(n)]=h
    return locks
def archive31(d,f,files,**v):
    io.npz_atomic(d/f,**{k:(x.detach().cpu().numpy() if torch.is_tensor(x) else x) for k,x in v.items()})
    files[f]=io.sha(d/f)
def parent31(n,stage='30C2',arms=('prior','paintonly')):
    w,d,q,h=inputs30(n,stage);assert list(w['ids'])==list(IDS) and len(IDS)==3
    G={}
    for k in arms:
        r=q['states']['full_'+k];G[k]=reconstruct(w,r,d,{})
        assert digest(G[k])==r['state'] and len(G[k][0])==3*H*W
    return w,G,h
def center(e):return -e[:3,:3].T@e[:3,3]
def viewpoints(w):
    E=np.array(w['E'],float);K=np.array(w['K'],float);c=np.stack([center(e) for e in E])
    unit=float(np.linalg.norm(np.diff(c,axis=0),axis=1).mean())
    z=float(np.median(w['Z']['prior'][1,H//4:3*H//4,W//4:3*W//4]))
    mid=E[1,:3,:3];pivot=c[1]+z*mid[2];norm=lambda v:v/np.linalg.norm(v)
    assert .001<unit<2. and z>.01
    A=[]
    for i,j in ((0,1),(1,2)):
        rot=Slerp([0,1],Rotation.from_matrix(E[[i,j],:3,:3]))
        for a in (.25,.75):
            r=rot(a).as_matrix();p=(1.-a)*c[i]+a*c[j]
            A.append(('between',(1.-a)*K[i]+a*K[j],r,p))
    for label,m,radius,phase in [('near',4,.45,45.),('far',8,1.15,0.)]:
        for i in range(m):
            a=np.deg2rad(phase+360.*i/m)
            p=c[1]+radius*unit*(mid[0]*np.cos(a)+mid[1]*np.sin(a))
            f=norm(pivot-p);u=norm(np.cross(mid[1],f));v=np.cross(f,u)
            A.append((label,K[1],np.stack([u,v,f]),p))
    R=[];L=[];S=[]
    for i,(kind,k,r,p) in enumerate(A):
        e=np.eye(4);e[:3,:3]=r;e[:3,3]=-r@p
        np.testing.assert_allclose(center(e),p,atol=1.e-7)
        np.testing.assert_allclose(r@r.T,np.eye(3),atol=1.e-6)
        assert np.linalg.det(r)>.99999
        dist=np.linalg.norm(c-p,axis=1);R.append(e);L.append(k)
        S.append(dict(view=i,band=kind,near_mm=float(dist.min()*1000.),base_mm=float(dist[1]*1000.),
                      unit=unit,pivot_z=z))
    assert len(R)==16
    return np.stack(L),np.stack(R),S
def project31(k,e,v,z,kk,ee):
    pts=(torch.cat([v,torch.ones_like(v[:,:1])],-1)@torch.linalg.inv(k).T*z[:,None]-e[:3,3])@e[:3,:3]
    X=(pts@ee[:3,:3].T+ee[:3,3])@kk.T
    uv=X[:,:2]/X[:,2:].clamp_min(.01)
    ok=(X[:,2]>.01)&(uv>=1.).all(-1)&(uv<T([W-2,H-2])).all(-1)
    return uv,X[:,2],ok
def fetch31(x,uv):
    q=uv.round().long()
    return x[q[:,1].clamp(0,H-1),q[:,0].clamp(0,W-1)]
def predict31(i,w,P,poses):
    # Fill probes are never used as inferred surfaces. They estimate whether another
    # camera could see a compatible completion of this void before paying for inference.
    k,e,old=P[i];hit=old>.01
    src=F.max_pool2d(T(w['Z']['prior'])[None],5,1,2)[0]
    far=F.max_pool2d(old[None,None],19,1,9)[0,0]
    p=(~hit)&(far>.01)
    v=xy(H,W)[p];z=far[p]
    inside=torch.zeros_like(z);front=inside.bool();back=inside.clone()
    for kk,ee,ref in zip(T(w['K']),T(w['E']),src):
        uv,t,ok=project31(k,e,v,z,kk,ee)
        ref=fetch31(ref,uv);inside+=ok.float();front|=ok&(t<ref-.005)
        back+=(ok&(t>ref+.012)).float()
    good=(inside==3)&(~front)&(back>=1)
    near=torch.zeros_like(z);side=near.clone();raw=near.clone()
    for j,(kk,ee,ref) in enumerate(P):
        if i==j:continue
        uv,t,ok=project31(k,e,v,z,kk,ee);depth=fetch31(ref,uv)
        visible=ok&((depth<.01)|(t<depth-.005))
        raw+=visible.float()
        if j<4:near+=visible.float()
        else:side+=visible.float()
    # Normalize the two bands separately, since they contain different numbers of cameras.
    a=near/(4-int(i<4));b=side/(12-int(i>=4))
    merit=.5*(a+b)+torch.minimum(a,b)
    return dict(probes=len(v),plausible=int(good.sum()),strict=int((back==3).sum()),
                near_votes=int(near[good].sum()),off_votes=int(side[good].sum()),
                expected=float(merit[good].sum()),raw=float(raw.sum()))
def colors31(o,valid):
    raw=o['rgb'].clamp(0.,1.)
    normalized=(o['rgb']/o['alpha'].clamp_min(.1)[...,None]).clamp(0.,1.)
    ix=distance_transform_edt(~valid.cpu().numpy(),return_distances=False,return_indices=True)
    assert valid.any() and ix.shape==(2,H,W)
    copied=normalized[T(ix[0],torch.long),T(ix[1],torch.long)]
    byte=lambda v:torch.round(v*255.).to(torch.uint8)
    src=byte(copied);im=byte(raw)
    # Preserve every well-covered pixel. A treatment changes only uncertain pixels.
    confident=o['alpha']>=.97
    fill=torch.where(confident[...,None],im,src)
    shift=torch.where(confident[...,None],im,src.roll((71,43),(0,1)))
    assert torch.equal(fill[confident],im[confident]) and torch.equal(shift[confident],im[confident])
    return dict(raw=im,fill=fill,shift=shift,uncertain=~confident)
@torch.no_grad()
def run(n,out):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);w,G,h=parent31(n);K,E,A=viewpoints(w);files={};P=[]
    archive31(d,'poses.npz',files,K=K,E=E)
    for i,(k,e) in enumerate(zip(K,E)):
        c=calibration(k,e,H,W)
        o,b=[render(c,*G[key]) for key in ('prior','paintonly')]
        ok=lambda t:(t['alpha']>=.5)&(t['depth']>.01)
        m=ok(o);both=m&ok(b);z=torch.where(m,o['depth'],0.)
        change=both&((z-b['depth']).abs()>=.005)
        c0=colors31(o,m)
        assert z.isfinite().all() and o['rgb'].isfinite().all()
        archive31(d,f'view{i}.npz',files,K=k,E=e,z=z,alpha=o['alpha'],**c0)
        A[i].update(scan=n,coverage=int(m.sum()),hole=int((~m).sum()),conflict=int(change.sum()),
           missing=int((m!=ok(b)).sum()),uncertain=int(c0['uncertain'].sum()),mae=float((c0['raw'].float()-c0['fill'].float()).abs().mean()))
        P.append((T(k),T(e),z));io.put(d/'progress.json',dict(files=files,last=i,seconds=time.monotonic()-t))
    for i,x in enumerate(A):x.update(predict31(i,w,P,A))
    picks=[]
    for band in ['all','between','near','far']:
        pool=[x for x in A if band=='all' or x['band']==band]
        for key in ['expected','hole','coverage','conflict','raw']:
            top=sorted(pool,key=lambda x:(-x[key],x['view']))
            for rank,a in enumerate(top):picks.append(dict(scan=n,region=band,score=key,rank=rank,view=a['view'],value=a[key]))
    table(d/'cameras.csv',A);table(d/'choices.csv',picks)
    for f in ['cameras.csv','choices.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,source=h,files=files,code=io.sha(Path(__file__)),inputs=list(IDS),
           states={k:digest(x) for k,x in G.items()},seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(A),[(v['score'],v['view'],v['value']) for v in picks if v['region']=='all' and v['rank']==0],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31A1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.out)