"""17B2. Register prospective repairs with an explicit cost of premature occlusion.
No measured depth or held camera information is read.
"""
from .r17_arc import *
from .r9_direct import maps
from .r10_mesh import pinned,block
from .r7_mesh import merge

def sources(n):
    large=maps(n)['high'];frames,h=pinned(n)
    for group in ['wide','high']:
        for j,c in enumerate(IDS):
            if group=='wide':v=frames['wide'][j]
            else:v=dict(z=large['depth_z'][j],K=large['K_processed'][j],w2c=large['w2c_input'][j])
            expected=(504,672) if group=='wide' else (1008,1008)
            assert v['z'].shape==expected
            yield f'{group}{c}',block(v)
def camera_cache(d):
    r=io.read(d/'sealed.json')
    with np.load(io.verified(d/'poses.npz',r['files']['poses.npz'])) as q:
        g=q['family'];assert all(g[:3]=='input')
        idx=np.concatenate([np.flatnonzero(g==k) for k in ('input','path','plus','minus')])
        assert len(idx)==33 and len(set(idx))==33
        return to(q['E'][idx,:3,:]).float(),to(q['K'][idx]).float(),to(q['depth'][idx]).float()
def marks(T0,C):
    E,K,z=C
    points=torch.cat([T0.mean(1,keepdim=True),T0],1).reshape(-1,3)
    x=points[None]@E[:,:,:3].transpose(1,2)+E[:,:,3][:,None]
    u=x@K.transpose(1,2)
    p=(u[:,:,:2]/u[:,:,2:].clamp_min(1.e-8)).round().long()
    i,j=p.unbind(2)
    inside=(i>=0)&(i<W)&(j>=0)&(j<H)&(x[:,:,2]>.01)
    prev=z[torch.arange(len(E),device='cuda')[:,None],j.clamp(0,H-1),i.clamp(0,W-1)]
    valid=inside&torch.isfinite(prev)
    gap=prev-x[:,:,2]
    near=(valid&(gap.abs()<=.005))[:3].view(3,-1,4)
    hole=(inside&~valid).view(33,-1,4)
    early=(valid&(gap>.005)).view(33,-1,4)
    later=(valid&(gap<-.005)).view(33,-1,4)
    channels=[near.any(2).sum(0),near.sum((0,2)),early[:3].sum((0,2)),hole[:3].sum((0,2)),later[:3].sum((0,2))]
    for start in [3,13,23]:
        for a in (hole,early):
            m=a[start:start+10]
            channels+=[m.sum((0,2)),m.any(2).sum(0)]
    return torch.stack(channels,1).to(torch.uint8)
def features(x,f,C):
    X=to(x).float();F=to(f).long()
    out=[]
    for a in F.split(32768):
        out.append(marks(X[a],C))
    return torch.cat(out).cpu().numpy()
def order(cost,mask,score,limit):
    use=np.flatnonzero(mask)
    take=use[np.argsort(-score[use],kind='stable')]
    n=np.searchsorted(np.cumsum(cost[take]),limit,side='right')
    out=np.zeros(len(mask),bool);out[take[:n]]=True
    return out
def choose(area,features):
    count,support,early,real,behind,h,views,bad,avoid,u,up,ub,ua,d,down,db,da=features.astype(np.int16).T
    valid=(early==0)
    repair=valid&(h>0);strict=repair&(bad==0)
    steady=strict&(u>0)&(d>0)&(ub==0)&(db==0)
    arms=dict(union=np.ones(len(h),bool),real=valid,close=valid&(count>=2),request=repair,cautious=strict,stable=steady)
    # Same amount of proposed 3D area per ranking, including the support-only comparator.
    limit=float(area[strict].sum())
    support0=count+support/12.+real/48.
    votes=views+h/40.
    net=votes-2.*avoid-.05*bad
    tilt=net+.4*(up+down-2.*(ua+da))+.03*(u+d-ub-db)
    for key,score in dict(agree=support0,demand=votes,net=net,tilt=tilt).items():
        arms[key]=order(area,valid,score,limit)
    return arms,limit
@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    d=folder('R17')/'17B2'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=d.parent.parent/'17B1'/d.name;C=camera_cache(b)
    par,h=parent(n)
    assert par==io.read(b/'sealed.json')['parent']
    blocks=[];features0=[];areas=[];splits=[];files={}
    for label,(x,f) in sources(n):
        a=x[f]
        m=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)*.5e6
        del a
        assert (m>0).all() and np.isfinite(m).all()
        f0=features(x,f,C)
        assert len(f0)==len(f)
        io.npz_atomic(d/(label+'.npz'),X=x,F=f,M=f0,area=m)
        files[label+'.npz']=io.sha(d/(label+'.npz'))
        splits.append(dict(name=label,faces=len(f),surface=float(m.sum())))
        features0.append(f0);areas.append(m)
        print('FIELD',n,label,len(f),int((f0[:,2]==0).sum()),int((f0[:,5]>0).sum()),round(time.monotonic()-t,1),flush=True)
    area=np.concatenate(areas);F=np.concatenate(features0)
    arms,limit=choose(area,F)
    rows=[]
    for k,mask in arms.items():
        start=0
        for rec in splits:
            z=slice(start,start+rec['faces']);start=z.stop
            m=mask[z]
            rows.append(dict(scan=n,arm=k,source=rec['name'],total=rec['faces'],selected=int(m.sum()),
                area=float(area[z][m].sum()),available=rec['surface'],budget=limit))
        print('ARM',n,k,int(mask.sum()),round(float(area[mask].sum()),4),flush=True)
    table(d/'selection.csv',rows)
    io.npz_atomic(d/'masks.npz',**{k:np.packbits(m) for k,m in arms.items()})
    for file in ('selection.csv','masks.npz'):files[file]=io.sha(d/file)
    io.put(d/'sealed.json',dict(scan=n,parent=par,source=io.sha(b/'sealed.json'),code=io.sha(Path(__file__)),files=files,
      splits=splits,budget=limit,arms=list(arms),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(area),round(limit,2),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in a.parse_args().scan:run(n)
