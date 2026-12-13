"""22D1. Counterfactual two-view charts and blind block acquisitions.
Reads two-view estimates, two-view RGB and calibration only per fold.
All policies are frozen before the separate third-view measurement program.
"""
from .r22_surfel import *
from .dtu import HASHES
from e1.prepare import _calibration

B=14
H,W=504,672
N=2*(H//B)*(W//B)
EPS=1./255
POL=('rnd601','rnd607','coverage','texture','gap','parallax','appearance','residual','conditional')
def blocks(t):
    assert t.shape==(2,H,W)
    return t.reshape(2,H//B,B,W//B,B).permute(0,1,3,2,4).reshape(N,-1)
def expand(t):
    return t.reshape(2,H//B,W//B).repeat_interleave(B,1).repeat_interleave(B,2)
def avg(t,m):
    b=blocks(m)
    return blocks(torch.where(m,t,0.)).sum(1)/b.sum(1).clamp_min(1)
def dist(a,b):
    return (a-b).abs().clamp_max(.15).mean(-1)
def sample(x,uv):
    grid=(uv+.5)*T([2./W,2./H])-1
    scalar=x.ndim==2
    if scalar:x=x[...,None]
    y=F.grid_sample(x.permute(2,0,1)[None],grid[None],align_corners=False)[0].permute(1,2,0)
    return y[...,0] if scalar else y
def camera_only(n,v):
    cam=folder('R1')/f'data/scan{n}/cameras.npz'
    with np.load(io.verified(scoped(cam),HASHES[n][0]),allow_pickle=False) as data:
        k,e,_,_=_calibration(dict(camera_id=int(v),size=[1600,1200]),data)
    e[:3,3]*=.001
    return np.diag([.42,.42,1.])@k,e
def pair(n,v):
    a=load_frame(n,f'p{v}_std');pool=[x for x in IDS if x!=v]
    np.testing.assert_array_equal(a['views'],pool)
    K=a['K_processed'];E=a['w2c_input'];rgb=a['processed_rgb']
    base=folder('R22');gd=base/f'22A2/scan{n}';idx=io.read(gd/'sealed.json')
    src={'rgb':io.read(base/f'22A/scan{n}/sealed.json')['frames'][f'p{v}_std']['data'],'cam':HASHES[n][0]}
    assert idx['scan']==n and rgb.shape==(2,H,W,3)
    z=[]
    for order in (pool,pool[::-1]):
        for j in pool:
            f='common_'+'_'.join(map(str,order))+f'_a{j}.npz'
            src[f]=idx['files'][f]
            with np.load(io.verified(gd/f,src[f])) as q:
                for k,y in (('K',K),('E',E),('views',pool)):
                    np.testing.assert_allclose(q[k],y,rtol=1.e-6,atol=1.e-5)
                z.append(q['depth'])
    Z=T(np.stack(z));assert bool((Z.isfinite()&(Z>.01)).all())
    return K,E,T(rgb)/255.,Z,src
def project(X,K,E,rendered):
    p=X@T(E[:3,:3]).T+T(E[:3,3]);q=p@T(K).T
    uv=q[...,:2]/q[...,2:].clamp_min(.001)
    ok=(p[...,2]>.01)&(uv>=0).all(-1)&(uv<=T([W-1,H-1])).all(-1)
    ok&=(sample(rendered['alpha'],uv)>=.5)&((sample(rendered['depth'],uv)-p[...,2]).abs()<=.005)
    return uv,ok
def acquire(n,v):
    K,E,rgb,Z,src=pair(n,v);kt,et=camera_only(n,v)
    y,x=torch.meshgrid(torch.arange(H,device='cuda'),torch.arange(W,device='cuda'),indexing='ij')
    uv=torch.stack([x,y],-1).float()
    torch.testing.assert_close(sample(rgb[0],uv),rgb[0],atol=.00015,rtol=0.)
    r=calibration(kt,et,H,W)
    cam=[calibration(K[i],E[i],H,W) for i in range(2)]
    costs=[];qmask=[];qpos=[];cmask=[];renders=[]
    for j,z in enumerate(Z):
        parts=[form(z[i],K[i],E[i],rgb[i])[0] for i in range(2)]
        G=fuse(parts);o=render(r,*G)
        renders.append(o['rgb'])
        if j>1:continue
        cs=[];cm=[];qm=[];qp=[]
        for i in range(2):
            X=parts[i][0].reshape(H,W,3)
            a=1-i
            other=render(cam[a],*G)
            p,m=project(X,K[a],E[a],other)
            cs.append(dist(sample(rgb[a],p),rgb[i]));cm.append(m)
            u,t=project(X,kt,et,o)
            qm.append(t);qp.append(u)
        costs.append(torch.stack(cs));cmask.append(torch.stack(cm))
        qpos.append(torch.stack(qp));qmask.append(torch.stack(qm))
    known=cmask[0]&cmask[1];query=qmask[0]&qmask[1]
    nc=blocks(known).sum(1);nq=blocks(query).sum(1)
    existing=torch.stack([avg(c,known) for c in costs])
    existing[:,nc<32]=0.
    delta=existing[0]-existing[1]
    pos=torch.stack(qpos)
    def difference(a,b):
        d=dist(renders[a],renders[b])
        return torch.stack([sample(d,u) for u in pos.flatten(0,1)]).view(2,2,H,W).mean(0)
    signal=avg(difference(0,1),query)
    noise=.5*avg(difference(0,2)+difference(1,3),query)
    residual=(signal-noise).clamp_min(0.)
    texture=blocks(rgb.mean(-1)).std(1)
    base=dict(coverage=nq.float(),texture=texture,gap=avg((Z[0]-Z[1]).abs()*1000.,query),
              parallax=avg((pos[0]-pos[1]).norm(dim=-1),query),appearance=signal,
              residual=residual,conditional=residual/(1.+delta.abs()/EPS))
    for seed in [601,607]:base['rnd'+str(seed)]=T(np.random.default_rng(seed).random(N))
    eligible=(nq>=32)
    assert bool(eligible.any())
    scores=torch.stack([base[k] for k in POL]);assert bool(scores.isfinite().all())
    scores[:,~eligible]=-1.
    # Same randomized tie breaker for all controls, no preference for the first chart.
    tie=T(np.random.default_rng(991).permutation(N),torch.long)
    order=tie[torch.argsort(scores[:,tie],descending=True,stable=True)]
    ranks=order.argsort(1);ranks[:,~eligible]=N
    logs=[]
    for i,k in enumerate(POL):
        for budget in (5,20,100):
            m=ranks[i]<(N*budget+99)//100
            logs.append(dict(scan=n,hidden=v,policy=k,budget=budget,blocks=int(m.sum()),
                available=int(eligible.sum()),query_count=int(nq[m].sum()),known_count=int(nc[m].sum()),
                first=int((m&(delta<=EPS)).sum()),unclear=int((m&(delta.abs()<=EPS)).sum()),
                gap_mm=float(base['gap'][m].mean()),parallax=float(base['parallax'][m].mean()),
                signal=float(signal[m].mean()),noise=float(noise[m].mean()),score=float(scores[i,m].mean())))
    data=dict(xy=pos,query=query,qmask=torch.stack(qmask),cmask=torch.stack(cmask),costs=existing,
              ranks=ranks.int(),scores=scores,noise=noise,nc=nc,nq=nq,init=(delta>EPS))
    q={k:t.cpu().numpy() for k,t in data.items()}
    return dict(**q,order=np.array(POL),K=kt,E=et,views=np.array([x for x in IDS if x!=v])),src,logs
@torch.no_grad()
def run(n,out):
    st=time.monotonic();assert out.isalnum()
    d=folder('R22')/out/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    rows=[];files={};inputs={}
    for v in IDS:
        obj,src,log=acquire(n,v)
        f=f'p{v}.npz';io.npz_atomic(d/f,**obj);files[f]=io.sha(d/f);inputs[str(v)]=src
        rows.extend(log);table(d/'budget.csv',rows)
        io.put(d/'progress.json',dict(files=files,inputs=inputs))
        print('PAIR',n,v,log[-1]['available'],len(rows),round(time.monotonic()-st,2),flush=True)
    files['budget.csv']=io.sha(d/'budget.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,inputs=inputs,code=io.sha(Path(__file__)),
           surfel=io.sha(Path(__file__).with_name('r22_surfel.py')),seconds=time.monotonic()-st))
    print('DONE',n,len(rows),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--out',default='22D1');b=a.parse_args();selftest()
    for n in b.scan:run(n,b.out)
