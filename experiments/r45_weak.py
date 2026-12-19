"""45B2. Dense cross-view evidence on stratified real K hit points.
No reference depths, held-out images or 3-D ground truth are accessed.
"""
from . import r45_realfeature as F
from .r45_realfeature import M,P,R,A,rec,SOURCES,path,meta,np,cv2,argparse,torch,sh,tensor
from scipy.spatial import cKDTree
import time,gc,os
GRID=np.arange(-48,49,dtype='f8')*.0005
NAMES=['one','some','conflict','stable']
PAIRS=[(1,0),(1,2),(0,2)]
LEVELS=['vae','u1','u2']
ORIG=np.array([[x,y] for y in [0,216,432,652] for x in [0,256,520,784,1040]],'i8')
NUM=192
def where(n,t):return path(n,t,'45B-weak')
def registry(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45B-weak-lock'/t)
def choose(n,k,e,earlier):
    X,part,h,pin=M.source(n)
    camera,=[v for v in X.actual if v.key.startswith('matched-') and v.source==25]
    np.testing.assert_equal(k[1],camera.k)
    full=R.cpu(R.render(X.obj,camera));H,W=full['z'].shape;assert (H,W)==(1164,1552)
    v,u=np.mgrid[52:H-52:6,52:W-52:6];q=np.stack([u,v],-1).reshape(-1,2)
    z=full['z'][v,u].ravel().astype('f8');ids=full['id'][v,u].ravel()
    sel=np.flatnonzero((z>.20)&(ids>=0))
    points=P.unproject(q[sel],z[sel],k[1],e[1]);ref=q[sel];ids=ids[sel]
    tag=np.full(len(ids),-1,'i1')
    weak=part['eligible'][ids]
    tag[weak&(part['seen'][ids]==1)]=0;tag[weak&(part['seen'][ids]>=2)]=1
    tag[part['conflict'][ids]]=2;tag[part['stable2'][ids]]=3
    keep=(tag>=0)&(cKDTree(earlier).query(points)[0]>.008)
    ray=points-P.center(e[1]);ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    for b in range(3):
        for a in (-.024,0.,.024):
            loc,d=P.project(points+a*ray,k[b],e[b])
            keep&=(d>.12)&(loc.min(1)>=36)&(loc[:,0]<W-37)&(loc[:,1]<H-37)
    rng=np.random.default_rng(452007+n)
    draws=[rng.permutation(np.flatnonzero(keep&(tag==i))) for i in range(4)]
    counts=list(map(len,draws))
    chosen=[];filled=[0]*4
    for j in range(max(counts)):
        for i in range(4):
            if j>=counts[i] or filled[i]>=NUM:continue
            a=draws[i][j]
            if chosen and ((np.sum((points[chosen]-points[a])**2,axis=1))<.004**2).any():continue
            filled[i]+=1;chosen.append(a)
        if min(filled)==NUM:break
    idx=np.array(chosen,dtype='i8');assert len(idx)>0
    pts=points[idx];uv=ref[idx]
    assert abs(P.project(pts,k[1],e[1])[0]-uv).max()<.005
    assert cKDTree(pts).query(pts,k=2)[0][:,1].min()>=.004-1.e-9
    print('STRATA',n,counts,filled,pin,flush=True)
    return dict(x=pts,uv=uv,facets=ids[idx],label=tag[idx],ray=ray[idx]),dict(counts=counts,drawn=filled,task=pin)
def tiled(probes,k,e):
    loc=[];cells=[];xyz=probes['x'][:,None]+probes['ray'][:,None]*GRID[None,:,None]
    for b in range(3):
        uv,d=P.project(xyz.reshape(-1,3),k[b],e[b]);uv=uv.reshape(len(xyz),97,2)
        lo=uv.min(1);hi=uv.max(1)
        margin=np.minimum(lo[:,None]-ORIG,ORIG+511-hi[:,None]).min(2)
        chosen=margin.argmax(1);assert margin.max(1).min()>=32
        local=uv-ORIG[chosen,None]
        assert d.min()>.1 and local.min()>0. and local.max()<511.
        loc.append(local);cells.append(chosen)
    return np.stack(loc),np.stack(cells)
def photometry(probes,k,e,images):
    y,x=np.mgrid[-4:5,-4:5];r=e[1,:3,:3];uv=x.ravel()[:,None]*r[0]+y.ravel()[:,None]*r[1]
    values=[];textures=[]
    for p in (.00048,.0012):
        curves=[];contrast=[]
        for a in range(0,len(probes['x']),20):
            block=probes['x'][a:a+20,None]+GRID[None,:,None]*probes['ray'][a:a+20,None]
            xyz=(block[:,:,None]+uv[None,None]*p).reshape(-1,3)
            pieces=[]
            for b in range(3):
                w,z=P.project(xyz,k[b],e[b])
                assert w.min()>=0. and w[:,0].max()<1551 and w[:,1].max()<1163 and z.min()>.1
                pieces.append(M.samples(images[b],w.reshape(-1,81,2)))
            co=[];tx=[]
            for i,j in PAIRS:
                c,v=M.score(pieces[i],pieces[j]);co.append(c.reshape(len(block),97));tx.append(v.reshape(len(block),97))
            curves.append(np.stack(co,1));contrast.append(np.stack(tx,1))
        values.append(np.concatenate(curves));textures.append(np.concatenate(contrast))
    return dict(rgb=np.stack(values,1).astype('f4'),texture=np.stack(textures,1).astype('f4'))
def emit(raw,model,seed):
    vae,net,sched,blank,embed,info=model
    x=tensor(raw).permute(2,0,1)[None].contiguous()/127.5-1.
    latent=vae.encode(x).latent_dist.mode()*info['scale']
    g=torch.Generator(device='cuda').manual_seed(seed)
    noise=torch.randn((2,4,64,64),device='cuda',generator=g)
    tt=torch.tensor([61,61],device='cuda',dtype=torch.long)
    z=sched.add_noise(latent.expand_as(noise),noise,tt)
    inp=torch.cat([z,torch.ones_like(z[:,:1]),blank.expand_as(z)],1).half()
    maps={'vae':latent}
    def hook(i):
        def save(_,args,out):maps[f'u{i}']=out.detach().float().mean(0,keepdim=True)
        return save
    hooks=[net.up_blocks[i].register_forward_hook(hook(i)) for i in (1,2)]
    try:
        y=net(inp,tt,encoder_hidden_states=embed.expand(2,-1,-1),return_dict=False)[0]
        assert torch.isfinite(y).all()
    finally:
        for h in hooks:h.remove()
    assert set(maps)==set(LEVELS)
    return maps,M.sha(sh.cpu(noise))
@torch.no_grad()
def evidence(model,n,probes,k,e,images):
    loc,cells=tiled(probes,k,e);N=len(probes['x'])
    main={};shift={};logs=[]
    for b in range(3):
        for site in np.unique(cells[b]):
            start=R.now();idx=np.where(cells[b]==site)[0];x,y=ORIG[site]
            crop=np.ascontiguousarray(images[b][y:y+512,x:x+512])
            seed=int(n*1000000+b*10000+site*11+452011)
            fields,sig=emit(crop,model,seed)
            p=tensor(loc[b,idx]);grid=(p+.5)/256.-1.
            for key,m in fields.items():
                m=m-m.mean((2,3),keepdim=True)
                assert torch.isfinite(m).all()
                if key not in main:
                    main[key]=torch.empty((3,N,97,m.shape[1]),dtype=torch.float16,device='cuda')
                    if key=='u1':shift[key]=torch.empty_like(main[key])
                def write(t,q):
                    a=F.sample(q,grid[None])[0].permute(1,2,0)
                    t[b,torch.as_tensor(idx,device='cuda')]=torch.nn.functional.normalize(a,dim=-1,eps=1.e-8).half()
                write(main[key],m)
                if key in shift:write(shift[key],m.roll(m.shape[-1]//4,dims=-1))
            logs.append(dict(scan=n,source=SOURCES[b],tile=int(site),x=int(x),y=int(y),count=len(idx),seed=seed,
                noise=sig,pixels=M.sha(crop),samples=2,seconds=R.now()-start))
            del fields
        print('TILES',n,b,len(logs),torch.cuda.max_memory_allocated(),flush=True)
    assert len({r['noise'] for r in logs})==len(logs)
    assert len(logs)<=60 and sum(w['count'] for w in logs)==3*N
    def pairs(x,y):
        return np.stack([sh.cpu(torch.einsum('nrd,nrd->nr',x[i],y[j]).float()) for i,j in PAIRS],1)
    out={name:pairs(v,v) for name,v in main.items()}
    out.update(shift=pairs(main['u1'],shift['u1']),cells=cells,local=loc.astype('f4'))
    assert all(np.isfinite(v).all() for v in out.values())
    return out,logs
def run(n,tag,model):
    d=where(n,tag);st=R.now();torch.cuda.reset_peak_memory_stats()
    earlier,k,e,ims=A.load(n)
    pts,source=choose(n,k,e,earlier)
    req=dict(scan=n,tag=tag,prior=A.PINS[str(n)],model=model[-1],labels=NAMES,grid=GRID.tolist(),pairs=[list(row) for row in PAIRS],generated=0,
        photos=[M.sha(y) for y in ims],**source,**meta(__file__,A.__file__,M.__file__,P.__file__,F.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    rgb=photometry(pts,k,e,ims);print('RGB',n,len(pts['x']),round(R.now()-st,3),flush=True)
    features,logs=evidence(model,n,pts,k,e,ims)
    with rec.produce(d/'evidence.npz') as w:np.savez_compressed(w,**pts,**rgb,**features)
    rec.table(d/'tiles.csv',logs)
    rec.seal(d,req,[d/x for x in ('request.json','tiles.csv','evidence.npz')],samples=2*len(logs),seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('WEAK_DONE',n,len(pts['x']),2*len(logs),rec.sha(d/'verified.json'),flush=True)
def seal(tag):
    d=registry(tag);book={};count=0
    for n in rec.DEV:
        p=where(n,tag);v=rec.verify(p);q=v['request']
        if tag=='weak1' and n in (24,37):
            rec.match(p/'verified.json',{24:'539d897daaed207aeff87cbf63b9c9323d947088f52c51a5a6e679ec4357de0e',37:'255c3d10230f1d3e66efd525de2cc2bbcb487cfcddcdb5112056be0195cb3b52'}[n])
            assert q['commit']=='ebdbc30deca56debadf32a4bef3af18396251c62' and q['code']['r45_weak.py']=='56cfcf6f86b29a9a2bc9073f08d192d13bb3fd036b276cb455c7eea99b9c2cfe'
        else:assert q['commit']==meta()['commit']
        assert q==rec.read(p/'request.json') and q['pairs']==[list(row) for row in PAIRS]
        assert q['scan']==n and q['prior']==A.PINS[str(n)] and q['generated']==0
        book[str(n)]=rec.sha(p/'verified.json');count+=v['samples']
    assert count<=576
    req=dict(tag=tag,book=book,samples=count,**meta(__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('WEAK_LOCK',rec.sha(d/'verified.json'),count,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV);a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup()
        with torch.no_grad():
            model=F.load()
            for n in a.scan:run(n,a.tag,model);gc.collect();torch.cuda.empty_cache()
