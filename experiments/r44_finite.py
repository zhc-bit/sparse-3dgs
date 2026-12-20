"""45D7. The finite admissible bank is fixed before reading either side verification image.
All units metres. Full input pixels refer to the optical centres indexed 0,...,W-1.
"""
from . import r44_parallax as X
from .r44_parallax import H,M,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A,KEYS
from torch.nn import functional as F
from scipy.spatial import cKDTree
RANGE=30
STEP=.001
PAD=8
SCALE=J.SCALE
ARMS=('Stereo','Broad','Wrong')
assert len(KEYS)==3 and SCALE==.0007
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-finite'/t)
def warp(n,phase):
    ids=H.IDS[phase];k,e=V.P.cams(n,ids);rgb,h=V.P.pictures(n,V.P.target(DEV),ids)
    return k.astype('f8'),e.astype('f8'),rgb,h
def rect(center,k,e):
    corner=(np.indices((2,2,2)).reshape(3,-1).T*2.-1.)*J.f.RADIUS
    u,d=H.P.project(center+corner,k,e);z=H.P.project(center[None],k,e)[1][0]
    assert d.min()>.1 and np.isfinite(u).all()
    lo=np.maximum(np.floor(u.min(0)).astype(int),[PAD,PAD])
    hi=np.minimum(np.ceil(u.max(0)).astype(int),[1599-PAD,1199-PAD])
    return np.r_[lo,hi].astype('i4'),z+np.arange(-RANGE,RANGE+1)*STEP
def prepare(n):
    k,e,rgb,h=warp(n,'fit')
    c=np.stack([V.centres(n,u)[0] for u in KEYS])
    assert c.shape==(3,24,3)
    for y in c:assert cKDTree(y).query(y,k=2)[0][:,1].min()>=.03-1.e-9
    centers,mapping=np.unique(c.reshape(-1,3),axis=0,return_inverse=True);mapping=mapping.reshape(3,24)
    assert np.array_equal(centers[mapping],c)
    table=[rect(x,k[j],e[j]) for j in range(2) for x in centers]
    box=np.stack([t[0] for t in table]).reshape(2,-1,4)
    depth=np.stack([t[1] for t in table]).reshape(2,-1,61)
    assert depth.min()>.01
    size=(box[:,:,2:]-box[:,:,:2]+1).clip(min=0).prod(-1)
    allowed=dict(k=k,e=e,centers=centers,group=mapping,boxes=box,levels=depth,amount=size)
    return allowed,h
def meta(*files):
    return H.meta(__file__,X.__file__,*files)
def freeze(t):
    d=root(t)/'bank';files=[];inputs={};pins={};table=[]
    for n in DEV:
        q,h=prepare(n);f=d/f'scan{n}.npz'
        rk.pack(f,**q);files.append(f);pins[str(n)]=L.digest(q)
        assert pins[str(n)]==L.digest(rk.arr(f));inputs[str(n)]=h
        for j in (0,1):
            for i,(box,size) in enumerate(zip(q['boxes'][j],q['amount'][j])):
                table.append(dict(scan=n,camera=H.IDS['fit'][j],cell=i,x0=box[0],y0=box[1],
                    x1=box[2],y1=box[3],pixels=size,hypotheses=size*61))
        print('FINITE',n,len(q['centers']),q['amount'].sum(),q['amount'].sum()*61,flush=True)
    rec.table(d/'inventory.csv',table);files.append(d/'inventory.csv')
    proof=dict(tag=t,source=inputs,arrays=pins,spacing=STEP,pad=PAD,range=RANGE,balls=V.BALLS,
               poses=V.P.CAMPIN,scale=SCALE,alpha=.86,allow=J.f.RADIUS-J.RADIUS,**meta())
    rec.seal(d,proof,files);rec.verify(d,proof);print('FINITE_PIN',rec.sha(d/'verified.json'),flush=True)
def book(t,h):
    p=root(t)/'bank';rec.match(p/'verified.json',h)
    r=rec.verify(p)['request'];assert r['tag']==t and r['balls']==V.BALLS and r['poses']==V.P.CAMPIN
    for f,g in r['code'].items():rec.match(Path(__file__).parent/f,g)
    return r
def load(t,bank,n):
    q=rk.arr(root(t)/'bank'/f'scan{n}.npz')
    assert L.digest(q)==bank['arrays'][str(n)]
    k,e,rgb,h=warp(n,'fit')
    assert h==bank['source'][str(n)] and np.array_equal(k,q['k']) and np.array_equal(e,q['e'])
    return q,rgb
def boxes(x):
    # Exact 9x9 means at strides 1,2 within a window of radius 8 around common centres.
    def mean(u):
        return F.avg_pool2d(F.avg_pool2d(u,(1,9),1),(9,1),1)
    first=mean(x)[:,:,4:-4,4:-4];second=torch.empty_like(first)
    for i in range(2):
        for j in range(2):second[:,:,i::2,j::2]=mean(x[:,:,i::2,j::2])
    return first,second
def cost(x,y,ok):
    # x is 1x3xHxW, y is Dx3xHxW. Raw moments accumulated in double.
    a=x.double()-.5;b=y.double()-.5
    a=a.expand_as(b)
    moments=torch.cat([a,b,a.square().mean(1,True),b.square().mean(1,True),(a*b).mean(1,True),
                      (a-b).abs().clamp_max(60./255.).mean(1,True),ok.double()[:,None]],1)
    values=[];std=[];valid=[]
    for q in boxes(moments):
        aa,bb=q[:,:3],q[:,3:6]
        sa=(q[:,6]-aa.square().mean(1)).clamp_min(0.).sqrt()
        sb=(q[:,7]-bb.square().mean(1)).clamp_min(0.).sqrt()
        prod=q[:,8]-(aa*bb).mean(1)
        ncc=(prod/(sa*sb).clamp_min(1.e-10)).clamp(-1.,1.)
        values.append(q[:,9]*(255./20.)+1.-ncc)
        std.append(sa);valid.append(q[:,10]>.999999)
    return .5*(values[0]+values[1]),.5*(std[0]+std[1]),valid[0]&valid[1]
def outcome(v,texture,valid):
    best,level=v.min(0);q=torch.arange(len(v),device=v.device)
    remote=(q[:,None,None]-level).abs()>=5
    margin=v.masked_fill(~remote,float('inf')).amin(0)-best
    ok=valid.all(0)&(texture[0]>=4./255.)&(best<=1.5)
    # Neighbours on the same selected chart. Local 4-connected spread, never shift a cell.
    from_center=[level,level.roll(1,0),level.roll(-1,0),level.roll(1,1),level.roll(-1,1)]
    ring=torch.stack(from_center)
    ok&=ring.amax(0)-ring.amin(0)<=6
    ok[0]=False;ok[-1]=False;ok[:,0]=False;ok[:,-1]=False
    return best,level,margin,ok,ok&(margin>=.05)
def test():
    rng=torch.Generator(device='cuda').manual_seed(450709)
    largest=0.
    for h,w in [(31,38),(32,39),(42,48)]:
        x=torch.rand((1,3,h,w),device='cuda',generator=rng);y=torch.rand((7,3,h,w),device='cuda',generator=rng)
        y[1]=x[0]
        ok=torch.ones((7,h,w),dtype=torch.bool,device='cuda');ok[3,0,0]=False
        v,s,b=cost(x,y,ok)
        assert not b[3,0,0] and b[1].all() and v[1].amax()<1.e-11
        for i,j in [(0,0),(1,2),(h-17,w-17)]:
            def ref(a):
                return torch.stack([a[:,:,i+8-4*u:i+9+4*u:u,j+8-4*u:j+9+4*u:u].flatten(2).transpose(1,2) for u in (1,2)],1)[None].double()
            r,t=X.compare(ref(x),ref(y))
            err=float((r[0]-v[:,i,j]).abs().max())
            assert err<1.e-11 and float((s[:,i,j]-t[0]).abs().max())<1.e-11
            largest=max(largest,err)
    t=torch.ones((61,5,5),device='cuda');t[30]=0.;ok=torch.ones_like(t,dtype=torch.bool)
    q=outcome(t,torch.ones_like(t),ok);assert q[-1].sum()==9
    t[37]=.02;q=outcome(t,torch.ones_like(t),ok);assert q[-2].sum()==9 and not q[-1].any()
    print('WINDOW_PASS',largest,flush=True)
def plan(q,j,cell,photo,check):
    x0,y0,x1,y1=map(int,q['boxes'][j,cell])
    if min(y1-y0,x1-x0)<2:return []
    k,e=q['k'][j],q['e'][j];lk,le,images=check
    l,f=lk[j],le[j]
    rot=f[:3,:3]@e[:3,:3].T;off=f[:3,3]-rot@e[:3,3]
    cast=lambda a:torch.as_tensor(a,dtype=torch.float64,device='cuda')
    mat=cast(l@rot@np.linalg.inv(k));shift=cast(l@off)
    y,x=torch.meshgrid(torch.arange(y0-8,y1+9,device='cuda'),torch.arange(x0-8,x1+9,device='cuda'),indexing='ij')
    src=photo[j:j+1,:,y0-8:y1+9,x0-8:x1+9]
    ray=torch.stack([x,y,torch.ones_like(x)],-1).double()@mat.T
    depths=cast(q['levels'][j,cell])
    vals=[[],[]];tex=[];good=[]
    for t in depths.split(8):
        h=ray[None]*t[:,None,None,None]+shift
        assert h[...,2].min()>.01
        u=h[...,:2]/h[...,2:]
        ok=((u>=0.)&(u<=u.new_tensor([1599.,1199.]))).all(-1)
        g=((u+.5)/u.new_tensor([800.,600.])-1.).float()
        for num,which in enumerate((j,1-j)):
            b=F.grid_sample(images[which:which+1].expand(len(t),-1,-1,-1),g,mode='bilinear',
                            padding_mode='border',align_corners=False)
            v,s,r=cost(src,b,ok)
            vals[num].append(v)
            if num==0:tex.append(s);good.append(r)
    tex=torch.cat(tex);good=torch.cat(good)
    ret=[]
    for num,a in enumerate(vals):
        v=torch.cat(a);assert torch.isfinite(v).all()
        least,idx,sep,broad,strict=outcome(v,tex,good)
        ok=strict if num else broad
        yy,xx=torch.where(ok)
        jx=idx[ok]
        uv=sh.numpy(torch.stack([xx+x0,yy+y0],1))
        z=sh.numpy(depths[jx]);x=H.P.unproject(uv,z,k,e)
        w=np.linalg.norm(x-q['centers'][cell],axis=1)
        keep=w+J.RADIUS<=J.f.RADIUS-1.e-7
        ids=j*1920000+uv[:,1]*1600+uv[:,0]
        out=dict(id=ids,level=sh.numpy(jx).astype('i1'),dist=w,score=sh.numpy(least[ok]),margin=sh.numpy(sep[ok]),
            unique=sh.numpy(strict[ok]),wrong=np.full(len(w),bool(num)),cell=np.full(len(w),cell,'i4'))
        ret.append({k:a[keep] for k,a in out.items()})
    return ret
def select(raw,q,policy,arm):
    group=q['group'][KEYS.index(policy)];n=int(q['centers'].shape[0]);label=np.full(n,-1,'i4')
    label[group]=np.arange(len(group))
    test=(label[raw['cell']]>=0)&(raw['wrong']==(arm=='Wrong'))
    if arm!='Broad':test&=raw['unique']
    ids=np.flatnonzero(test)
    v,inv,rep=np.unique(raw['id'][ids],return_inverse=True,return_counts=True)
    sel=ids[rep[inv.ravel()]==1]
    assert len(np.unique(raw['id'][sel]))==len(sel)
    return sel,label[raw['cell'][sel]],len(ids)-len(sel)
def summarize(q,raw,n):
    rows=[]
    for k in KEYS:
        for arm in ARMS:
            ix,task,dup=select(raw,q,k,arm)
            rows.append(dict(scan=n,policy=k,mode=arm,admitted=len(ix),tasks=len(np.unique(task)),
                 camera46=int((raw['id'][ix]//1920000==0).sum()),duplicates=dup))
    return rows
@torch.no_grad()
def run(t,h):
    bank=book(t,h);test();rows=[];pins={}
    for n in DEV:
        q,rgb=load(t,bank,n);k,e,frames,proof=warp(n,'check')
        d=root(t)/'matched'/f'scan{n}'
        req=dict(tag=t,check=proof,bank=h,scan=n,**meta())
        if not (d/'verified.json').exists():
            st=R.now();torch.cuda.reset_peak_memory_stats()
            def prep(x):return torch.as_tensor(x,device='cuda').permute(0,3,1,2).contiguous().float()/255.
            x=prep(rgb);b=prep(frames);stream=[]
            for j in (0,1):
                for i in range(len(q['centers'])):
                    stream.extend(plan(q,j,i,x,(k,e,b)))
                    if i%16==15:print('PLANE',n,j,i+1,round(R.now()-st,2),flush=True)
            raw={a:np.concatenate([u[a] for u in stream]) for a in stream[0]}
            assert (raw['unique']|~raw['wrong']).all() and np.isfinite(raw['score']).all()
            f=d/'pixels.npz';rk.pack(f,**raw)
            assert L.digest(raw)==L.digest(rk.arr(f))
            desc=summarize(q,raw,n);rec.table(d/'groups.csv',desc)
            rec.seal(d,req,[f,d/'groups.csv'],identity=L.digest(raw),seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
            del x,b,stream,raw;gc.collect();torch.cuda.empty_cache()
        rec.verify(d,req);pins[str(n)]=rec.sha(d/'verified.json')
        stats=C.rows(d/'groups.csv');rows+=stats
        print('MATCH_GROUP',n,*[i['admitted'] for i in stats],flush=True)
    d=root(t)/'matched'/'sealed';rec.table(d/'groups.csv',rows)
    rec.seal(d,dict(tag=t,bank=h,pins=pins,**meta()),[d/'groups.csv'])
    rec.verify(d);print('MATCH_PIN',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','check','test'));p.add_argument('--tag',default='sides1')
    p.add_argument('--pin');arg=p.parse_args();assert __debug__
    if arg.action=='freeze':freeze(arg.tag)
    else:
        R.setup()
        if arg.action=='test':test()
        else:run(arg.tag,arg.pin)
