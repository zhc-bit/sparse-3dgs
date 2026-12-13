"""27A1. Recover physical correspondence from calibrated changes of image coordinates.
The three measured photographs and calibration are the sole scene observations.
"""
from .r23_state import *
from torchvision.models.optical_flow import raft_large
MODEL='raft_large_C_T_SKHT_V2-ff5fadd5.pth'
SHA='ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322'
DEPTHS=(0,700,900,1100)
LEVELS=(1,2)
def out27(n,name):
    assert name.isalnum()
    d=folder('R27')/name/f'scan{n}'
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b27(n,stage):return bundle23(n,stage,'R27')
def verified27(n,stage,f):
    d,q,h=b27(n,stage)
    return io.verified(d/f,q['files'][f])
def lock27(stage):
    hashes={}
    for n in NS:
        d,q,h=b27(n,stage)
        for f,g in q['files'].items():io.verified(d/f,g)
        hashes[str(n)]=h
    return hashes

def scene27(n,stage):
    with np.load(verified27(n,stage,'full.npz')) as q:
        return dict(ids=q['ids'],K=q['K'],E=q['E'],rgb=q['rgb'],Z={k[2:]:q[k] for k in q if k.startswith('z_')})

def getnet():
    precision();torch.backends.cudnn.allow_tf32=False
    p=io.verified(folder('R27')/'model'/MODEL,SHA)
    m=raft_large(weights=None,progress=False)
    m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
    return m.eval().cuda()
def inside(g,h,w,m=2):
    return (g[...,0]>=m)&(g[...,1]>=m)&(g[...,0]<=w-1-m)&(g[...,1]<=h-1-m)
def colorat(a,g):
    return torch.stack([sampler(c,g.contiguous()) for c in a.unbind(-1)],-1)
def induced(K,A,L,B,z):
    if not z:return torch.eye(3,device='cuda')
    r=B[:3,:3]@A[:3,:3].T;t=B[:3,3]-r@A[:3,3]
    return L@(r+t[:,None]*T([[0.,0.,1./z]]))@torch.linalg.inv(K)
def mapxy(M,g):
    x=g@M[:,:2].T+M[:,2]
    return x[...,:2]/x[...,2:].clamp_min(1.e-6)
def solve(proj,q):
    D,t=proj
    a=q*D[...,2:]-D[...,:2]
    b=t[:2]-q*t[2]
    z=(a*b).sum(-1)/a.square().sum(-1).clamp_min(1.e-7)
    pred,depth=warp(proj,z)
    e=(pred-q).norm(dim=-1)
    dp=D[...,:2]*t[2]-t[:2]*D[...,2:]
    sens=dp.norm(dim=-1)*.001/depth.clamp_min(.01).square()
    ok=(z>.15)&(z<2.5)&(depth>.12)&(sens>.005)&torch.isfinite(q).all(-1)
    return z,e,sens,ok
def pair27(net,a,b,M,scale=1,iterations=12):
    h,w=a.shape[:2];assert b.shape==a.shape and h%8==w%8==0
    g=xy(h,w);u=mapxy(M,g/scale)*scale
    valid=inside(u,h,w,0)
    bp=torch.where(valid[...,None],colorat(b,u),.5)
    def prep(x):return (x*2-1).permute(2,0,1)[None].contiguous()
    f=net(prep(a),prep(bp),num_flow_updates=iterations)[-1][0].permute(1,2,0)
    assert torch.isfinite(f).all()
    r=(g+f)[::scale,::scale].contiguous()/scale
    q=mapxy(M,r)
    ok=inside(r,h//scale,w//scale)&inside(q,h//scale,w//scale)
    return q,ok
def tests(net):
    torch.manual_seed(2701);h,w=240,320
    a=torch.rand(h,w,3,device='cuda');g=xy(h,w);K=T([[360,0,160],[0,360,120],[0,0,1]]);A=torch.eye(4,device='cuda')
    z=torch.ones_like(g[...,0])*.9;out={}
    for s in (-1,1):
        B=A.clone();B[0,3]=s*.015
        P=transform(K,A,K,B,h,w)
        q,dep=warp(P,z)
        torch.testing.assert_close(q,g+T([s*6.,0.]),atol=1.e-4,rtol=0.)
        zz,e,sens,ok=solve(P,q)
        assert ok.all() and (zz-z).abs().max()<.00003 and e.max()<.0001
        for v in DEPTHS:
            M=induced(K,A,K,B,v*.001)
            r=mapxy(torch.linalg.inv(M),q)
            torch.testing.assert_close(mapxy(M,r),q,atol=.0002,rtol=0.)
            if v==900:torch.testing.assert_close(r,g,atol=.0002,rtol=0.)
        assert not inside(q,h,w).all()
        b=torch.roll(a,s*6,1)
        m=inside(g,h,w,30);raw,valid=pair27(net,a,b,torch.eye(3,device='cuda'))
        rep,_=pair27(net,a,b,torch.eye(3,device='cuda'))
        pre,_=pair27(net,a,b,induced(K,A,K,B,.9))
        out[str(s)]=dict(raw_med=float((raw-q).norm(dim=-1)[m].median()),pre_med=float((pre-q).norm(dim=-1)[m].median()),
               valid=float(valid[m].float().mean()),repeat=float((raw-rep).abs().max()))
    assert not solve(transform(K,A,K,A,h,w),g)[3].any()
    print('CHECK',out,flush=True)
    return out
def images27(n):
    images=[]
    for i,v in enumerate(IDS):
        p=io.verified(scoped(folder('R1')/f'data/scan{n}/image/{v:06d}.png'),HASHES[n][i+1])
        img=cv2.imread(str(p),cv2.IMREAD_COLOR)
        assert img.shape==(1200,1600,3)
        images.append(T(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))/255.)
    return images
def fname(i,j,s,h):return f'p{i}{j}_x{s}_h{h}.npz'
@torch.inference_mode()
def run(n,out,net,test):
    st=time.monotonic();d=out27(n,out)
    w=charts23(n,'full','23A2');K=T(w['K']);E=T(w['E']);assert list(w['ids'])==list(IDS)
    raw=images27(n);ref=bundle23(n,'23A2')[2]
    ident=dict(scan=n,model=SHA,code=io.sha(Path(__file__)),charts=ref,images=HASHES[n][1:4])
    files={};rows=[]
    for s in LEVELS:
        grid=xy(H*s,W*s)/(s*SCALE)
        ims=[colorat(a,grid) for a in raw]
        for i,a in enumerate(IDS):
            for j,b in enumerate(IDS):
                if i==j:continue
                proj=transform(K[i],E[i],K[j],E[j],H,W)
                for h in DEPTHS:
                    f=fname(i,j,s,h);M=induced(K[i],E[i],K[j],E[j],h*.001)
                    torch.cuda.synchronize();start=time.monotonic();torch.cuda.reset_peak_memory_stats()
                    q,inframe=pair27(net,ims[i],ims[j],M,s)
                    z,e,sens,phys=solve(proj,q);ok=phys&inframe
                    torch.cuda.synchronize();secs=time.monotonic()-start
                    arrays=dict(q=q,z=z,epi=e,sens=sens,ok=ok,inframe=inframe)
                    io.npz_atomic(d/f,**{k:x.cpu().numpy() for k,x in arrays.items()})
                    files[f]=io.sha(d/f)
                    def med(x):return float(x[ok].median()) if ok.any() else -1.
                    rows.append(dict(scan=n,origin=int(a),dest=int(b),scale=s,h=h,N=H*W,inframe=int(inframe.sum()),valid=int(ok.sum()),
                      ep1=int((ok&(e<1.)).sum()),depth=med(z),epi=med(e),px_mm=med(sens),seconds=secs,peak=torch.cuda.max_memory_allocated()))
                    table(d/'pairs.csv',rows)
                    io.put(d/'progress.json',dict(**ident,files=files,last=rows[-1]))
                print('PAIR',n,s,a,b,'med_epi',*[round(r['epi'],4) for r in rows[-4:]],round(time.monotonic()-st,1),flush=True)
    assert len(files)==48
    files['pairs.csv']=io.sha(d/'pairs.csv')
    io.put(d/'sealed.json',dict(**ident,files=files,test=test,seconds=time.monotonic()-st))
    print('DONE',n,len(rows),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='27A1')
    a=p.parse_args();cv2.setNumThreads(1);torch.set_num_threads(2)
    with torch.inference_mode():
        net=getnet();test=tests(net)
        for n in a.scan:run(n,a.out,net,test)
