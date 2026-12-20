"""46L1. Restrict evaluation to the convex hull of three source directions in a SH3 feature space."""
from . import r46_pairviews as B, r34_fov as Cal
from .r46_pairviews import D,M,R,Q,V,rec,io,torch,np,Path,mean,table,argparse,gc
from . import r43_points as sh
import os,math,itertools
SRC="f296bb72300338de2dcdb83c67d2dd9960682eb8fd13fa8ba77d8ef705acfb21"
DEV=(24,37,40,106)
assert D.SIX==DEV and len(Cal.ALL)==25
ROOT=rec.checked(rec.base(46)/"results/46L1-hull")
NAMES=("Base","Hull","Box","Chord","Nearest","Reverse")
ARMS=("K","R")
INDEX=(22,25,28)
PAIRS=((0,2),(1,2),(0,1))
def distance(t):
    a=.5*t
    return a*(36.-21.*a+5.*a*a)/6.
def square(a,b):
    return ((a-b)**2).sum(-1)
def prepare(d):
    return torch.stack([square(d[:,i],d[:,j]) for i,j in PAIRS],1)
def project(D,Y):
    # Minimize w.Y - sum_{i<j} w_i w_j D_ij subject to sum=1 and w>=0.
    assert D.dtype==Y.dtype==torch.float64 and D.shape==Y.shape and D.shape[-1]==3
    a,b,c=D.unbind(1);x,y,z=Y.unbind(1)
    cross=.5*(a+b-c);h=.5*(z-x+a);k=.5*(z-y+b)
    det=a*b-cross*cross
    valid=(det>1.e-13*torch.maximum(torch.maximum(a,b),c).square())
    den=torch.where(valid,det,torch.ones_like(det))
    u=(b*h-cross*k)/den;v=(a*k-cross*h)/den;w=1.-u-v
    inside=valid&(u>=0.)&(v>=0.)&(w>=0.)
    def seg(i,j,r):
        t=(.5*(r+Y[:,j]-Y[:,i])/r.clamp_min(1.e-29)).clamp(0.,1.)
        s=1.-t;zero=torch.zeros_like(t)
        q=[zero,zero,zero];q[i]=t;q[j]=s
        return t*Y[:,i]+s*Y[:,j]-s*t*r,torch.stack(q,1)
    best,near=seg(0,2,a)
    for i,j,r in ((1,2,b),(0,1,c)):
        score,edge=seg(i,j,r)
        near=torch.where((score<best)[:,None],edge,near);best=torch.minimum(best,score)
    weight=torch.where(inside[:,None],torch.stack((u,v,w),1),near)
    # First-order optimality over all three vertices, valid for collapsed and duplicate vertices too.
    u,v,w=weight.unbind(1)
    vec=torch.stack([c*v+a*w-x,c*u+b*w-y,a*u+b*v-z],1)
    gap=(vec-(vec*weight).sum(1,keepdim=True)).amax(1)
    err=torch.stack((gap.amax(),(weight.sum(1)-1.).abs().amax(),-weight.amin()))
    return weight,inside,err
def phi(d):
    return torch.cat([sh.band(d,j)/math.sqrt(j*(j+1)/2.) for j in (1,2,3)],-1)
def brute(x,y):
    parts=[]
    for i,j in PAIRS:
        dv=x[i]-x[j]
        den=float(dv@dv)
        w=np.clip((y-x[j])@dv/den,0.,1.) if den>0 else 0.
        parts.append(x[j]+dv*w)
    u=x[:2]-x[2]
    fit=np.linalg.lstsq(u.T,y-x[2],rcond=1.e-13)[0]
    if fit.min()>=0 and fit.sum()<=1:parts.append(x[2]+fit@u)
    return min(parts,key=lambda z:np.linalg.norm(z-y))
def unit():
    rng=np.random.default_rng(461001)
    q=torch.as_tensor(rng.normal(size=(1200,4,3)),dtype=torch.float64)
    q[0:100,1:3]=q[0:100,0:1].clone()
    q[100:200,2]=q[100:200,0].clone()
    q[200:400,2]=q[200:400,0]+1.e-8*q[200:400,2]
    q[400:500,2]=-q[400:500,1]
    q[500:600,3]=q[500:600,1]
    q=torch.nn.functional.normalize(q,dim=2)
    d,y=q[:,:3],q[:,3];D=prepare(d);Y=square(d,y[:,None,:])
    p=phi(q);eye=distance(D)-prepare(p[:,:3]);assert eye.abs().max()<1.e-12
    assert (distance(Y)-square(p[:,:3],p[:,3:])).abs().max()<1.e-12
    rows=[]
    for name,a,b,t in (("Hull",distance(D),distance(Y),p),("Chord",D,Y,q)):
        w,inside,err=project(a,b)
        x=t[:,:3].numpy();c=t[:,3].numpy()
        exact=np.array([brute(j,i) for j,i in zip(x,c)])
        candidate=(w.numpy()[:,:,None]*x).sum(1)
        loss=np.linalg.norm(exact-candidate,axis=1)
        assert np.max(loss)<1.e-6 and float(err.max())<1.e-6
        rows.append(dict(mode=name,n=len(t),max=float(loss.max()),gap=float(err[0]),kernel=float(eye.abs().max())))
    return rows
def cameras(n):
    assert n in DEV
    p=Cal.io.verified(Cal.scoped(Cal.openroot(n)/f"scan{n}/cameras.npz"),Cal.HASHES[n][0])
    with np.load(p,allow_pickle=False) as f:
        for v in INDEX+tuple(Cal.ALL):
            k,e,_,_=Cal._calibration(dict(camera_id=v,size=[1600,1200]),f);e[:3,3]*=.001
            yield v,k,e
def dirs(c,xyz):
    return torch.nn.functional.normalize(c.double()[None]-xyz,dim=-1)
class Field:
    def __init__(self,f):
        self.f=f;self.xyz=f.geo["xyz"].double()
        self.centres=f.params[3]
        self.d=torch.stack([dirs(c,self.xyz) for c in self.centres],1)
        self.src=torch.stack([f.run(c.contiguous()) for c in self.centres],1)
        assert self.src.shape==self.d.shape and torch.isfinite(self.src).all()
        self.lo=self.src.amin(1);self.hi=self.src.amax(1)
        self.D=prepare(self.d);self.K=distance(self.D)
        self.var=((self.hi-self.lo).amax(1)>1.e-7)
        assert self.var.any()
    def variants(self,c,source):
        base=self.f.run(c)
        d=dirs(c,self.xyz);Y=square(self.d,d[:,None])
        H,inside,err=project(self.K,distance(Y));L,within,errL=project(self.D,Y)
        gap=float(torch.maximum(err,errL).max());assert gap<1.e-6,("projection",gap)
        def mix(u):return (self.src.double()*u[:,:,None]).sum(1).float()
        raw=mix(H);chord=mix(L)
        # A straight chord interpolation applies to the *original source colours*, never to the unknown target.
        new=torch.where(inside[:,None],base,raw)
        box=torch.maximum(self.lo,torch.minimum(base,self.hi))
        near=torch.gather(self.src,1,Y.argmin(1)[:,None,None].expand(-1,1,3))[:,0].contiguous()
        out=dict(Base=base,Hull=new,Box=box,Chord=chord,Nearest=near,Reverse=base+(base-new))
        assert tuple(out)==NAMES
        violation=float(torch.maximum(self.lo-new,new-self.hi).max())
        assert violation<2.e-5,("violation",violation)
        centre=float(torch.linalg.norm(self.centres.double()-c.double()[None],dim=-1).min())
        diff=max(float((val-base).abs().max()) for val in out.values()) if source else 0.
        if source:
            assert centre<=2.e-6 and diff<2.e-5,("source precision",centre,diff)
            # Preserve byte identity at a registered source, after auditing the unforced difference.
            out={k:base for k in NAMES}
        else:assert centre>2.e-6
        n=int(self.var.sum());ex=((new-base).abs().amax(1)>1.e-5)
        return out,dict(gap=gap,source_error=diff,dist=centre,overshoot=violation,directional=n,
                  extrapolate=int((self.var&~inside).sum()),changed=int(ex.sum()),
                  box=int(((base-box).abs().amax(1)>1.e-5).sum()),max_shift=float(abs(new-base).max()),
                  shift=float(abs(new-base).double().mean()))
def code():
    return {Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,B.__file__,Cal.__file__,R.__file__,D.__file__,M.__file__,V.__file__,Q.__file__)}
def parent(t):
    assert __debug__ and t.isalnum();return rec.checked(ROOT/t)
def proof():
    return dict(code=code(),lock=SRC,cameras=list(Cal.ALL),scans=list(DEV),source=list(INDEX),arms=list(ARMS),methods=list(NAMES))
def folder(t,n,phase):
    assert n in DEV and phase in ("pred","read")
    return parent(t)/phase/f"scan{n}"
def unit_lock(t):
    torch.set_num_threads(1)
    p=parent(t)/"algebra";q=proof()
    a=unit();rec.table(p/"test.csv",a);rec.seal(p,q,[p/"test.csv"]);rec.verify(p,q)
    print("HULL_ALGEBRA",rec.sha(p/"verified.json"),max(u["max"] for u in a),flush=True)
def cert(t,h):
    p=parent(t)/"algebra";rec.match(p/"verified.json",h);rec.verify(p,proof())
def entry(n,g,arm):
    model,a=B.get(n,g,"time1",SRC,arm)
    assert a["scan"]==n and model.manifest["degree"]==3 and not model.manifest["stat"]["literal"]
    return Field(model),a
def pieces(n,field,arm):
    for v,k,e in cameras(n):
        view=R.P.View("score",k,e,1200,1600,"readout",-1);c=Q.center(view)
        colors,a=field.variants(c,v in INDEX);info=dict(scan=n,arm=arm,camera=v,**a)
        geo=None;baseline=None;rays=None
        for method,y in colors.items():
            assert torch.isfinite(y).all() and y.is_contiguous()
            if v in INDEX and method!="Base":
                assert torch.equal(y,colors["Base"])
                dig=dict(baseline,method=method)
            else:
                with M.strict():rays=R.render(Q.uniform(field.f.geo,y),view)
                if geo is None:geo={k:V.msha(rays[k]) for k in ("z","id","alpha")}
                else:assert all(torch.equal(rays[k],saved[k]) for k in geo)
                dig=dict(scan=n,arm=arm,camera=v,method=method,colors=V.msha(y),rgb=V.msha(rays["rgb"]),**geo)
                if method=="Base":baseline=dig;saved={k:rays[k] for k in geo}
            yield v,k,e,method,dig,info,rays
@torch.no_grad()
def seal(t,g,n,h):
    cert(t,h);p=folder(t,n,"pred")
    req=dict(tag=t,gpu=g,scan=n,algebra=h,**proof());st=R.now()
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);rows=[];info=[]
        for arm in ARMS:
            f,model=entry(n,g,arm)
            for v,k,e,method,dig,summary,rays in pieces(n,f,arm):
                if method=="Base":info.append(summary)
                rows.append(dig)
            print("HULL_SOURCE",n,arm,max(x["source_error"] for x in info if x["arm"]==arm),flush=True)
            del f,rays;gc.collect();torch.cuda.empty_cache()
        assert len(info)==56 and len(rows)==336
        rec.table(p/"digest.csv",rows);rec.table(p/"projection.csv",info)
        rec.seal(p,req,[p/"request.json",p/"digest.csv",p/"projection.csv"],seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(p,req);print("HULL_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,h):
    cert(t,h);p=parent(t)/"lock";pins={}
    for g,part in D.W.PART.items():
        for n in part:
            d=folder(t,n,"pred");q=rec.verify(d,dict(tag=t,gpu=g,scan=n,algebra=h,**proof()))
            assert len(table(d/"digest.csv"))==336
            pins[str(n)]=rec.sha(d/"verified.json")
    assert set(map(int,pins))==set(DEV)
    req=dict(tag=t,algebra=h,pins=pins,**proof())
    rec.put(p/"request.json",req);rec.seal(p,req,[p/"request.json"]);rec.verify(p,req)
    print("HULL_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    cmd=argparse.ArgumentParser();cmd.add_argument("phase",choices=("test","seal","lock"));cmd.add_argument("tag")
    cmd.add_argument("--gpu",choices=D.W.PART);cmd.add_argument("--pin");a=cmd.parse_args()
    assert __debug__
    if a.phase=="test":unit_lock(a.tag)
    elif a.phase=="lock":lock(a.tag,a.pin)
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu;R.setup()
        for n in D.W.PART[a.gpu]:
            torch.cuda.reset_peak_memory_stats();seal(a.tag,a.gpu,n,a.pin)
