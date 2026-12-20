"""K8. Isolate the matrix adjoint with the exact original bilinear forward. No held-out data."""
from . import r46_gradprobe as G
from .r46_gradprobe import k,rec,torch,np,Path,patch,tempfile,os,sys,time,gc,F,contextmanager,argparse,SPLIT,GPU
from contextlib import nullcontext
PINS={"24":"2b6f1535d6221392d8a523359a2d181e11cf9d30aeb8c8242beed323ee555f18","37":"9c67fbcc4127aeaaaaed9400426ab207d4e25aa65aa5abe70e6b7892e40fe553","40":"a0b58e347fd1ccd8e0968af594984331a411406f373b47ceee014b6cc23c395b","106":"a8c7002d29d01b941bea4768d9b0d0eb44acaa5e4d6a7ba9d271674dff43f38a"}
ROOT=rec.checked(Path(os.environ["W46"])/"results/46K8-repeat")
UP=F.interpolate
ADAM=torch.optim.Adam.step
@contextmanager
def linear():
    assert not torch.backends.cuda.matmul.allow_tf32
    cache={};seen=[]
    class Adjoint(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):
            y=UP(x,size=(504,672),mode="bilinear",align_corners=False)
            key=tuple(x.shape)
            if key not in cache:cache[key]=G.axes(x,y)
            ctx.key=key
            return y
        @staticmethod
        def backward(ctx,h):
            seen.append(ctx.key)
            return G.adjoint(h.contiguous(),cache[ctx.key])
    def hook(x,*args,**kw):
        if x.requires_grad and x.ndim==4 and tuple(x.shape) in ((3,3,16,21),(3,3,126,168)):
            assert not args and tuple(kw["size"])==(504,672) and kw["mode"]=="bilinear" and not kw["align_corners"]
            return Adjoint.apply(x)
        return UP(x,*args,**kw)
    with patch.object(F,"interpolate",hook):yield seen
def load(n):
    d=G.ROOT/"grad1"/f"scan{n}";rec.match(d/"verified.json",PINS[str(n)])
    v=rec.verify(d);assert v["request"]["source"]==rec.sha(Path(G.__file__))
    with np.load(d/"motion-input.npz",allow_pickle=False) as f:w={k:f[k] for k in f.files}
    assert rec.read(d/"record.json")["front"]=={s:k.rawsha(x) for s,x in w.items()}
    assert tuple(w["ids"])==(0,1,2)
    return w
def replay(n,w,mode,j,d,custom=None):
    signals=[];k.precise()
    def tap(opt,*a,**kw):
        result=ADAM(opt,*a,**kw)
        i=len(signals)+1
        if i in (1,2,3,10,45,90,135,180):
            geo,paint=[p["params"][0] for p in opt.param_groups]
            signals.append(dict(scan=n,mode=mode,trial=j,step=i,geo=G.digest(geo),paint=G.digest(paint)))
        else:signals.append(None)
        return result
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=d,prefix="motion-") as td:
        with patch.object(torch.optim.Adam,"step",tap), (linear() if mode!="Native" else nullcontext([])) as seen, (custom() if custom else nullcontext()):
            q=k.movement(w,"K",Path(td),dict(scan=n,version=mode,source=PINS[str(n)]))
        assert len(signals)==180 and len(seen)==(0 if mode=="Native" else 360)
        proof=rec.read(Path(td)/"Atlas/done.json")
        for key,h in proof["files"].items():rec.match(Path(td)/"Atlas"/key,h)
        assert np.isfinite(q["z"]).all() and np.isfinite(q["rgb"]).all()
    return q,[x for x in signals if x],time.monotonic()-start
def distance(y,ref):
    z=abs(y["z"].astype("f8")-ref["z"])*1.e3;rgb=abs(y["rgb"].astype("f8")-ref["rgb"])*255.
    return dict(n=z.size,changed=int((z>0).sum()),mean=float(z.mean()),p99=float(np.quantile(z,.99)),peak=float(z.max()),
        over01=int((z>.01).sum()),over10=int((z>.1).sum()),color=float(rgb.mean()),maxrgb=float(rgb.max()))
def run(tag,n):
    w=load(n);d=ROOT/tag/f"scan{n}";order=["Native","Linear","Linear","Native","Native","Linear"]
    if n in (40,106):order=order[::-1]
    req=dict(tag=tag,scan=n,order=order,steps=180,code=rec.sha(Path(__file__)),parent=PINS[str(n)])
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req);out=[];trace=[];files=[d/"request.json"]
    for j,mode in enumerate(order):
        q,s,elapsed=replay(n,w,mode,j,d);trace+=s;out.append(q)
        f=d/f"{j}-{mode}.npz"
        with f.open("xb") as t:np.savez(t,**q)
        files.append(f);gc.collect();torch.cuda.empty_cache()
    rows=[]
    for j,(q,mode) in enumerate(zip(out,order)):
        for origin in ("Native","Linear"):
            ref=order.index(origin)
            rows.append(dict(scan=n,trial=j,mode=mode,origin=origin,ref=ref,z=k.rawsha(q["z"]),rgb=k.rawsha(q["rgb"]),**distance(q,out[ref])))
    assert len(trace)==48 and len(rows)==12
    for key,t in (("controls",trace),("diff",rows)):
        f=d/(key+".csv");rec.table(f,t);files.append(f)
    rec.seal(d,req,files);rec.verify(d,req);print("MOTION_SEAL",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");a=p.parse_args();assert a.tag.isalnum()
    G.setup()
    for n in SPLIT[GPU]:run(a.tag,n);gc.collect();torch.cuda.empty_cache()
