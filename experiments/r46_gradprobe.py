"""K7. Identify the first non-repeatable backward mapping on exactly the first step of K motion."""
from . import r42_clock as C,r42_camera as cal
from .r42_clock import k,native,io,torch,cv2,os,sys,np,Path,tempfile,argparse,patch,gc
from .r46_singlesh import rec
from torch.nn import functional as F
from contextlib import contextmanager
import json,time,hashlib
ROOT=rec.checked(Path(os.environ["W46"])/"results/46K7-grad")
GPU=os.environ["CUDA_VISIBLE_DEVICES"]
SPLIT={"0":(24,40),"1":(37,106)}
PARTS=("E","K","basis","center","conf","delta","high","ids","keep","low","rgb","z")
class EndCapture(Exception):pass
def setup():
    assert __debug__ and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    assert C.ROOT in Path(tempfile.gettempdir()).resolve().parents
    env=os.environ
    env.update(GIT_OPTIONAL_LOCKS="0",PYTHONDONTWRITEBYTECODE="1",WANDB_MODE="disabled",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               GRADIO_ANALYTICS_ENABLED="False",PYTHONHASHSEED="601",PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]),
               str(C.REPO),str(C.REPO/"2d-gaussian-splatting"),env.get("PYTHONPATH","")]),PATH=str(Path(sys.executable).parent)+os.pathsep+env["PATH"])
    torch.set_num_threads(2);cv2.setNumThreads(1);assert torch.cuda.get_device_name().startswith("NVIDIA A100")
def digest(t):return k.rawsha(t.detach().cpu().contiguous().numpy())
def compare(n,group,key,ref,t,j):
    x=t.detach();b=ref.detach();assert torch.isfinite(x).all() and x.shape==b.shape
    d=(x.double()-b.double());norm=b.double().norm().item()
    return dict(scan=n,group=group,key=key,repeat=j,hash=digest(x),n=x.numel(),changed=int((x!=b).sum()),
        absolute=float(d.abs().max()),relative=float(d.norm())/max(norm,1.e-30),scale=norm)
def repeat(n,group,names,fn,rows,ref=None):
    for i in range(4):
        z=tuple(t.detach() for t in fn())
        if ref is None:ref=tuple(t.clone() for t in z)
        assert len(z)==len(ref)==len(names)
        for k,a,b in zip(names,ref,z):rows.append(compare(n,group,k,a,b,i))
    return ref
def matrix(a,b,like):
    t=((torch.arange(b,device="cpu",dtype=torch.float64)+.5)*(a/b)-.5).clamp(0,a-1)
    y=(1.-(t[:,None]-torch.arange(a,dtype=torch.float64)[None,:]).abs()).clamp_min(0.)
    assert (y.sum(1)-1.).abs().max()<1.e-12
    return y.to(like)
def axes(t,z):return matrix(t.shape[-2],z.shape[-2],t),matrix(t.shape[-1],z.shape[-1],t)
def adjoint(z,bank):
    h,w=bank
    return (h.T@z)@w
def diagnose(n,m,rows,detail):
    m.modes=m.baseline_modes
    state,pars,geo,paint=m.arm("atlas",True)
    assert geo.shape==(3,3,16,21) and paint.shape==(3,3,126,168)
    up=F.interpolate;active=[]
    def save(x,*args,**kw):
        z=up(x,*args,**kw)
        if x is geo or x is paint:active.append(z)
        return z
    with patch.object(F,"interpolate",save):delta,col,pen=state()
    assert len(active)==2
    g=m.bundle(delta,col,0,False)
    def render():return k.r23_fit.render(m.camera[0],*g)
    o=render();mask=m.visible[False,0]
    loss=k.r23_fit.loss_image(o["rgb"],m.rgb[0],mask)
    lost=((m.reference[False,0]-o["alpha"]).relu()*mask).sum()/mask.sum()
    total=loss+pen+.05*lost
    detail.update(loss=float(total),photo=float(loss),prior=float(pen),alpha=float(lost),
        strict=torch.are_deterministic_algorithms_enabled(),tf32=torch.backends.cuda.matmul.allow_tf32)
    def forward():
        with torch.no_grad():
            out=render()
            score=k.r23_fit.loss_image(out["rgb"],m.rgb[0],mask)+pen+.05*((m.reference[False,0]-out["alpha"]).relu()*mask).sum()/mask.sum()
            return out["rgb"],out["alpha"],score
    repeat(n,"forward",("rgb","alpha","loss"),forward,rows,(o["rgb"],o["alpha"],total))
    inputs=(o["rgb"],o["alpha"],g[0],g[3],delta,col,*active,geo,paint)
    names=("rgb","alpha","xyz","color","delta","col","geoUp","paintUp","geo","paint")
    def grad(y,x,h=None):return torch.autograd.grad(y,x,grad_outputs=h,retain_graph=True)
    gold=repeat(n,"backward",names,lambda:grad(total,inputs),rows)
    r=repeat(n,"raster",names[2:4],lambda:grad(inputs[:2],inputs[2:4],gold[:2]),rows)
    repeat(n,"bundle",names[4:6],lambda:grad(inputs[2:4],inputs[4:6],r),rows)
    repeat(n,"control",names[-2:],lambda:grad(inputs[4:6],inputs[-2:],gold[4:6]),rows)
    orig=repeat(n,"bilinear",names[-2:],lambda:grad(inputs[6:8],inputs[-2:],gold[6:8]),rows)
    banks=[axes(x,y) for x,y in zip(inputs[-2:],active)]
    use=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        fn=lambda:tuple(adjoint(z,a) for z,a in zip(gold[6:8],banks))
        t=repeat(n,"matrix",names[-2:],fn,rows)
        for key,p,q in zip(names[-2:],orig,t):rows.append(compare(n,"matrix_vs_original",key,p,q,0))
        before=torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            repeat(n,"strict_bilinear",names[-2:],lambda:grad(inputs[6:8],inputs[-2:],gold[6:8]),rows)
            detail["strict_interpolation"]="available"
        except RuntimeError as exc:
            msg=str(exc)
            if "determin" not in msg:raise
            detail["strict_interpolation"]=msg[:260]
        finally:torch.use_deterministic_algorithms(before)
    finally:torch.backends.cuda.matmul.allow_tf32=use
def one(tag,n,m,api,net):
    d=ROOT/tag/f"scan{n}";start=time.monotonic()
    q=dict(tag=tag,scan=n,device=GPU,commit=Path("source-commit.txt").read_text().strip(),source=rec.sha(Path(__file__)),
           codes={Path(mod.__file__).name:rec.sha(Path(mod.__file__)) for mod in (k,k.r23_fit,k.r22_fit,native,cal)})
    if (d/"verified.json").is_file():rec.verify(d,q);return
    torch.cuda.reset_peak_memory_stats();rec.put(d/"request.json",q);k.reset39()
    rows=[];detail={}
    with tempfile.TemporaryDirectory(dir=d,prefix="stage-") as t:
        wd=Path(t);name,trip,_,signals,_=cal.input42(n,"Native",wd);assert name==f"scan{n}"
        w,summary,peak=native.estimate(trip,api,m,net,None,wd)
        arrays={z:w[z] for z in PARTS}
        assert all(isinstance(x,np.ndarray) and not x.dtype.hasobject for x in arrays.values())
        proof=rec.checked(Path(os.environ["W46"])/"results/46K6-cross"/f"cross1ProbeK-{n}-c1")
        stamp=rec.read(proof/"monitor.json");file="cold/probe-hashes.json"
        old=rec.read(proof/file,stamp["receipts"][file])
        front={z["stage"].split(".",1)[-1]:z["hash"] for z in old if z["stage"].startswith("estimate.")}
        assert front=={s:k.rawsha(x) for s,x in arrays.items()}
        with (d/"motion-input.npz").open("xb") as f:np.savez(f,**arrays)
        detail.update(probe=rec.sha(proof/"monitor.json"),front=front,source=signals)
        def capture(model,folder,label,steps,identity):
            assert label=="Atlas" and steps==180
            diagnose(n,model,rows,detail);raise EndCapture()
        with patch.object(k.r23_fit,"train",capture):
            try:k.movement(w,"K",wd,{})
            except EndCapture:pass
            else:raise AssertionError("missing intercept")
    assert len(rows)>=94
    rec.table(d/"gradients.csv",rows);rec.put(d/"record.json",detail)
    rec.seal(d,q,[d/f for f in ("request.json","record.json","gradients.csv","motion-input.npz")],
        peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    rec.verify(d,q);print("FIRST_BACK",n,sha(d/"verified.json"),flush=True)
sha=rec.sha
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");a=p.parse_args();assert a.tag.isalnum()
    setup();m,api,_=k.setup();net=k.getnet()
    for n in SPLIT[GPU]:one(a.tag,n,m,api,net);gc.collect();torch.cuda.empty_cache()
