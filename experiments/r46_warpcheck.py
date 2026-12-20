"""K15. Same input tensors for the three full backward calls. No parameter updates."""
from . import r46_warp as U,r46_exactcheck as A
from .r46_exactcheck import F,P,G,k,np,torch,Path,rec,patch,GPU,SPLIT,tempfile,os,time,gc,argparse
import itertools,hashlib
from statistics import median
def signature(obj):
    return [dict(shape=list(z.shape),dtype=str(z.dtype),sha=hashlib.sha256(z.detach().cpu().numpy().tobytes()).hexdigest()) for z in obj]
def compare(n,j,args,libs,rows,checks):
    assert len(args)==22
    inp=signature([t for t in args if isinstance(t,torch.Tensor)])
    def go(mode):return F.execute(libs[mode],args)
    ref=go("R");expected=signature(ref);assert len(expected)==8
    assert all(torch.isfinite(x).all() for x in ref)
    for mode in U.ARM:
        other=go(mode)
        assert signature(other)==expected,("warm mismatch",n,j,mode)
        for q,x in enumerate(expected):
            checks.append(dict(scan=n,camera=j,mode=mode,index=q,sha=x["sha"],shape="x".join(map(str,x["shape"]))))
        del other
    del ref
    plan=list(itertools.permutations(U.ARM))
    for rep in (0,1):
        for order in (plan if rep==0 else plan[::-1]):
            for pos,mode in enumerate(order):
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize();t=time.perf_counter();start.record()
                values=go(mode)
                end.record();end.synchronize()
                wall=1000*(time.perf_counter()-t);gpu=start.elapsed_time(end)
                assert gpu>0 and wall>0 and signature(values)==expected,("backward mismatch",n,j,mode,rep,pos)
                rows.append(dict(scan=n,camera=j,repeat=rep,order="".join(order),rank=pos,mode=mode,wall=wall,gpu=gpu))
                del values
    assert inp==signature([t for t in args if isinstance(t,torch.Tensor)])
    print("WARP_PAIR",n,j,*[round(median(x["gpu"] for x in rows if x["camera"]==j and x["mode"]==m),5) for m in U.ARM],flush=True)
def paired(n,m,libs,rows,checks):
    from diff_surfel_rasterization import _C
    m.modes=m.baseline_modes
    state,_,_,_=m.arm("atlas",True);delta,col,_=state()
    for j in (0,1,2):
        z=m.bundle(delta,col,j,False);out=k.r23_fit.render(m.camera[j],*z)
        p=(out["rgb"],out["alpha"]);a=(z[0],z[3]);mask=m.visible[False,j]
        loss=k.r23_fit.loss_image(p[0],m.rgb[j],mask)+.05*((m.reference[False,j]-p[1]).relu()*mask).sum()/mask.sum()
        h=torch.autograd.grad(loss,p,retain_graph=True)
        calls=[]
        def once(*args):
            calls.append(1);compare(n,j,args,libs,rows,checks);return F.execute(libs["R"],args)
        with patch.object(_C,"rasterize_gaussians_backward",once):
            b=torch.autograd.grad(p,a,grad_outputs=h,retain_graph=True)
        assert len(calls)==1 and all(torch.isfinite(x).all() for x in b)
def run(tag,n,libs,pins):
    w=P.load(n);d=rec.checked(U.ROOT/tag/f"scan{n}");st=time.monotonic()
    q=dict(tag=tag,scan=n,parent=P.PINS[str(n)],op=pins,device=GPU,
       code={Path(m).name:rec.sha(Path(m)) for m in (__file__,F.__file__,P.__file__,U.__file__,A.__file__)})
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",q);rows=[];checks=[]
        def hook(m,path,label,steps,identity):
            assert label=="Atlas" and steps==180
            paired(n,m,libs,rows,checks);raise G.EndCapture()
        with tempfile.TemporaryDirectory(dir=d,prefix="stage-") as f,patch.object(k.r23_fit,"train",hook):
            try:k.movement(w,"K",Path(f),{})
            except G.EndCapture:pass
            else:raise AssertionError("no capture")
        assert len(rows)==108 and len(checks)==72
        rec.table(d/"timing.csv",rows);rec.table(d/"identical.csv",checks)
        rec.seal(d,q,[d/"request.json",d/"timing.csv",d/"identical.csv"],seconds=time.monotonic()-st,
                 peak=torch.cuda.max_memory_allocated())
    rec.verify(d,q);print("WARP_VALID",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");a=p.parse_args();assert __debug__ and a.tag.isalnum()
    G.setup();libs={};pins={}
    for mode in U.ARM:
        libs[mode],pins[mode]=U.lib(mode)
        if mode!="R":print("WARP_TESTS",mode,U.check(libs[mode]),flush=True)
    for n in SPLIT[GPU]:
        torch.cuda.reset_peak_memory_stats();run(a.tag,n,libs,pins);gc.collect();torch.cuda.empty_cache()
