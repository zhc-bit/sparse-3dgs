"""K9. Paired fixed upstream adjoints at the original motion initialization."""
from . import r46_exactvjp as F,r46_gradrepeat as P
from .r46_gradrepeat import G,k,np,torch,Path,rec,patch,GPU,SPLIT,tempfile,os,time,gc,argparse
def verify_one(n,m,lib,rows):
    m.modes=m.baseline_modes
    state,_,_,_=m.arm("atlas",True);delta,col,_=state()
    for j in (0,1,2):
        z=m.bundle(delta,col,j,False);out=k.r23_fit.render(m.camera[j],*z)
        p=(out["rgb"],out["alpha"]);a=(z[0],z[3]);mask=m.visible[False,j]
        loss=k.r23_fit.loss_image(p[0],m.rgb[j],mask)+.05*((m.reference[False,j]-p[1]).relu()*mask).sum()/mask.sum()
        h=torch.autograd.grad(loss,p,retain_graph=True)
        def back():return torch.autograd.grad(p,a,grad_outputs=h,retain_graph=True)
        ref=back();ref2=back()
        with F.active(lib) as calls:
            targets=[]
            for i in range(4):
                new=back()
                for key,current,native,repeat in zip(("xyz","color"),new,ref,ref2):
                    check=G.compare(n,"fixed",key,native,current,i)
                    check.update(camera=j,objective=float(loss),upstream=G.digest(h[0]),original=G.digest(native),
                      original_spread=G.compare(n,"original",key,native,repeat,1)["relative"])
                    rows.append(check)
                targets.append(tuple(G.digest(x) for x in new))
            assert len(calls)==4
        assert len(set(targets))==1
        print("PAIR_FIXED",n,j,*[r["relative"] for r in rows[-2:]],flush=True)
def run(t,n,lib,pin):
    w=P.load(n);d=F.BASE/t/f"scan{n}";st=time.monotonic()
    q=dict(tag=t,scan=n,code=rec.sha(Path(__file__)),op=pin,parent=P.PINS[str(n)],threshold=.00002)
    rec.put(d/"request.json",q);rows=[]
    def hook(m,path,label,steps,identity):
        assert label=="Atlas" and steps==180
        verify_one(n,m,lib,rows);raise G.EndCapture()
    with tempfile.TemporaryDirectory(dir=d,prefix="stage-") as f,patch.object(k.r23_fit,"train",hook):
        try:k.movement(w,"K",Path(f),{})
        except G.EndCapture:pass
        else:raise AssertionError("no capture")
    rec.table(d/"adjoint.csv",rows)
    assert len(rows)==24 and max(x["relative"] for x in rows)<=q["threshold"]
    rec.seal(d,q,[d/"request.json",d/"adjoint.csv"],seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,q);print("ADJOINT_VALID",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");a=p.parse_args();assert a.tag.isalnum()
    G.setup();lib,pin=F.compiled()
    for n in SPLIT[GPU]:
        torch.cuda.reset_peak_memory_stats();run(a.tag,n,lib,pin);gc.collect();torch.cuda.empty_cache()
