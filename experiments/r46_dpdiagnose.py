"""Observe the first non-finite training value, without making this run scoreable."""
import sys,math,json,os
from pathlib import Path
from unittest.mock import patch
import torch
from . import r46_dptrain as T
from .r46_dptrain import rec,HOME

class StopDiagnostic(Exception):pass
def summary(q):
    q=q.detach()
    m=torch.isfinite(q)
    count=q.numel()-int(m.sum())
    y=q[m]
    z=dict(shape=list(q.shape),bad=count)
    if y.numel():
        z.update(lo=float(y.min()),hi=float(y.max()))
    if count and q.ndim:
        z.update(bad_rows=int((~m.reshape(q.shape[0],-1).all(1)).sum()),
                 example=torch.nonzero(~m).narrow(0,0,1).cpu().tolist())
    return z
def tensors(d):
    return {k:summary(q) for k,q in d.items() if isinstance(q,torch.Tensor)}
def branches(f,loss,p):
    terms={k:f.get(k) for k in ("image_loss","normal_loss","ncc_loss","normal_guided_depth_loss","depth_smooth_loss","gt_normal_loss")}
    if torch.is_tensor(f.get("min_scale_loss")):
        terms["scale"]=f["min_scale_loss"].mean()*f["opt"].scale_loss_weight
    terms["total"]=loss
    rend={k:v for k,v in f["render_pkg"].items() if isinstance(v,torch.Tensor) and v.requires_grad}
    out={}
    for k,v in terms.items():
        if not torch.is_tensor(v) or not v.requires_grad:continue
        obj=dict(loss=summary(v))
        # Some optional losses can be stale locals from earlier steps. Check graph membership.
        try:
            if k not in ("total","scale") and torch.autograd.grad(loss,v,retain_graph=True,allow_unused=True)[0] is None:
                obj["inactive"]=True
            else:
                targets={**p,**{"out_"+key:t for key,t in rend.items()}}
                grads=torch.autograd.grad(v,list(targets.values()),retain_graph=True,allow_unused=True)
                obj["grads"]=tensors(dict(zip(targets,grads)))
        except RuntimeError as e:obj["error"]=str(e)[:300]
        out[k]=obj
    return out
def run(n,arm,t):
    assert n in T.SIX and arm in T.CAL and t.isalnum()
    d=rec.checked(HOME/"diagnostic"/t/f"scan{n}"/arm)
    old=torch.Tensor.backward
    report={};history=[];i=0
    def loc(s,tag,a,probe=False):
        assert (s,tag,a,probe)==(n,t,arm,False)
        return d
    def backward(loss,*args,**kw):
        nonlocal i
        frame=sys._getframe(1)
        if frame.f_code.co_name!="training" or Path(frame.f_code.co_filename).name!="train.py":
            return old(loss,*args,**kw)
        f=frame.f_locals;ga=f["gaussians"];it=int(f["iteration"])
        assert it==i+1 and not args and not kw and f["loss"] is loss
        i=it
        p={g["name"]:g["params"][0] for g in ga.optimizer.param_groups}
        assert set(p)=={"xyz","knn_f","f_dc","f_rest","opacity","scaling","rotation"}
        old(loss,retain_graph=True)
        grads={k:v.grad for k,v in p.items() if v.grad is not None}
        check={"loss":loss,**p,**{"grad_"+k:v for k,v in grads.items()}}
        bad=not bool(torch.stack([torch.isfinite(v.detach()).all() for v in check.values()]).all())
        if bad or i%200==0 or i==1:
            num=int(p["xyz"].shape[0])
            entry=dict(iteration=i,camera=f["viewpoint_cam"].image_name,points=num,
                       min_scale=float(ga._scaling.detach().min()),total=float(loss.detach()))
            entry={k:(v if not isinstance(v,float) or math.isfinite(v) else str(v)) for k,v in entry.items()}
            history.append(entry)
            if bad or i%1000==0:print("\nDP_OBSERVE",n,arm,i,entry["camera"],num,entry["total"],entry["min_scale"],flush=True)
        if bad:
            report.update(first=i,camera=f["viewpoint_cam"].image_name,params=tensors(p),grad=tensors(grads),
                named=tensors({k:f.get(k) for k in ("depth","normal","depth_normal","ref_local_n","ref_local_d","map_z",
                    "d_mask","pixel_noise","image_weight","depth_pred","depth_mask","depth_mask_tmp","normal_sim",
                    "vectors","ncc","ncc_confidence_all","weights","depth_valid","depth_nearest","min_scale_loss")}),
                image=tensors(f["render_pkg"]),branches=branches(f,loss,p))
            for name,g in grads.items():
                if not torch.isfinite(g).all():
                    badidx=torch.nonzero(~torch.isfinite(g).reshape(g.shape[0],-1).all(1))[:,0]
                    report["bad_params"]=tensors({k:v[badidx] for k,v in p.items()})
                    break
            for k in ("depth_mask","depth_mask_tmp","d_mask"):
                if torch.is_tensor(f.get(k)):report[k+"_positive"]=int((f[k]>0).sum())
            raise StopDiagnostic()
    try:
        with patch.object(T,"location",loc),patch.object(torch.Tensor,"backward",backward):
            T.train(n,t,arm,False)
        assert i==T.ITER
        report.update(first=None)
    except StopDiagnostic:
        assert report["first"]==i
    report.update(scan=n,arm=arm,tag=t,observer=rec.sha(Path(__file__)),trace=history)
    rec.put(d/"diagnosis.json",report)
    print("DP_DIAG",n,arm,i,report["first"],rec.sha(d/"diagnosis.json"),flush=True)
    for k,v in report.get("branches",{}).items():
        print("DP_BRANCH",k,{key:b["bad"] for key,b in v.get("grads",{}).items() if b["bad"]},v.get("error","")[:90],flush=True)
if __name__=="__main__":
    assert __debug__ and len(sys.argv)==4
    run(int(sys.argv[1]),sys.argv[2],sys.argv[3])
