"""Isolated scan40 diagnostic. Never continues an official training job.
Source run.env, export V J DP Q CAP and optionally BW174 (r174_repeat.py).
python -Bu r174_step.py --verify    # source and data only, no torch import
python -Bu r174_step.py             # one GPU, exclusive r173.lock

One author first forward. Four true autograd VJPs on that graph, with the
same checked rasterizer inputs and upstream gradients. Replay the original
first Adam step in fresh copies, then evaluate the author's second camera.
"""
import argparse
import copy
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import sys
import textwrap
import time
from unittest.mock import patch

FILE=Path(__file__).absolute()
REPEAT="c5f89115ba36c1bb558af6ba8daeb2151eabdc6cfddd0e16dbed557856eddf31"
PINS={
    "gaussian_renderer/__init__.py":"972c1ea6eec31033e907f3f3bc38b47732d838efecc3187d5268ce2d8c1633eb",
    "scene/app_model.py":"e538d1304c09b489b4dddd7d5d57f5dae49fadfc0c0d72bfbaa34ac8dcd7c70b",
    "arguments/__init__.py":"b6617b6af001762297f9dc66eab3267c8346a260a84e606cef60424e189f0625",
    "utils/loss_utils.py":"8eb0add042de7072ac4dd09de87ae3d388d4ab5a616797db42ee910dca355ffc",
    "submodules/diff-plane-rasterization/rasterize_points.cu":"5e60011dd62ec108e1ef1dda61531f41a89cb9c0fe6eee68cb8bb914d5f78606",
    "submodules/diff-plane-rasterization/cuda_rasterizer/rasterizer_impl.h":"58b97a9728e24d41602a2ac3e8eace025cfd3228de6e75033dc458d0303a46f4",
    "submodules/diff-plane-rasterization/cuda_rasterizer/rasterizer_impl.cu":"dcb68ebe103a6c4e8a3c2899c5779c2ff08628ac2c8bb51dd8f40f01a13b4cf1",
    "submodules/diff-plane-rasterization/cuda_rasterizer/forward.cu":"f91ad5f48ee19221207dd9c91ff552d86ed04856953966295612169f15d018a7",
}
SLOTS=("xyz","knn_f","f_dc","f_rest","opacity","scaling","rotation","appear_ab")
SCREEN=("viewspace_points","viewspace_points_abs")


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def module(j,p,h):
    need(j in p.parents and p.resolve(strict=True)==p and sha(p)==h,p)
    spec=importlib.util.spec_from_file_location(p.stem,p)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def fragments(path,repeat):
    src=path.read_text("utf8")
    def chunk(a,b):
        need(src.count(a)==src.count(b)==1,"training anchors")
        return compile(textwrap.dedent(src[src.index(a):src.index(b)]),str(path),"exec")
    # No training_report or test renders at i=1. Include the real densification
    # accumulators, both step() calls and both zero_grad() calls.
    tail=chunk("            if args.opacity_decay and iteration > opt.densify_from_iter",
               "            if (iteration in args.checkpoint_iterations):")
    second=chunk("        gaussians.update_learning_rate(iteration)","        loss.backward()\n")
    return compile(repeat.inject(src),str(path),"exec"),tail,second


def parameters(g,app):
    groups=g.optimizer.param_groups+app.optimizer.param_groups
    need(tuple(z["name"] for z in groups)==SLOTS and all(len(z["params"])==1 for z in groups),"parameter groups")
    p={z["name"]:z["params"][0] for z in groups}
    expected=(g._xyz,g._knn_f,g._features_dc,g._features_rest,g._opacity,g._scaling,g._rotation,app.appear_ab)
    need(all(x is y and x.is_leaf and x.requires_grad for x,y in zip(p.values(),expected)), "parameter aliases")
    return p


def fields(a,b,repeat):
    need(a.keys()==b.keys(),"field names")
    result={}
    for k,x in a.items():
        y=b[k]
        need((x is None)==(y is None),("unmatched missing tensor",k))
        result[k]=None if x is None else repeat.delta(x.detach(),y.detach())
    return result


def cov64(q,s):
    # Independently check the packed upper triangle R diag(scale**2) R^T.
    # Use the renderer's actual input, already normalized in gaussian_renderer.
    import torch
    w,x,y,z=q.double().unbind(-1)
    r=torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                   2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                   2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],-1).reshape(-1,3,3)
    t=r*s.double()[:,None,:]
    return torch.stack([(t[:,i]*t[:,j]).sum(-1) for i,j in ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))],-1)


def covariance(buffer,radii,q,s):
    # GeometryState::fromChunk on this pinned release uses 128-byte alignment
    # for each field. Consult only rows with radius > 0, never culled storage.
    import torch
    n=len(radii)
    need(buffer.dtype==torch.uint8 and buffer.ndim==1 and buffer.is_contiguous()
         and q.shape==(n,4) and s.shape==(n,3) and radii.shape==(n,), "geometry layout")
    origin=buffer.data_ptr()
    pos=origin
    for size in (4,3,4,8):   # depth, clamped[3], int radius, float2 center
        pos=((pos+127)//128)*128+n*size
    start=((pos+127)//128)*128-origin
    need(start+24*n<=buffer.numel(),"geometry buffer size")
    valid=radii>0
    need(valid.any(),"no valid projected rows")
    raw=buffer[start:start+24*n].view(torch.float32).reshape(n,6)
    vals=raw[valid]
    expected=cov64(q[valid],s[valid])
    denom=s[valid].double().square().amax(1)
    err=float(((expected-vals).abs().amax(1)/denom).amax())
    need(math.isfinite(err) and err<5e-5,("unsupported covariance layout or values",err))
    kept=torch.zeros((n,6),device=s.device,dtype=torch.float32)
    kept[valid]=vals
    return kept,dict(offset=start,valid=int(valid.sum()),max_abs_error_over_max_variance=err)


def originals(d):
    g,app=d["gaussians"],d["app_model"]
    return (g.capture(),g.use_app,app.state_dict(),app.optimizer.state_dict())


def repeat_backward(d,c,b,native,rng):
    import torch
    g,app=d["gaussians"],d["app_model"]
    params=parameters(g,app)
    params.update({k:d["render_pkg"][k] for k in SCREEN})
    first_rng=rng()
    vjp=native.rasterize_gaussians_backward
    primary,grads,rows=[],[],[]
    baseline={}
    def wrapped(*args):
        need(len(args)==26 and args[8]==1 and not args[9].numel() and args[24] and not args[25],
             "unexpected rasterizer backward")
        need(len(rows)==len(grads),"more than one rasterizer call")
        digest=c.state_hash(args)
        if not primary:
            primary.append(args)
            cov,meta=covariance(args[20],args[3],args[7],args[6])
            need(torch.equal(args[7],g.get_rotation) and torch.equal(args[6],g.get_scaling),
                 "model/rasterizer inputs")
            baseline.update(inputs=digest,upstream=c.state_hash(args[14:17]),
                            covariance=dict(meta,sha256=c.state_hash(cov)))
        need(digest==baseline["inputs"] and rng()==first_rng,"backward inputs or RNG changed")
        # Reuse the first exact argument objects, after independently checking
        # that this autograd call produced identical upstream arguments.
        y=vjp(*primary[0])
        need(len(y)==len(b.FIELDS) and c.state_hash(primary[0])==digest and rng()==first_rng,
             "backward arguments changed in place")
        raw={k:z.detach().clone() for k,z in zip(b.FIELDS,y)}
        if not rows:
            baseline["raw"]=raw
        q=g.get_rotation
        rot=raw["rotation"]
        # Direct normalization VJP. All-map paths, if present, are still
        # propagated by real autograd below and can be seen in the residual.
        projection=(rot-(q*rot).sum(-1,keepdim=True)*q)/g._rotation.norm(dim=1,keepdim=True)
        rows.append(dict(index=len(rows),inputs=digest,upstream=c.state_hash(args[14:17]),
                         raw_sha256=c.state_hash(raw),raw_delta=fields(baseline["raw"],raw,b),
                         projection=projection))
        return y
    with patch.object(native,"rasterize_gaussians_backward",wrapped):
        for i in range(4):
            g.optimizer.zero_grad(set_to_none=True)
            app.optimizer.zero_grad(set_to_none=True)
            for key in SCREEN:
                params[key].grad=None
            need(all(z.grad is None for z in params.values()),"stale gradient")
            d["loss"].backward(retain_graph=i<3)
            need(len(rows)==i+1 and rng()==first_rng,"rasterizer count or RNG")
            item={k:None if z.grad is None else z.grad.detach().clone() for k,z in params.items()}
            need(all(item[k] is not None for k in ("rotation","xyz","scaling",*SCREEN)), "missing required gradients")
            grads.append(item)
            row=rows[-1]
            row.update(grad_sha256=c.state_hash(item),grad_delta=fields(grads[0],item,b),
                       normalization_only_vs_full=b.delta(row.pop("projection"),item["rotation"]))
    del baseline["raw"]
    primary.clear()
    g.optimizer.zero_grad(set_to_none=True)
    app.optimizer.zero_grad(set_to_none=True)
    for key in SCREEN:
        params[key].grad=None
    return grads,dict(baseline,samples=rows,rng=first_rng)

def replay(d,env,c,native,tail,second,grad,initial,rng):
    import torch
    g=type(d["gaussians"])(d["gaussians"].max_sh_degree)
    g.restore(c.freeze(d["gaussians"].capture(),torch),d["opt"])
    g.use_app=d["gaussians"].use_app
    app=copy.deepcopy(d["app_model"])
    p=parameters(g,app)
    replay=dict(env)
    replay.update(d)
    replay.update(gaussians=g,app_model=app,viewpoint_stack=d["viewpoint_stack"].copy(),
                  render_pkg=dict(d["render_pkg"]))
    need(c.state_hash(originals(replay))==initial and not g.optimizer.state and not app.optimizer.state,
         "not the original pre-step state")
    for key,x in p.items():
        if grad[key] is not None:
            x.grad=grad[key].clone()
    for key in SCREEN:
        x=d["render_pkg"][key].detach().clone().requires_grad_(True)
        x.grad=grad[key].clone()
        replay["render_pkg"][key]=x
    replay["viewspace_point_tensor"]=replay["render_pkg"][SCREEN[0]]
    before=rng()
    with torch.no_grad():
        exec(tail,replay)
        need(all(x.grad is None for x in p.values()) and rng()==before,"first optimizer step")
        adam={}
        for k,x in p.items():
            state=(app if k=="appear_ab" else g).optimizer.state.get(x,{})
            if grad[k] is None:
                need(not state,k)
                continue
            need(int(state["step"])==1 and all(torch.isfinite(state[z]).all() for z in ("exp_avg","exp_avg_sq")),k)
            adam[k]={z:state[z].detach() for z in ("exp_avg","exp_avg_sq")}
        after_step=c.state_hash(originals(replay))
        rot=g.get_rotation.detach()
        scale=g.get_scaling.detach()
        need(torch.isfinite(rot).all() and torch.isfinite(scale).all() and (scale>0).all(),"invalid rotation or scale")
        need((rot.norm(dim=-1)-1).abs().max()<2e-6,"rotation normalization")
        params={k:v.detach() for k,v in p.items()}
    # All other calls are deterministic checks. Only the known camera draw
    # is allowed to consume global randomness, which we restore on return.
    start=random.getstate()
    predictor=random.Random(0)
    predictor.setstate(start)
    cams=d["viewpoint_stack"]
    expected=cams[predictor.randint(0,len(cams)-1)]
    draw_rng=rng(predictor.getstate())
    out={}
    fwd=native.rasterize_gaussians
    def observed(*args):
        need(not out and len(args)==21 and args[6]==1 and not args[7].numel()
             and torch.equal(args[4],scale) and torch.equal(args[5],rot),"second forward arguments")
        y=fwd(*args)
        need(len(y)==9,"second rasterizer outputs")
        cov,meta=covariance(y[6],y[2],args[5],args[4])
        out.update(cov=cov,cov_meta=meta)
        return y
    try:
        replay["iteration"]=2
        with patch.object(native,"rasterize_gaussians",observed):
            exec(second,replay)
        need(replay["viewpoint_cam"] is expected and rng()==draw_rng and "cov" in out,
             "different second camera, RNG or dispatch")
    finally:
        random.setstate(start)
    need(rng()==before,"camera reset")
    pkg=replay["render_pkg"]
    mask=replay["visibility_filter"]
    render={k:x.detach() for k,x in dict(rgb=replay["image"],depth=replay["depth"],
                                            normal=pkg["rendered_normal"]).items()}
    losses={k:float(replay[k].detach()) for k in ("Ll1","image_loss","loss")}
    need(all(math.isfinite(v) for v in losses.values()),"second loss")
    out.update(parameters=params,adam=adam,rotation=rot,scale=scale,
               visible=mask,observed=(pkg["out_observe"]>0)&mask,render=render,losses=losses)
    out["meta"]=dict(step1_state=after_step,parameters=c.state_hash(params),adam=c.state_hash(adam),
                     step2_camera=expected.image_name,step2_rng=draw_rng,gt=c.state_hash(replay["gt_image"]),
                     step2_lr=g.optimizer.param_groups[0]["lr"],projected=int(mask.sum()),
                     observed=int(out["observed"].sum()),losses=losses,
                     anisotropic=int((scale.amax(1)!=scale.amin(1)).sum()),
                     rotation=c.state_hash(rot),scale=c.state_hash(scale),
                     covariance=dict(out["cov_meta"],sha256=c.state_hash((mask,out["cov"]))),
                     render={k:c.state_hash(v) for k,v in render.items()})
    return out


def differences(ref,test,b):
    import torch
    for k in ("step2_camera","step2_rng","gt","step2_lr"):
        need(ref["meta"][k]==test["meta"][k],k)
    a,bq=ref["rotation"].double(),test["rotation"].double()
    a=a/a.norm(dim=1,keepdim=True)
    bq=bq/bq.norm(dim=1,keepdim=True)
    chord=torch.minimum((a-bq).norm(dim=1),(a+bq).norm(dim=1))
    degrees=4*torch.asin((chord/2).clamp(max=1))*(180/math.pi)
    common=ref["visible"] & test["visible"]
    active=ref["observed"] & test["observed"]
    changed=(ref["cov"]!=test["cov"]).any(1)
    rgb0,rgb1=ref["render"]["rgb"],test["render"]["rgb"]
    rgb=(rgb0!=rgb1).any(dim=0)
    def rgb8(x):
        return (x.clamp(0,1)*255).round()
    diff=(rgb0.double()-rgb1.double()).abs()
    def angle(mask):
        sub=degrees[mask]
        return dict(rows=len(sub),over_1e_6_deg=int((sub>1e-6).sum()),
                    maximum=float(sub.amax()) if len(sub) else None,
                    mean=float(sub.mean()) if len(sub) else None)
    return dict(parameter=fields(ref["parameters"],test["parameters"],b),
                adam={k:fields(ref["adam"][k],test["adam"][k],b) for k in ref["adam"]},
                normalized_rotation=b.delta(ref["rotation"],test["rotation"]),
                rotation_angle_deg=angle(torch.ones_like(common)),observed_angle_deg=angle(active),
                projected_both=int(common.sum()),visibility_changed=int((ref["visible"]!=test["visible"]).sum()),
                covariance=b.delta(ref["cov"][common],test["cov"][common]),
                covariance_rows=int((changed&common).sum()),observed_covariance_rows=int((changed&active).sum()),
                render=fields(ref["render"],test["render"],b),
                changed_pixels=int(rgb.sum()),pixels=rgb.numel(),
                changed_after_rounding_to_8bit=int((rgb8(rgb0)!=rgb8(rgb1)).any(0).sum()),
                rgb_mean_absolute=float(diff.mean()),rgb_rms=float(diff.square().mean().sqrt()),
                loss_change={k:test["losses"][k]-v for k,v in ref["losses"].items()})


def experiment(d,env,c,b,native,tail,second,progress):
    import torch
    import numpy as np
    def rng(python=None):
        state=c.rng_state(torch,np)
        if python is not None:
            state["python"]=python
        return c.state_hash(state)
    g,app,opt=d["gaussians"],d["app_model"],d["opt"]
    need(d["iteration"]==1 and len(d["viewpoint_stack"])==2 and torch.initial_seed()==0
         and not g.optimizer.state and not app.optimizer.state and not g.use_app
         and all(x.grad is None for x in parameters(g,app).values())
         and not d["pipe"].compute_cov3D_python and opt.densify_from_iter>2 and opt.iterations==10000,
         "initial training configuration")
    need(isinstance(g.optimizer,torch.optim.Adam) and g.optimizer.defaults["eps"]==1e-15,"Adam")
    initial=c.state_hash(originals(d))
    scale=g.get_scaling.detach()
    setup=dict(step1_state=initial,points=len(g._xyz),camera=d["viewpoint_cam"].image_name,
               stack=[x.image_name for x in d["viewpoint_stack"]],image=c.state_hash(d["image"].detach()),
               l1=float(d["Ll1"].detach()),loss=float(d["loss"].detach()),
               isotropic=int((scale.amax(1)==scale.amin(1)).sum()),
               groups={x["name"]:{k:x[k] for k in ("eps","lr","betas","weight_decay")}
                       for op in (g.optimizer,app.optimizer) for x in op.param_groups})
    grads,backward=repeat_backward(d,c,b,native,rng)
    need(c.state_hash(originals(d))==initial,"training state changed during VJPs")
    record=dict(setup=setup,backward=backward,branches=[])
    progress(record)
    def run(i,role,gradient):
        current=replay(d,env,c,native,tail,second,gradient,initial,rng)
        need(rng()==backward["rng"],"RNG after replay")
        return current,dict(index=i,role=role,gradient=c.state_hash(gradient),meta=current["meta"])
    ref,base=run(0,"full",grads[0])
    record["branches"].append(base)
    ctrl,control=run(0,"same_gradient",grads[0])
    control["vs_reference"]=differences(ref,ctrl,b)
    record["branches"].append(control)
    record["same_gradient_exact"]=base["meta"]==control["meta"]
    del ctrl
    progress(record)
    for i in range(1,4):
        alt=grads[i]
        full,complete=run(i,"full",alt)
        complete["vs_reference"]=differences(ref,full,b)
        record["branches"].append(complete)
        for label,source,new_rotation in (("rotation_only",grads[0],alt["rotation"]),
                                          ("rotation_fixed",alt,grads[0]["rotation"])):
            arm,report=run(i,label,dict(source,rotation=new_rotation))
            nonrot=ref if label=="rotation_only" else full
            rotation=full if label=="rotation_only" else ref
            report["other_parameters_match"]=all(torch.equal(arm["parameters"][k],nonrot["parameters"][k])
                                                 for k in SLOTS if k!="rotation")
            report["rotation_matches"]=torch.equal(arm["parameters"]["rotation"],rotation["parameters"]["rotation"])
            report["vs_reference"]=differences(ref,arm,b)
            if label=="rotation_fixed":
                report["vs_full"]=differences(full,arm,b)
            record["branches"].append(report)
            del arm
        del full
        progress(record)
    need(c.state_hash(originals(d))==initial and len(record["branches"])==11,"unexpected state changes")
    record["controls_exact"]=record["same_gradient_exact"] and all(
        r.get("other_parameters_match",True) and r.get("rotation_matches",True) for r in record["branches"])
    return record

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    v,j=Path(os.environ["V"]),Path(os.environ["J"])
    need(v.name=="VRLab" and v.is_absolute() and v.resolve(strict=True)==v and
         j.parent==v and j in FILE.parents and FILE.resolve()==FILE,"job")
    b=module(j,Path(os.environ.get("BW174",FILE.with_name("r174_repeat.py"))),REPEAT)
    c=module(j,Path(os.environ["CAP"]),b.CAP)
    root,dp,q,_=c.configure()
    need(root==j,"root")
    src=c.safe(j/"data/small_overlap/scan40",j)
    inputs=q.verify_data(src,40)
    pins=dict(PINS)
    pins["submodules/diff-plane-rasterization/cuda_rasterizer/backward.cu"]=b.BWD
    pins["submodules/diff-plane-rasterization/diff_plane_rasterization/__init__.py"]=b.WRAPPER
    for rel,h in pins.items():
        need(sha(c.safe(dp/rel,dp))==h,rel)
    trainer,tail,second=fragments(dp/"train.py",b)
    need("torch" not in sys.modules,"unexpected torch before device lock")
    print("VERIFY_STEP174",sha(FILE),inputs,flush=True)
    if args.verify:
        return
    import fcntl
    with c.safe(j/"logs/r173.lock",j).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wd=c.safe(j/f"out/R174/step40/{time.time_ns()}",j)
        wd.mkdir(parents=True)
        sys.path.insert(0,str(dp))
        os.chdir(dp)
        sys.argv=[str(dp/"train.py"),*q.train_options(src,wd/"model")]
        record=dict(program=sha(FILE),repeat=REPEAT,capture=b.CAP,commit=q.DP_PIN,queue=c.QUEUE,
                    train=q.TRAIN,model=c.MODEL,source=inputs,pins=pins,start=time.time(),
                    output=str(wd),argv=sys.argv,scope="scan40 one forward, four backward, first step and second camera only")
        q.save(wd/"start.json",record)
        def progress(value):
            q.save(wd/f"progress-{len(value['branches']):02d}.json",dict(record,result=value))
        def observe(d):
            import torch
            import diff_plane_rasterization as dr
            need("result" not in record and torch.cuda.device_count()==1,"one assigned GPU required")
            so=c.safe(Path(dr._C.__file__).resolve(),j)
            py=c.safe(Path(dr.__file__).resolve(),j)
            need(sha(py)==b.WRAPPER and d["loss"].is_cuda,"loaded extension")
            for name in ("gaussian_renderer","scene.app_model","arguments","utils.loss_utils","scene.gaussian_model"):
                actual=c.safe(Path(sys.modules[name].__file__).resolve(),dp)
                key=actual.relative_to(dp).as_posix()
                need(sha(actual)==(c.MODEL if name=="scene.gaussian_model" else PINS[key]),name)
            record.update(extension=sha(so),extension_path=str(so),wrapper=str(py),torch=torch.__version__,
                          device=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                          visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
            record["result"]=experiment(d,ns,c,b,dr._C,tail,second,progress)
            record["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        ns=dict(__name__="__main__",__file__=str(dp/"train.py"),_only_once=observe)
        try:
            exec(trainer,ns)
            result=record["result"]
            need(len(result["backward"]["samples"])==4 and len(result["branches"])==11 and
                 record["program"]==sha(FILE) and inputs==q.verify_data(src,40),"incomplete or modified probe")
            record["end"]=time.time()
            q.save(wd/"complete.json",record)
            print("STEP174",wd,sha(wd/"complete.json"),"control",result["controls_exact"],
                  "camera",result["setup"]["camera"],result["branches"][0]["meta"]["step2_camera"],flush=True)
            for z in result["backward"]["samples"]:
                raw=z["raw_delta"]["rotation"]
                leaf=z["grad_delta"]["rotation"]
                print("GRAD174",z["index"],"raw_sign,max",raw["opposite_sign"],raw["maximum"],
                      "leaf_sign,max",leaf["opposite_sign"],leaf["maximum"],flush=True)
            for z in result["branches"]:
                ds=z.get("vs_reference")
                if ds is None:
                    print("BASE174",z["meta"]["losses"],flush=True)
                    continue
                print("RENDER174",z["index"],z["role"],"qmax",ds["normalized_rotation"]["maximum"],
                      "degmax",ds["rotation_angle_deg"]["maximum"],"cov_rows",ds["covariance_rows"],
                      "pix",ds["changed_pixels"],"pix8",ds["changed_after_rounding_to_8bit"],
                      "RGBmax",ds["render"]["rgb"]["maximum"],"L1diff",ds["loss_change"]["Ll1"],flush=True)
        except BaseException as e:
            q.save(wd/"failure.json",dict(error=repr(e),time=time.time()))
            raise


if __name__=="__main__":
    main()
