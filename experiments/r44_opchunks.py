"""Frozen compositor adjoint checks under deterministic pixel partitioning.
Split only the backward seed and accumulate partial gradients in double precision."""
from . import r44_colorop as U
from .r44_colorop import P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp
from unittest.mock import patch
def groupid(y,count):
    side=math.isqrt(count);assert side*side==count
    h,w=y.shape[:2];r=torch.arange(h,device=y.device,dtype=torch.int32)%side
    s=torch.arange(w,device=y.device,dtype=torch.int32)%side
    return r[:,None]*side+s[None,:]
@torch.enable_grad()
def adjoint(cam,G,rhs=None,count=1):
    c=G[3].detach().requires_grad_(True)
    y=S0.render(cam,*S0.set_rgb(G,c))["rgb"]
    g=torch.ones_like(y) if rhs is None else (y.detach()-rhs)
    if count==1:
        v,=torch.autograd.grad(y,c,g.contiguous())
    else:
        label=groupid(y,count)
        v=torch.zeros_like(c,dtype=torch.float64)
        for j in range(count):
            mask=(label==j)[:,:,None]
            part=torch.where(mask,g,0.).contiguous()
            w,=torch.autograd.grad(y,c,part,retain_graph=j<count-1)
            v+=w.double()
        v=v.float()
    return y.detach(),v,g
def check(cam,G,count):
    x=G[3];u=torch.arange(x.numel(),device=x.device).reshape_as(x)
    b=torch.sin((u%307)*.03)
    y=S0.render(cam,*G)["rgb"]
    i=torch.arange(y.numel(),device=x.device).reshape_as(y)
    r=torch.cos((i%179)*.042)
    del i
    _,v,g=adjoint(cam,G,y-r,count)
    h=S0.render(cam,*S0.set_rgb(G,b))["rgb"]
    left=(h.double()*g).sum();right=(v.double()*b).sum()
    err=float((left-right).abs()/(h.double().norm()*g.double().norm()).clamp_min(1.))
    return err
def run(sc,t):
    p=U.dest(sc,t,"all")
    req=dict(scene=sc,inputs=N,tag=t,parts=[1,4,16],script=rec.sha(Path(__file__).resolve()),op=rec.sha(Path(U.__file__).resolve()))
    if (p/"verified.json").exists():rec.verify(p,req);return
    st=timestamp();torch.cuda.reset_peak_memory_stats()
    rec.put(p/"request.json",req);entries=[];sources=[];allinfo=[]
    for k in ["M0","K"]:
        # First establish identical forward operators, using the single-pass diagnostic separately.
        def record(cam,g):return check(cam,g,1)
        with patch.object(S0,"verify_w",record):
            S,cams,c0,tr,info=U.load(sc,k)
        sources.append(tr);allinfo.append(info)
        for idx,m in enumerate(S[0]):
            cam=m["cam"];op=m["op"]
            w=S0.render(cam,*op)["alpha"].double().sum()
            for count in req["parts"]:
                sec=timestamp()
                err=tr[idx]["adjoint"] if count==1 else check(cam,op,count)
                if count==1:v=m["v"]/m["weight"]
                else:v=adjoint(cam,op,None,count)[1][:,0]
                total=float(v.double().sum())
                relative=float(abs(total-w)/w)
                row=dict(scene=sc,inputs=N,model=k,source=idx%N,standard=int(idx>=N),count=count,
                      signed=err,mass=relative,seconds=timestamp()-sec,support=int((v>0).sum()),maxmass=float(v.max()))
                entries.append(row)
                assert math.isfinite(err+relative)
                if err>=1.e-6 or relative>=1.e-6:
                    print("OP_DEFECT",sc,N,k,idx,count,err,relative,flush=True)
            print("OP_CHECK",sc,N,k,idx,flush=True)
        del S,c0,cams,m,op,v;gc.collect();torch.cuda.empty_cache()
    for k in ("meta","mu","train","pin"):assert allinfo[0][k]==allinfo[1][k]
    for a,b in zip(*sources):
        for k in ("source","standard","height","width","image","intrinsics","weight"):assert a[k]==b[k]
    files=[p/"request.json"]
    for key,rows in [("M0",sources[0]),("K",sources[1]),("checks",entries)]:
        f=p/(key+".csv");rec.table(f,rows);files.append(f)
    f=p/"info.json";rec.put(f,allinfo);files.append(f)
    rec.seal(p,req,files,seconds=timestamp()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(p,req);print("CHUNK_LOCK",sc,N,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;T.setup()
    for scene in ["garden","bonsai"]:run(scene,"part1")
