"""Synthetic whole-ray and real camera regressions. Uses no GT or test images."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
if __package__:
    from . import r177_appearance as A
else:
    import r177_appearance as A
S = A.S


def primal(obs,c0,d,op):
    # Dense 15-column reference. Build the exact primal response matrix,
    # then repeat all 24 updates without using the centered dual kernel.
    n = d.size(1)
    v = torch.stack([obs[i]["v"]+obs[n+i]["v"] for i in range(n)],1)
    h = sum(u["v"] for u in obs)
    q = v.double()/v.double().sum(1,keepdim=True).clamp_min(1.e-20)
    x = S.design(S.unit(d),3)
    u = x-(q[:,:,None]*x).sum(1,keepdim=True)
    lam = d.double().new_tensor([1.]*3+[3.]*5+[6.]*7)*S.REG
    ut = u.transpose(1,2)
    inv = torch.linalg.solve((ut*v[:,None])@u+lam.diag(),ut)
    H = (u@inv).to(v.dtype)
    y = c = c0.clone()
    ext = f = c0.new_zeros(len(v),n,3)
    for step in range(1,25):
        g = S.REG*(y-c0)
        r = torch.zeros_like(ext)
        for t in obs:
            j = t["slot"]
            grad = op(t,y+ext[:,j],True)*t["weight"]
            g += grad
            r[:,j] += grad
        temp = (y-g/(h+S.REG)[:,None]).clamp(0.,1.)
        mu = (step-1.)/(step+2.)
        y,c = temp+mu*(temp-c),temp
        b = v[:,:,None]*ext-r
        target = H@b
        ext,f = target+mu*(target-f),target
    return c,v,b,f


def operate(u,x,g):
    a = u["matrix"]
    y = a@x
    return a.T@(y-u["y"]) if g else y


@torch.no_grad()
def main(out,device):
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(177609)
    torch.set_num_threads(2)
    ids = [22,25,28,4,38,0,8,44,18,40,6,7,13,16,17,19,20,21,36,37]
    for n in (3,5,10,20):
        rand = lambda *shape: torch.rand(*shape,device=device)
        m = 192
        pos,cameras,c0 = (rand(m,3)-.5)*.2,rand(n,3)+.3,rand(m,3)
        dirs = A.directions(pos,cameras)
        active = rand(m,n)>.25
        active[:16] = True
        active[16:19] = False
        active[17,0] = True
        obs = []
        for pixels in (168,80):
            for i in range(n):
                a = rand(pixels,m)
                a[a<.93] = 0.
                a[:,~active[:,i]]=0.
                a /= a.sum(1,keepdim=True).clamp_min(1.)
                w = 80./(2*pixels)
                obs.append(dict(slot=i,camera=ids[i],matrix=a,weight=w,v=w*a.sum(0),
                                y=rand(pixels,3)))
        c,v,b,f,info = A.solve(obs,c0,dirs,operate,block=13)
        c1,v1,b1,f1 = primal(obs,c0,dirs,operate)
        ok = v>0
        err = max(float((c-c1).abs().max()),float((f[ok]-f1[ok]).abs().max()))
        assert err<1.e-5,err
        assert info["history"][-1]["loss"] <= info["history"][0]["loss"]
        packed,diag=S.pack(dirs,v,b,c,block=16)
        geometry=hashlib.sha256(pos.cpu().numpy().tobytes()).hexdigest()
        file = out/f"{n}.bin"
        length = S.save(file,packed,cameras.cpu().numpy(),geometry)
        packed,eyes=S.load(file,geometry)
        reader = A.Reader(packed,eyes,pos,block=17)
        key=rand(9,3)+.2
        pred=torch.stack([reader.color(k) for k in key],1)
        query=A.directions(pos,key)
        slow=S.evaluate(packed,pos,eyes,query)
        const,coef,_=S.explicit(dirs,v,b,c)
        expected=const[:,None]+S.design(query,3)@coef
        worst=float((pred-expected).abs().max())
        assert worst<1.e-5 and torch.equal(pred,slow.float())
        source = torch.stack([reader.color(k) for k in cameras],1)
        gap=float((source-c[:,None]-f).abs()[ok].max())
        assert gap<1.e-5
        print(json.dumps(dict(n=n,m=m,updates=info["steps"],obs=len(obs),error=err,novel=worst,source=gap,
              histogram=info["m"],literal=diag["literals"],file_bytes=length,device=device)), flush=True)
        wrong = [dict(u) for u in obs]
        wrong[-1]["camera"]=999
        try:
            A.solve(wrong,c0,dirs,operate)
        except ValueError:
            pass
        else:
            raise AssertionError("wrong camera at second scale")
    print("PASS")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    main(args.output,args.device)
