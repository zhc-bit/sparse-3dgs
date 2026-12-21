"""45G3. Generate paired targets with identical noise, swapping only their ray slots."""
import os,sys,cv2,argparse,time
import numpy as np
import torch
from pathlib import Path
from . import r45_matrixnet as N, r45_matrixcam as A, r43_record as rec

HOME=rec.checked(rec.base(45)/"results/45G3-repeat")
SEEDS=(451101,451107)
PIN="070508093f78ab51efbe7daf1f9077f23f300da88e183dc2f0d27443257b2dac"
ENC=451099
PART={"0":(24,40),"1":(37,106)}
def load(n):
    base=HOME/"fresh1"/"sources"
    r=base/"lock";rec.match(r/"verified.json",PIN);q=rec.verify(r)["request"]
    assert set(q["pins"])==set(map(str,rec.DEV)) and q["tag"]=="fresh1"
    d=base/f"scan{n}";rec.match(d/"verified.json",q["pins"][str(n)])
    info=rec.verify(d)["request"]
    assert info["inputs"]==list(rec.INPUTS) and info["pairs"]==[[31,1],[34,46],[30,45],[12,9]] and info["scan"]==n
    with np.load(d/"three.npz",allow_pickle=False) as a:
        assert set(a.files)=={"K","E","rgb"}
        K,E,rgb=a["K"],a["E"],a["rgb"]
    assert K.shape==(11,3,3) and E.shape==(11,4,4)
    assert rgb.shape==(3,1200,1600,3) and rgb.dtype==np.uint8
    k,box=zip(*(A.canvas(x,1200,1600) for x in K))
    assert set(box)=={(64,0,384,512)}
    photos=np.stack([A.image(s,b) for s,b in zip(rgb,box[:3])])
    return info,np.stack(k),E,photos,q["pins"][str(n)]
def cond(net,features,rays,seed,swap):
    raw=net.prepare(features,rays,seed,joint=True)
    pin=N.tag(raw)
    r=raw["conds"]["ray"]
    assert not torch.equal(r[:,3],r[:,4])
    if swap:raw["conds"]["ray"]=r[:,[0,1,2,4,3]]
    return pin,N.tag(raw)
def sample(net,n,g,t):
    assert t=="fresh1"
    info,k,e,src,h=load(n)
    d=rec.checked(HOME/t/"sample"/f"scan{n}")
    req=dict(scan=n,tag=t,source=h,register=PIN,backbone=N.PIN,enc=ENC,seeds=list(SEEDS),steps=50,
        cfg=1.5,box=[64,0,384,512],pairs=info["pairs"],canvas=N.tag(src),gpu=g,
        code={Path(f).name:rec.sha(Path(f)) for f in [__file__,N.__file__,A.__file__]})
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];rows=[]
        torch.cuda.synchronize();start=time.monotonic();features=net.encode(src,ENC)
        encoded=N.tag(features);sec=time.monotonic()-start
        print("MAT_ENCODE",n,encoded,round(sec,3),flush=True)
        for j,pair in enumerate(info["pairs"]):
            indices=[0,1,2,3+2*j,4+2*j]
            y,D,c,err,condition=A.directions(k[indices],e[indices])
            assert D>0 and np.isfinite(y).all() and err<1.e-6
            print("MAT_RAYS",n,j,pair,D,err,condition,flush=True)
            for seed in SEEDS:
                test=[]
                for swap in (0,1):
                    ix=[0,1,2,4,3] if swap else list(range(5))
                    rays=y[ix]
                    pin,neutral=cond(net,features,rays,seed,swap)
                    name=f"pair{j}-s{seed}-x{swap}"
                    p=d/name
                    u=dict(scan=n,tag=t,pair=j,seed=seed,swap=swap,encoded=encoded,rays=N.tag(rays),pin=pin,
                           neutral=neutral,D=D,source=h,backbone=N.PIN,steps=50,code=req["code"])
                    if not (p/"verified.json").exists():
                        rgb,disp,out=net.infer(features,rays,seed,joint=True,steps=50)
                        assert out["pin"]==pin
                        with rec.produce(p/"prediction.npz") as f:np.savez(f,rgb=rgb,disp=disp)
                        rec.seal(p,u,[p/"prediction.npz"],result=out)
                    out=rec.verify(p,u)["result"]
                    assert out["pin"]==pin and N.tag(features)==encoded
                    with np.load(p/"prediction.npz",allow_pickle=False) as a:
                        assert set(a.files)=={"rgb","disp"}
                        assert N.tag(a["rgb"])==out["rgb"] and N.tag(a["disp"])==out["disp"]
                        positive=float((a["disp"]>0).mean())
                    row=dict(scan=n,pair=j,seed=seed,swap=swap,first=pair[swap],second=pair[1-swap],
                             directory=name,D=D,condition=condition,error=err,positive=positive,neutral=neutral,**out)
                    test.append(row);rows.append(row);files.extend([p/"verified.json",p/"prediction.npz"])
                one,two=test
                assert all(one[key]==two[key] for key in ("rng","finish","neutral","D"))
                assert one["neutral"]==one["pin"]!=two["pin"]
                print("MAT_PAIR",n,j,seed,round(one["seconds"]+two["seconds"],3),flush=True)
        assert len(rows)==16 and len({x["pin"] for x in rows})==16
        rec.table(d/"calls.csv",rows);files.append(d/"calls.csv")
        rec.seal(d,req,files,features=encoded,preparation=sec,seconds=time.monotonic()-start)
    rec.verify(d,req)
    print("MAT_SAMPLE",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=PART);a=p.parse_args()
    assert __debug__ and a.tag.isalnum() and os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
    cv2.setNumThreads(1)
    t=time.monotonic();net=N.Runner();torch.cuda.synchronize()
    print("MAT_BOOT",time.monotonic()-t,flush=True)
    for n in PART[a.gpu]:sample(net,n,a.gpu,a.tag)
