"""45G4. Classify inputs before sampling, use K only in the three source depth slots."""
from . import r45_matpairs as M
from .r45_matpairs import A,N,PART,ENC,SEEDS,rec,Path,np,torch,os,cv2,argparse,time
import csv
ARMS=("Metric","Flat","Flip")
ROOT=rec.checked(rec.base(45)/"results/45G4-source/cond1")
CODE="91df93e19884596db0d871db11106a4e5645f37eef03950e95ecc39ca63d8e8b"
MATPAIRS="b6acaf50638d09b26f511c0c6ae21d2f56b96ecb25381816f9e9d171eb9a704a"
def conds(z,D):
    assert z.shape==(3,128,128) and D>0 and np.isfinite(D)
    assert not z[:,:16].any() and not z[:,112:].any()
    assert np.isfinite(z).all() and np.all(z>=0)
    val=np.divide(D,z.astype("f8"),where=z>0,out=np.zeros_like(z,dtype="f8")).astype("f4")
    valid=(val>0)&(val<10)
    value=np.where(valid,(val-np.float32(1.1))*np.float32(2.),np.float32(0.))
    flat=np.zeros_like(value);flip=np.zeros_like(value)
    for j,active in enumerate(valid):
        if active.any():flat[j,active]=np.median(value[j,active])
        for y,keep in enumerate(active):
            flip[j,y,keep]=value[j,y,keep][::-1]
    assert np.array_equal(np.sort(flip,axis=-1),np.sort(value,axis=-1))
    def pack(x):
        p=np.stack([x,valid.astype("f4")],axis=1)
        assert np.isfinite(p).all() and not p[:,0][~valid].any()
        return p
    return dict(Metric=pack(value),Flat=pack(flat),Flip=pack(flip))
def test():
    y,x=np.indices((128,128))
    z=np.stack([.5+j*.1+x*.005+y*.001 for j in range(3)]).astype("f4")
    z[:,:16]=0;z[:,112:]=0;z[:,:,30:36]=0
    z[:,24,39]=.008;z[:,24,40]=.125
    for j in range(3):
        if j==1:z[2]=0
        if j==2:z[:]=0
        a=conds(z,1.25);x=a["Metric"][:,0]
        for v in ARMS:
            p=a[v]
            assert p.dtype==np.float32 and p.shape==(3,2,128,128)
            assert np.array_equal(p,conds(4*z,5.)[v])
            assert np.array_equal(p[:,1],(z>.125))
            assert not p[:,0][p[:,1]==0].any()
        m=a["Metric"][:,1]>0
        assert np.allclose(x[m]/2.+1.1,1.25/z[m],atol=3.e-7,rtol=1.e-6)
        for i in range(3):
            if m[i].any():assert np.ptp(a["Flat"][i,0][m[i]])==0
            for row in range(128):
                s=m[i,row];assert np.array_equal(a["Flip"][i,0,row,s][::-1],x[i,row,s])
    print("DGEN_TEST",3,rec.sha(Path(__file__)),flush=True)
class Runner(N.Runner):
    source=None
    @torch.no_grad()
    def prepare(self,features,rays,seed,joint=True):
        raw=super().prepare(features,rays,seed,joint=joint)
        if self.source is not None:
            assert joint and len(features)==3 and len(rays)==5
            flags=raw["mods_flags"]["depth"]
            assert flags[0].tolist()==[-1,-1,-1,1,1]
            d=raw["conds"]["depth"]
            flags[0,:3]=0;d[0,:3]=torch.as_tensor(self.source,device=d.device,dtype=d.dtype)
            assert not torch.count_nonzero(d[0,3:]) and not torch.count_nonzero(raw["conds"]["rgb"][0,3:])
            assert (d[0,:3,1].sum((1,2))>0).all() and torch.isfinite(d).all()
        return raw
def table(d):return list(csv.DictReader((d/"calls.csv").open()))
def depth(n,g,h,info,source):
    d=ROOT/"input";rec.match(d/"verified.json",h)
    q=rec.verify(d)["request"]
    assert set(q["pins"])==set(map(str,rec.DEV)) and q["arm"]==list(ARMS) and q["sourcecode"]==CODE
    assert q["tag"]=="cond1" and q["source"]==list(rec.INPUTS) and q["size"]==[96,128] and q["pad"]==16
    d=ROOT/"source"/f"scan{n}";pin=q["pins"][str(n)];rec.match(d/"verified.json",pin)
    src=rec.verify(d)
    assert src["request"]==dict(scan=n,gpu=g,cfg=info,original=source,**{k:q[k] for k in q if k!="pins"})
    with np.load(d/"depth.npz",allow_pickle=False) as f:z=f["z"]
    assert N.tag(z)==src["signature"]
    return z,pin
def old(n,g,info,source):
    d=M.HOME/"ctrl1"/"sample"/f"scan{n}"
    x=rec.verify(d);u=x["request"]
    assert u["scan"]==n and u["source"]==source and u["gpu"]==g and u["pairs"]==info["pairs"]
    assert u["code"]["r45_matpairs.py"]==MATPAIRS==rec.sha(Path(M.__file__))
    calls=table(d);book={(int(v["pair"]),int(v["seed"]),int(v["swap"])):v for v in calls}
    assert len(book)==len(calls)==8
    return rec.sha(d/"verified.json"),x["features"],book
def run(net,n,g,h):
    info,k,e,src,source=M.load(n)
    z,pin=depth(n,g,h,info,source)
    origin,encoded,base=old(n,g,info,source)
    d=rec.checked(ROOT/"sample"/f"scan{n}")
    req=dict(scan=n,tag="cond1",source=source,anchor=pin,lock=h,base=origin,backbone=N.PIN,enc=ENC,seeds=list(SEEDS),
              cfg=1.5,steps=50,pairs=info["pairs"],gpu=g,arms=list(ARMS),code={Path(f).name:rec.sha(Path(f)) for f in [__file__,M.__file__,N.__file__,A.__file__]})
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];rows=[];reps=[];details=[]
        start=time.monotonic()
        assert list(net.cfg.data.shift_scales.depth)==[1.1,2.] and net.cfg.data.use_depth_valid_only
        features=net.encode(src,ENC)
        assert encoded==N.tag(features)
        for j,pair in enumerate(info["pairs"]):
            ix=[0,1,2,3+2*j,4+2*j]
            y,D,c,err,condition=A.directions(k[ix],e[ix]);assert err<1.e-6
            cond=conds(z,D)
            m=cond["Metric"]
            for sid,cam in enumerate(rec.INPUTS):
                take=m[sid,1]>0
                changes=np.count_nonzero(m[sid,0]!=cond["Flip"][sid,0])
                assert changes>0 and np.array_equal(take,z[sid]>0)
                details.append(dict(scan=n,pair=j,camera=cam,valid=int(take.sum()),flipped=int(changes),
                     median=float(np.median(m[sid,0][take]))/2.+1.1,D=D))
            for seed in SEEDS:
                for swap in (0,1):
                    rays=y[[0,1,2,4,3]] if swap else y
                    ref=base[j,seed,swap]
                    net.source=None
                    oldpin,neutral=M.cond(net,features,rays,seed,swap)
                    assert ref["pin"]==oldpin and ref["neutral"]==neutral and float(ref["D"])==D
                    assert int(ref["first"])==pair[swap] and int(ref["second"])==pair[1-swap]
                    if n==PART[g][0] and j==swap==0 and seed==SEEDS[0]:
                        _,_,v=net.infer(features,rays,seed,joint=True,steps=50)
                        assert all(v[b]==ref[b] for b in ("pin","rng","finish","rgb","disp"))
                        reps.append(dict(scan=n,seed=seed,**v));print("DGEN_REPLAY",n,v["disp"],flush=True)
                    for a in ARMS:
                        net.source=cond[a]
                        key,stand=M.cond(net,features,rays,seed,swap)
                        assert key!=oldpin
                        name=f"{a}-p{j}-s{seed}-x{swap}";p=d/name
                        q=dict(scan=n,arm=a,pair=j,seed=seed,swap=swap,feature=encoded,input=key,old=oldpin,
                               new=N.tag(net.source),D=D,lock=h,code=req["code"])
                        if not (p/"verified.json").exists():
                            rgb,disp,v=net.infer(features,rays,seed,joint=True,steps=50)
                            assert v["pin"]==key and v["rng"]==ref["rng"] and v["finish"]==ref["finish"]
                            with rec.produce(p/"prediction.npz") as f:np.savez(f,rgb=rgb,disp=disp)
                            rec.seal(p,q,[p/"prediction.npz"],result=v)
                        v=rec.verify(p,q)["result"]
                        assert v["pin"]==key and all(v[b]==ref[b] for b in ("rng","finish")) and encoded==N.tag(features)
                        with np.load(p/"prediction.npz",allow_pickle=False) as f:
                            assert N.tag(f["disp"])==v["disp"] and N.tag(f["rgb"])==v["rgb"]
                            pos=float((f["disp"]>0).mean())
                        rows.append(dict(scan=n,arm=a,pair=j,seed=seed,swap=swap,first=pair[swap],second=pair[1-swap],
                             directory=name,D=D,neutral=stand,baseline=oldpin,condition=q["new"],positive=pos,**v))
                        files.extend([p/"verified.json",p/"prediction.npz"])
                        print("DGEN_CALL",n,j,seed,swap,a,round(v["seconds"],2),round(pos,4),flush=True)
                    assert len({r["pin"] for r in rows[-3:]})==3
                    print("DGEN_RESPONSE",n,j,seed,swap,len({x["disp"] for x in rows[-3:]}|{ref["disp"]}),flush=True)
        assert len(rows)==24 and len({v["pin"] for v in rows})==24
        assert len(reps)==int(n==PART[g][0])
        rec.table(d/"calls.csv",rows);rec.table(d/"conditions.csv",details)
        files.extend([d/"calls.csv",d/"conditions.csv"])
        rec.seal(d,req,files,features=encoded,replay=reps,seconds=time.monotonic()-start)
    rec.verify(d,req);print("DGEN_SAMPLE",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("test","sample"));p.add_argument("--gpu",choices=PART);p.add_argument("--lock")
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if a.mode=="test":test()
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
        net=Runner()
        for n in PART[a.gpu]:run(net,n,a.gpu,a.lock)
