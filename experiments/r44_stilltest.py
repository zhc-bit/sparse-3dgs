"""45E2s / 44G23. Compare time positions on the *same* physical target in frozen static guides."""
from . import r44_videoread as E,r44_videorim as R
from .r44_videoread import O,X,W,U,D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from statistics import mean
import json
SEEDS=E.SEEDS
def code():
    return dict(E.code(),**{Path(f).name:rec.sha(Path(f)) for f in (__file__,R.__file__)})
def compose(s,i):
    data,meta=s
    d,q,route,poses,state=data
    r=poses[i];j=int(r["index"]);idx=int(r["idx"]);part=r["part"]
    entry,checks,x,z,low,out,known=E.versions(data,i)
    assert {k:str(v) for k,v in entry.items()}==meta[i]
    guide=P.load(route/f"guide{j}.npz")["rgb"];guide[1:]=guide[15].copy()
    assert all(np.array_equal(x0,guide[15]) for x0 in guide[1:])
    h,w,left,top,width,height=[int(r[k]) for k in ("H","W","left","top","width","height")]
    assert z.shape==(h,w)
    mask=R.band(z);masks=dict(Zero=z,Rim=mask,Deep=z&~mask,Known=~z)
    def frames():
        for ix,seed in enumerate(SEEDS,1):
            stem=part+"-"+str(seed)+"-Still20";p=d/stem
            v=rec.read(p/"verified.json",q["clips"][stem])
            cfg=rec.read(p/"request.json",v["files"]["request.json"])
            assert cfg["guide"]==B.sha(guide) and cfg["length"]==20 and cfg["mode"]=="Still20" and cfg["seed"]==seed
            rec.match(p/"all.npy",v["files"]["all.npy"])
            movie=np.load(p/"all.npy",allow_pickle=False,mmap_mode="r")
            assert movie.shape==(20,576,1024,3) and movie.dtype==np.uint8
            assert np.array_equal(movie[15],np.rint(np.load(p/"target.npy",allow_pickle=False)*255.).astype("u1"))
            for k in range(1,20):
                a=movie[k,top:top+height,left:left+width].astype("f4")/255.
                y=cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR)
                assert y.shape==low.shape and y.dtype==np.float32 and np.isfinite(y).all() and y.min()>=0. and y.max()<=1.
                row=dict(index=j,idx=idx,part=part,seed=seed,frame=k+1,video=q["clips"][stem],guide=B.sha(guide[15]),
                         low=entry["Low"],raw=B.sha(movie[k]),image=B.sha(y),zero=entry["mask"],band=B.sha(mask),
                         delta16=0.,max16=0.)
                if k==15:
                    dif=abs(y[z]-out["Still20"+str(ix)])
                    assert np.max(dif)<=.5/255.+1.e-6
                    row.update(delta16=float(dif.mean()*255.),max16=float(dif.max()*255.))
                yield row,y
    return low,masks,frames()
def freeze(sc,tag,pin):
    key=sc+str(N);s=R.state(sc,pin);d=P.root(sc,tag)
    req=dict(scene=sc,inputs=N,tag=tag,e1=pin,code=code(),frames=[2,20],mode="Still20",seeds=list(SEEDS),precision="uint8")
    if not (d/"verified.json").exists():
        rows=[]
        for i in range(2):
            low,masks,frames=compose(s,i)
            for r,y in frames:rows.append(r)
        assert len(rows)==76
        rec.put(d/"request.json",req);rec.table(d/"predictions.csv",rows)
        rec.seal(d,req,[d/"request.json",d/"predictions.csv"])
    rec.verify(d,req);print("TIME_SEAL",key,rec.sha(d/"verified.json"),flush=True)
def window(trace):
    rows=[]
    for idx in sorted(set(x["idx"] for x in trace)):
        for seed in SEEDS:
            a=[v for v in trace if v["idx"]==idx and v["seed"]==seed]
            assert [r["frame"] for r in a]==list(range(2,21))
            row=dict(idx=idx,seed=seed,part=a[0]["part"])
            for name in ("ZeroMAE","RimMAE","DeepMAE","KnownMAE","FullPSNR","ZeroMSE"):
                b=[r[name] for r in a]
                row.update({name+"_"+l:mean(b[st-2:en-1]) for l,st,en in (("first",2,5),("middle",9,12),("pre",13,16),("end",17,20))})
                row[name+"_late"]=row[name+"_end"]-row[name+"_pre"]
                row[name+"_step"]=b[-1]-b[14]
                row[name+"_earlier"]=row[name+"_middle"]-row[name+"_first"]
                row[name+"_slope"]=sum((i-9)*v for i,v in enumerate(b[:15],2))/sum((i-9)**2 for i in range(2,17))
            rows.append(row)
    return rows
def score(sc,tag,pin,prior):
    key=sc+str(N);d=P.root(sc,tag);rec.match(d/"verified.json",pin);q=rec.verify(d)["request"]
    assert q["code"]==code() and q["scene"]==sc and q["inputs"]==N and q["tag"]==tag
    prev=B.folder(sc,"vcfill1");rec.match(prev/"verified.json",prior)
    v=rec.verify(prev)["request"];assert v["pin"]==q["e1"] and v["code"]==E.code()
    old=H.U.table(prev/"views.csv")
    s=R.state(sc,q["e1"]);exp=H.U.table(d/"predictions.csv");assert len(exp)==76
    _,_,test,cams,_,_,_=W.prior(sc,"band2",X.PINS[key]);assert rec.sha(test/"verified.json")==v["test"]
    f=B.folder(sc,tag)
    req=dict(scene=sc,inputs=N,tag=tag,seal=pin,prior=prior,code=code(),test=v["test"])
    if not (f/"verified.json").exists():
        rec.put(f/"request.json",req);rows=[];st=time.monotonic()
        for i in range(2):
            low,masks,frames=compose(s,i);z=masks["Zero"]
            j=s[0][4][1][i];cam,hw=cams[j];im=B.imgread(test/cam["name"])
            assert im.shape[:2]==tuple(hw) and im.shape==low.shape
            gt=im.astype("f8")/255.
            known=float(np.sum((low[~z].astype("f8")-gt[~z])**2)/3.)
            base=known+np.sum((low[z].astype("f8")-gt[z])**2)/3.
            r0,=[r for r in old if int(r["index"])==j and r["region"]=="Full" and r["method"]=="Low"]
            assert abs(U.stat(base/z.size)-float(r0["psnr"]))<1.e-7
            for r,y in frames:
                assert int(cam["idx"])==r["idx"] and cam["part"]==r["part"] and j==r["index"]
                assert {k:str(v) for k,v in r.items()}==exp[len(rows)]
                err=y.astype("f8")-gt;sq=np.mean(err**2,axis=-1);ab=np.mean(abs(err),axis=-1)*255.
                row={k:r[k] for k in ("idx","index","part","seed","frame","delta16","max16")}
                for group,mask in masks.items():
                    assert mask.any()
                    row[group+"N"]=int(mask.sum());row[group+"MAE"]=float(ab[mask].mean());row[group+"MSE"]=float(sq[mask].mean())
                assert row["RimN"]+row["DeepN"]==row["ZeroN"]
                row["FullPSNR"]=U.stat((known+row["ZeroMSE"]*row["ZeroN"])/z.size)
                if r["frame"] in (16,20):
                    full=low.copy();full[z]=y[z];assert abs(H.psnr(full,im)-row["FullPSNR"])<1.e-7
                    if r["frame"]==16:
                        nm="Still20"+str(SEEDS.index(r["seed"])+1)
                        o,=[u for u in old if int(u["index"])==j and u["method"]==nm and u["region"]=="Zero"]
                        assert abs(math.sqrt(row["ZeroMSE"])-math.sqrt(float(o["rgb"])/int(o["N"])))<=.5/255.+1.e-6
                rows.append(row)
            del low,masks,im,gt;gc.collect()
        assert len(rows)==76
        a=window(rows);assert len(a)==4
        rec.table(f/"frames.csv",rows);rec.table(f/"summary.csv",a)
        rec.seal(f,req,[f/"request.json",f/"frames.csv",f/"summary.csv"],seconds=time.monotonic()-st)
    rec.verify(f,req);print("TIME_SCORE",key,rec.sha(f/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["seal","score"]);p.add_argument("scene",choices=SCENES)
    p.add_argument("pin");p.add_argument("--prior");p.add_argument("--tag",default="vctime1")
    a=p.parse_args();assert __debug__ and a.tag.isalnum();cv2.setNumThreads(1)
    if a.phase=="seal":assert not a.prior;freeze(a.scene,a.tag,a.pin)
    else:assert a.prior;score(a.scene,a.tag,a.pin,a.prior)
