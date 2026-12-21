"""46M5. Reproduce every checkpoint and evaluate support-controlled late increments after all predictions are bound."""
from . import r46_increments as F,r46_hullread as U
from .r46_increments import P,D,R,V,rec,io,torch,np,Path,table,argparse,os,gc,DEV,NAMES
from statistics import mean
def all_old(n,g,h,t):
    root=F.home(t)/"lock";rec.match(root/"verified.json",h)
    q=rec.verify(root)["request"];assert q==dict(tag=t,pins=q["pins"],algebra=q["algebra"],**F.proof())
    assert set(q["pins"])==set(map(str,DEV));F.certify(t,q["algebra"])
    p=F.path(t,n,"pred");pin=q["pins"][str(n)]
    rec.match(p/"verified.json",pin);rec.verify(p,F.spec(t,n,g,q["algebra"]))
    d=F.J.folder("trial3",n,"read")
    v=rec.read(d/"verified.json",OLD[str(n)])
    assert rec.verify(d)["request"]["lock"]==F.LOCK
    reference={(x["method"],int(x["camera"]),x["part"]):x for x in table(d/"views.csv")}
    return pin,table(p/"predictions.csv"),reference
OLD={"24":"a27512daa381575b1dafa5c8b8f4883d27f68c56b981ee1eade85fea094aed3b","37":"863859fffe438980ae89bf30d6f4f33e89672480fc36bf3baec2cd8195896595","40":"e18955b26a01ebcf2e9901e8ecbea9be7b0cc00a05054732c9d4326723e8292c","106":"70cb919e32765d57b3954828ff746c2a7cfb606c6d7f603e1fc34696b3e81ea8"}
def groups(a,band,im,fg):
    ids=a["id"].squeeze().long()
    allowed=ids>=0
    assert ids.min()>=-1 and ids.max()<len(band)
    z=torch.where(allowed,band[ids.clamp_min(0)],torch.full_like(ids,3))
    err=(a["rgb"].clamp(0.,1.)-im).square().mean(-1).double()
    counts=0;bottom=0.;sub={}
    for j,k in enumerate(("low","middle","high","missing")):
        active=fg&(z==j)
        sub[k+"_n"]=int(active.sum());sub[k+"_sse"]=float(err[active].sum())
        counts+=sub[k+"_n"];bottom+=sub[k+"_sse"]
    assert counts==int(fg.sum()) and abs(bottom-float(err[fg].sum()))<1.e-7
    return sub
@torch.no_grad()
def score(n,g,t,h):
    st=R.now()
    pin,old,ref=all_old(n,g,h,t)
    p=D.root("time1","read")/f"scan{n}"
    rec.match(p/"verified.json",U.PINS[str(n)]);prior=rec.verify(p)["request"];assert prior["source"]==P.SRC
    book=V.target(DEV);assert V.ready(DEV)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,DEV,book);assert len(bank)==25 and prior["truth"]==sig
    refs={v:(k,e,im,y,s) for v,k,e,im,y,s in bank}
    dest=F.path(t,n,"read")
    req=dict(scan=n,tag=t,lock=h,pin=pin,trial=OLD[str(n)],sig=sig,script=rec.sha(Path(__file__)),**F.proof())
    if not (dest/"verified.json").exists():
        rec.put(dest/"request.json",req);rows=[];extra=[];i=0
        for r,a,band,k,e in F.images(n,g):
            v=r["camera"];m=r["method"]
            assert {key:str(val) for key,val in r.items()}==old[i],(n,m,v,i)
            i+=1
            kk,ee,im,y,s=refs[v]
            assert np.array_equal(kk,k) and np.array_equal(ee,e)
            u=V.measure(n,"K",v,0.,a["rgb"],a["z"],a["alpha"],im,y,{key:s[key] for key in ("whole","fg")})
            assert len(u)==2
            for line in u:
                part=line["part"];ic=ref["KFree",v,part]
                assert all(abs(float(line[score])-float(ic[score]))<1.e-7 for score in ("L5","L200","mean_alpha"))
                if m in NAMES[:3]:
                    assert all(abs(float(line[score])-float(ref[m,v,part][score]))<1.e-7 for score in ("psnr","ssim"))
                line.update(method=m,dPSNR=line["psnr"]-float(ic["psnr"]),dSSIM=line["ssim"]-float(ic["ssim"]),near=int(v in P.Cal.SIDE))
                rows.append(line)
            sub=groups(a,band,im,s["fg"][0])
            extra.append(dict(scan=n,camera=v,method=m,**sub))
        assert i==len(old)==len(extra)==len(NAMES)*25
        summary=[]
        for m in NAMES:
            entry=dict(scan=n,method=m)
            for part in ("fg","whole"):
                take=[r for r in rows if r["method"]==m and r["part"]==part]
                assert len(take)==25
                for metric in ("psnr","ssim","dPSNR","dSSIM"):
                    entry[part+"_"+metric]=mean(q[metric] for q in take)
                for j,key in enumerate(("far","near")):
                    entry[part+"_"+key]=mean(q["psnr"] for q in take if q["near"]==j)
            summary.append(entry)
        files=[dest/"request.json"]
        for name,data in (("views",rows),("bands",extra),("summary",summary)):
            f=dest/(name+".csv");rec.table(f,data);files.append(f)
        rec.seal(dest,req,files,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(dest,req)
    b={x["method"]:float(x["fg_psnr"]) for x in table(dest/"summary.csv")}
    print("SUPPORT_SCORE",n,rec.sha(dest/"verified.json"),round(b["Support"]-b["Energy"],6),round(b["Support"]-b["Shuffle"],6),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=D.W.PART);p.add_argument("pin")
    a=p.parse_args();assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
    R.setup()
    def forbid(*a,**kw):raise RuntimeError("unexpected fit")
    F.J.Z.D3.step=F.J.Z.J.gradient=forbid
    for n in D.W.PART[a.gpu]:
        torch.cuda.reset_peak_memory_stats();score(n,a.gpu,a.tag,a.pin);gc.collect();torch.cuda.empty_cache()
