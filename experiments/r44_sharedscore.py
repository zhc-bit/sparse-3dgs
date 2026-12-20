"""44G16-M score frozen geometry x appearance swap. Re-read each target only after all 12 outputs verified."""
from . import r44_commonview as F
from .r44_commonview import U,P,H,T,B,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,timestamp,mean,MODELS,HEADS,MODES
OLD={"bonsai5":"d03cf4f652454d7de763038ae0146f2e0ac6ccdf84d5c5de1385f25f9c4d5b61","bonsai3":"9b9dccb1a0cf780acba0bc4e3e3c1b7d2600415924f91385ae3f7470beea9234","garden5":"52b28e4bf56ec9117faf2d79bcf353042e570f8216a535bcb68a91b1ae9f9121","garden3":"393f560201e0ad74e84d7ceb6c6a5c48fb97e558c61d820cf381d4e3e3cf133f"}
def read(cam,j,x,s,u,gt,o):
    out=[]
    for model in MODELS:
        for head in HEADS:
            for mode in MODES:
                im=x[model][head,mode];ps=H.psnr(im,gt)
                err=(im.astype("f8")-gt.astype("f8")/255.)**2
                se=err.mean(2)
                assert abs(-10.*math.log10(se.mean())-ps)<1.e-8
                base=o[j,model,mode]
                if head=="AsIs":assert abs(ps-base)<1.e-8
                out.append(dict(index=j,idx=cam["idx"],part=cam["part"],n=se.size,model=model,head=head,mode=mode,
                      psnr=ps,shift=ps-base,total=float(se.sum()),Ns=int(s.sum()),strong=float(se[s].sum()),
                      Nj=int(u.sum()),joint=float(se[u].sum())))
    return out
def summary(rows):
    stats=[];parts=[]
    for mode in MODES:
        for name in HEADS:
            pairs={}
            for model in MODELS:
                z=[x for x in rows if x["mode"]==mode and x["head"]==name and x["model"]==model]
                assert len(z)==10 and [q["index"] for q in z]==list(range(10))
                pairs[model]=z
                alt=[x for x in rows if x["mode"]==mode and x["head"]=="MeanDC" and x["model"]==model]
                for r,d in zip(z,alt):
                    assert r["index"]==d["index"] and r["part"]==d["part"]
                    r["angular"]=r["psnr"]-d["psnr"]
                for part in ["all","near","wide"]:
                    u=[x for x in z if part in ["all",x["part"]]]
                    stats.append(dict(mode=mode,model=model,head=name,subset=part,
                       avg=mean(x["psnr"] for x in u),delta=mean(x["shift"] for x in u),win=sum(x["shift"]>1.e-9 for x in u),
                       angular=mean(x["angular"] for x in u),angwin=sum(x["angular"]>1.e-9 for x in u)))
            delta=[]
            for m,k in zip(pairs["M0"],pairs["K"]):
                assert all(m[v]==k[v] for v in ["index","idx","part","Ns","Nj","n"])
                diff=k["psnr"]-m["psnr"]
                scale=diff/(m["total"]-k["total"]) if m["total"]!=k["total"] else 10./(m["total"]*math.log(10.))
                s1=(m["strong"]-k["strong"])*scale
                s2=(m["joint"]-k["joint"])*scale
                delta.append(dict(part=m["part"],difference=diff,high=s1,shared=s2,other=diff-s2,
                     win=int(diff>1.e-9),highwin=int(s1>1.e-9),sharedwin=int(s2>1.e-9)))
            for part in ["all","near","wide"]:
                z=[x for x in delta if part in ["all",x["part"]]]
                parts.append(dict(mode=mode,head=name,subset=part,lo=min(x["difference"] for x in z),hi=max(x["difference"] for x in z),
                  **{key:mean(q[key] for q in z) for key in ["difference","high","shared","other"]},
                  **{key:sum(q[key] for q in z) for key in ["win","highwin","sharedwin"]}))
    return stats,parts
@torch.no_grad()
def score(sc,h,t,dest):
    p=P.root(sc,t);rec.match(p/"verified.json",h);q=rec.verify(p)["request"]
    assert q==F.request(sc,t,q["pin"],q["source"])
    state,previous,heads=F.load(sc,q["source"],q["pin"])
    pred=H.U.table(p/"sealed.csv");assert len(pred)==10
    test=P.dest(sc)/"test";assert rec.verify(test)["request"]["lock"]==state[3]["lock"]
    b=B.folder(sc,"common1");prior=OLD[sc+str(N)];rec.match(b/"verified.json",prior)
    assert rec.verify(b)["request"]["lock"]==q["prior"]
    old={(int(x["index"]),x["model"],x["method"]):float(x["psnr"]) for x in H.U.table(b/"views.csv") if x["region"]=="Full"}
    assert len(old)==100
    out=B.folder(sc,dest)
    req=dict(scene=sc,inputs=N,pin=h,tag=t,dest=dest,source=q["pin"],prior=prior,test=rec.sha(test/"verified.json"),
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,F.__file__,H.__file__,B.__file__)})
    if not (out/"verified.json").exists():
        rec.put(out/"request.json",req);torch.cuda.reset_peak_memory_stats();st=timestamp()
        rows=[];files=[out/"request.json"]
        for j in range(10):
            cam,proof,ans,s,u=F.runview(state,previous,heads,j)
            assert {k:str(v) for k,v in proof.items()}==pred[j]
            gt=B.imgread(test/cam["name"])
            rows+=read(cam,j,ans,s,u,gt,old)
            print("APPEAR",sc,N,j,len(rows),flush=True)
            del ans,gt;gc.collect()
        totals,paired=summary(rows)
        assert len(rows)==120 and len(totals)==36 and len(paired)==18
        for title,x in [("views",rows),("report",totals),("paired",paired)]:
            f=out/(title+".csv");rec.table(f,x);files.append(f)
        rec.seal(out,req,files,seconds=timestamp()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(out,req)
    print("SAME_RESULT",sc,N,rec.sha(out/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="same1");p.add_argument("--dest",default="same1")
    p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    a=p.parse_args();assert __debug__;T.setup()
    for sc,h in zip(SCENES,[a.bonsai,a.garden]):
        score(sc,h,a.tag,a.dest);gc.collect();torch.cuda.empty_cache()
