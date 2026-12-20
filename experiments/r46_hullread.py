"""46L1. Independent scoring after all predictions were sealed at the four scenes."""
from . import r46_hull as P
from .r46_hull import B,M,R,V,D,rec,io,torch,np,Path,mean,table,argparse,os,gc,DEV,NAMES,ARMS,INDEX
PINS={"24":"2efa91f7df72ce6369c860eb968a4b0bde4ec3f6b60038cbc448a7b386cab240","37":"d5548e106566c3f556c21f9f9f7086618b4f4c8d206b92f5665319cb3a87a4bb","40":"b4af6ee23906d8ca93fd40bc535f9d89eb34edf67941abb4ea6301dd703c807b","106":"6517e820023cc231b0ade19c1a20bd5b20f10c409677c5364053a9de01d2db34"}
def read(n,g,t,h):
    root=P.parent(t)/"lock";rec.match(root/"verified.json",h);q=rec.verify(root)["request"]
    assert q==dict(tag=t,pins=q["pins"],algebra=q["algebra"],**P.proof())
    P.cert(t,q["algebra"])
    p=P.folder(t,n,"pred");rec.match(p/"verified.json",q["pins"][str(n)])
    rec.verify(p,dict(tag=t,gpu=g,scan=n,algebra=q["algebra"],**P.proof()))
    rows=table(p/"digest.csv");details=table(p/"projection.csv");assert len(rows)==336 and len(details)==56
    return p,rows,details
@torch.no_grad()
def score(n,g,t,h):
    st=R.now()
    p,old,extra=read(n,g,t,h)
    src=D.root("time1","read")/f"scan{n}"
    rec.match(src/"verified.json",PINS[str(n)]);base=rec.verify(src)["request"]
    assert base["source"]==P.SRC
    book=V.target(DEV);assert V.ready(DEV)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,DEV,book);assert len(bank)==25 and base["truth"]==sig
    refs={v:(k,e,im,y,s) for v,k,e,im,y,s in bank}
    orig={(r["arm"],int(r["camera"])):r for r in table(src/"hash.csv")}
    before={(r["arm"],int(r["camera"]),r["part"]):r for r in table(src/"metrics.csv")}
    dest=P.folder(t,n,"read")
    req=dict(scene=n,tag=t,prediction=rec.sha(p/"verified.json"),lock=h,gpu=g,previous=PINS[str(n)],test=sig,
             code=dict(P.code(),read=rec.sha(Path(__file__))))
    if not (dest/"verified.json").exists():
        rec.put(dest/"request.json",req);rows=[];i=0;ctr=0
        for arm in ARMS:
            f,model=P.entry(n,g,arm)
            for v,k,e,m,r,d,a in P.pieces(n,f,arm):
                assert {k:str(z) for k,z in r.items()}==old[i];i+=1
                if m=="Base":
                    assert {k:str(z) for k,z in d.items()}==extra[ctr];ctr+=1
                if v in INDEX:continue
                cam,pose,im,y,regions=refs[v]
                assert np.array_equal(k,cam) and np.array_equal(e,pose)
                z=orig[arm,v];assert all(r[k]==z[k] for k in ("id","z","alpha"))
                if m=="Base":assert r["rgb"]==z["rgb"]
                selected={s:regions[s] for s in ("whole","fg")}
                u=V.measure(n,arm,v,0.,a["rgb"],a["z"],a["alpha"],im,y,selected)
                assert len(u)==2
                for line in u:
                    ref=before[arm,v,line["part"]]
                    for metric in ["L200","L5","mean_alpha"]+(["psnr","ssim"] if m=="Base" else []):
                        assert abs(float(line[metric])-float(ref[metric]))<1.e-7
                    line.update(method=m,dPSNR=line["psnr"]-float(ref["psnr"]),dSSIM=line["ssim"]-float(ref["ssim"]),
                            near=int(v in P.Cal.SIDE),extrapolate=d["extrapolate"],changed=d["changed"])
                    rows.append(line)
            del f,a;gc.collect();torch.cuda.empty_cache()
        assert i==336 and ctr==56 and len(rows)==600
        summary=[]
        for arm in ARMS:
            for m in NAMES:
                tab=dict(scan=n,arm=arm,method=m)
                for part in ("fg","whole"):
                    r=[x for x in rows if x["arm"]==arm and x["method"]==m and x["part"]==part]
                    assert len(r)==25
                    for name in ("dPSNR","dSSIM","psnr","ssim"):
                        tab[part+"_"+name]=mean(x[name] for x in r)
                    tab[part+"_win"]=sum(x["dPSNR"]>0. for x in r)
                    for j,k in enumerate(("far","near")):
                        tab[part+"_"+k]=mean(x["dPSNR"] for x in r if x["near"]==j)
                summary.append(tab)
        for title,result in (("summary",summary),("views",rows)):rec.table(dest/(title+".csv"),result)
        rec.seal(dest,req,[dest/z for z in ("request.json","views.csv","summary.csv")],
            seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(dest,req)
    print("HULL_SCORE",n,rec.sha(dest/"verified.json"),*[round(float(r["fg_dPSNR"]),6) for r in table(dest/"summary.csv") if r["method"]=="Hull"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=D.W.PART);p.add_argument("pin")
    z=p.parse_args();assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==z.gpu
    R.setup()
    for n in D.W.PART[z.gpu]:
        torch.cuda.reset_peak_memory_stats();score(n,z.gpu,z.tag,z.pin);gc.collect();torch.cuda.empty_cache()
