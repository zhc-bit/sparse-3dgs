"""46P. Read 25 held-out test views only after locking all twelve outcomes; reproduce every per-camera hash."""
from . import r46_dplock as D
from .r46_dplock import V as B,T,rec,I,Path,SIX,IDS,argparse,table,np
import torch,cv2,gc,time
from statistics import mean
def base(n,record):
    from .r46_score import Zones,io,V
    p=I.K5/"build1"/"read"/f"scan{n}"
    rec.match(p/"verified.json",record["read"])
    q=rec.verify(p)["request"]
    assert q["source"]==record["source"] and q["new"]["files"]["surface.ply"]["sha"]==record["mesh"]
    assert q["new"]["files"]["field.json"]["sha"]==record["field"]
    book=V.target(SIX);assert V.ready(SIX)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,SIX,book);assert sig==q["truth"] and len(bank)==25
    zones=Zones(n);assert zones.hashes==q["mask"]
    old=table(p/"metrics.csv");rows=[a for a in old if a["arm"]=="K5"]
    assert len(rows)==75
    return bank,zones,rows,q
def summarize(n,k,rows):
    z=dict(scan=n,arm=k)
    for group in ("whole","fg","common"):
        a=[x for x in rows if x["part"]==group]
        assert len(a)==len(set(int(x["camera"]) for x in a))==25
        for what in ("psnr","ssim","L5","L200","hit5","miss_rate"):
            z[group+"_"+what]=mean(float(x[what]) for x in a)
    return z
@torch.no_grad()
def score(n,t,h):
    from .r46_score import V
    branch=D.locked(t,h)[str(n)]
    d=D.home(t)/"images"/f"scan{n}"
    req=dict(scene=n,tag=t,lock=h,source=branch["K5"]["read"],measure=rec.sha(Path(V.measure.__code__.co_filename)),
             view=rec.sha(Path(V.__file__)),script=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req)
        torch.cuda.reset_peak_memory_stats();begin=time.monotonic()
        bank,zones,k5,spec=base(n,branch["K5"])
        lookup={v:(k,e,im,y,s) for v,k,e,im,y,s in bank}
        ref={(int(r["camera"]),r["part"]):r for r in k5}
        observations=[];models=[];logs=[]
        u=summarize(n,"K5",k5)
        known,=[v for v in table(I.K5/"build1"/"read"/f"scan{n}"/"summary.csv") if v["arm"]=="K5"]
        for key in set(u)-{"arm","scan"}:assert abs(u[key]-float(known[key]))<1.e-9
        models.append(u)
        arms=[v for v in ("DPO","DPP") if D.good(branch[v])]
        if not arms:
            print("DP_NO_MODEL",n,flush=True)
        for arm in arms:
            a=branch[arm];tr,r,src,m=T.verify(n,a["fit"],arm,a["model"])
            p=B.where(n,arm,a["grid"]);rec.match(p/"verified.json",a["gridHash"]);rec.verify(p)
            pred={int(x["camera"]):x for x in table(p/"cameras.csv")};assert set(pred)==set(lookup)
            g=B.load_model(tr/"model"/T.POINT,a["observed"]["gaussians"])
            rows=[]
            for v,k,e in B.rig(n):
                kk,ee,im,y,s=lookup[v]
                assert np.array_equal(k,kk) and np.array_equal(e,ee)
                image,proof=B.render(g,v,k,e,m,1600,1200)
                assert pred[v]=={name:str(z) for name,z in proof.items()},(arm,n,v)
                logs.append(dict(arm=arm,**proof))
                fg=s["fg"][0]&(y>0);areas=V.add_domain(s,zones.camera(k,e,y.double(),fg),fg)
                scores=V.measure(n,arm,v,0.,image["rgb"],image["z"],image["alpha"],im,y,areas)
                assert len(scores)==3
                for row in scores:
                    old=ref[v,row["part"]]
                    for key in ("n","pixels","windows"):assert int(row[key])==int(old[key])
                    row.update(hit5=row["within5"]/row["n"],miss_rate=row["miss"]/row["n"])
                    for key in ("psnr","ssim","L5","L200","hit5","miss_rate"):row["K5_"+key]=float(old[key])
                rows.extend(scores)
            models.append(summarize(n,arm,rows));observations.extend(rows)
            del g;torch.cuda.empty_cache()
        assert len(observations)==75*len(arms) and len(logs)==25*len(arms) and len(models)==len(arms)+1
        files=[d/"request.json"]
        for name,rows in (("summary",models),("metrics",observations),("replay",logs)):
            if rows:
                rec.table(d/(name+".csv"),rows);files.append(d/(name+".csv"))
        rec.seal(d,req,files,seconds=time.monotonic()-begin,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print("DP_IMAGES",n,rec.sha(d/"verified.json"),*[round(float(a["whole_psnr"]),6) for a in table(d/"summary.csv")],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("pin");p.add_argument("--scan",type=int,choices=SIX,nargs="+",required=True)
    q=p.parse_args();assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1)
    D.locked(q.tag,q.pin);T.entry("DPP")
    for n in q.scan:score(n,q.tag,q.pin);gc.collect();torch.cuda.empty_cache()
