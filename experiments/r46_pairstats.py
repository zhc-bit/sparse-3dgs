"""46K13. Verify process receipts before reading a single trial. Aggregate per-scene medians and paired order effects."""
from . import r46_pairmonitor as M
from .r46_pairmonitor import BASE,SIX,order,folder,read,sha,put,csv,argparse,Path
from statistics import median,mean
import json,hashlib
COMMIT="43480c1cf9e463aeac1c12694b47d7acfe04b575"
def table(d,k,rows):
    with (d/(k+".csv")).open("x",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def extract(t,n,i,v,trace,proof):
    group=t+("Probe" if trace else "Time")+v
    d=folder(group,n,i);q=M.recheck(d);r=q["request"];dev=r["gpu"]
    assert n in M.PART[dev] and r["version"]==v and r["trace"]==trace and r["scan"]==n
    assert r["commit"]==COMMIT and r["cold"]==i and r["tag"]==group
    assert r["warm"]==(3 if trace or i==4 else 0)
    assert r["period"]==(1 if trace else order(n,i).index(v)+1)
    proof[d.name]=sha(d/"monitor.json")
    out=[];part={};digest=[]
    for j in range(r["warm"]+1):
        k="warm"+str(j) if j else "cold"
        M.check_data(d,k,n,j,r,part)
        item=read(d/k/"verified.json");u=item["result"]
        ev=item["events"];tt=lambda x:ev[x]["elapsed"]
        front=hashlib.sha256(json.dumps(u["source"],sort_keys=True).encode()).hexdigest()
        assert u["grid_s"]==tt("common") and tt("field")<tt("common")
        z=dict(scan=n,gpu=dev,trial=i,version=v,period=r["period"],warm=j,mode="hot" if j else "cold",
               field=tt("field"),grid=tt("common"),sh=tt("field")-tt("geometry_checks"),fit=tt("colour")-tt("appearance_input"),
               position=tt("position")-tt("depth_flow"),extinction=tt("extinction")-tt("graph"),pre=tt("geometry_checks"),peak=u["peak_b"]/1e9,bytes=u["model_bytes"],field_sha=u["model"],mesh=u["mesh"],
               geometry=u["geometry"],front=front,monitor=proof[d.name],begin=item["mono_start"],end=item["mono_start"]+item["elapsed"])
        out.append(z)
        if trace:
            a=read(d/k/"probe-hashes.json")
            h={t["stage"]:t["hash"] for t in a};assert len(h)==len(a)
            h.update(geometry=u["geometry"],mesh=u["mesh"],field=u["model"])
            digest.append(h)
    assert all(q["receipts"][k]==h for k,h in part.items())
    return out,digest
def report(t,trace,out):
    proof={};data=[];summary=[];stage=[];pairs=[]
    for n in SIX:
        if trace:
            rows,h=extract(t,n,1,"K",True,proof)
            assert len(h)==4 and len({r["front"] for r in rows})==1
            data+=rows
            for name in h[0]:
                assert all(list(q)==list(h[0]) for q in h)
                stage.append(dict(scan=n,stage=name,distinct=len({q[name] for q in h}),same=sum(a[name]==h[0][name] for a in h)))
            print("CROSS_PROBE",n,*(z["stage"] for z in stage if z["scan"]==n and z["distinct"]>1),flush=True)
            continue
        by={};valid=[]
        for i in (1,2,3,4):
            for v in order(n,i):
                rows,_=extract(t,n,i,v,False,proof);data+=rows;valid+=rows
                for r in rows:by[i,r["warm"],v]=r
            for j in range(4 if i==4 else 1):
                a,b=[by[i,j,v] for v in order(n,i)]
                assert a["gpu"]==b["gpu"] and a["end"]<=b["begin"]
                x=by[i,j,"K"];y=by[i,j,"R"]
                pairs.append(dict(scan=n,trial=i,order=order(n,i),warm=j,mode=x["mode"],**{k:x[k]-y[k] for k in ("field","grid","sh","fit","pre","peak","position","extinction")}))
        assert len(valid)==14 and len({r["front"] for r in valid})==1
        for v in "KR":
            allruns=[r for r in valid if r["version"]==v];assert len(allruns)==7
            print("PAIR_STABLE",n,v,*(len(set(r[k] for r in allruns)) for k in ("geometry","field_sha","mesh")),flush=True)
        for mode in ("cold","hot"):
            for v in "KR":
                x=[r for r in valid if r["version"]==v and r["mode"]==mode]
                assert len(x)==(4 if mode=="cold" else 3)
                summary.append(dict(scan=n,mode=mode,version=v,n=len(x),
                    **{k:median(z[k] for z in x) for k in ("field","grid","sh","fit","pre","peak","position","extinction")},
                    lo=min(z["field"] for z in x),hi=max(z["field"] for z in x),
                    geo=len({z["geometry"] for z in x}),mesh=len({z["mesh"] for z in x})))
    if not trace:
        assert len(data)==56 and len(proof)==32 and len(pairs)==28 and len(summary)==16
        for mode in ("cold","hot"):
            for v in "KR":
                r=[s for s in summary if s["mode"]==mode and s["version"]==v]
                print("PAIR_MED",mode,v,*[round(mean(z[k] for z in r),5) for k in ("field","grid","sh","fit","pre","peak","position","extinction")])
            for kind in ("KR","RK"):
                x=[s for s in pairs if s["mode"]==mode and s["order"]==kind]
                print("PAIR_ORDER",mode,kind,len(x),sum(z["field"]>0 for z in x),round(mean(z["field"] for z in x),5))
    else:assert len(data)==16 and len(proof)==4
    dest=BASE/out/("trace" if trace else "time")
    dest.mkdir(parents=True,exist_ok=False)
    req=dict(code=sha(Path(__file__).resolve()),tag=t,trace=trace,proof=proof)
    put(dest/"request.json",req)
    for k,q in (("raw",data),("medians",summary),("pairs",pairs),("stages",stage)):
        if q:table(dest,k,q)
    put(dest/"verified.json",dict(request=req,files={f.name:sha(f) for f in dest.iterdir()}))
    print("PAIR_TIME",int(trace),sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("--trace",action="store_true");p.add_argument("--out",default="score1")
    a=p.parse_args();assert a.tag.isalnum() and a.out.isalnum() and not a.trace and __debug__;report(a.tag,a.trace,a.out)
