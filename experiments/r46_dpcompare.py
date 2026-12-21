"""46P. Verify every completed score against its original model, then compare only like scene sets."""
from . import r46_dplock as D
from .r46_dplock import T,I,rec,table,home,SIX,Path,argparse,np
from statistics import mean,median
import math
BASE="261704ded25e51fcd7f513d9f27d4ccb3473891ad21d8ded3631a463de29c91b"
K=I.K5/"build1"
METRICS=("whole_psnr","fg_psnr","whole_ssim","fg_ssim","fg_L200","fg_hit5","fg_miss_rate","common_psnr","common_L200")
GEO=("keep","d2s_keep","s2d_keep","F1","F5","cap20","mean","bad","d2s_F1","s2d_F1","d2s_F5","s2d_F5")
def eq(a,b,eps=1.e-7):
    assert abs(float(a)-float(b))<eps,(a,b)
def verify(p,pin):
    rec.match(p/"verified.json",pin)
    return rec.verify(p)
def choose(rows,**f):
    r,=[a for a in rows if all(str(v)==a[k] for k,v in f.items())]
    return r
def baseline():
    p=K/"report/all";v=verify(p,BASE)
    assert v["request"]["tag"]=="build1"
    return v["request"]["check"],table(p/"scores.csv"),table(p/"times.csv")
def geo(d,n,key,mesh,lock):
    ok=rec.read(d/"ok.json")
    assert ok["scan"]==n and ok["key"]==key and ok["lock"]==lock
    for f,h in ok["files"].items():rec.match(d/f,h)
    rec.match(d/"lock.json",ok["stamp"])
    item=rec.read(d/"verified.json")["row"]
    assert item["mesh"]==mesh and item["arm"]==key
    src=rec.read(d/"output/dtueval-trace.json")
    assert src["inputs"]["mesh"]==mesh and src["inputs"]["scan"]==n and src["inputs"]["seed"]==23
    eq(src["inputs"]["density_mm"],.2)
    reg=rec.read(d/"region.json")
    assert reg["request"]["mesh"]==mesh
    rows={r["zone"]:r for r in reg["rows"]}
    assert set(rows)=={"outside","ambiguous","blocked","cropped","single","multi","common","fov","all"}
    r=rows["all"]
    for a,b in (("cd","keep"),("F1","F1"),("F5","F5"),("mean","mean")):eq(r[a],item[b])
    for c,b in (("d","d2s"),("s","s2d")):
        eq(r[c+"_sum20"]/r[c+"_kept"],item[b+"_keep"])
        eq(r[c+"_total"]/r[c+"_n"],item[b+"_mean"])
        for k in ("F1","F5"):eq(100.*r[c+"_"+k]/r[c+"_n"],item[b+"_"+k])
        assert r[c+"_n"]==item[b+"_n"] and r[c+"_n"]-r[c+"_kept"]==item[b+"_d20"]
    eq((item["d2s_keep"]+item["s2d_keep"])*.5,item["keep"])
    return {k:item[k] for k in GEO},rows,src["inputs"]["truth"],reg["request"]["source"],rec.sha(d/"ok.json")
def image(n,where,spec,pin,arms):
    k5=spec["K5"];p=K/"read"/f"scan{n}";s=verify(p,k5["read"])["request"]
    assert s["source"]==k5["source"] and s["new"]["files"]["field.json"]["sha"]==k5["field"]
    old=[u for u in table(p/"metrics.csv") if u["arm"]=="K5"]
    d=where/"images"/f"scan{n}";r=rec.verify(d)["request"]
    assert r["lock"]==pin and r["scene"]==n and r["source"]==k5["read"]
    sums=table(d/"summary.csv");assert [u["arm"] for u in sums]==["K5",*arms]
    active=table(d/"metrics.csv") if arms else []
    replay=table(d/"replay.csv") if arms else []
    assert len(active)==75*len(arms) and len(old)==75
    assert len(replay)==25*len(arms)
    totals={};detail=[]
    for name in ["K5",*arms]:
        tab=choose(sums,arm=name,scan=n)
        subset=[x for x in old+active if x["arm"]==name]
        assert len(subset)==75
        total={}
        for part in ("fg","whole","common"):
            vals=[x for x in subset if x["part"]==part]
            assert len(vals)==len({x["camera"] for x in vals})==25
            for key in ("psnr","ssim","L5","L200","hit5","miss_rate"):
                total[part+"_"+key]=mean(float(u[key]) for u in vals)
                eq(total[part+"_"+key],tab[part+"_"+key],1.e-9)
            for u in vals:
                b=choose(old,camera=u["camera"],part=part)
                assert all(u[q]==b[q] for q in ("n","pixels","windows"))
                eq(-10.*math.log10(float(u["mse"])),u["psnr"])
                eq(int(u["within5"])/int(u["n"]),u["hit5"])
                detail.append(dict(scan=n,method=name,part=part,camera=int(u["camera"]),
                    psnr=float(u["psnr"]),ssim=float(u["ssim"]),L200=float(u["L200"]),
                    dPSNR=float(u["psnr"])-float(b["psnr"]),dSSIM=float(u["ssim"])-float(b["ssim"])))
        if name!="K5":total["negative"]=sum(int(x["negative"]) for x in replay if x["arm"]==name)
        for part in ("fg","whole"):
            total[part+"_wins"]=sum(x["dPSNR"]>0 for x in detail if x["method"]==name and x["part"]==part)
        totals[name]=total
    return totals,detail,rec.sha(d/"verified.json")
def surface(region,n,arm,variant,rows):
    for zone,z in rows.items():
        u={k:v for k,v in z.items() if k not in ("scan","arm","zone")}
        region.append(dict(scan=n,method=arm,variant=variant,zone=zone,**u))
def delta(rows,arm,base,variant):
    a={x["scan"]:x for x in rows if x["method"]==arm and x["variant"]==variant}
    b={x["scan"]:x for x in rows if x["method"]==base and x["variant"]==("K5" if base=="K5" else variant)}
    shared=sorted(set(a)&set(b));count=len(shared)
    if not count:return
    for key in (*GEO,*METRICS):
        l=[b[n][key] for n in shared];r=[a[n][key] for n in shared]
        diff=[x-y for x,y in zip(l,r)]
        sign=-1 if key in ("keep","mean","d2s_keep","s2d_keep","bad","cap20","fg_L200","fg_miss_rate","common_L200") else 1
        leave=[mean(d for j,d in enumerate(diff) if j!=i) for i in range(count)] if count>1 else [float(diff[0])]
        yield dict(lhs=base,rhs=arm,variant=variant,key=key,count=count,scans=" ".join(map(str,shared)),
                   left=mean(l),right=mean(r),difference=mean(diff),median=median(diff),
                   left_wins=sum(sign*x>0 for x in diff),right_wins=sum(sign*x<0 for x in diff),min_loo=min(leave),max_loo=max(leave))
def run(t,h):
    branch=D.locked(t,h);where=home(t)
    records,k5,clock=baseline();rows=[];parts=[];views=[];fail=[];timing=[];inputs={}
    labels={"K5":"K5","DPO":"DPO","DPP":"DPP"}
    if t=="paired1":labels.update(DPO="DPG",DPP="DPS")
    for n in SIX:
        g=branch[str(n)];source=g["K5"];pr=records[str(n)]
        assert pr["read"]==source["read"]
        arms=[k for k in ("DPO","DPP") if D.good(g[k])]
        for k in ("DPO","DPP"):
            if k not in arms:
                assert t=="first"
                # The lock is the receipt after source verification. Rebuild it from its input.
                model,_=D.failed(n,k,{key:value for key,value in g[k].items() if key!="source"})
                assert model==g[k]
                fail.append(dict(scan=n,method=k,points=g[k]["count"],nan=g[k]["bad"],ply=g[k]["ply"]))
        image_tot,obs,images=image(n,where,g,h,arms)
        for x in obs:x["method"]=labels[x["method"]]
        views.extend(obs)
        p=K/"geo"/f"scan{n}"/"Native"
        v,reg,refm,refz,proof=geo(p,n,"Native",source["mesh"],source["source"])
        assert proof==pr["grid"]
        base=choose(k5,scan=n)
        for k,l in (("cd","keep"),("F1","F1"),("F5","F5")):eq(base[k],v[l])
        for k,l in (("psnr","fg_psnr"),("whole_psnr","whole_psnr"),("ssim","fg_ssim"),("L200","fg_L200")):eq(base[k],image_tot["K5"][l])
        rows.append(dict(scan=n,method="K5",variant="K5",**v,**image_tot["K5"]))
        surface(parts,n,"K5","K5",reg);inputs[str(n)]=dict(images=images,K5=proof)
        cold=choose(clock,scan=n,mode="cold")
        timing.append(dict(scan=n,method="K5",first=float(base["first_s"]),median_field=float(cold["field"]),
                           median_mesh=float(cold["common"]),peak=float(cold["peak"])))
        for arm in arms:
            q=g[arm];o=q["observed"]
            t0=rec.verify(T.P.prior(n,"mast","b"))["seconds"]
            t1=rec.verify(T.P.prior(n,"normal","b"))["seconds"]
            guard={}
            if t=="paired1":
                from . import r46_dppaired as Guard
                r=Guard.validate(n,arm,t,q["model"],q["guard"])
                assert r["empty"]==o["empty"] and r["active"]==o["propagations"]
                guard=dict(empty=r["empty"])
            timing.append(dict(scan=n,method=labels[arm],prior_points=t0,prior_normals=t1,fit=o["fit"],peak=o["peak"]/1.e9,
                native=o["native"],grid=o["common"],read=o["views"],load=o["load"],gaussians=o["gaussians"],
                propagated=o["propagations"],**guard))
            for key,kind in (("Native","native"),("Grid","grid")):
                p=where/"geo"/f"scan{n}"/(arm+key)
                values,reg,ss,zz,sig=geo(p,n,arm+key,q["artifacts"][kind]["sha"],h)
                assert ss==refm and zz==refz,(n,arm,key)
                inputs[str(n)][arm+key]=sig
                rows.append(dict(scan=n,method=labels[arm],variant=key,**values,**image_tot[arm]))
                surface(parts,n,labels[arm],key,reg)
        print("DP_VERIFIED",n,len(arms),images,flush=True)
    assert len(rows)==6+2*(12-len(fail)) and len(views)==75*(18-len(fail)) and len(parts)==9*len(rows)
    stats=[]
    for key in ("Native","Grid"):
        for a,b in (("DPO","K5"),("DPP","K5"),("DPP","DPO")):stats.extend(delta(rows,labels[a],labels[b],key))
    f=where/"report"
    req=dict(tag=t,lock=h,base=BASE,inputs=inputs,labels=labels,source=rec.sha(Path(__file__)))
    rec.put(f/"request.json",req);files=[f/"request.json"]
    for title,data in (("scores",rows),("view",views),("zones",parts),("cost",timing),("failures",fail),("contrasts",stats)):
        if not data:continue
        p=f/(title+".csv");rec.table(p,data);files.append(p)
    rec.seal(f,req,files);rec.verify(f,req)
    print("DP_REPORT",t,rec.sha(f/"verified.json"),len(rows),len(fail),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("first","paired1"));p.add_argument("pin")
    a=p.parse_args();assert __debug__;run(a.tag,a.pin)
