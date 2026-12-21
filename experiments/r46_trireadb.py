"""K16. Verify run identity, balanced periods, source seals and paired timing. CPU aggregation only."""
from . import r46_trimonitorb as W,r46_checkmem as guard,r43_record as rec
from .r46_trimonitorb import Path,SIX,BASE
import csv,argparse,statistics as st,itertools
def inputs():
    from . import r46_warp as Z,r46_exactvjp as F,r46_pairlock as ref
    ident={"K":""}
    for mode in ("R","Z"):
        _,_,p,q=F.data() if mode=="R" else Z.data(mode)
        rec.verify(p,q)
        ident[mode]=rec.sha(p/"verified.json")
    k13="f296bb72300338de2dcdb83c67d2dd9960682eb8fd13fa8ba77d8ef705acfb21"
    refs=ref.locked("time1",k13)
    for n in SIX:
        a=refs[str(n)]["R"]
        for f in ("geometry.npz","angles.bin","field.json","surface.ply","median.npz"):ref.artifact(n,"R",a,f)
    return refs,ident
def assemble(t):
    assert t.isalnum() and W.design()
    refs,ident=inputs();cross=W.qualification();hw=W.hardware()
    req=dict(tag=t,commit=Path("source-commit.txt").read_text().strip(),files=W.code(),code=rec.sha(Path(__file__)),
             qualification=cross,ops=ident,hardware=hw)
    runs=[];pins={}
    for gpu,ns in W.PART.items():
        for n in ns:
            prior=refs[str(n)]["R"]
            for k in (0,2,3):assert hw[gpu].split(", ")[k]==prior["hw"].split(", ")[k]
            for i in range(1,7):
                for period,mode in enumerate(W.order(n,i),1):
                    d=W.folder(t+"Time"+mode,n,i)
                    m=W.recheck(d);j=m["request"]
                    assert j==dict(scan=n,tag=t+"Time"+mode,gpu=gpu,cold=i,trace=False,qualification=cross,version=mode,
                        period=period,warm=1,files=req["files"],hardware=hw[gpu],commit=req["commit"])
                    assert W.read(d/"launch.json")==j and guard.verify(m["identity"],325)
                    samples=list(csv.DictReader((d/"gpu.csv").open()))
                    assert m["samples"]==len(samples) and len(samples)>8 and m["identity"]["gpu"]==gpu
                    pid=str(m["identity"]["driver"])
                    assert {r["processes"] for r in samples}<=set(("",pid)) and any(r["processes"]==pid for r in samples)
                    assert int(m["peak"])==max(int(x["memory_MiB"]) for x in samples)
                    pins[d.name]=rec.sha(d/"monitor.json")
                    for r,kind in enumerate(("cold","warm1")):
                        checks={};W.check_data(d,kind,n,r,j,checks)
                        assert all(m["receipts"][key]==v for key,v in checks.items())
                        f=d/kind;q=W.read(f/"verified.json");a=q["request"];b=q["result"];e=q["events"];view=W.read(f/"retained.json")
                        assert a["vjp"]==ident[mode] and a["input"]==prior["source"]
                        if mode!="K":
                            hashes=view["prior"]
                            for name,h in hashes["current"].items():assert prior["files"][name]["sha"]==h
                            assert b["geometry"]==prior["geometry"]
                        def time(k):return float(e[k]["elapsed"])
                        assert 0.<time("depth_flow")<time("position")<time("common")<=time("receipts")<=q["elapsed"]
                        assert abs(time("common")-b["grid_s"])<1.e-7
                        runs.append(dict(scan=n,gpu=gpu,trial=i,period=period,arm=mode,kind=kind,elapsed=q["elapsed"],
                            grid=b["grid_s"],position=time("position")-time("depth_flow"),setup=time("weights"),
                            colour=time("colour")-time("appearance_input"),peak=b["peak_b"],model=b["model"],
                            mesh=b["mesh"],geometry=b["geometry"],total_process=m["seconds"],sample_peak=m["peak"],
                            pid=m["identity"]["process"],driver=m["identity"]["driver"],monitor=pins[d.name]))
    assert len(pins)==72 and len(runs)==144
    req["monitors"]=pins
    return runs,req
def summary(rows):
    raw=[];out=[];summary=[]
    for kind in ("cold","warm1"):
        for a,b in (("Z","R"),("Z","K"),("R","K")):
            for n in SIX:
                delta=[]
                for i in range(1,7):
                    v={r["arm"]:r for r in rows if r["trial"]==i and r["scan"]==n and r["kind"]==kind}
                    assert len(v)==3 and {w["period"] for w in v.values()}=={1,2,3}
                    r=dict(scan=n,kind=kind,trial=i,against=a+b,pa=v[a]["period"],pb=v[b]["period"])
                    for k in ("elapsed","grid","position","peak","setup","colour"):
                        r[k]=v[b][k]-v[a][k]
                    r.update(pct=100*r["elapsed"]/v[b]["elapsed"],test=v[a]["elapsed"],base=v[b]["elapsed"])
                    raw.append(r);delta.append(r)
                z=dict(scan=n,kind=kind,against=a+b,wins=sum(x["elapsed"]>0 for x in delta))
                for k in ("test","base","elapsed","grid","position","peak","setup","colour","pct"):
                    z[k]=st.median(r[k] for r in delta)
                z["worst"]=min(x["elapsed"] for x in delta)
                z["best"]=max(x["elapsed"] for x in delta)
                out.append(z)
            m=out[-4:];x=[q["elapsed"] for q in m]
            y=dict(kind=kind,against=a+b,wins=sum(q["wins"] for q in m),positive=sum(v>0. for v in x),
                   omit=(sum(x)-max(x))/3.,minimum=min(x))
            for k in ("test","base","elapsed","grid","position","peak","setup","colour","pct"):
                y[k]=st.mean(r[k] for r in m)
            y["pass_gate"]=int(y["wins"]>=18 and y["positive"]==4 and y["elapsed"]>=.3 and y["omit"]>0)
            summary.append(y)
    assert len(raw)==144 and len(out)==24 and len(summary)==6
    return raw,out,summary
def main(tag):
    rows,q=assemble(tag);p=BASE/tag/"results"
    pairs,scenes,total=summary(rows)
    rec.put(p/"request.json",q)
    paths=[p/"request.json"]
    for k,x in (("reconstructions",rows),("pairs",pairs),("scenes",scenes),("summary",total)):
        f=p/(k+".csv");rec.table(f,x);paths.append(f)
    rec.seal(p,q,paths)
    rec.verify(p,q)
    for v in total:print("TRI_DIFF",v["kind"],v["against"],round(v["elapsed"],5),v["wins"],v["positive"],v["pass_gate"],flush=True)
    print("TRI_SIGNED",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag")
    main(p.parse_args().tag)
