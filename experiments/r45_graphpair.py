"""Re-read the already sealed 45B3g correspondences. Revalidate the actual graph producer and RAFT dependency.
No weights, inference, images from the target bank, or new candidates used."""
from . import r45_trackref as V
from .r45_trackref import B,np,cv2,time,sha,Path,json,csv
from . import r45_vgraph as G
from .r45_vgraph import Q
PIN={"r45_vgraph.py":"087c1830b226f9587f595158dbb48e334d4ccac26ef105ab198c06c5076bd178","r45_vraft.py":"b96b907ad4a3157b05557faa62c6707e6049f9d8803dd55cb881f16bd5492fb7","r45_trackref.py":"d542a0da94cc3cafa381d0897a425b6b4a6324422b6862b5959ce164de84303b","r45_vbook.py":"977b42f5a645a89dc32bc5a0081f2b9d5340e8e6cb8345c133bdf26bb51587f4"}
def run(n,kind):
    for f in [G.__file__,Q.__file__,V.__file__,B.__file__]:
        p=Path(f).resolve();assert sha(p)==PIN[p.name]
    tag="graph1";src=B.ROOT/"motion"/tag/f"scan{n}"/kind
    h=sha(src/"verified.json");q=B.read(src/"verified.json",h)
    for f,x in q["files"].items():assert sha(src/f)==x
    req=q["request"]
    assert req["scan"]==n and req["tag"]==tag and req["kind"]==kind and req["source"]==B.LOCK
    assert req["codes"]=={k:v for k,v in PIN.items() if k!="r45_vraft.py"}
    out=B.ROOT/"motion"/"graph1d"/f"scan{n}"/kind;assert out.resolve()==out
    out.mkdir(parents=True,exist_ok=False)
    ticket=dict(tag="graph1d",source=B.LOCK,scan=n,kind=kind,pins=PIN,primary=h,code=sha(Path(__file__).resolve()))
    files=[out/"request.json"];B.write(files[0],ticket)
    start=time.monotonic();review=[];rows=[];half=[]
    with (src/"summary.csv").open() as f:primary=list(csv.DictReader(f))
    assert len(primary)==(12 if kind=="control" else 8)
    for r in primary:
        arm=r["arm"];model=r["model"];seed=int(r["seed"])
        a=V.get(n,arm)
        f=src/f"{model}-{arm}-{seed}.npz"
        assert f.name in q["files"]
        with np.load(f) as z:flow={k:z[k] for k in z.files}
        assert np.array_equal(flow["keep"],flow["count"]>0)
        assert (flow["keep2"]<=flow["keep"]).all()
        assert np.array_equal(flow["keep2"][1:],flow["count"][1:]>=2)
        if model=="Geometry" and arm in B.ARMS[:2]:
            for i in range(1,16):
                j=i//2
                if not np.isfinite(flow["E"][j]).all():continue
                center=V.invert(a["E"][0])
                desire=V.invert(a["E"][i])-center;d2=desire@desire
                actual=V.invert(a["E"][j])-center
                estimated=V.invert(flow["E"][j])-center
                half.append(dict(scan=n,arm=arm,frame=i+1,source=j+1,expected=actual@desire/d2,
                 ratio=estimated@desire/d2,error=float(np.linalg.norm(estimated-actual)*1000.)))
        def tracker(im,g):
            return dict(uv=flow["uv"],ncc=flow["ncc"],fb=flow["fb"],keep=flow["keep2"],count=flow["count"])
        # V.one reads image errors for bookkeeping. The exact same primary images are revalidated.
        if model in ("viewcrafter","cami2v"):
            im,signature,sec,peak=V.generated(model,n,arm,seed,a)
        else:
            if model=="Geometry":
                if "chart" not in locals():chart=V.chart(n)
            im,signature,sec,peak=V.raw(n,arm,a,model,seed,chart if model=="Geometry" else None)
        assert signature==r["hash"]
        z,table,file=V.one(n,arm,a,model,seed,im,[signature,float(r["source_seconds"]),int(r["peak"])],out,tracker)
        assert abs(z["first"]-float(r["first"]))<1.e-6
        review.append(z);rows+=table;files.append(file)
    for k,m in [("summary",review),("frames",rows),("halftime",half)]:
        if m:f=out/(k+".csv");V.table(f,m);files.append(f)
    B.write(out/"verified.json",dict(request=ticket,files={f.name:sha(f) for f in files},seconds=time.monotonic()-start))
    print("DOUBLE_LOCK",n,kind,sha(out/"verified.json"),flush=True)
if __name__=="__main__":
    n,kind,_,_=V.args();assert __debug__;run(n,kind)
