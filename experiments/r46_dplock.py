"""46P. Bind every first-run outcome, including explicit non-finite failures, all successful exports and images before reading new scores."""
from . import r46_dptrain as T,r46_dpnative as N,r46_dpviews as V
from .r46_dptrain import Path,rec,HOME,SIX,IDS,np,argparse,I,C,P
import csv,json
MESH={s+suffix:(s,k) for s in ("DPO","DPP") for suffix,k in (("Native","native"),("Grid","grid"))}
def table(f):
    with f.open("r") as a:return list(csv.DictReader(a))
def home(t):
    assert t.isalnum() and __debug__
    return rec.checked(HOME/"evaluation"/t)
def check(n,arm,q):
    h=q["model"];d,r,src,m=T.verify(n,q["fit"],arm,h)
    security={}
    if q["fit"]=="paired1":
        from . import r46_dppaired as Pair
        security=Pair.validate(n,arm,"paired1",h,q["guard"])
        assert q["native"]==q["grid"]=="paired1" and security["active"]==r["checks"][0]["propagations"]
    else:assert q["fit"] in ("a","b") and "guard" not in q
    assert r["request"]["source"]==rec.sha(Path(T.__file__))
    c=rec.read(d/"effective.json")
    assert c["seed"]==0 and c["points"]==r["request"]["prior"]["count"]
    assert len(c["cameras"])==3 and sorted(int(z["name"]) for z in c["cameras"])==list(IDS)
    files={};outcomes={}
    for stage in ("native","grid"):
        tag=q[stage];a=N.folder(n,arm,tag) if stage=="native" else V.where(n,arm,tag)
        rec.match(a/"verified.json",q[stage+"Hash"]);v=rec.verify(a);z=v["request"]
        assert z["scan"]==n and z["arm"]==arm and z["model"]==h and z["train"]==q["fit"] and z["tag"]==tag
        if stage=="native":
            assert z["cal"]==T.CAL[arm] and z["script"]==rec.sha(Path(N.__file__)) and z["unit"]==m["unit"] and z["origin"]==m["origin"]
            assert z["args"]==N.cli(n,a/"model")
            assert v["files"]["model/"+T.POINT]==r["files"]["model/"+T.POINT]
            desc=v["mesh"];outcomes["native"]=v["seconds"]
        else:
            assert z["render"]=="DPP" and z["cal"]==T.CAL["DPP"] and z["code"]["r46_dpviews.py"]==rec.sha(Path(V.__file__))
            desc=v["info"]["grid"]
            assert v["info"]["k_mesh"]==m["mesh"]
            assert [int(x["camera"]) for x in table(a/"sources.csv")]==list(IDS)
            views=table(a/"cameras.csv")
            assert [int(x["camera"]) for x in views]==[j for j,_,_ in V.rig(n)]
            for k in ("load","common","views"):outcomes[k]=v[k]
        assert desc["faces"]>0 and desc["vertices"]>0 and desc["sha"]==v["files"]["surface.ply"]
        files[stage]=dict(path=str(a/"surface.ply"),sha=desc["sha"],faces=desc["faces"],vertices=desc["vertices"])
    info=dict(points=c["points"],gaussians=r["checks"][0]["count"],propagations=r["checks"][0]["propagations"],
         fit=r["seconds"],peak=r["peak"],**outcomes,**security)
    return dict(artifacts=files,observed=info,source=rec.sha(src/"verified.json"),**q),c
def failed(n,arm,q):
    from plyfile import PlyData
    assert q["failed"]=="nonfinite" and q["fit"]=="a"
    d=T.location(n,q["fit"],arm);assert not (d/"verified.json").exists()
    src,z,m=T.bundle(n);a=rec.read(d/"request.json",q["request"])
    assert a["scan"]==n and a["arm"]==arm and a["inputs"]==rec.sha(src/"verified.json")
    assert a["args"]==T.argv(src,d/"model") and a["prior"]==m and a["source"]==rec.sha(Path(T.__file__))
    assert a["tag"]=="a" and a["cal"]==T.CAL[arm] and not a["init_only"]
    c=rec.read(d/"effective.json",q["effective"])
    l=rec.checked(I.W/"logs"/f"46P-Fit{n}{arm[-1]}A.log")
    rec.match(l,q["log"]);assert l.with_suffix(".rc").read_text().strip()=="1"
    x=PlyData.read(rec.match(d/"model"/T.POINT,q["ply"]))["vertex"].data
    bad=np.isnan(x["x"])
    keys=["x","y","z","opacity"]+[f"scale_{i}" for i in range(3)]+[f"rot_{i}" for i in range(4)]
    assert int(bad.sum())==q["bad"]>0 and len(x)==q["count"]
    for k in x.dtype.names:
        if k in keys:assert np.array_equal(bad,np.isnan(x[k])) and np.isfinite(x[k][~bad]).all()
        else:assert np.isfinite(x[k]).all()
    return dict(source=rec.sha(src/"verified.json"),**q),c
def good(model):return "failed" not in model
def join(n,plans):
    assert set(plans)==set(T.CAL)
    a,x=(check if good(plans["DPO"]) else failed)(n,"DPO",plans["DPO"])
    b,y=(check if good(plans["DPP"]) else failed)(n,"DPP",plans["DPP"])
    assert a["source"]==b["source"] and x["xyz"]==y["xyz"] and x["extent"]==y["extent"]
    for i,j in zip(x["cameras"],y["cameras"]):
        assert all(i[f]==j[f] for f in ("name","peers","rgb","normal","edge"))
    assert set(x["config"])==set(y["config"])
    assert all(x["config"][k]==y["config"][k] for k in x["config"] if k!="model_path")
    doc,u,root=I.original(n)
    return {"DPO":a,"DPP":b,"K5":dict(field=u["files"]["field.json"]["sha"],mesh=u["files"]["surface.ply"]["sha"],
        triplet=u["files"]["triplet.json"]["sha"],source=I.LOCK[SIX.index(n)%2],read=I.READ[str(n)])}
def proof():
    from . import r46_dppaired as Pair
    return {Path(f).name:rec.sha(Path(f)) for f in (I.__file__,T.__file__,N.__file__,C.__file__,V.__file__,Pair.__file__,__file__)}
def freeze(t,raw):
    assert set(raw)==set(map(str,SIX)) and t in ("first","paired1")
    for k in raw.values():
        assert set(k)==set(T.CAL)
        assert all((v["fit"]=="paired1")== (t=="paired1") for v in k.values())
        if t=="paired1":assert all(good(v) and "guard" in v for v in k.values())
    bank={}
    for n in SIX:
        bank[str(n)]=join(n,raw[str(n)])
        print("DP_PAIR",n,*[bank[str(n)][a].get("observed",{}).get("gaussians","FAIL") for a in T.CAL],flush=True)
    p=home(t)/"lock"
    q=dict(tag=t,models=bank,code=proof(),commit=I.CODE)
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("DP_LOCK",rec.sha(p/"verified.json"),flush=True)
def locked(t,h):
    p=home(t)/"lock";rec.match(p/"verified.json",h)
    r=rec.verify(p)["request"];assert r==rec.read(p/"request.json")
    assert r["tag"]==t and r["code"]==proof() and set(r["models"])==set(map(str,SIX))
    return r["models"]
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("models")
    a=p.parse_args();freeze(a.tag,json.loads(a.models))
