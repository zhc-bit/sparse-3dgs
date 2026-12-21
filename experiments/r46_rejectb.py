"""45F2 / 44G24. All six prediction manifests must precede an independent scoring run."""
import argparse,os,csv,json,gc,hashlib
from pathlib import Path
import numpy as np
from . import r43_record as rec
from . import r46_regiongateb as A
HERE=Path(__file__).resolve()
ROOT=rec.ROOT
SELF=HERE.parents[3]
F1LOCK="7f2dc8d22fe45135f9937fb171b95a523fdbb19e755c84fcc7594bae2967e785"
REFS={"bonsai5":"35e0bb8d93d30cfe5664020f5bd49dcc237f143b13c4aba8157289e8e2e0568c","garden5":"0172b61fef9a27656e20b819810f90ed8cdd8ed16c89b389c8941ff0b9b98bce","bonsai3":"356749ed9b633467e65f466004d4f11b9b2e77aae0a1f976258bc0a4c36ae9bc","garden3":"47c1db321bbe044c0a748a09b1de23846781a60aabf929554e01467fb73f42cb","scan37":"7f2dc8d22fe45135f9937fb171b95a523fdbb19e755c84fcc7594bae2967e785","scan40":"7f2dc8d22fe45135f9937fb171b95a523fdbb19e755c84fcc7594bae2967e785"}
def base(k):
    j=46 if k.startswith("scan") else 44
    return rec.checked(ROOT/("sparse-round"+str(j))/"job-18193332")
def path(tag,k,stage):
    assert k in REFS and tag.isalnum() and stage in ("pred","score","lock")
    root=base(k)/"results/45F2-select"/tag/stage
    if stage=="lock":root=base("scan37")/"results/45F2-select"/tag/stage
    else:root=root/k
    return rec.checked(root)
def specs(k):
    assert k in REFS
    if k.startswith("scan"):
        return ("Post","B","Local")
    return ("Extend","Native")
def info(tag,k):
    assert SELF==base(k)
    return dict(group=k,tag=tag,previous=REFS[k],methods=list(specs(k)),arms=list(A.NAMES),radii=list(A.RADII),
        code=rec.sha(HERE),gate=rec.sha(Path(A.__file__)),commit=rec.checked(HERE.parents[1]/"source-commit.txt").read_text().strip())
def table(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def validate(tag,k,h=None):
    p=path(tag,k,"pred")
    if h:rec.match(p/"verified.json",h)
    q=rec.verify(p)["request"]
    assert q["group"]==k and q["tag"]==tag and q["previous"]==REFS[k] and q["methods"]==list(specs(k))
    assert q["gate"]==rec.sha(Path(A.__file__)) and q["arms"]==list(A.NAMES)
    assert q==rec.read(p/"request.json")
    rows=table(p/"predictions.csv");assert len(rows)==len(specs(k))*len(A.NAMES)*2
    assert len({(x["camera"],x["form"],x["arm"]) for x in rows})==len(rows)
    assert {x["part"] for x in rows}=={"near","wide"}
    for part in ("near","wide"):
        r=[x for x in rows if x["part"]==part]
        assert [(x["form"],x["arm"]) for x in r]==[(m,a) for m in specs(k) for a in A.NAMES]
        for key in ("camera","known","mask","radius","energy","count","eligible","base"):
            assert len({x[key] for x in r})==1
        assert all(x["image"]==x["base"] for x in r if x["arm"]=="Low")
    return q,rows
def lock(tag):
    pins={};codes={}
    for k in REFS:
        q,r=validate(tag,k);pins[k]=rec.sha(path(tag,k,"pred")/"verified.json")
        codes[k]=q
    assert len({x["commit"] for x in codes.values()})==2
    p=path(tag,"scan37","lock")
    req=dict(tag=tag,pins=pins,codes=codes);rec.put(p/"request.json",req);rec.seal(p,req,[p/"request.json"]);rec.verify(p,req)
    print("F2_LOCK",rec.sha(p/"verified.json"),flush=True)
def frozen(tag,k,h):
    p=path(tag,k,"lock");rec.match(p/"verified.json",h);r=rec.verify(p)["request"]
    assert r["tag"]==tag and set(r["pins"])==set(REFS)
    for u in REFS:
        q,y=validate(tag,u,r["pins"][u]);assert q==r["codes"][u]
        if u==k:rows=y
    assert r["codes"][k]==info(tag,k)
    return rows
def predict(tag,k):
    q=info(tag,k);p=path(tag,k,"pred")
    if not (p/"verified.json").exists():
        test=A.selftest();print("F2_TEST",test,flush=True)
        rec.put(p/"request.json",q);rows=[]
        for meta,x,z,low,modes in inputs(k):
            assert tuple(modes)==specs(k)
            for record,*_ in A.render(x,z,low,modes):
                rows.append(dict(**meta,**record))
            print("F2_VIEW",k,meta["part"],int(z.sum()),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.seal(p,q,[p/"request.json",p/"predictions.csv"],test=test)
    assert validate(tag,k)[0]==q
    print("F2_PRED",k,rec.sha(p/"verified.json"),flush=True)
def score(tag,k,h):
    rows=frozen(tag,k,h)
    p=path(tag,k,"score")
    obtain,sig=truth(k)
    q=dict(prediction=rec.sha(path(tag,k,"pred")/"verified.json"),lock=h,truth=sig,**info(tag,k))
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);results=[];byradius=[]
        for meta,x,z,low,modes in inputs(k):
            y,fg=obtain(meta,x,z)
            assert y.shape==x.shape and (fg is None or fg.shape==z.shape)
            for record,values,w,r in A.render(x,z,low,modes):
                assert {k0:str(u) for k0,u in dict(**meta,**record).items()}==rows[len(results)]
                m,t=A.metrics(z,low,values,w,r,y,fg)
                lab=dict(**meta,form=record["form"],arm=record["arm"])
                results.append(dict(**lab,mean=record["mean"],applied=record["applied"],eligible=record["eligible"],**m))
                byradius.extend(dict(**lab,**v) for v in t)
            gc.collect()
        assert len(results)==len(rows)
        rec.table(p/"results.csv",results);rec.table(p/"radii.csv",byradius)
        rec.seal(p,q,[p/f for f in ("request.json","results.csv","radii.csv")])
    rec.verify(p,q);print("F2_SCORE",k,rec.sha(p/"verified.json"),flush=True)
from . import r46_foutb as H
def setup(k):
    assert k.startswith("scan");H.R.setup()
    return H.torch.no_grad()
def inputs(k):
    n=int(k[4:]);g=os.environ["CUDA_VISIBLE_DEVICES"]
    a=H.folder("dual1","lock");rec.match(a/"verified.json",F1LOCK);req=rec.verify(a)["request"]
    assert req["goals"]==H.prooflist("dual1",req["pins"])
    p=H.folder("dual1","pred",n);rec.match(p/"verified.json",req["preds"][str(n)])
    rec.verify(p,req["goals"][str(n)]);old=table(p/"forecast.csv")
    j=0
    for row,au,mask,items in H.maps(n,g,"dual1",req["pins"]):
        keep={}
        for val,raw,full in items:
            assert {a:str(v) for a,v in val.items()}==old[j];j+=1
            if val["method"] in specs(k):keep[val["method"],val["seed"]]=raw
        modes={m:tuple(keep[m,t] for t in (0,*H.SEEDS)) for m in specs(k)}
        meta=dict(scene=k,inputs=3,camera=row["camera"],part=row["part"])
        yield meta,mask["x"],mask["z"],mask["base"],modes
    assert j==56
def truth(k):
    from . import r46_fscoreb as E
    n=int(k[4:]);bank,h=E.truth(n);cam={v:(u,e) for v,u,e in H.F.P.cameras(n)}
    def read(meta,x,z):
        v=meta["camera"];u,e,im,fg=bank[v]
        assert np.array_equal(u,cam[v][0]) and np.array_equal(e,cam[v][1])
        return H.sh.numpy(im),H.sh.numpy(fg)
    return read,h
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("stage",choices=["test","pred","lock","score"])
    a.add_argument("tag");a.add_argument("key",nargs="?");a.add_argument("--pin")
    u=a.parse_args();assert __debug__ and u.tag.isalnum()
    if u.stage=="test":print("F2_TEST",A.selftest(),flush=True)
    elif u.stage=="lock":lock(u.tag)
    else:
        with setup(u.key):
            if u.stage=="pred":predict(u.tag,u.key)
            else:score(u.tag,u.key,u.pin)
