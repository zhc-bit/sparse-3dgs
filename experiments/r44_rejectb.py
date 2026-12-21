"""45F2 / 44G24. All six prediction manifests must precede an independent scoring run."""
import argparse,os,csv,json,gc,hashlib
from pathlib import Path
import numpy as np
from . import r43_record as rec
from . import r44_regiongateb as A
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
from . import r44_videorim as M
E=M.E
def setup(k):
    assert k in REFS and not k.startswith("scan") and int(k[-1])==E.N
    E.T.setup()
    return E.torch.no_grad()
def inputs(k):
    sc=k[:-1];s,rows=M.state(sc,REFS[k])
    d,q,route,req,past=s
    for i in range(2):
        record,_,x,z,low,opt,gen=E.versions(s,i)
        assert {k0:str(v) for k0,v in record.items()}==rows[i]
        r=req[i];j=int(r["index"])
        raw,_=E.samples(d,q,j,route,r)
        h,w,left,top,width,height=[int(r[m]) for m in ("H","W","left","top","width","height")]
        def up(v):return E.cv2.resize(v[top:top+height,left:left+width],(w,h),interpolation=E.cv2.INTER_LINEAR)
        modes={m:(gen[m],*(up(raw[m,seed]) for seed in E.SEEDS)) for m in specs(k)}
        for m,(_,v1,v2) in modes.items():
            assert np.array_equal(v1[z],opt[m+"1"]) and np.array_equal(v2[z],opt[m+"2"])
        meta=dict(scene=sc,inputs=E.N,camera=record["idx"],part=record["part"])
        yield meta,x,z,low,modes
def truth(k):
    sc=k[:-1];_,_,test,views,_,_,_=E.W.prior(sc,"band2",E.X.PINS[k])
    def read(meta,x,z):
        match=[a for a,hw in views if int(a["idx"])==meta["camera"] and a["part"]==meta["part"] and tuple(hw)==z.shape]
        assert len(match)==1
        img=E.B.imgread(test/match[0]["name"])
        return img.astype("f8")/255.,None
    return read,rec.sha(test/"verified.json")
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
