"""D14b. Rebuild the two distributions from complete signed evaluations, including rollback and task checks."""
from . import r43_record as rec
from pathlib import Path
import csv,statistics as st,numpy as np,argparse,re,json,hashlib
HOME=rec.base(44)
BASE=HOME/"results"
VOTES=BASE/"44F-taskvote"
ORIGINAL="72e8902efc53fe3164efc096b7fdbe28959af9f4a22fa2d96106ccb95fb50859"
SEAL="ad376275aaceab11b0b870e4c097731ddd3fb26b619a978f82c823469c1b84a0"
START={"Evidence":{"add":"33448a9fc170baeae2d6626c6457e2f5893a8bc2716dc45931cc715bd4f038db","score":"74ea217d2105bd9b16670b4ce80d9e38b4f7dece5b97a4940e53d15faed77b74"},"Random":{"add":"89a4d4b2f3dee5bcd8e8daa0ba4257887cb5053c02a74a1ee82c64db2c636662","score":"57d1ba53caf46be50599b22d8ebc12c3a5d7dd8c41435512528723c0547be913"}}
S=(24,37,40,106)
NEW=[f"I{i:02d}" for i in range(2,21)]+[f"S{i:02d}" for i in range(1,21)]
TYPES=["Evidence","Random"]+NEW
KEEP={24:72,37:974,40:1746,106:640}
MODES=("fix","exact","strong","risk","net","local","positive","robust")
def rows(p):return list(csv.DictReader(rec.checked(p).open()))
def get(p,pin):
    rec.match(p/"verified.json",pin)
    return rec.verify(p)
def same(a,b):assert abs(float(a)-float(b))<2.e-7,(a,b)
def token(x):
    h=hashlib.sha256()
    for k in sorted(x):
        a=np.ascontiguousarray(x[k])
        assert not a.dtype.hasobject
        h.update(json.dumps([k,a.shape,a.dtype.str],separators=(",",":")).encode()+b"\n")
        if a.size:h.update(memoryview(a).cast("B"))
    return h.hexdigest()
def choices():
    d=VOTES/"null1";source=get(d,SEAL);p=VOTES/"vote1";first=get(p,ORIGINAL)
    assert source["request"]["prior"]==ORIGINAL and source["request"]["policies"]==NEW
    draws=rows(d/"draws.csv")
    assert len(draws)==624
    masks={}
    for n in S:
        with np.load(p/f"scan{n}.npz",allow_pickle=False) as f:o=dict(f)
        with np.load(d/f"scan{n}.npz",allow_pickle=False) as f:q=dict(f)
        assert token(o)==first["plans"][str(n)] and token(q)==source["plans"][str(n)]
        for m in TYPES:
            act=o[m] if m in START else q[m]
            assert act.dtype==bool and act.sum()==KEEP[n]
            for side in (0,1):
                for bank in (0,1):
                    ind=(o["donor"]==side)&(o["bank"]==bank)
                    assert act[ind].sum()==o["Evidence"][ind].sum()
                    if m in NEW:
                        r,=[r for r in draws if int(r["scan"])==n and r["mode"]==m and int(r["side"])==side and int(r["bank"])==bank]
                        assert int(r["kept"])==act[ind].sum() and int(r["n"])==ind.sum()
                        assert int(r["changed"])==int((o["Evidence"][ind]!=act[ind]).sum())
            masks[n,m]=token(dict(selected=act))
    return masks
def pins(partial=False):
    ans=dict(START);logs={}
    for i in (0,1):
        name=f"44F-NullTest{i}A"
        log=HOME/"logs"/(name+".log")
        if not partial:
            assert rec.checked(log.with_suffix(".rc")).read_text().strip()=="0"
            logs[name]=rec.sha(log)
        names=[];z={}
        for line in rec.checked(log).read_text(errors="replace").splitlines():
            if line.startswith("NULL_START "):
                assert not z
                m=line.split()[1];z=dict(name=m)
            elif line.startswith("CAP_ADD_LOCK Long "):
                assert len(z)==1;z["add"]=line.split()[2]
            elif line.startswith("CAP_SCORE "):
                assert len(z)==2 and line.split()[1]==m;z["score"]=line.split()[2]
            elif line.startswith("NULL_DONE "):
                assert line.split()[1]==m==z.pop("name") and m not in ans and len(z)==2
                assert all(re.fullmatch(r"[a-f0-9]{64}",v) for v in z.values())
                ans[m]=z;z={};names.append(m)
        expect=[k for k in NEW if k[0]=="IS"[i]]
        if not partial:assert not z and names==expect
        else:assert names==expect[:len(names)]
    return ans,logs
def extract(m,h,masks):
    base,judge= ("f20a","f20read1") if m in START else ("f20b","f20bread1")
    tag=base+m+"Low";p=BASE/"44F-capJudge"/judge/m;d=BASE/"44F-fullAdd"/tag/"Long"
    a=get(d/"sealed",h["add"])["request"];b=get(p/"all",h["score"])["request"]
    assert a["tag"]==b["tag"]==tag and b["arms"]=={"Long":h["add"]} and b["batch"]==m
    assert a["key"]=="Long" and a["policy"]=="Low"
    out=[];tot=rows(p/"all/scenes.csv");assert len(tot)==4
    for n in S:
        root=d/f"scan{n}";read=p/f"scan{n}"
        r=get(root,a["pins"][str(n)]);g=get(read,b["pins"][str(n)])
        z=r["request"];v=r["summary"]
        assert z["mode"]==m and z["tag"]==tag and z["scan"]==n
        assert z["votes"]==(ORIGINAL if m in START else SEAL) and z["mask"]==masks[n,m]
        assert g["request"]["arms"]==b["arms"] and g["request"]["coverage"]==b["cover"]
        assert g["request"]["scan"]==n and g["request"]["batch"]==m
        assert v["kept_static"]==KEEP[n] and v["id_or_z"]==v["source_bad"]==0
        replay=rows(root/"reload.csv");back=rows(root/"rollback.csv")
        assert len(replay)==len(back)==108
        for j,(x,y) in enumerate(zip(replay,back)):
            assert int(x["idx"])==int(y["camera"])==j and x["passed"]=="True" and int(x["id_or_z"])==0
            assert x["deletion"]==y["deletion"] and x["result"]==y["new"]
            if j<12:assert int(x["cap_active"])+int(x["gained"])==0
        rec0,=rows(read/"scenes.csv")
        assert rec0 in tot and int(rec0["scan"])==n and rec0["arm"]=="Long"
        cells=rows(read/"area.csv");tasks=rows(read/"tasks.csv");views=rows(read/"views.csv")
        assert len(cells)==12 and len(tasks)==288 and len(views)==21
        assert len({x["camera"] for x in views})==21 and not set(int(x["camera"]) for x in views)&{22,25,28,42,43,46,47}
        for key in ("dPSNR","whole","gain","gain5"):same(st.mean(float(y[key]) for y in views),rec0[key])
        for key in ("newCorrect","oldRight","wrong","beyond20","blockedOK","blockedBad","changes"):
            same(sum(int(r[key]) for r in views),rec0[key])
        for q in cells:
            ex=q["exclude"];rule=q["rule"]
            t=[w for w in tasks if (w["exclude"],w["rule"])==(ex,rule)]
            assert len(t)==24 and {int(y["task"]) for y in t}==set(range(24))
            for r0 in t:same(float(r0["fixTask"])-float(r0["riskInside"]),r0["net"])
            same(q["local"],sum(float(x["net"]) for x in t))
            same(q["net"],float(q["fix"])-float(q["risk"]))
            assert int(q["positive"])==sum(float(x["net"])>0 for x in t)
            assert int(q["robust"])==sum(float(x["net"])>0 and float(x["strongTask"])>0 for x in t)
            if rule=="disc":
                for k in MODES:same(q[k],rec0[ex+k])
        row=dict(mode=m,scan=n,kept=KEEP[n],mask=masks[n,m],add=a["pins"][str(n)],score=b["pins"][str(n)])
        for k in MODES:row[k]=float(rec0["Union"+k])
        for k in ("dPSNR","whole","gain","gain5","newCorrect","wrong","beyond20","changes","active","tasks","virtual"):
            row[k]=float(rec0[k])
        out.append(row)
    return out
def mean4(data):
    assert [r["scan"] for r in data]==list(S)
    k=data[0]["mode"]
    y=dict(mode=k,kind="E" if k=="Evidence" else "I" if k=="Random" else k[0])
    for key in MODES+("dPSNR","whole","gain","gain5"):
        y[key]=st.mean(r[key] for r in data)
    y["both"]=int(all(x["robust"]>=2 for x in data if x["scan"] in (37,40)))
    for r in data:
        for key in ("net","risk","robust","changes","newCorrect","beyond20"):y[key+str(r["scan"])]=r[key]
    return y
def compare(data):
    out=[];orig=data[0]
    assert orig["mode"]=="Evidence" and len(data)==41
    for group in ("I","S"):
        sub=[x for x in data if x["kind"]==group];assert len(sub)==20
        for key in ("net","risk","fix","exact","strong","local","positive","robust","dPSNR","whole","gain","gain5",
                    *[f"{a}{s}" for a in ("net","risk","robust") for s in S]):
            a=[x[key] for x in sub];ref=orig[key];ge=sum(z>=ref for z in a);le=sum(z<=ref for z in a)
            x=dict(kind=group,measure=key,ref=ref,mean=st.mean(a),median=st.median(a),sd=st.stdev(a),gap=ref-st.mean(a),
                  lo=min(a),q05=float(np.quantile(a,.05)),q95=float(np.quantile(a,.95)),hi=max(a),ge=ge,le=le,
                  ties=a.count(ref),both=sum(r["both"] for r in sub),joint=sum(r["net"]>=orig["net"] and r["risk"]<=orig["risk"]
                  and r["robust37"]>=orig["robust37"] and r["robust40"]>=orig["robust40"] for r in sub))
            out.append(x)
    return out
def main(t,test):
    assert t.isalnum() and __debug__
    m=choices();ref,logs=pins(test)
    if test:
        for k in ("Evidence","Random","I02","S01"):
            assert len(extract(k,ref[k],m))==4
        print("DATA_CHECK_ONLY",len(m),flush=True);return
    assert set(ref)==set(TYPES)
    y=[];allsc=[]
    for k in TYPES:
        x=extract(k,ref[k],m);allsc+=x;y.append(mean4(x))
    assert len(allsc)==164 and len(y)==41 and len({(x["scan"],x["mode"]) for x in allsc})==164
    z=compare(y);d=VOTES/t
    q=dict(original=ORIGINAL,seal=SEAL,logs=logs,pins=ref,code=rec.sha(Path(__file__)))
    rec.put(d/"request.json",q)
    for name,v in (("all",allsc),("draw",y),("summary",z)):rec.table(d/(name+".csv"),v)
    rec.seal(d,q,[d/file for file in ("request.json","all.csv","draw.csv","summary.csv")])
    rec.verify(d,q)
    print("NULL_SIGNED",rec.sha(d/"verified.json"),flush=True)
    for x in z:
        if x["measure"] in ("net","risk"):print("NULL_DIST",x["kind"],x["measure"],x["ref"],x["mean"],x["ge"],x["le"],x["both"],x["joint"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("--check",action="store_true")
    a=p.parse_args();main(a.tag,a.check)
