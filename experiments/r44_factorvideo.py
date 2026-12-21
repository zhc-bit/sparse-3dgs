"""45F3 / 44G25. Predict on all four factorial cells, globally lock all images, then score with original cameras."""
from . import r44_counterguide as F,r44_videorim as M
from .r44_videorim import E,O,X,W,U,D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from . import r44_regiongateb as A
import json
VROOT=rec.base(45)/"results/45F3-mip"
OLD=rec.base(45)/"results/45E1-mip/video1"
ROOT=rec.base(44)/"results/44G25-main"
KEYS=("bonsai5","garden5","bonsai3","garden3")
PINS={"bonsai3":"253c5d9cf20fae47ee31957beaa240370faf81476ce2b67e93c7f3625f4c470f","garden3":"52a41a8fb74987b4d79ebf6a312e84c0f4ef550ca56dd212b8093d0bbc058e70","bonsai5":"758abbc3887b6fe14a56a4d01c10d5fac07953ecb5b552b5ca1a1905c388193b","garden5":"5580ae4ec0f2d96aef9386ccef7d0080ebea4ef900696a6359e5b24db93e2ad9"}
VCODE="16b26df64a421ff0cbe6774d0b6df668b7825064122e16367053027b6aaaee38"
VCMT="48bc0cb6c7555be38e7ba92400a2b7774467154c"
GCODE="e26de49f1a800daff26ab868cdcd757d77d7209bc952fd0fe594cc383a44eb5b"
MODES=("Black","Target","Other","All")
NAMES=("Low",*MODES,"Add","Minus","Shift")
def dest(t,k,phase):
    assert t.isalnum() and k in KEYS and phase in ("pred","score","lock")
    d=ROOT/t/phase
    return rec.checked(d if phase=="lock" else d/k)
def sealed(d,h):
    rec.match(d/"verified.json",h)
    m=rec.verify(d)
    assert rec.read(d/"request.json")["key"] in KEYS
    return m
def film(t,k,h):
    p=rec.checked(VROOT/t/k)
    q=rec.read(p/"verified.json",h);info=q["request"]
    assert info==rec.read(p/"config.json",q["config"]) and info["key"]==k and info["old"]==PINS[k]
    assert info["tag"]==t and info["code"]==VCODE and info["commit"]==VCMT
    assert info["seed"]==list(E.SEEDS) and len(q["clips"])==16
    controls=[]
    for i,key in enumerate(KEYS[:2]):
        d=VROOT/t/"probe"/key
        ctrl=rec.read(d/"control.json",info["probes"][i])
        assert ctrl["key"]==key and ctrl["tag"]==t and ctrl["code"]==VCODE
        v=sealed(d,ctrl["clip"]);b=rec.read(OLD/key/"verified.json",PINS[key])
        assert ctrl["prior"]==b["clips"]["near-"+str(E.SEEDS[0])+"-Extend"]
        a=sealed(OLD/key/("near-"+str(E.SEEDS[0])+"-Extend"),ctrl["prior"])
        assert ctrl["exact"]==all(a["files"][u]==v["files"][u] for u in ("all.npy","target.npy","rng.json"))
        controls.append(ctrl)
    assert info["repeat"]==(not all(m["exact"] for m in controls))
    return q,controls
def data(t,k,h):
    assert int(k[-1])==N
    q,c=film(t,k,h);doc=q["request"]
    s,meta=M.state(k[:-1],F.PINS[k]);d,old,route,r,_=s
    assert old["request"]["weight"]==doc["weight"]
    f=P.root(k[:-1],doc["guidetag"]);v=sealed(f,doc["guide"])["request"]
    assert v["code"]["r44_counterguide.py"]==GCODE and v["route"]==old["request"]["pin"]
    records=H.U.table(f/"sequences.csv")
    for i,record in enumerate(r):
        inf,_,x,z,low,opt,gens=E.versions(s,i);assert {k:str(v) for k,v in inf.items()}==meta[i]
        j=inf["index"];part=inf["part"]
        raw=P.load(route/f"guide{j}.npz")["rgb"];filled=P.load(f/f"all{j}.npz")["rgb"]
        guides=F.sets(raw,filled);assert all(B.sha(guides[m])==records[i][m] for m in MODES)
        top,left,high,wide=[int(record[y]) for y in ("top","left","height","width")]
        height,width=z.shape;clips={};audit=[]
        def up(u):return cv2.resize(u[top:top+high,left:left+wide],(width,height),interpolation=cv2.INTER_LINEAR)
        for seed in E.SEEDS:
            oldpath=d/(part+"-"+str(seed)+"-Extend")
            rng=rec.read(oldpath/"rng.json")
            signatures=[]
            for m in MODES:
                stem=f"{part}-{seed}-{m}";aa=q["clips"][stem];src=aa["origin"]
                expected="new"
                if m=="Black":
                    if not doc["repeat"]:expected="E1"
                    elif k in KEYS[:2] and part=="near" and seed==E.SEEDS[0]:expected="control"
                assert src==expected
                if src=="E1":
                    p=oldpath;assert aa["pin"]==old["clips"][p.name]
                elif src=="control":
                    p=VROOT/t/"probe"/k;assert aa["pin"]==c[KEYS.index(k)]["clip"]
                else:p=VROOT/t/k/stem
                rec.match(p/"verified.json",aa["pin"]);u=rec.verify(p)
                assert set(u["files"])=={"request.json","all.npy","target.npy","rng.json"}
                r0=rec.read(p/"request.json");rr=rec.read(p/"rng.json")
                if src!="E1":
                    assert r0["key"]==k and r0["mode"]==m and r0["part"]==part and r0["noise"]==seed and r0["sequence"]==records[i][m]
                    assert r0["code"]==VCODE and r0["guide"]==doc["guide"] and r0["weight"]==doc["weight"]
                    if src=="new":assert all(r0[a]==b for a,b in doc.items())
                else:assert r0["guide"]==records[i][m]
                assert all(rr[a]==rng[a] for a in ("prefix","extra","tokens"))
                assert len(rr["extra"])==len(rr["prefix"])==51
                signatures.append(rr["latent"][0])
                y=np.load(p/"target.npy",allow_pickle=False);seq=np.load(p/"all.npy",allow_pickle=False,mmap_mode="r")
                assert seq.shape==(20,576,1024,3) and u["shape"]==list(seq.shape)
                assert u["index"]==15 and u["keep"]==16 and u["drop"]==4 and B.sha(y)==u["target"]
                assert np.array_equal(np.rint(y*255.).astype("u1"),seq[15])
                assert np.isfinite(y).all() and y.min()>=0. and y.max()<=1. and y.dtype==np.float32
                clips[m,seed]=y
                audit.append(dict(group=k,camera=inf["idx"],part=part,seed=seed,method=m,origin=src,
                      seconds=u["seconds"],peak=u["peak"],target=u["target"],clip=aa["pin"],latent=rr["latent"][0]))
            assert len(set(signatures))==4
        def predictions():
            for seed in (0,*E.SEEDS):
                field={m:up(clips[m,seed] if seed else .5*(clips[m,E.SEEDS[0]]+clips[m,E.SEEDS[1]])) for m in MODES}
                if not doc["repeat"] and not seed:assert np.array_equal(field["Black"],gens["Extend"])
                prior=low[z].astype("f8")
                specs={m:v[z] for m,v in field.items()}
                neigh=.5*((specs["All"].astype("f8")-specs["Target"])+(specs["Other"].astype("f8")-specs["Black"]))
                vals=dict(Low=low[z],**specs,Add=np.clip(prior+neigh,0.,1.).astype("f4"),
                        Minus=np.clip(prior-neigh,0.,1.).astype("f4"),Shift=np.clip(prior+np.roll(neigh,len(neigh)//2,axis=0),0.,1.).astype("f4"))
                assert tuple(vals)==NAMES
                for name,value in vals.items():
                    if name=="Low" and seed:continue
                    out=x.copy();out[z]=value;assert np.array_equal(out[~z],low[~z]) and np.isfinite(out).all()
                    ref=field.get(name,low)
                    row=dict(group=k,part=part,camera=inf["idx"],index=j,seed=seed,method=name,pixels=int(z.sum()),
                         mask=B.sha(z),keep=B.sha(out[~z]),out=B.sha(out),whole=B.sha(ref) if name in MODES else "",
                         change=B.sha(neigh),rangeclips=int(((prior+neigh<0.)|(prior+neigh>1.)).sum()))
                    yield row,value,ref,neigh
        yield inf,x,z,low,audit,predictions()
def origin(tag,t,k,h):
    code=M.code()
    code.update({Path(f).name:rec.sha(Path(f).resolve()) for f in (F.__file__,A.__file__,__file__)})
    return dict(key=k,inputs=int(k[-1]),tag=tag,film=t,pin=h,prior=PINS[k],code=code,
         commit=(Path(__file__).resolve().parents[1]/"source-commit.txt").read_text().strip(),methods=list(NAMES),seeds=list(E.SEEDS))
def valid(tag,k,h=None):
    p=dest(tag,k,"pred")
    if h:rec.match(p/"verified.json",h)
    q=rec.verify(p)["request"]
    assert q==rec.read(p/"request.json")==origin(tag,q["film"],k,q["pin"])
    v,ctrl=film(q["film"],k,q["pin"])
    a=H.U.table(p/"predictions.csv");b=H.U.table(p/"clips.csv")
    assert len(a)==44 and len(b)==16
    assert all(r["group"]==k for r in a+b)
    assert len({(r["part"],r["seed"],r["method"]) for r in b})==16
    for part,j in zip(("near","wide"),E.V.TARGET[k]):
        y=[r for r in a if r["part"]==part];z=[r for r in b if r["part"]==part]
        assert len(y)==22 and len(z)==8 and all(int(r["camera"])==j for r in y+z)
        assert [(int(r["seed"]),r["method"]) for r in y]==[(s,m) for s in (0,*E.SEEDS) for m in NAMES if m!="Low" or not s]
        for f in ("pixels","keep","mask","index"):assert len({r[f] for r in y})==1
        for r in z:
            src=v["clips"][part+"-"+r["seed"]+"-"+r["method"]]
            assert r["origin"]==src["origin"] and r["clip"]==src["pin"]
    return q,a,b
def pred(tag,t,k,h):
    p=dest(tag,k,"pred");q=origin(tag,t,k,h)
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rows=[];clips=[]
        for inf,x,z,low,a,iterator in data(t,k,h):
            clips.extend(a)
            rows.extend(v for v,_,_,_ in iterator)
            print("F3_VIEW",k,inf["part"],len(rows),flush=True)
            gc.collect()
        rec.table(p/"predictions.csv",rows);rec.table(p/"clips.csv",clips)
        rec.seal(p,q,[p/f for f in ("request.json","predictions.csv","clips.csv")])
    assert q==valid(tag,k)[0]
    print("F3_PRED",k,rec.sha(p/"verified.json"),flush=True)
def lock(tag):
    p=dest(tag,KEYS[0],"lock")
    cfg={};pins={};runs=[]
    for k in KEYS:
        q,a,b=valid(tag,k)
        cfg[k]=q;pins[k]=rec.sha(dest(tag,k,"pred")/"verified.json")
        runs.append(film(q["film"],k,q["pin"])[0]["request"])
    for f in ("film","commit","code"):
        assert all(v[f]==cfg[KEYS[0]][f] for v in cfg.values())
    for f in ("tag","repeat","probes","weight","commit","code","sampler","upstream","guidetag"):
        assert all(r[f]==runs[0][f] for r in runs)
    q=dict(pins=pins,config=cfg,tag=tag)
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("F3_LOCK",rec.sha(p/"verified.json"),flush=True)
def frozen(tag,k,h):
    p=dest(tag,k,"lock");rec.match(p/"verified.json",h)
    q=rec.verify(p)["request"]
    assert set(q["pins"])==set(q["config"])==set(KEYS) and q["tag"]==tag
    for key in KEYS:
        cfg,rows,b=valid(tag,key,q["pins"][key])
        assert q["config"][key]==cfg
        if key==k:images,clips=rows,b
    return q["config"][k],q["pins"][k],images,clips
def region(z,low,y):
    assert y.shape==low.shape and y.min()>=0. and y.max()<=1.
    known=~z
    before=low[z].astype("f8");res=y[z]-before
    hit=((y[known]-low[known])**2).sum()/3.
    old=(res*res).sum()/3.;rim=M.band(z)[z]
    assert np.array_equal(rim,A.box(~z,2)[z]>0.)
    db=lambda e:10.*math.log10(z.size/(hit+e))
    def measure(v,raw,neigh,is_raw):
        diff=v.astype("f8")-before
        err=((res-diff)**2).mean(-1);dot=(res*diff).sum()/3.;power=(diff**2).sum()/3.
        total=float(err.sum());gain=old-total
        assert abs(gain-(2.*dot-power))<1.e-7
        return dict(psnr=db(total),dPSNR=db(total)-db(old),hit=hit,old=old,zero=total,gain=gain,
                rimCount=int(rim.sum()),rim=err[rim].sum(),deep=err[~rim].sum(),corr=dot,norm=power,
                transfer=(res*neigh).sum()/3.,energy=(neigh**2).sum()/3.,
                knownMAE=float(255.*np.abs(raw[known]-y[known]).mean()) if is_raw else -1.)
    return measure
def score(tag,k,h):
    q,s,rows,clips=frozen(tag,k,h)
    _,_,test,cams,_,_,_=W.prior(k[:-1],"band2",X.PINS[k])
    p=dest(tag,k,"score")
    req=dict(**q,lock=h,prediction=s,truth=rec.sha(test/"verified.json"))
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);results=[];fresh=[]
        for inf,x,z,low,a,iterator in data(q["film"],k,q["pin"]):
            fresh.extend(a)
            matched=[c for c,hw in cams if int(c["idx"])==inf["idx"] and c["part"]==inf["part"] and tuple(hw)==z.shape]
            assert len(matched)==1
            y=B.imgread(test/matched[0]["name"]).astype("f8")/255.
            measure=region(z,low,y)
            for row,v,raw,neigh in iterator:
                assert {f:str(r) for f,r in row.items()}==rows[len(results)]
                m=measure(v,raw,neigh,row["method"] in MODES)
                results.append(dict(**row,**m))
            print("F3_MEASURE",k,inf["part"],len(results),flush=True)
            del measure,y
            gc.collect()
        assert len(results)==len(rows)==44 and [{k:str(v) for k,v in r.items()} for r in fresh]==clips
        rec.table(p/"results.csv",results)
        rec.seal(p,req,[p/"request.json",p/"results.csv"])
    rec.verify(p,req);print("F3_SCORE",k,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("pred","score","lock","probe"))
    p.add_argument("tag");p.add_argument("key",nargs="?",choices=KEYS);p.add_argument("--film");p.add_argument("--pin")
    a=p.parse_args();assert __debug__ and a.tag.isalnum()
    if a.action=="lock":lock(a.tag)
    else:
        assert a.key and int(a.key[-1])==N and a.pin
        cv2.setNumThreads(1)
        with torch.no_grad():
            if a.action=="probe":
                d=VROOT/a.film/"probe"/a.key
                z=rec.read(d/"control.json",a.pin);assert z["code"]==VCODE and z["exact"]
                b=sealed(d,z["clip"]);q=rec.read(OLD/a.key/"verified.json",PINS[a.key])
                assert z["prior"]==q["clips"]["near-"+str(E.SEEDS[0])+"-Extend"]
                old=sealed(OLD/a.key/("near-"+str(E.SEEDS[0])+"-Extend"),z["prior"])
                assert all(old["files"][f]==b["files"][f] for f in ("all.npy","target.npy","rng.json"))
                print("F3_CHECK",a.key,origin(a.tag,a.film,a.key,a.pin)["commit"],flush=True)
            else:
                T.setup()
                if a.action=="pred":pred(a.tag,a.film,a.key,a.pin)
                else:score(a.tag,a.key,a.pin)
