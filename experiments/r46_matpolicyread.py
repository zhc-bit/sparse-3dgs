"""45G3. Measure the full deployed policy and expectation under a matched budget, without reselection."""
from . import r46_matpolicy as F
from .r46_matpolicy import S,L,G,R,D,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time,TAG,PAIRS,METHODS
PARTS=("all","close","far","stable")
def locked(h):
    root=rec.checked(S.HOME/TAG/"lock");rec.match(root/"verified.json",h)
    v=rec.verify(root)["request"]
    assert v==dict(pins=v["pins"],**F.proof())==rec.read(root/"request.json")
    assert set(v["pins"])==set(map(str,DEV))
    for g,ns in D.W.PART.items():
        for n in ns:
            p=S.path(TAG,n,"pred")
            rec.match(p/"verified.json",v["pins"][str(n)])
            kp,im=[rec.sha(S.path(TAG,n,key)/"verified.json") for key in ("k5","sample")]
            rec.verify(p,F.spec(n,g,kp,im))
    return v
def loss(z,truth):
    d=np.where((z>.01)&np.isfinite(z),np.abs(z*1000.-truth),np.inf)
    return dict(hit5=d<=5.,hit20=d<=20.,L5=np.minimum(d,5.),L200=np.minimum(d,200.),missing=~np.isfinite(d))
def measure(scan,i,z,cases,groups,fg,depth):
    assert z.shape==fg.shape==depth.shape and np.isfinite(depth).all() and fg.dtype==bool
    valid=fg&(depth>0.)
    area=int(valid.sum());assert area
    v=valid[z];front=fg[z];truth=depth[z][v].astype("f8")
    assert len(v)==len(groups["all"]) and np.all(truth>0.)
    n=int(v.sum());base=cases["Nearest"][0][v];prev=loss(base,truth)
    masks={name:groups[name] for name in PARTS}
    for method,(estimate,prior) in cases.items():
        wt=prior.astype("f8",copy=False)
        act=wt[v];sc=loss(estimate[v],truth)
        stat={k:prev[k].astype("f8")*(1.-act)+sc[k]*act for k in sc}
        if method not in ("Distance","Joint"):
            assert np.array_equal(wt,wt.astype(bool))
            check=loss(np.where(act>0,estimate[v],base),truth)
            assert all(np.array_equal(stat[k],check[k]) for k in stat)
        for part,mask in masks.items():
            sel=mask[v]
            nv=int(sel.sum());den=int(mask.sum());total=float(wt[mask].sum())
            cnt=float(act[sel].sum())
            outside=float(wt[mask&~front].sum());unknown=float(wt[mask&front&~v].sum())
            assert abs(total-cnt-outside-unknown)<1.e-6
            row=dict(scan=scan,camera=i,method=method,part=part,fg=area,n=nv,pixels=den,chosen=total,
                     inside=cnt,outside=outside,no_depth=unknown)
            for key,b in stat.items():
                value=float(b[sel].sum())
                row["sum_"+key]=value
                row[key]=value/nv if nv else ""
            for k,cut in [("hit5","5"),("hit20","20")]:
                after=sc[k];before=prev[k]
                row["gain"+cut]=float(act[sel&~before&after].sum())
                row["hurt"+cut]=float(act[sel&before&~after].sum())
                row["chosenHit"+cut]=float(act[sel&after].sum())
                assert abs(float(before[sel].sum())+row["gain"+cut]-row["hurt"+cut]-row["sum_"+k])<1.e-6
            row["chosenBad20"]=cnt-row["chosenHit20"]
            row["deltaL200"]=row["sum_L200"]-float(prev["L200"][sel].sum())
            row["whole_deltaL200"]=row["deltaL200"]/area
            row["whole_delta5"]=(row["gain5"]-row["hurt5"])/area
            yield row
@torch.no_grad()
def score(n,g,h):
    lock=locked(h)
    pred=S.path(TAG,n,"pred")
    pin=lock["pins"][str(n)];req=rec.verify(pred)["request"]
    rows=table(pred/"decisions.csv")
    sig,bank,prior,metrics=G.truth(n)
    d=S.path(TAG,n,"score")
    request=dict(tag=TAG,scan=n,lock=h,pred=pin,truth=sig,reader=rec.sha(Path(__file__)),regions=list(PARTS))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",request);ret=[];replay=[];start=time.monotonic()
        for row,z,cases,groups,k,e in F.scene(n,g,req["k5"],req["sample"]):
            assert rows[len(replay)]=={key:str(v) for key,v in row.items()}
            i=row["camera"];replay.append(row)
            kk,ee,_,truth,b=bank[i]
            assert np.array_equal(kk,k) and np.array_equal(ee,e)
            assert all(row[key]==prior[i][key] for key in ["alpha","z"])
            fg=b["fg"][0].cpu().numpy();y=truth.cpu().numpy()
            m=list(measure(n,i,z,cases,groups,fg,y))
            assert len(m)==len(PARTS)*len(METHODS) and m[0]["fg"]==int(metrics[i,"fg"]["n"])
            ret.extend(m)
            print("CONS_READ",n,i,m[0]["n"],flush=True)
        assert len(ret)==8*len(METHODS)*len(PARTS) and len(replay)==len(rows)==8
        rec.table(d/"results.csv",ret);rec.table(d/"replay.csv",replay)
        rec.seal(d,request,[d/z for z in ("request.json","results.csv","replay.csv")],seconds=time.monotonic()-start)
    rec.verify(d,request);print("CONS_SCORE",n,rec.sha(d/"verified.json"),flush=True)
def test():
    yy,xx=np.indices((47,86));alpha=(xx<30).astype("f8");z=alpha==0
    k=.6+xx*.0005+yy*.0004
    rng=np.random.default_rng(783)
    a=k[None]+rng.normal(0,.017,(4,)+k.shape)
    b=k[None]+rng.normal(0,.011,(4,)+k.shape)
    cases,groups,info=F.decisions(alpha,k,a,b)
    for j in range(3):
        y=k*1000.;fg=(yy%3>0)
        if j==1:fg[z]=False
        if j==2:y[:,40:]=0.
        t=list(measure(0,j,z,cases,groups,fg,y))
        assert len(t)==len(METHODS)*len(PARTS)
        for method in METHODS:
            r={x["part"]:x for x in t if x["method"]==method}
            for p in ("n","chosen","inside","outside","no_depth","sum_hit5","sum_L200","deltaL200"):
                assert abs(r["all"][p]-r["far"][p]-r["close"][p])<1.e-6
            if method in ("Distance","Joint","Gate","Seed1","Seed2","Close","Small","Wrong","Reverse","WrongMAD"):
                assert abs(r["all"]["chosen"]-info["budget"])<1.e-6
    print("CONS_CHECK",3,len(t),rec.sha(Path(__file__)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("test","score"));p.add_argument("--gpu",choices=D.W.PART);p.add_argument("--pin")
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if a.mode=="test":test()
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
        R.setup()
        for n in D.W.PART[a.gpu]:
            score(n,a.gpu,a.pin);gc.collect();torch.cuda.empty_cache()
