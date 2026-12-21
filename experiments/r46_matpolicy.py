"""45G3. Predeclare and hash support decisions and exact distance-controlled action probabilities."""
from . import r46_matrepeat as S, r46_matrelay as L
from .r46_matrelay import G,R,Q,P,D,B,M,V,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time
from scipy.ndimage import distance_transform_edt
import math,json
TAG="fresh1"
PAIRS=[[31,1],[34,46],[30,45],[12,9]]
SRC="070508093f78ab51efbe7daf1f9077f23f300da88e183dc2f0d27443257b2dac"
NET="102d258c51ca62ec3085e4cdc7733050bf16be871109332517d3cffebce31cef"
BACK=U.BACK
SEEDS=U.SEEDS
STAGE="48f6f6aee2cab144f2dee6610d80a4cbe924d9f5ed47459a8b99a44c1993fe45"
DIST=(1.,2.,4.,8.,16.,32.,64.,128.,256.,512.)
STEP=(1.,2.,5.,10.,20.,50.,100.,200.)
METHODS=("Nearest","Relay","Gate","Close","Small","WrongMAD","Distance","Joint","Wrong","Reverse","Raw","Seed1","Seed2")
def proof():
    rec.match(Path(S.__file__),STAGE)
    return dict(tag=TAG,register=SRC,net=NET,backbone=BACK,method=list(METHODS),dist=list(DIST),step=list(STEP),
              pairs=PAIRS,seeds=list(SEEDS),history=L.proof(),code={Path(f).name:rec.sha(Path(f)) for f in (S.__file__,__file__)})
def read(n,t,kpin,pin):
    assert t==TAG
    q,k,e,rgb=S.inputs(TAG,n,SRC)
    kdir=S.path(TAG,n,"k5")
    rec.match(kdir/"verified.json",kpin)
    locked=rec.verify(kdir)["request"]
    assert locked["cfg"]==q and locked["scan"]==n and locked["stage"]==rec.sha(Path(S.__file__))
    assert locked["mu"]==(rgb.mean((0,1,2))/255.).astype("f4").tolist()
    assert locked["levels"]==list(S.LEVELS) and locked["source"]==SRC
    v=S.path(t,n,"sample");rec.match(v/"verified.json",pin)
    seal=rec.verify(v);r=seal["request"]
    assert r["tag"]==t and r["scan"]==n and r["backbone"]==BACK and r["code"]["r45_matnew.py"]==NET
    assert r["cfg"]==1.5 and r["steps"]==50 and r["enc"]==451099 and r["register"]==SRC
    assert r["seeds"]==list(SEEDS) and r["pairs"]==q["pairs"]==PAIRS and r["box"]==[64,0,384,512]
    assert r["source"]==rec.sha(S.path(TAG,n,"sources")/"verified.json")
    calls=table(v/"calls.csv")
    book={(int(a["pair"]),int(a["seed"]),int(a["swap"])):a for a in calls}
    assert len(calls)==len(book)==16
    for j,pair in enumerate(q["pairs"]):
        for seed in SEEDS:
            l,b=book[j,seed,0],book[j,seed,1]
            assert all(l[z]==b[z] for z in ("D","neutral","rng","finish")) and l["neutral"]==l["pin"]!=b["pin"]
            for swap,c in enumerate((l,b)):
                assert [int(c["first"]),int(c["second"])]==[pair[swap],pair[1-swap]]
                assert c["directory"]==f"pair{j}-s{seed}-x{swap}"
                u=rec.verify(v/c["directory"]);r=u["request"]
                assert all(str(r[k])==c[k] for k in ("pair","seed","swap","D","pin","neutral","scan"))
                assert r["encoded"]==seal["features"] and r["code"]==seal["request"]["code"]
                assert all(str(val)==c[key] for key,val in u["result"].items())
                assert float(c["D"])>0 and float(c["error"])<1.e-6
    base=table(kdir/"hash.csv");assert [int(x["camera"]) for x in base]==sum(q["pairs"],[])
    return q,k,e,kdir,v,book,base

def prob(labels,mask):
    assert labels.ndim==mask.ndim==1 and len(labels)==len(mask)
    num=np.bincount(labels,weights=mask.astype("f8"))
    den=np.bincount(labels)
    p=num[labels]/den[labels]
    assert np.all((p>=0.)&(p<=1.))
    assert np.max(np.abs(np.bincount(labels,weights=p)-num))<1.e-4
    assert abs(float(p.sum())-int(mask.sum()))<1.e-7
    return p
def sample(n,cam,v,book,pair,target):
    out=[]
    for match in [1,0]:
        maps=[]
        for seed in SEEDS:
            for slot in (0,1):
                swap=slot^target^(1-match)
                call=book[pair,seed,swap]
                used=int(call[("first","second")[slot]])
                assert int(call["scan"])==n and (used==cam)==bool(match)
                rgb,inv,dep=U.decode(v,call,slot)
                assert rgb.shape==(1200,1600,3) and inv.shape==dep.shape==(1200,1600)
                maps.append(dep)
        out.append(np.stack(maps))
    return out
def decisions(alpha,k,match,wrong):
    z=alpha==0.
    values,sets,info=L.calc(alpha,k,match,wrong)
    num=info["pixels"];budget=num//4;known=L.select(alpha,k)
    if known.any():
        d,ix=distance_transform_edt(~known,return_indices=True)
        dist=d[z];anc=(ix[0][z],ix[1][z])
    else:
        anc=np.nonzero(z);dist=np.full(num,float(k.size))
    assert U.tag(np.stack(anc))==info["ix"] and U.tag(dist)==info["dist"]
    base=values["Nearest"];main=values["Relay"]
    def estimate(s):
        p=s[:,z];a=s[:,anc[0],anc[1]]
        ok=np.isfinite(p)&(p>0)&np.isfinite(a)&(a>0)
        m=ok.all(0)&(base>.01)
        lp=np.log(np.where(ok,p,1.));la=np.log(np.where(ok,a,1.))
        gap=lp-la;med=np.median(gap,axis=0)
        deviation=np.where(m,np.median(np.abs(gap-med),axis=0),1.e30)
        bias=np.median(lp,axis=0)-np.median(la,axis=0)
        result=np.where(m,np.exp(np.log(np.where(m,base,1.))+bias),0.)
        return result,L.first(deviation,budget),deviation
    x,gate,spread=estimate(match);w,gw,_=estimate(wrong)
    assert np.array_equal(gate,sets["stable"]) and U.tag(spread)==info["madHash"]
    assert np.allclose(x,main,rtol=1.e-12,atol=1.e-12) and np.allclose(w,values["Wrong"],rtol=1.e-12,atol=1.e-12)
    assert match.shape[0]==wrong.shape[0]==4
    a1,g1,_=estimate(match[:2]);a2,g2,_=estimate(match[2:])
    gap=np.abs(main-base)*1000.
    small=L.first(gap,budget)
    distance=np.searchsorted(DIST,dist,side="left")
    strata=distance*(len(STEP)+1)+np.searchsorted(STEP,gap,side="left")
    pd=prob(distance,gate);pj=prob(strata,gate)
    assert np.array_equal(gate.sum(),budget)
    zero=np.zeros(num,dtype=bool);full=~zero
    cases=dict(Nearest=(base,zero),Relay=(main,full),Gate=(main,gate),Close=(main,sets["nearest"]),
         Small=(main,small),WrongMAD=(main,gw),Distance=(main,pd),Joint=(main,pj),
         Wrong=(values["Wrong"],gate),Reverse=(values["Reverse"],gate),Raw=(values["Raw"],full),
         Seed1=(a1,g1),Seed2=(a2,g2))
    assert tuple(cases)==METHODS
    for key,(x,g) in cases.items():
        assert x.shape==g.shape==(num,) and np.isfinite(x).all() and np.all(x>=0.)
        if key not in ("Nearest","Relay","Raw"):assert abs(float(g.sum())-budget)<1.e-7
        info["action_"+key]=U.tag(g);info["proposal_"+key]=U.tag(x)
    info.update(budget=budget,nearN=int(sets["close"].sum()),gateNear=int((gate&sets["close"]).sum()),
        distanceBins=U.tag(distance),jointBins=U.tag(strata),activeBins=int(len(np.unique(strata))))
    return cases,sets,info
def unit():
    import itertools
    for w in [1,2,3,4]:
        labels=np.array([0,0,0,2,2,3,3,3,3],int)
        mask=np.array([1,0,0,1,0,1,0,1,0],bool)
        gain=np.arange(1,10,dtype=float)**w
        calc=float(prob(labels,mask)@gain)
        parts=[list(itertools.combinations(np.flatnonzero(labels==l),mask[labels==l].sum())) for l in (0,2,3)]
        truth=np.mean([gain[list(x+y+z)].sum() for x,y,z in itertools.product(*parts)])
        assert abs(calc-truth)<1.e-9
    rng=np.random.default_rng(33401)
    yy,xx=np.indices((129,177));z=xx>=55
    k=.45+xx*.0004+yy*.0002
    a=1.-z.astype("f8");s=np.array([.7,.86,1.1,1.7])[:,None,None]
    h=np.ones_like(k)[None]*s
    for j in range(5):
        m=k[None]*s;w=h.copy()
        if j:
            m+=rng.normal(0,.015,size=m.shape)
            w+=rng.normal(0,.02,size=w.shape)
            if j==4:m[0,35:80,75:100]=0.
        b,r,t=decisions(a,k,m,w)
        assert t["pixels"]==int(z.sum()) and t["budget"]==int(z.sum())//4
        if j==0:
            assert np.max(np.abs(k[z]-b["Relay"][0]))<1.e-12
            assert np.max(np.abs(b["Wrong"][0]-b["Nearest"][0]))<1.e-12
    print("CONS_TEST",4,5,rec.sha(Path(__file__)),flush=True)
def spec(n,g,kpin,pin):
    return dict(scan=n,gpu=g,k5=kpin,sample=pin,**proof())
@torch.no_grad()
def scene(n,g,kpin,pin):
    q,k,e,kdir,v,book,base=read(n,TAG,kpin,pin)
    f,model=B.get(n,g,"time1",P.SRC,"K");assert model["files"]["field.json"]["sha"]==q["field"]
    for j,i in enumerate(sum(PAIRS,[]),3):
        view=R.P.View("score",k[j],e[j],1200,1600,"readout",-1)
        with M.strict():u=R.render(Q.uniform(f.geo,f.run(Q.center(view))),view)
        assert all(V.msha(u[key])==base[j-3][key] for key in ("z","id","alpha","rgb"))
        alpha=u["alpha"].squeeze().double().cpu().numpy();kz=u["z"].squeeze().double().cpu().numpy()
        z,low=U.mask(kdir,base[j-3]);assert np.array_equal(z,alpha==0.)
        pair,order=divmod(j-3,2)
        cases,groups,info=decisions(alpha,kz,*sample(n,i,v,book,pair,order))
        row=dict(scan=n,camera=i,field=q["field"],z=base[j-3]["z"],alpha=base[j-3]["alpha"],**info)
        yield row,z,cases,groups,k[j],e[j]
def predict(g):
    R.setup()
    for n in D.W.PART[g]:
        kpin,pin=[rec.sha(S.path(TAG,n,key)/"verified.json") for key in ["k5","sample"]]
        p=S.path(TAG,n,"pred");q=spec(n,g,kpin,pin);start=time.monotonic()
        if not (p/"verified.json").exists():
            rec.put(p/"request.json",q);rows=[]
            for item,*_ in scene(n,g,kpin,pin):rows.append(item)
            assert len(rows)==8
            rec.table(p/"decisions.csv",rows);rec.seal(p,q,[p/"request.json",p/"decisions.csv"],seconds=time.monotonic()-start)
        rec.verify(p,q);print("CONS_PRED",n,rec.sha(p/"verified.json"),flush=True)
        gc.collect();torch.cuda.empty_cache()
def lock():
    pins={}
    for g,ns in D.W.PART.items():
        for n in ns:
            p=S.path(TAG,n,"pred")
            kpin,pin=[rec.sha(S.path(TAG,n,key)/"verified.json") for key in ["k5","sample"]]
            read(n,TAG,kpin,pin);rec.verify(p,spec(n,g,kpin,pin));pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=rec.checked(S.HOME/TAG/"lock");q=dict(pins=pins,**proof())
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("CONS_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("mode",choices=["test","pred","lock"]);a.add_argument("--gpu",choices=D.W.PART)
    q=a.parse_args();assert __debug__;cv2.setNumThreads(1)
    if q.mode=="test":unit()
    elif q.mode=="lock":lock()
    else:assert os.environ["CUDA_VISIBLE_DEVICES"]==q.gpu;predict(q.gpu)
