"""45G5. Pretruth, fixed-budget localization and signed depth interventions on existing support."""
from . import r46_matdepthread as Y
from .r46_matdepthread import X,S,L,G,R,D,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time
from .r46_matdepthgen import Q,P,B,M,V
from scipy.ndimage import maximum_filter,minimum_filter
from scipy.stats import rankdata
LOCK="8d8cb563fef8271e95f54bac43bfdff8f0d55145cc9777159930fa63ebc4986c"
BASE=rec.checked(rec.base(45)/"results/45G5-disagreement")
ARMS=("Base","Metric","Flat","Flip","Wrong")
METHODS=("Random","Alpha","Jump","Local")+ARMS
PROPS=ARMS+("Median",)
def root(n,part):
    assert part in ("pred","lock","score","unit") and ((n is None)==(part in ("lock","unit")))
    if n is not None:assert n in DEV
    d=BASE/"audit1"/part
    return rec.checked(d if n is None else d/f"scan{n}")
def alg():
    return dict(source=LOCK,budget=[1,10],rule="positive alpha, finite depth >10 mm, near-3x3, full image before masks",
          steps_mm=[-5,5],rank="midrank, permuted fixed ties",controls=list(METHODS),proposals=list(PROPS),
          code={Path(a).name:rec.sha(Path(a)) for a in (__file__,X.__file__,Y.__file__,S.__file__,U.__file__)})
def top(x,r,k):
    assert k>0 and np.isfinite(x).all() and x.ndim==1
    w=x[r];t=np.partition(w,len(w)-k)[len(w)-k]
    a=np.flatnonzero(w>t);b=np.flatnonzero(w==t)
    selected=np.sort(r[np.concatenate((a,b[:k-len(a)]))])
    assert len(selected)==k and np.all(np.diff(selected)>0) and x[selected].min()>=t
    return selected
def frozen():
    return Y.reference(LOCK)
def gen(n,g):
    q=frozen();return dict(scan=n,gpu=g,arm=q["pins"][str(n)],**alg())
def choose(z,alpha,dep,seed):
    valid=(alpha>0)&(z>.01)&np.isfinite(z)&np.isfinite(alpha)
    ids=np.flatnonzero(valid);k=len(ids)//10;assert k>0
    flat=lambda x:x.ravel()[ids]
    f=np.where(valid,z,0.)
    jump=maximum_filter(f,3,mode="nearest")-minimum_filter(f,3,mode="nearest")
    med=cv2.medianBlur(f.astype("f4"),3).astype("f8")
    y=flat(z);a=-flat(alpha);u=flat(jump)
    proposals={key:flat(dep[key]) for key in ARMS}
    proposals["Median"]=flat(med)
    scores=dict(Alpha=a,Jump=u,Local=rankdata(a)+rankdata(u))
    for name in ARMS:
        v=proposals[name]
        scores[name]=np.where(v>.01,np.abs(v-y),-1.)
    r=np.random.default_rng(seed).permutation(len(ids))
    picks=dict(Random=np.sort(r[:k]))
    for name,x in scores.items():picks[name]=top(x,r,k)
    assert tuple(picks)==METHODS and tuple(proposals)==PROPS
    return ids,picks,y,proposals
def row(n,i,source,ids,picks,y,p):
    return dict(scan=n,camera=i,n=len(ids),selected=len(picks["Metric"]),source=source,idx=U.tag(ids),
        K=U.tag(y),**{"selected_"+k:U.tag(ids[v]) for k,v in picks.items()},**{"depth_"+k:U.tag(v) for k,v in p.items()})
@torch.no_grad()
def scene(n,g):
    src=frozen()
    _,data,groups,_=X.inputs(n,g,src["root"])
    q,k,e,kdir,v,book,base=data
    dig=table(S.folder("pred",n)/"digest.csv")
    assert len(dig)==64
    cache={(int(t["camera"]),t["arm"],t["set"]):t for t in dig}
    assert len(cache)==64
    model,seal=B.get(n,g,"time1",P.SRC,"K")
    assert seal["files"]["field.json"]["sha"]==q["field"]
    for j,i in enumerate(sum(q["pairs"],[])):
        view=R.P.View("score",k[j+3],e[j+3],1200,1600,"readout",-1)
        with M.strict():u=R.render(Q.uniform(model.geo,model.run(Q.center(view))),view)
        assert all(V.msha(u[a])==base[j][a] for a in ("alpha","z","rgb","id"))
        alpha=u["alpha"].squeeze().double().cpu().numpy();kz=u["z"].squeeze().double().cpu().numpy()
        dep={}
        for a in ARMS:
            label="Wrong" if a=="Wrong" else "All";arm="Metric" if a=="Wrong" else a
            p,calls=groups[arm];raw,_=X.candidate(i,j,p,calls,a!="Wrong")
            good=(raw>0.)&np.isfinite(raw)
            depth=np.where(good.all(0),np.exp(np.median(np.log(np.where(good,raw,1.)),axis=0)),0.)
            old=cache[i,arm,label]
            assert U.tag(depth)==old["raw"] and all(old[x]==base[j][x] for x in ("alpha","z"))
            dep[a]=depth
        ids,picks,y,p=choose(kz,alpha,dep,45050000+100*n+i)
        yield row(n,i,q["field"],ids,picks,y,p),ids,picks,y,p,k[j+3],e[j+3]
def test():
    x=np.arange(1200,dtype="f8").reshape(30,40)/12000+.4;a=np.ones_like(x);a[2]=0
    d={k:x.copy() for k in ARMS};d["Metric"][0:5]+=.06
    i,p,y,z=choose(x,a,d,400)
    assert len(i)==1160 and all(len(j)==116 for j in p.values())
    assert (i[p["Metric"]]<200).all() and not np.any((i>=80)&(i<120))
    a[0]=0
    assert np.array_equal(p["Alpha"],p["Random"]) and len(np.unique(p["Jump"]))==116
    t=np.array([1.,2.,3.,4.,5.]);assert np.array_equal(top(t,np.arange(5),2),[3,4])
    print("G5_UNIT",len(p),len(z),flush=True)
def predict(g):
    R.setup()
    for n in D.W.PART[g]:
        p=root(n,"pred");req=gen(n,g)
        if not (p/"verified.json").exists():
            rec.put(p/"request.json",req);rows=[];t=time.monotonic()
            for a,*_ in scene(n,g):
                rows.append(a);print("G5_SELECT",n,a["camera"],a["n"],a["selected"],flush=True)
            assert len(rows)==4 and len({a["camera"] for a in rows})==4
            rec.table(p/"hash.csv",rows);rec.seal(p,req,[p/"request.json",p/"hash.csv"],elapsed=time.monotonic()-t)
        rec.verify(p,req);gc.collect();torch.cuda.empty_cache()
def lock():
    pins={}
    for g,ns in D.W.PART.items():
        for n in ns:
            p=root(n,"pred");rec.verify(p,gen(n,g));pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=root(None,"lock");q=dict(pins=pins,**alg())
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("G5_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=("test","pred","lock"));ap.add_argument("--gpu",choices=D.W.PART)
    a=ap.parse_args();assert __debug__;cv2.setNumThreads(1);torch.set_num_threads(2)
    if a.mode=="test":test()
    elif a.mode=="lock":lock()
    else:assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu;predict(a.gpu)
