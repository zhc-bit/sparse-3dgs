"""43G7 independent readback. Explicit SH polynomials audit all points.
Original CUDA readback and all seven variants on the same camera bank.
"""
from . import r46_gramfit as F,r46_kernelread as B
from .r46_gramfit import M,rec,DEV,np,Path,argparse,gc
from .r46_kernelread import V,U,Q,R,sh,torch,O,DOM,mean
HIST="eb077ba791f56f3759052da941720aeb485dbd7d413799d4b309209587a0249e"
def bind(t,h):
    d=F.base(t)/"sealed";rec.match(d/"verified.json",h);m=rec.verify(d)["request"]
    assert m["inputs"]==F.PIN and m["tag"]==t and set(m["pins"])==set(map(str,DEV))
    return m
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/"results/43G-gram-read"/t)
def sealref(n):
    a=B.root("basis1");v=a/"all";rec.match(v/"verified.json",HIST)
    summary=rec.verify(v)["request"];assert summary["prediction"]==F.PIN
    p=a/f"scan{n}";rec.match(p/"verified.json",summary["pins"][str(n)])
    doc=rec.verify(p)["request"];assert doc["prediction"]==F.PIN and doc["scan"]==n
    pix={int(x["view"]):x["rgb"] for x in O.table(p/"pixels.csv") if x["method"]=="Direct"}
    scores={(int(x["view"]),x["part"]):x for x in O.table(p/"metrics.csv") if x["method"]=="Direct"}
    assert len(pix)==25 and len(scores)==75
    return pix,scores,doc
def unpack(label,b):
    # Independent recovery of all three source weights.
    n=len(label);weights=np.zeros((n,3,3),"f8")
    for m,ids in ((3,(0,1)),(5,(0,2)),(6,(1,2)),(7,(0,1,2))):
        ix=(label&7)==m
        for j,i in enumerate(ids[:-1]):weights[ix,i]=b[ix,j]
        weights[ix,ids[-1]]=-weights[ix].sum(1)
    return weights
def tensor(x):
    return torch.as_tensor(x,device="cuda").contiguous()
def explicit(x,centers,raw,new):
    p=unpack(new[0],new[2])-unpack(raw[0],raw[2])
    c=np.abs(new[1].astype("f8")-raw[1]);a=[];d=[];b=[]
    xyz=x.cpu().numpy()
    for i in M.parts(len(p)):
        directions=torch.nn.functional.normalize(tensor(centers).double()[None]-x[i].double()[:,None],dim=-1)
        co=sh.design(directions,3).transpose(1,2)@tensor(p[i])
        val=tensor(c[i])+sum(torch.linalg.vector_norm(co[:,j:k],dim=1)/f for j,k,f in ((0,3,1.),(3,8,3.),(8,15,6.)))
        w=M.expand(new[0][i]&7,new[2][i])-M.expand(raw[0][i]&7,raw[2][i])
        gr=M.grams(M.units(xyz[i],centers));pred=c[i]+M.support_error(w,gr)
        truth=val.cpu().numpy();diff=truth-pred
        a.append(truth.max(1));b.append(pred.max(1));d.append([diff.max(),diff.min()])
    z=np.concatenate(a);e=np.array(d);assert np.isfinite(z).all() and e[:,0].max()<1.e-10
    return dict(gram=float(np.concatenate(b).max()),explicit=float(z.max()),excess=float(e[:,0].max()),
           gap=-float(e[:,1].min()),over10=int((z>.1/255.).sum()),over50=int((z>.5/255.).sum()))
def build(n,t,h,geo):
    p=F.base(t)/f"scan{n}";rec.match(p/"verified.json",h);a=rec.verify(p,F.request(n,t))
    src,g,r=F.origin(n);count=len(geo["xyz"])
    assert g==a["geometry"]==sh.geo_digest(geo)
    with (src/"angles.bin").open("rb") as f:c,*raw=M.load(f,g,count,"Orig")
    engine=U.load();params=U.stream(src/"angles.bin",count,g)
    assert all(torch.equal(tensor(z),u) for z,u in zip((*M.to_float_bank(raw),c),params))
    orig=U.runner(engine,geo["xyz"],params);arms={};checks=[]
    for idx,k in enumerate(M.VARIANTS):
        start=R.now()
        with (p/(k+".bin")).open("rb") as f:c1,*new=M.load(f,g,count,k)
        assert np.array_equal(c1,c)
        live=tuple(tensor(z) for z in (*M.to_float_bank(new),c1))
        arms[k]=U.runner(engine,geo["xyz"],live)
        elapsed=R.now()-start
        test=explicit(geo["xyz"],c,raw,new)
        z=a["summary"][idx+1];assert z["method"]==k and U.nbytes(live)==z["device"]
        assert abs(test["gram"]-z["peak"])<1.e-12
        if k!="Half":assert test["explicit"]<=M.TOL[k]+1.e-10
        checks.append(dict(scan=n,method=k,load=elapsed,**test))
    return orig,arms,checks
def request(n,t,h,d,m):
    return dict(scan=n,tag=t,lock=h,ref=HIST,manifest=m,library=rec.sha(U.place()[0]/"verified.json"),
       source=d,**B.A.signature(__file__,F.__file__,M.__file__,B.__file__,V.__file__,V.geo.__file__,U.__file__,Q.__file__,Q.D.__file__))
@torch.no_grad()
def score(n,t,h):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    book=bind(t,h);d=root(t)/f"scan{n}";p,g,r=F.origin(n)
    geo=Q.D.geometry(p,g)
    orig,arms,checks=build(n,t,book["pins"][str(n)],geo)
    old,expected,hist=sealref(n)
    rt=V.target(DEV);assert V.ready(DEV)==rec.read(rt/"eligibility.json")
    views,_,_,m=V.bank34(n,DEV,rt);zones=V.geo.Zones(n)
    assert len(views)==25 and m==hist["manifest"] and zones.hashes==hist["source"]
    req=request(n,t,h,zones.hashes,m);assert req["library"]==hist["library"]
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req);files=[d/"request.json"];pixels=[];metrics=[]
    for v,k,e,im,y,sets in views:
        mask=sets["fg"][0]&(y>0);z=zones.camera(k,e,y.double(),mask);parts=V.v42.add_domain(sets,z,mask)
        cam=R.P.View("gram",k,e,1200,1600,"readout",-1);c=Q.center(cam)
        color=orig(c);ref=R.render(Q.uniform(geo,color),cam)
        assert V.msha(ref["rgb"])==old[v]
        base=V.measure(n,"Direct",v,0.,ref["rgb"],ref["z"],ref["alpha"],im,y,parts)
        stat={(v,r["part"]):r for r in base};assert len(stat)==3
        for key,record in stat.items():
            assert abs(float(expected[key]["db"])-record["psnr"])<1.e-7
            assert abs(float(expected[key]["ssim"])-record["ssim"])<1.e-7
        for nm,fn in arms.items():
            st=R.now();z1=fn(c);view=R.render(Q.uniform(geo,z1),cam)
            delta=(z1-color).abs()
            pix,rows=Q.compare(n,v,nm,ref,view,(im,y,parts),stat,R.now()-st)
            cap=M.TOL[nm]
            pix.update(point=float(delta.max()),pointExceed=int((delta>cap).sum()) if cap>0 else -1,
                  imageExceed=int(((ref["rgb"]-view["rgb"]).abs()>cap).sum()) if cap>0 else -1)
            pixels.append(pix);metrics+=rows
        if len(pixels)%35==0:print("G7_PROGRESS",n,len(pixels)//7,flush=True)
    assert len(metrics)==525 and len(pixels)==175
    summary=[]
    for nm in M.VARIANTS:
        px=[x for x in pixels if x["method"]==nm];ms=[x for x in metrics if x["method"]==nm]
        count=lambda f:sum(x[f] for x in px)
        scores=[x for x in ms if x["part"]=="whole"]
        summary.append(dict(scan=n,method=nm,point=max(x["point"] for x in px),peak=max(x["peak"] for x in px),
           pointExceed=count("pointExceed"),imageExceed=count("imageExceed"),changed=count("changed"),samples=count("samples"),
           whole=mean(x["db"] for x in scores),delta=mean(x["delta"] for x in scores),
           fg=mean(x["delta"] for x in ms if x["part"]=="fg"),ds=mean(x["ds"] for x in scores),
           worst=max(abs(x["delta"]) for x in scores),maxssim=max(abs(x["ds"]) for x in ms)))
    for name,rows in (("checks",checks),("summary",summary),("pixels",pixels),("metrics",metrics)):
        path=d/(name+".csv");rec.table(path,rows);files.append(path)
    rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print("G7_SCORE",n,rec.sha(d/"verified.json"),flush=True)
def finish(t,h):
    bind(t,h);m=[];z=[];pins={}
    for n in DEV:
        p=root(t)/f"scan{n}";q=rec.verify(p)["request"];assert q==request(n,t,h,q["source"],q["manifest"])
        pins[str(n)]=rec.sha(p/"verified.json");m+=O.table(p/"summary.csv");z+=O.table(p/"checks.csv")
    assert len(m)==len(z)==28
    d=root(t)/"all";files=[d/"summary.csv",d/"checks.csv"];rec.table(files[0],m);rec.table(files[1],z)
    req=dict(tag=t,lock=h,pins=pins,history=HIST)
    rec.seal(d,req,files);rec.verify(d,req);print("G7_DONE",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("lock");a.add_argument("--tag",default="gram1");o=a.parse_args()
    assert __debug__
    R.setup();V.renderer.check_id();V.cv2.setNumThreads(1)
    for n in DEV:score(n,o.tag,o.lock);gc.collect();torch.cuda.empty_cache()
    finish(o.tag,o.lock)
