"""43G7d. Diagnose each excess in the original CUDA readout. Re-read both sealed revisions."""
from . import r46_gramguard as S,r46_gramread as E
from .r46_gramread import M,F,B,rec,DEV,np,Path,argparse,gc,V,U,Q,R,sh,torch,O,DOM,mean,HIST,tensor,explicit,sealref
ARMS=dict(Keep1="Keep1",Move1="Move1",Move10="Move10",Safe1="Move1",Safe10="Move10")
def bind(t,h):
    p=S.root(t)/"sealed";rec.match(p/"verified.json",h);a=rec.verify(p)["request"]
    assert a["source"]==S.SOURCE and a["tag"]==t and a["margin"]==S.SAFETY
    return a
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/"results/43G-gram-safety-read"/t)
def explain(n,v,c,xyz,raw,a,b,delta,nm,key,row):
    ind=torch.nonzero(delta>M.TOL[key],as_tuple=False)
    if not len(ind):return []
    i=sh.numpy(ind[:,0]);ch=sh.numpy(ind[:,1])
    x=sh.numpy(xyz[ind[:,0]]).astype('f8')
    center,orig,by=raw;new=by[nm]
    u=M.units(x,center);d=M.units(x,sh.numpy(c).reshape(1,3))[:,0]
    dot=(u*d[:,None]).sum(2)
    kernel=dot*(.75+.5*dot+(5./12.)*dot*dot)
    pick=np.arange(len(i)),ch
    def grad(z):
        w=E.unpack(z[0][i],z[2][i]);dc=z[1][i].astype("f8")
        y=dc+(w*kernel[:,:,None]).sum(1)
        return y[pick],w,dc
    y,w,d0=grad(orig);z,p,d1=grad(new)
    cuda0=sh.numpy(a[ind[:,0],ind[:,1]]).astype('f8');cuda1=sh.numpy(b[ind[:,0],ind[:,1]]).astype('f8')
    exact=abs(z-y);assert exact.max()<=M.TOL[key]+1.e-10
    rows=[]
    for j,l in enumerate(i):
        rows.append(dict(scan=n,view=v,method=nm,point=int(l),channel=int(ch[j]),cuda=abs(cuda1[j]-cuda0[j]),
           ideal=exact[j],cap=M.TOL[key],a=cuda0[j],b=cuda1[j],round0=cuda0[j]-y[j],round1=cuda1[j]-z[j],
           kind=int(orig[0][l]&7),kind2=int(new[0][l]&7),sameW=int(np.array_equal(w[j,:,ch[j]],p[j,:,ch[j]])),
           sameDC=int(d0[j,ch[j]]==d1[j,ch[j]]),visible=int(0<=cuda0[j]<=1 and 0<=cuda1[j]<=1),
           clip=abs(np.clip(cuda1[j],0.,1.)-np.clip(cuda0[j],0.,1.))))
    assert len(rows)==row["pointExceed"]
    return rows
def build(n,t,h,geo):
    p=S.root(t)/f"scan{n}";rec.match(p/"verified.json",h);a=rec.verify(p,S.spec(n,t));old,prior=S.old(n);by={}
    src,g,r=F.origin(n);count=len(geo["xyz"])
    assert g==a["geometry"]==sh.geo_digest(geo)
    with (src/"angles.bin").open("rb") as f:c,*raw=M.load(f,g,count,"Orig")
    engine=U.load();params=U.stream(src/"angles.bin",count,g)
    assert all(torch.equal(tensor(z),u) for z,u in zip((*M.to_float_bank(raw),c),params))
    orig=U.runner(engine,geo["xyz"],params);arms={};checks=[]
    for label,k in ARMS.items():
        safe=label.startswith('Safe');folder=p if safe else old
        start=R.now()
        with (folder/(k+".bin")).open("rb") as f:c1,*new=M.load(f,g,count,k)
        assert np.array_equal(c1,c)
        live=tuple(tensor(z) for z in (*M.to_float_bank(new),c1))
        by[label]=new;arms[label]=U.runner(engine,geo["xyz"],live)
        elapsed=R.now()-start
        test=explicit(geo["xyz"],c,raw,new)
        z=next(u for u in (a if safe else prior)["summary"] if u["method"]==k);assert z["method"]==k and U.nbytes(live)==z["device"]
        assert abs(test["gram"]-z["peak"])<1.e-12
        if k!="Half":assert test["explicit"]<=M.TOL[k]+1.e-10
        checks.append(dict(scan=n,method=label,load=elapsed,**test))
    return orig,arms,checks,(c,raw,by)
def request(n,t,h,d,m):
    return dict(scan=n,tag=t,lock=h,ref=HIST,manifest=m,library=rec.sha(U.place()[0]/"verified.json"),
       source=d,**B.A.signature(__file__,S.__file__,E.__file__,F.__file__,M.__file__,B.__file__,V.__file__,V.geo.__file__,U.__file__,Q.__file__,Q.D.__file__))
@torch.no_grad()
def score(n,t,h):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    book=bind(t,h);d=root(t)/f"scan{n}";p,g,r=F.origin(n)
    geo=Q.D.geometry(p,g)
    orig,arms,checks,raw=build(n,t,book["pins"][str(n)],geo)
    old,expected,hist=sealref(n)
    rt=V.target(DEV);assert V.ready(DEV)==rec.read(rt/"eligibility.json")
    views,_,_,m=V.bank34(n,DEV,rt);zones=V.geo.Zones(n)
    assert len(views)==25 and m==hist["manifest"] and zones.hashes==hist["source"]
    req=request(n,t,h,zones.hashes,m);assert req["library"]==hist["library"]
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req);files=[d/"request.json"];pixels=[];metrics=[];ex=[]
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
            cap=M.TOL[ARMS[nm]]
            pix.update(point=float(delta.max()),pointExceed=int((delta>cap).sum()) if cap>0 else -1,
                  imageExceed=int(((ref["rgb"]-view["rgb"]).abs()>cap).sum()) if cap>0 else -1)
            if pix["pointExceed"]:ex+=explain(n,v,c,geo["xyz"],raw,color,z1,delta,nm,ARMS[nm],pix)
            pixels.append(pix);metrics+=rows
        if len(pixels)%25==0:print("SAFE_PROGRESS",n,len(pixels)//5,flush=True)
    assert len(metrics)==375 and len(pixels)==125
    summary=[]
    if ex:
        files.append(d/"excess.csv");rec.table(files[-1],ex)
    for nm in ARMS:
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
    print("SAFE_SCORE",n,rec.sha(d/"verified.json"),flush=True)
def finish(t,h):
    bind(t,h);m=[];z=[];pins={}
    for n in DEV:
        p=root(t)/f"scan{n}";q=rec.verify(p)["request"];assert q==request(n,t,h,q["source"],q["manifest"])
        pins[str(n)]=rec.sha(p/"verified.json");m+=O.table(p/"summary.csv");z+=O.table(p/"checks.csv")
    assert len(m)==len(z)==20
    d=root(t)/"all";files=[d/"summary.csv",d/"checks.csv"];rec.table(files[0],m);rec.table(files[1],z)
    req=dict(tag=t,lock=h,pins=pins,history=HIST)
    rec.seal(d,req,files);rec.verify(d,req);print("SAFE_DONE",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("lock");a.add_argument("--tag",default="safety1");o=a.parse_args()
    assert __debug__
    R.setup();V.renderer.check_id();V.cv2.setNumThreads(1)
    for n in DEV:score(n,o.tag,o.lock);gc.collect();torch.cuda.empty_cache()
    finish(o.tag,o.lock)
