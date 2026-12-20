"""44G16-M. Geometry vs appearance on identical sources. Independent DC vs direct compact SH3.
All color parameters originate in the mean RGB of the input photographs."""
from . import r44_rowcheck as V
from .r44_rowcheck import U,J,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp
from .r44_colorop import C
def constant(S,zero,op):
    views,mass,_,ad=S
    c=zero.clone();y=c;den=(mass+.035)[:,None];rows=[]
    assert T.LAMBDA==.035 and T.STEP==24
    t=timestamp()
    for i in range(25):
        if i:
            g=.035*(y-zero)
            for m in views:g+=m["weight"]*op(m,y,True)
            u=(y-g/den).clamp(0.,1.)
            y=u+(i-1)/(i+2.)*(u-c)
            c=u
        if i in S0.STEPS:
            e=zero.new_zeros(());ss=[]
            for m in views:
                diff=(op(m,c,False)-m["y"]).square()
                e+=diff.sum()*m["weight"]
                ss.append(float(-10*torch.log10(diff.mean().clamp_min(1.e-12))))
            d=3*N*S0.PIXELS;val=(e+.035*(c-zero).square().sum())/d
            assert math.isfinite(float(val))
            rows.append(dict(step=i,obj=float(val),mse=float(e/d),full=np.mean(ss[:N]).item(),std=np.mean(ss[N:]).item(),
                    seconds=timestamp()-t))
    assert torch.isfinite(c).all() and rows[-1]["obj"]<rows[0]["obj"]
    return c,rows
def ticket(sc,k,t,h):
    p=U.dest(sc,"row2","all");rec.match(p/"verified.json",h)
    q=rec.verify(p)["request"];assert q["inputs"]==N and q["scene"]==sc and q["stage"]=="rows"
    for f,d in q["code"].items():rec.match(Path(__file__).resolve().parent/f,d)
    ref=rec.read(p/"models.json")[["M0","K"].index(k)]
    assert ref["kind"]==k
    return dict(scene=sc,inputs=N,tag=t,kind=k,pin=h,step=T.STEP,lambda0=T.LAMBDA,orders=[0,3],from_mean=True,
        source=ref,code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,U.__file__,V.__file__,J.__file__,T.__file__,S0.__file__)}),p
def run(sc,k,t,h,lib):
    start=timestamp();q,ref=ticket(sc,k,t,h)
    d=U.dest(sc,t,k)
    if (d/"verified.json").exists():rec.verify(d,q);return
    rec.put(d/"request.json",q)
    torch.cuda.reset_peak_memory_stats()
    S,cams,zero,trace,info,detail=V.prep(sc,k,lib)
    for name,x in q["source"].items():
        if name!="adjoint":assert info[name]==x,name
    old=H.U.table(ref/(k+".csv"))
    for u,v in zip(trace,old):
        for col in ("image","intrinsics","alpha","n","standard","source"):assert str(u[col])==v[col]
    ready=timestamp()
    c,dc=constant(S,zero,V.op)
    afterDC=timestamp()
    a,trace3,source3,detail3=T.solve(S,zero,V.op)
    done=timestamp()
    assert trace3[-1]["obj"]<trace3[0]["obj"] and abs(trace3[0]["obj"]-dc[0]["obj"])<1.e-6
    assert len(c)==info["n"] and torch.isfinite(c).all()
    files=[d/"request.json"]
    for name,rows in [("DC",dc),("SH3",trace3),("source3",source3),("weights",detail)]:
        f=d/(name+".csv");rec.table(f,rows);files.append(f)
    path=d/"base.npy"
    with rec.produce(path) as stream:np.save(stream,sh.numpy(c),allow_pickle=False)
    files.append(path)
    name=d/"angles.bin"
    with rec.produce(name) as stream:stats=T.store(stream,a,cams,info["geometry"])
    files.append(name)
    assert stats["literal"]==0 and stats["size"]==name.stat().st_size
    params=C.stream(name,len(c),info["geometry"]);xyz=S[0][0]["op"][0]
    read=C.runner(C.load(),xyz,params);assert torch.equal(params[-1],cams)
    delta=0.;maximum=0.
    for idx,m in enumerate(S[0]):
        color=read(cams[idx%N]).clamp(0.,1.)
        y=V.op(m,color,False)
        mae=abs(float(-10*torch.log10((y-m["y"]).square().mean().clamp_min(1.e-18)))-source3[-2*N+idx]["psnr"])
        delta=max(delta,mae)
        for u in [c,color]:
            check=S0.render(m["cam"],*S0.set_rgb(m["op"],u))
            assert B.sha(sh.numpy(check["alpha"]))==trace[idx]["alpha"]
            maximum=max(maximum,float((V.op(m,u,False)-check["rgb"]).abs().max()))
    print("REFIT",sc,N,k,len(c),round(dc[-1]["full"],6),round(trace3[-1]["full"],6),delta,maximum,flush=True)
    assert delta<.002 and maximum<1.e-6
    rec.seal(d,q,files,dc=dc[-1],sh3=trace3[-1],timing=detail3,stored=stats,
     src_psnr_drift=delta,raster_drift=maximum,load=ready-start,dc_seconds=afterDC-ready,sh3_seconds=done-afterDC,
     total=timestamp()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,q);print("REFIT_LOCK",sc,N,k,rec.sha(d/"verified.json"),flush=True)
@torch.no_grad()
def main(a):
    T.setup();lib=J.load()
    for sc,h in zip(SCENES,[a.bonsai,a.garden]):
        for k in ("M0","K"):
            run(sc,k,a.tag,h,lib)
            gc.collect();torch.cuda.empty_cache()
        p=U.dest(sc,a.tag,"all");q=dict(inputs=N,scene=sc,tag=a.tag,pin=h,arms={})
        for k in ("M0","K"):
            r,_=ticket(sc,k,a.tag,h);f=U.dest(sc,a.tag,k);rec.verify(f,r)
            q["arms"][k]=rec.sha(f/"verified.json")
        if not (p/"verified.json").exists():
            rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"])
        rec.verify(p,q)
        print("REFIT_BOTH",sc,N,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser();p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    p.add_argument("--tag",default="shared1");main(p.parse_args())
