"""45G1. Score locked swaps per physical target. No geometry or colour fitting."""
from . import r46_matpredict as U, r46_hullread as Prev
from .r46_matsetup import B,P,M,R,Q,V,D,rec,io,torch,np,Path,argparse,cv2,gc,DEV,os
from .r46_hull import table
from .r33_eval import depths
import math,time
W=1600;H=1200
def inp(n,t,h):
    root=rec.checked(U.HOME/t/"lock")
    rec.match(root/"verified.json",h)
    q=rec.verify(root)["request"];assert q==dict(run=t,pins=q["pins"],**U.cfg())
    assert set(q["pins"])==set(map(str,DEV))
    p=U.S.path(t,n,"pred");rec.match(p/"verified.json",q["pins"][str(n)])
    spec=rec.verify(p)["request"]
    assert spec==dict(run=t,scan=n,sample=spec["sample"],**U.cfg())
    old=table(p/"digest.csv");assert len(old)==32
    return old,q["pins"][str(n)],U.read(n,t,spec["sample"])
def truth(n):
    p=D.root("time1","read")/f"scan{n}"
    rec.match(p/"verified.json",Prev.PINS[str(n)]);req=rec.verify(p)["request"]
    assert req["source"]==P.SRC
    book=V.target(DEV);assert V.ready(DEV)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,DEV,book);assert sig==req["truth"] and len(bank)==25
    ref={v:(k,e,im,y,s) for v,k,e,im,y,s in bank}
    base={int(r["camera"]):r for r in table(p/"hash.csv") if r["arm"]=="K"}
    metrics={(int(r["camera"]),r["part"]):r for r in table(p/"metrics.csv") if r["arm"]=="K"}
    return sig,ref,base,metrics
def area(mse,masks):
    row={}
    for key,sel in masks.items():
        n=int(sel.sum());row[key+"_px"]=n
        if not n:continue
        v=float(mse[sel].double().mean());assert math.isfinite(v) and v>=0.
        row[key+"_mse"]=v;row[key+"_db"]=(-10.*math.log10(v) if v>0 else "inf")
    return row
def depth(z,y,masks):
    row={}
    e=(z-y).abs();assert not torch.isnan(e).any()
    for part,m in masks.items():
        count=int(m.sum());row[part+"_n"]=count
        if not count:continue
        err=e[m];good=torch.isfinite(err)
        for mm in (5,20,200):row[part+"_L"+str(mm)]=float(err.clamp_max(mm).mean())
        for mm in (5,20):row[part+"_hit"+str(mm)]=float((err<=mm).double().mean())
        row[part+"_miss"]=1.-float(good.double().mean())
        if good.any():row[part+"_median_bias"]=float((z[m][good]-y[m][good]).median())
    return row
def prepare(n,i,j,f,k,e,base,prev,metrics,ref,z):
    kk,ee,im,y,s=ref[i];assert np.array_equal(k[j],kk) and np.array_equal(e[j],ee)
    view=R.P.View("score",kk,ee,1200,1600,"readout",-1)
    with M.strict():u=R.render(Q.uniform(f.geo,f.run(Q.center(view))),view)
    assert all(V.msha(u[key])==prev[i][key]==base[j-3][key] for key in ("z","id","alpha","rgb"))
    zone=torch.as_tensor(z,device=y.device)
    assert torch.equal(zone,u["alpha"].squeeze()==0)
    fg=s["fg"][0];assert s["whole"][0].all()
    masks=dict(whole=s["whole"][0],fg=fg,empty=zone,emptyfg=zone&fg)
    valid=fg&(y>0);depths0=dict(fg=valid,void=valid&zone,kept=valid&~zone)
    assert torch.isfinite(y).all()
    error=(u["rgb"].clamp(0.,1.)-im).square().mean(-1)
    a=area(error,masks)
    b=depth(depths(u["z"].squeeze()),y.double(),depths0)
    for part in ("fg","whole"):
        old=metrics[i,part];assert abs(float(old["psnr"])-a[part+"_db"])<1.e-7
        if part=="fg":
            assert int(old["n"])==b["fg_n"]
            for key in ("L5","L200","hit5"):assert abs(float(old[key])-b["fg_"+key])<1.e-7
    return masks,depths0,im,y.double(),error,zone,a,b
@torch.no_grad()
def score(n,g,t,h):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    old,pin,data=inp(n,t,h);q,k,e,kdir,v,book,base=data
    sig,ref,prev,metrics=truth(n)
    dest=U.S.path(t,n,"score");req=dict(scan=n,run=t,pred=pin,lock=h,old=Prev.PINS[str(n)],truth=sig,
           methods=["K","Low","Shrink","Video","Smooth","Raw"],read_code=rec.sha(Path(__file__)),**U.cfg())
    if not (dest/"verified.json").exists():
        rec.put(dest/"request.json",req);f,model=B.get(n,g,"time1",P.SRC,"K")
        assert model["files"]["field.json"]["sha"]==q["field"]
        colors=[];geo=[];count=0;trace=[];camera=None
        for r,z,x,d,edits in U.pieces(n,q,kdir,v,book,base):
            assert old[count]=={key:str(val) for key,val in r.items()},(n,count)
            count+=1;i=r["camera"]
            record=dict(scan=n,pair=r["pair"],camera=i)
            if camera!=i:
                j=3+sum(q["pairs"],[]).index(i)
                masks,depthm,im,y,error,zone,orig,base_depth=prepare(n,i,j,f,k,e,base,prev,metrics,ref,z)
                colors.append(dict(**record,method="K",**orig))
                geo.append(dict(**record,method="K",**base_depth))
                anchor=torch.full_like(y,r["D"]*1000.)
                geo.append(dict(**record,method="ConstantD",**depth(anchor,y,depthm)))
                camera=i;seen={}
                print("MAT_TARGET",n,i,base_depth["void_n"],base_depth["kept_n"],flush=True)
            cond={k:r[k] for k in ("seed","match","slot","swap","render")}
            image=torch.as_tensor(x,device=y.device)
            dep=torch.as_tensor(d,device=y.device)
            assert torch.equal(torch.as_tensor(z,device=y.device),zone)
            # Inverse depths <=0 are invalid. Positive predictions are evaluated with K's >1 cm validity rule.
            zz=depths(dep)
            item=depth(zz,y,depthm)
            geo.append(dict(**record,**cond,method="Raw",nonpositive=r["bad"]/(H*W),**item))
            colors.append(dict(**record,**cond,method="Raw",**area((image-im).square().mean(-1),masks)))
            for mode,tmp in edits.items():
                if mode in ("Low","Shrink") and mode in seen:
                    assert seen[mode]==r[mode];continue
                seen[mode]=r[mode]
                err=error.clone();pix=torch.as_tensor(tmp,device=y.device)
                err[zone]=(pix-im[zone]).square().mean(-1)
                assert torch.equal(err[~zone],error[~zone])
                extra=cond if mode in ("Smooth","Video") else {}
                colors.append(dict(**record,method=mode,**extra,**area(err,masks)))
            trace.append(r)
        assert count==32 and len(colors)==4*(3+3*8) and len(geo)==4*(2+8)
        files=[dest/"request.json"]
        for title,rows in (("colors",colors),("depths",geo),("replay",trace)):
            a=dest/(title+".csv");rec.table(a,rows);files.append(a)
        rec.seal(dest,req,files,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(dest,req)
    print("MAT_SCORE",n,rec.sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=D.W.PART);p.add_argument("pin")
    a=p.parse_args();assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
    cv2.setNumThreads(1);R.setup()
    for n in D.W.PART[a.gpu]:
        score(n,a.gpu,a.tag,a.pin);gc.collect();torch.cuda.empty_cache()
