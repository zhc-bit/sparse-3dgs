"""46M4c. Read locked fields, never refit. Validate the four-scene lock, reproduce all predictions, compare with the K5 test bank."""
from . import r46_stepsbridge as J,r46_hullread as U
from .r46_stepsfit import P,B,M,R,V,D,rec,io,torch,np,Path,table,argparse,os,gc,DEV,NAMES
from statistics import mean
def read(n,g,t,h):
    root=J.home(t)/"lock";rec.match(root/"verified.json",h);q=rec.verify(root)["request"]
    assert q==dict(tag=t,pins=q["pins"],algebra=q["algebra"],**J.proof())
    J.algebra_check(t,q["algebra"])
    p=J.folder(t,n,"pred");rec.match(p/"verified.json",q["pins"][str(n)])
    rec.verify(p,J.request(t,n,g,q["algebra"]))
    rows=table(p/"predictions.csv");details=table(p/"source.csv")
    assert len(rows)==len(NAMES)*25 and len(details)==len(NAMES)
    return p,rows,details,rec.read(p/"inputs.json")
@torch.no_grad()
def score(n,g,t,h):
    st=R.now()
    p,old,extra,inp=read(n,g,t,h)
    src=D.root("time1","read")/f"scan{n}"
    rec.match(src/"verified.json",U.PINS[str(n)]);base=rec.verify(src)["request"]
    assert base["source"]==P.SRC
    book=V.target(DEV);assert V.ready(DEV)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,DEV,book);assert len(bank)==25 and base["truth"]==sig
    refs={v:(k,e,im,y,s) for v,k,e,im,y,s in bank}
    orig={(r["arm"],int(r["camera"])):r for r in table(src/"hash.csv")}
    before={(r["arm"],int(r["camera"]),r["part"]):r for r in table(src/"metrics.csv")}
    dest=J.folder(t,n,"read")
    req=dict(scene=n,tag=t,prediction=rec.sha(p/"verified.json"),lock=h,gpu=g,previous=U.PINS[str(n)],test=sig,
             code=dict(J.proof()["code"],read=rec.sha(Path(__file__)),pins=rec.sha(Path(U.__file__))))
    if not (dest/"verified.json").exists():
        rec.put(dest/"request.json",req);rows=[];i=0
        for d,meta,r,a,k,e in J.allviews(n,g,p,read=True):
            m=r["method"];v=int(r["camera"])
            assert {key:str(z) for key,z in r.items()}==old[i],(i,n,m,v)
            if i%25==0:
                stored=extra[i//25]
                for key,val in d.items():
                    if key not in ("inv","drift","roundtrip","update"):assert str(val)==stored[key],(n,m,key)
                assert float(stored["roundtrip"])<.0005 and float(stored["drift"])<5.e-5
                assert "adjoint" in meta and 0.<=meta["adjoint"]<1.e-6 and 0.<=inp["adjoint"]<1.e-6
                assert dict(meta,adjoint=inp["adjoint"])==inp
                if i==0:print("STEPS_ADJOINT",n,inp["adjoint"],meta["adjoint"],flush=True)
            i+=1
            cam,pose,im,y,regions=refs[v]
            assert np.array_equal(k,cam) and np.array_equal(e,pose)
            z=orig["K",v];assert all(r[key]==z[key] for key in ("id","z","alpha"))
            if m=="KFree":assert r["rgb"]==z["rgb"]
            selected={s:regions[s] for s in ("whole","fg")}
            u=V.measure(n,"K",v,0.,a["rgb"],a["z"],a["alpha"],im,y,selected)
            assert len(u)==2
            for line in u:
                ref=before["K",v,line["part"]]
                for metric in ["L200","L5","mean_alpha"]+(["psnr","ssim"] if m=="KFree" else []):
                    assert abs(float(line[metric])-float(ref[metric]))<1.e-7
                line.update(method=m,pairRMS=r["pairRMS"],dPSNR=line["psnr"]-float(ref["psnr"]),dSSIM=line["ssim"]-float(ref["ssim"]),
                             near=int(v in P.Cal.SIDE))
                rows.append(line)
        assert i==25*len(NAMES) and len(rows)==50*len(NAMES)
        summary=[]
        for m in NAMES:
            tab=dict(scan=n,method=m)
            for part in ("fg","whole"):
                r=[x for x in rows if x["method"]==m and x["part"]==part]
                ic={x["camera"]:x for x in rows if x["method"]=="KFree" and x["part"]==part}
                assert len(r)==len(ic)==25
                for name in ("dPSNR","dSSIM","psnr","ssim"):
                    tab[part+"_"+name]=mean(x[name] for x in r)
                tab[part+"_winK"]=sum(x["psnr"]>ic[x["camera"]]["psnr"] for x in r)
                tab[part+"_max"]=max(abs(x["dPSNR"]) for x in r)
                for j,key in enumerate(("far","near")):
                    tab[part+"_"+key]=mean(x["psnr"] for x in r if x["near"]==j)
            z=[float(r["pairRMS"])**2 for r in rows if r["part"]=="whole" and r["method"]==m]
            assert len(z)==25 and all(q>=0 for q in z)
            tab["novelRMS"]=mean(z)**.5
            summary.append(tab)
        for title,result in (("summary",summary),("views",rows)):rec.table(dest/(title+".csv"),result)
        rec.seal(dest,req,[dest/z for z in ("request.json","views.csv","summary.csv")],
            seconds=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(dest,req)
    result={r["method"]:r for r in table(dest/"summary.csv")}
    gap=max(float(result["KFree"][p+"_max"]) for p in ("fg","whole"))
    assert gap<=.0001,(n,gap)
    print("STEPS_SCORE",n,rec.sha(dest/"verified.json"),round(float(result["GZ24"]["fg_psnr"])-float(result["KFree"]["fg_psnr"]),6),gap,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=D.W.PART);p.add_argument("pin")
    z=p.parse_args();assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==z.gpu
    R.setup()
    def forbid(*a,**k):raise RuntimeError("unexpected fitting")
    J.D3.step=J.savepoint=J.J.fits=J.J.uncentered=J.J.centered=J.J.gradient=forbid
    for n in D.W.PART[z.gpu]:
        torch.cuda.reset_peak_memory_stats();score(n,z.gpu,z.tag,z.pin);gc.collect();torch.cuda.empty_cache()
