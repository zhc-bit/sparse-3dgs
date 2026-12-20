"""46K4. Original 46J products versus independently fitted native and cached fields, same geometry.
Only read 25 cameras on each of the six previously evaluated development scenes."""
from . import r46_rowtrain as D,r46_packviewsfix as U
from .r46_packviewsfix import F,P,H,G,rec,Path,table,mean,argparse,np,R,J,Q,V,SIX,Zones,io,torch,gc
HISTORY={"55":"0ff65a51206f6bd88d6910e819d6503bd6d80ff2e03b81936a2cff1f0e216fea","63":"917b764f3a362bfc66e86e78df23bd14ec407ba8998c834caf2cbdf06218ebc8","65":"1cbef78c4c599dd2acc973c03f99d455664353dd9d45a7820dfd8b2f974f8931","69":"b6bcc0d3bee2bed6ab7c60de21d1371fb204d57533041ad456c444385e7f00c6","83":"71c67e92fe35c3c7863dbbbebb42a853404e76cee65e1531cb6001c8f2b28785","97":"12d7c1b284b57b29c1c7e57d31285dbc1dd23d1b878276bb97a866cae196d314"}
def products(n,t,card,h):
    root=D.root(t);p=root/("card"+card);rec.match(p/"verified.json",h)
    q=rec.verify(p)["request"]
    assert q["tag"]==t and q["prior"]==D.PINS[card] and n in P.W.PART[card]
    d=root/f"scan{n}";r=q["pins"][str(n)];rec.match(d/"verified.json",r)
    z=rec.verify(d,D.spec(n,t,card));assert z["passed"]
    a=P.locked("pack1",D.PINS[card])[str(n)]["Native"]
    assert z["prior"]==a
    f=P.artifact(n,"Native",a,"field.json")
    ref=J.fetched(f.parent,a["files"]["field.json"]["sha"])
    assert ref.manifest["geometry"]==a["geometry"]==z["signal"]["geometry"]
    models=dict(Prior=ref.run)
    for name in ["Native","Rows"]:
        x=J.U.stream(d/(name+".bin"),len(ref.geo["xyz"]),a["geometry"])
        assert torch.equal(x[-1],ref.params[-1])
        models[name]=J.U.runner(J.U.load(),ref.geo["xyz"],x)
    return models,ref.geo,a,r
@torch.no_grad()
def score(n,t,card,h):
    now=R.now();torch.cuda.reset_peak_memory_stats()
    models,geo,a,r=products(n,t,card,h)
    old=P.root("pack1","read")/f"scan{n}";rec.match(old/"verified.json",HISTORY[str(n)])
    prev=rec.verify(old)["request"];assert prev["model"]==a and prev["direct"]==D.PINS[card]
    proof={int(q["camera"]):q for q in table(old/"hash.csv") if q["arm"]=="J"}
    book=V.target(SIX);assert V.ready(SIX)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,SIX,book);assert sig==prev["truth"] and len(bank)==len(proof)==25
    zones=Zones(n);assert zones.hashes==prev["masks"]
    dest=D.root(t)/"read"/f"scan{n}"
    req=dict(scan=n,tag=t,lock=h,prior=HISTORY[str(n)],pair=r,truth=sig,mask=zones.hashes,
         **G.protocol(__file__,D.__file__,J.__file__,Q.__file__,U.__file__,V.__file__))
    if (dest/"verified.json").exists():rec.verify(dest,req);return
    rec.put(dest/"request.json",req);pairs=[];image=[];hashes=[]
    for v,k,e,im,y,sets in bank:
        fg=sets["fg"][0]&(y>0);labels=zones.camera(k,e,y.double(),fg);parts=V.add_domain(sets,labels,fg)
        view=R.P.View("score",k,e,1200,1600,"readout",-1);c=Q.center(view)
        z={};vals={}
        for name,run in models.items():
            with J.strict():o=R.render(Q.uniform(geo,run(c)),view)
            digest={f:V.msha(o[f]) for f in ("z","id","alpha","rgb")}
            if name=="Prior":assert all(digest[k]==proof[v][k] for k in digest)
            hashes.append(dict(scan=n,camera=v,arm=name,**digest));z[name]=o
            b=V.measure(n,name,v,0.,o["rgb"],o["z"],o["alpha"],im,y,parts)
            assert len(b)==3
            vals[name]={x["part"]:x for x in b};image+=b
        for label,ref in [("Rows","Native"),("Native","Prior"),("Rows","Prior")]:
            lhs=z[label];rhs=z[ref]
            assert all(torch.equal(lhs[x],rhs[x]) for x in ("z","id","alpha"))
            diff=(lhs["rgb"]-rhs["rgb"]).abs()
            u=lambda x:(x.clamp(0.,1.)*255.).round().byte()
            row=dict(scan=n,camera=v,arm=label,ref=ref,peak=float(diff.max())*255.,mae=float(diff.double().mean())*255.,
                    changed=int((u(lhs["rgb"])!=u(rhs["rgb"])).sum()),samples=diff.numel(),over=int((diff*255.>1.).sum()))
            for part in ("whole","fg","common"):
                x,y0=vals[label][part],vals[ref][part]
                assert all(x[k]==y0[k] for k in ("L5","L200","within5","miss","n","pixels","windows"))
                for k in ("psnr","ssim"):row[part+"_"+k]=x[k]-y0[k]
            pairs.append(row)
        del z,vals
    assert len(pairs)==75 and len(image)==225 and len(hashes)==75
    files=[dest/"request.json"]
    for key,data in [("pairs",pairs),("metrics",image),("hash",hashes)]:
        f=dest/(key+".csv");rec.table(f,data);files.append(f)
    worst=max(abs(r[k+"_psnr"]) for r in pairs if r["ref"]=="Native" for k in ("whole","fg","common"))
    rec.seal(dest,req,files,passed=bool(worst<.002),worst=worst,peak=torch.cuda.max_memory_allocated(),elapsed=R.now()-now)
    rec.verify(dest,req)
    print("K4_VIEW",n,rec.sha(dest/"verified.json"),worst,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--card",choices=P.W.PART,required=True);p.add_argument("--tag",default="same1")
    p.add_argument("--pin",required=True);a=p.parse_args()
    assert __debug__;R.setup()
    for n in P.W.PART[a.card]:score(n,a.tag,a.card,a.pin);gc.collect();torch.cuda.empty_cache()
