"""46K5. Independent source-to-model reconstruction versus the pre-cache compact deployment."""
from . import r46_klock as D,r46_rowengine as M,r46_packviewsfix as U
from .r46_packviewsfix import P,G,rec,Path,table,mean,argparse,np,R,J,Q,V,SIX,Zones,io,torch,gc
PINS={"0":"64a104bfdb734851142cd76fa7dc8058d093cf4c0e1dda8e171426016c84f5cb","1":"bd0ee88050cb523824f79cbde97d14f84e7d23722dc8c16aeaae26f2d0fb3333"}
HISTORY={"55":"0ff65a51206f6bd88d6910e819d6503bd6d80ff2e03b81936a2cff1f0e216fea","63":"917b764f3a362bfc66e86e78df23bd14ec407ba8998c834caf2cbdf06218ebc8","65":"1cbef78c4c599dd2acc973c03f99d455664353dd9d45a7820dfd8b2f974f8931","69":"b6bcc0d3bee2bed6ab7c60de21d1371fb204d57533041ad456c444385e7f00c6","83":"71c67e92fe35c3c7863dbbbebb42a853404e76cee65e1531cb6001c8f2b28785","97":"12d7c1b284b57b29c1c7e57d31285dbc1dd23d1b878276bb97a866cae196d314"}
def get(n,card,t,h,d,m):
    a=d.locked(t,h)[str(n)]["Native"]
    path=d.artifact(n,"Native",a,"field.json")
    field=m.fetched(path.parent,a["files"]["field.json"]["sha"])
    assert field.manifest["geometry"]==a["geometry"] and a["gpu"]==card
    return field,a
@torch.no_grad()
def score(n,t,g,h):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    before,a=get(n,g,"pack1",PINS[g],P,J)
    current,b=get(n,g,t,h,D,M)
    assert a["hw"]==b["hw"] and a["source"]==b["source"] and torch.equal(before.params[-1],current.params[-1])
    old=P.root("pack1","read")/f"scan{n}";rec.match(old/"verified.json",HISTORY[str(n)])
    prev=rec.verify(old)["request"];assert prev["model"]==a and prev["direct"]==PINS[g]
    orig={int(q["camera"]):q for q in table(old/"hash.csv") if q["arm"]=="J"}
    book=V.target(SIX);assert V.ready(SIX)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,SIX,book);assert sig==prev["truth"] and len(bank)==len(orig)==25
    zones=Zones(n);assert zones.hashes==prev["masks"]
    dest=D.root(t,"read")/f"scan{n}"
    req=dict(tag=t,scan=n,source=h,prior=HISTORY[str(n)],new=b,truth=sig,mask=zones.hashes,
         **G.protocol(__file__,M.__file__,D.__file__,J.__file__,Q.__file__,U.__file__,V.__file__))
    if (dest/"verified.json").exists():rec.verify(dest,req);return
    rec.put(dest/"request.json",req);rows=[];digests=[];dif=[]
    for v,k,e,im,y,s in bank:
        fg=s["fg"][0]&(y>0);parts=V.add_domain(s,zones.camera(k,e,y.double(),fg),fg)
        view=R.P.View("score",k,e,1200,1600,"readout",-1);c=Q.center(view)
        pair=[]
        for name,f in [("J",before),("K5",current)]:
            with M.strict():r=R.render(Q.uniform(f.geo,f.run(c)),view)
            hashes={key:V.msha(r[key]) for key in ("z","id","alpha","rgb")}
            if name=="J":assert all(hashes[k]==orig[v][k] for k in hashes)
            digests.append(dict(scan=n,camera=v,arm=name,**hashes))
            b0=V.measure(n,name,v,0.,r["rgb"],r["z"],r["alpha"],im,y,parts)
            assert len(b0)==3
            for z in b0:z.update(hit5=z["within5"]/z["n"],miss_rate=z["miss"]/z["n"])
            rows+=b0;pair.append(r)
        dif.append(dict(scan=n,camera=v,**{key:int((pair[0][key]!=pair[1][key]).sum()) for key in ("z","id","alpha","rgb")}))
    summary=[]
    for name in ("J","K5"):
        u=dict(scan=n,arm=name)
        for part in ("whole","fg","common"):
            x=[r for r in rows if r["arm"]==name and r["part"]==part]
            assert len(x)==25
            for key in ("psnr","ssim","L5","L200","hit5","miss_rate"):u[part+"_"+key]=mean(z[key] for z in x)
        summary.append(u)
    files=[dest/"request.json"]
    for title,data in [("metrics",rows),("hash",digests),("diff",dif),("summary",summary)]:
        f=dest/(title+".csv");rec.table(f,data);files.append(f)
    rec.seal(dest,req,files,elapsed=R.now()-st,peak=torch.cuda.max_memory_allocated());rec.verify(dest,req)
    print("K5_SCENE",n,rec.sha(dest/"verified.json"),summary[1]["fg_L200"],summary[1]["whole_psnr"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="build1");p.add_argument("--card",choices=D.W.PART,required=True)
    p.add_argument("--pin",required=True);a=p.parse_args();assert __debug__;R.setup()
    for n in D.W.PART[a.card]:score(n,a.tag,a.card,a.pin);gc.collect();torch.cuda.empty_cache()
