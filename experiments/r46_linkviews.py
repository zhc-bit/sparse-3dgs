"""46N1. Evaluation only. Physical cameras and image support taken from the original development split."""
from . import r46_link as D,r46_hullread as Parent,r46_rowengine as M,r46_packviewsfix as U,r42_geo as geo
from .r46_packviewsfix import G,rec,Path,table,mean,argparse,np,R,Q,V,io,torch,gc
from unittest.mock import patch
SIX=D.SIX
def inputs(n,g,t,h):
    assert n in D.SPLIT[g]
    d,v=D.retained(t,n,h)
    assert v["request"]["gpu"]==g
    fields={name:M.fetched(d/name,v["files"][name+"/field.json"]) for name in D.METHODS}
    assert all(torch.equal(f.params[-1],fields["Base"].params[-1]) for f in fields.values())
    src=D.D.root("time1","read")/f"scan{n}"
    rec.match(src/"verified.json",Parent.PINS[str(n)])
    old=rec.verify(src)
    q={int(r["camera"]):r for r in table(src/"hash.csv") if r["arm"]=="R"}
    assert len(q)==25 and old["request"]["source"]==D.SRC
    return fields,rec.sha(d/"verified.json"),q,old["request"]["truth"]
@torch.no_grad()
def score(n,t,g,h):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    fields,pin,orig,truth=inputs(n,g,t,h)
    book=V.target(SIX);assert V.ready(SIX)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,SIX,book);assert len(bank)==25 and truth==sig
    old=geo.folder
    with patch.object(geo,"folder",lambda k:rec.base(42) if k=="W" else old(k)):zones=geo.Zones(n)
    dest=D.home(t)/"read"/f"scan{n}"
    req=dict(tag=t,scan=n,source=h,baseline=Parent.PINS[str(n)],prediction=pin,truth=sig,mask=zones.hashes,
         **G.protocol(__file__,M.__file__,D.__file__,Q.__file__,U.__file__,V.__file__,geo.__file__))
    if (dest/"verified.json").exists():rec.verify(dest,req);return
    rec.put(dest/"request.json",req);rows=[];digests=[];dif=[]
    for v,k,e,im,y,s in bank:
        fg=s["fg"][0]&(y>0);parts=V.add_domain(s,zones.camera(k,e,y.double(),fg),fg)
        view=R.P.View("score",k,e,1200,1600,"readout",-1);c=Q.center(view)
        pair=[]
        for name,f in fields.items():
            with M.strict():r=R.render(Q.uniform(f.geo,f.run(c)),view)
            hashes={key:V.msha(r[key]) for key in ("z","id","alpha","rgb")}
            if name=="Base":assert all(hashes[key]==orig[v][key] for key in hashes)
            digests.append(dict(scan=n,camera=v,arm=name,**hashes))
            b0=V.measure(n,name,v,0.,r["rgb"],r["z"],r["alpha"],im,y,parts)
            assert len(b0)==3
            for z in b0:z.update(hit5=z["within5"]/z["n"],miss_rate=z["miss"]/z["n"])
            rows+=b0;pair.append(r)
        for j,name in enumerate(D.METHODS[1:],1):
            dif.append(dict(scan=n,camera=v,arm=name,**{key:int((pair[0][key]!=pair[j][key]).sum()) for key in ("z","id","alpha","rgb")}))
    assert len(rows)==300 and len(digests)==100 and len(dif)==75
    summary=[]
    for name in D.METHODS:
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
    print("N_VIEW",n,rec.sha(dest/"verified.json"),summary[1]["fg_L200"],summary[1]["whole_psnr"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="time1");p.add_argument("--card",choices=D.SPLIT,required=True)
    p.add_argument("--pin",required=True);a=p.parse_args();assert __debug__;R.setup()
    for n in D.SPLIT[a.card]:score(n,a.tag,a.card,a.pin);gc.collect();torch.cuda.empty_cache()
