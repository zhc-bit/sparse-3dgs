"""46K14. Evaluation only. Physical cameras and image support taken from the original development split."""
from . import r46_distlock as D,r46_rowengine as M,r46_packviewsfix as U,r42_geo as geo
from .r46_packviewsfix import G,rec,Path,table,mean,argparse,np,R,Q,V,io,torch,gc
from unittest.mock import patch
SIX=D.SIX
def get(n,card,t,h,arm):
    a=D.locked(t,h)[str(n)][arm]
    path=D.artifact(n,arm,a,"field.json")
    field=M.fetched(path.parent,a["files"]["field.json"]["sha"])
    assert field.manifest["geometry"]==a["geometry"] and a["gpu"]==card
    return field,a
@torch.no_grad()
def score(n,t,g,h):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    records={u:get(n,g,t,h,u) for u in D.MESH}
    models={k:q[1] for k,q in records.items()}
    assert all(torch.equal(q[0].params[-1],records["K2"][0].params[-1]) for q in records.values())
    viewpins={"24":"2efa91f7df72ce6369c860eb968a4b0bde4ec3f6b60038cbc448a7b386cab240","37":"d5548e106566c3f556c21f9f9f7086618b4f4c8d206b92f5665319cb3a87a4bb","40":"b4af6ee23906d8ca93fd40bc535f9d89eb34edf67941abb4ea6301dd703c807b","106":"6517e820023cc231b0ade19c1a20bd5b20f10c409677c5364053a9de01d2db34"}
    historic=D.root("time1","read")/f"scan{n}"
    rec.match(historic/"verified.json",viewpins[str(n)])
    orig=rec.verify(historic)["request"];assert orig["source"]==D.BASE
    book=V.target(SIX);assert V.ready(SIX)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,SIX,book);assert len(bank)==25
    old=geo.folder
    with patch.object(geo,"folder",lambda k:rec.base(42) if k=="W" else old(k)):zones=geo.Zones(n)
    dest=D.root(t,"read")/f"scan{n}"
    assert orig["truth"]==sig and orig["mask"]==zones.hashes
    req=dict(tag=t,scan=n,source=h,models=models,previous=viewpins[str(n)],truth=sig,mask=zones.hashes,
         **G.protocol(__file__,M.__file__,D.__file__,Q.__file__,U.__file__,V.__file__,geo.__file__))
    if (dest/"verified.json").exists():rec.verify(dest,req);return
    rec.put(dest/"request.json",req);rows=[];digests=[];dif=[]
    for v,k,e,im,y,s in bank:
        fg=s["fg"][0]&(y>0);parts=V.add_domain(s,zones.camera(k,e,y.double(),fg),fg)
        view=R.P.View("score",k,e,1200,1600,"readout",-1);c=Q.center(view)
        pair=[]
        for name,(f,_) in records.items():
            with M.strict():r=R.render(Q.uniform(f.geo,f.run(c)),view)
            hashes={key:V.msha(r[key]) for key in ("z","id","alpha","rgb")}
            digests.append(dict(scan=n,camera=v,arm=name,**hashes))
            b0=V.measure(n,name,v,0.,r["rgb"],r["z"],r["alpha"],im,y,parts)
            assert len(b0)==3
            for z in b0:z.update(hit5=z["within5"]/z["n"],miss_rate=z["miss"]/z["n"])
            rows+=b0;pair.append(r)
        for j in (1,2):
            dif.append(dict(scan=n,camera=v,ref="K2",other="K"+str(2+j),**{key:int((pair[0][key]!=pair[j][key]).sum()) for key in ("z","id","alpha","rgb")}))
    summary=[]
    for name in D.MESH:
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
    print("DIST_SCENE",n,rec.sha(dest/"verified.json"),summary[1]["fg_L200"],summary[1]["whole_psnr"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="replica1");p.add_argument("--card",choices=D.W.PART,required=True)
    p.add_argument("--pin",required=True);a=p.parse_args();assert __debug__;R.setup()
    for n in D.W.PART[a.card]:score(n,a.tag,a.card,a.pin);gc.collect();torch.cuda.empty_cache()
