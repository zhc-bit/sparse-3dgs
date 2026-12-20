"""46K14. Three new native draws per development scene before any scoring."""
from . import r46_pairlock as Prior
from .r46_pairlock import W,K,D,rec,sh,Path,np,csv,argparse,SIX,RUN,asset,entry,root
BASE="f296bb72300338de2dcdb83c67d2dd9960682eb8fd13fa8ba77d8ef705acfb21"
MESH={a:(a,"surface.ply") for a in ("K2","K3","K4")}
def lock(t):
    v=Prior.locked("time1",BASE);allmodels={};rows=[]
    for n in SIX:
        prev=v[str(n)]["K"];table={}
        for ver in MESH:
            tag="rep"+ver[-1]+"TimeK";p=W.folder(tag,n,1)
            q=W.recheck(p);m=q["request"]
            assert m["cold"]==m["period"]==1 and m["version"]=="K" and m["tag"]==tag
            assert m["warm"]==0 and not m["trace"]
            u=entry(tag,n)
            assert all(u[k]==prev[k] for k in ("source","gpu","profile","hw","scan"))
            assert rec.read(p/"cold/request.json")["reduction"]=="K"
            rows.append(dict(scan=n,version=ver,gpu=m["gpu"],tag=tag,monitor=u["monitor"],model=u["files"]["field.json"]["sha"],
                       mesh=u["files"]["surface.ply"]["sha"],geometry=u["geometry"]))
            table[ver]=u
        allmodels[str(n)]=table
    assert len(rows)==12 and len(set(r["monitor"] for r in rows))==12
    d=root(t,"lock")
    req=dict(tag=t,source=RUN,models=allmodels,code=rec.sha(Path(__file__)),reference=BASE,reader=rec.sha(Path(Prior.__file__)),watch=W.code())
    rec.put(d/"request.json",req);rec.table(d/"models.csv",rows)
    rec.seal(d,req,[d/"request.json",d/"models.csv"]);rec.verify(d,req)
    print("DIST_LOCK",rec.sha(d/"verified.json"),flush=True)
def locked(t,h):
    d=root(t,"lock");rec.match(d/"verified.json",h);q=rec.verify(d)["request"]
    assert q["tag"]==t and q["source"]==RUN and q["watch"]==W.code() and q["reference"]==BASE
    assert q["reader"]==rec.sha(Path(Prior.__file__)) and q["code"]==rec.sha(Path(__file__))
    return q["models"]
def artifact(n,arm,v,file):
    assert arm in MESH and v["tag"]=="rep"+arm[-1]+"TimeK"
    return Prior.artifact(n,"K",v,file)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");a=p.parse_args();assert a.tag.isalnum() and __debug__;lock(a.tag)
