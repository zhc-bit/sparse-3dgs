"""46K13 separate predictions, first products and timing. No novel cameras here."""
from . import r46_pairmonitor as W,r46_rowengine as D,r46_default as K
from .r46_rowengine import rec,sh,Path,np
import statistics as st,csv,argparse
SIX=W.SIX
RUN='43480c1cf9e463aeac1c12694b47d7acfe04b575'
MESH={a:(a,"surface.ply") for a in ("K","R")}
PRIOR={"24":"3432cd379314d99926296ffb393ee4559201c4adf53e3896a7bb637ddc01c8e6","37":"15869d52dcccc9b41af06ecc502339e2465d4a5f3aadc39175de261a5b5282fc","40":"6154eadfbee7eda2fe28ba9732fef4c53c75e68898321c267c84736c8861ef3d","106":"cb6fb1a46a1d69a1a7ac3d4db0af56431dcf36d1107e6187b46fc6a8e8c2007c"}
def root(tag,stage):
    assert tag.isalnum() and stage in ('geo','lock','read','time','report','refit')
    return rec.checked(W.BASE/tag/stage)
def trial(t,n,i):return rec.checked(W.folder(t,n,i))
def asset(t,n,file):
    assert file in (*D.PRODUCT,'median.npz','surface.ply','profile.json','triplet.json','complete.json')
    return rec.checked(trial(t,n,1)/'cold/products'/file)
def entry(t,n):
    d=trial(t,n,1);r=W.recheck(d);q=r['request']
    assert q['commit']==RUN and q['scan']==n and q['cold']==1 and q['warm']==0 and n in W.PART[q['gpu']]
    a=rec.read(d/'cold/verified.json',r['receipts']['cold/verified.json'])
    b=rec.read(d/'cold/retained.json',r['receipts']['cold/retained.json'])
    req=a['request'];res=a['result']
    assert b['measurement']==r['receipts']['cold/verified.json'] and b['all'] and b['post']>=b['end']-1.e-5
    assert req['config']==res['profile']==D.identity() and req['repeat']==0 and req['arm']=='Native'
    assert req['scan']==n and req['source']==RUN and res['steps']==K.STEPS and res['degree']==3
    f=rec.read(asset(t,n,'complete.json'),res['base_complete'])
    assert f['identity']['arm']=='Native' and f['inputs']==res['source'] and f['video']==0
    assert rec.read(asset(t,n,'triplet.json'))['aperture']=='rectified'
    idx=rec.match(asset(t,n,'field.json'),res['model'])
    v,record=D.arrays(idx.parent,res['model'])
    assert record['count']==1016064 and record['stat']['literal']==0 and sh.geo_digest(v)==res['geometry']
    assert sum(asset(t,n,k).stat().st_size for k in D.PRODUCT)==res['model_bytes']
    assert all(rec.sha(asset(t,n,k))==b['products'][k]['sha'] for k in D.PRODUCT)
    assert res['model']==f['field']['sha'] and res['mesh']==f['mesh']['sha']
    rec.match(asset(t,n,'surface.ply'),res['mesh'])
    with np.load(asset(t,n,'median.npz'),allow_pickle=False) as data:
        assert data['z'].shape==(3,504,672) and data['K'].shape==(3,3,3) and data['E'].shape==(3,4,4)
    return dict(tag=t,scan=n,monitor=rec.sha(d/'monitor.json'),measured=b['measurement'],source=req['input'],
          files=b['products'],gpu=q['gpu'],geometry=res['geometry'],profile=req['config'],hw=q['hardware'])
def lock(t):
    models={};match=[]
    for n in SIX:
        m={a:entry(t+"Time"+a,n) for a in MESH}
        assert m["K"]["hw"]==m["R"]["hw"] and m["K"]["source"]==m["R"]["source"]
        src=rec.checked(W.BASE.parent/"46K11-chain"/"chain1"/f"scan{n}")
        rec.match(src/"verified.json",PRIOR[str(n)]);q=rec.verify(src)
        assert q["divergent"]==[]
        rows={r["stage"]:r["first"] for r in csv.DictReader((src/"stages.csv").open())}
        for a,o in m.items():
            x={"geometry":o["geometry"],**{k:o["files"][f]["sha"] for k,f in
                  (("field","field.json"),("mesh","surface.ply"),("median","median.npz"),("structure","geometry.npz"),("angles","angles.bin"))}}
            match.append(dict(scan=n,arm=a,**{k:int(v==rows[k]) for k,v in x.items()}))
        models[str(n)]=m
    p=root(t,"lock")
    req=dict(tag=t,models=models,source=RUN,default=K.profile(),reference=PRIOR,
              code=rec.sha(Path(__file__)),watch=W.code())
    rec.put(p/"request.json",req);rec.table(p/"compare.csv",match)
    rec.seal(p,req,[p/"request.json",p/"compare.csv"]);rec.verify(p,req)
    print("PAIR_LOCK",rec.sha(p/"verified.json"),sum(sum(list(x.values())[2:]) for x in match if x["arm"]=="R"),flush=True)
def locked(t,h):
    p=root(t,"lock");rec.match(p/"verified.json",h);q=rec.verify(p)["request"]
    assert q["tag"]==t and q["source"]==RUN and q["watch"]==W.code()
    assert q["default"]==K.profile() and set(q["models"])==set(map(str,SIX))
    assert q["code"]==rec.sha(Path(__file__))
    return q["models"]
def artifact(n,arm,v,file):
    assert v["scan"]==n and arm in MESH and v["tag"].endswith("Time"+arm) and v["profile"]==D.identity()
    p=asset(v["tag"],n,file)
    assert p.stat().st_size==v["files"][file]["bytes"]
    return rec.match(p,v["files"][file]["sha"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");a=p.parse_args();assert a.tag.isalnum() and __debug__;lock(a.tag)
