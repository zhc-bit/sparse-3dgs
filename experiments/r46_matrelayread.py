"""45G2. Independently hash every generated candidate and score only after the four-scene lock."""
from . import r46_matrelay as L
from .r46_matrelay import G,R,D,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time
from .r33_eval import depths
def frozen(t,h):
    root=L.folder(t,"lock");rec.match(root/"verified.json",h)
    q=rec.verify(root)["request"]
    assert q==dict(tag=t,pins=q["pins"],test=q["test"],**L.proof())==rec.read(root/"request.json")
    assert set(q["pins"])==set(map(str,DEV))
    L.test(t,q["test"])
    for g,ns in D.W.PART.items():
        for n in ns:
            p=L.folder(t,"pred",n);rec.match(p/"verified.json",q["pins"][str(n)])
            rec.verify(p,L.config(t,n,g,q["test"]))
    return q
@torch.no_grad()
def score(t,h,n,g):
    q=frozen(t,h)
    p=L.folder(t,"pred",n);ref=table(p/"predictions.csv")
    sig,bank,kprev,metrics=G.truth(n)
    src=U.S.path("ctrl1",n,"score");rec.match(src/"verified.json",OLD[str(n)]);u=rec.verify(src)
    assert u["request"]["lock"]==L.SEAL and u["request"]["truth"]==sig
    orig={int(x["camera"]):x for x in table(src/"depths.csv") if x["method"]=="K"}
    dest=L.folder(t,"score",n);pin=q["pins"][str(n)]
    req=dict(scan=n,tag=t,lock=h,truth=sig,old=OLD[str(n)],code=rec.sha(Path(__file__)),pred=pin)
    if not (dest/"verified.json").exists():
        rec.put(dest/"request.json",req);rows=[];proof=[];start=time.monotonic()
        for r,z,values,groups,k,e in L.scene(n,g):
            i=r["camera"]
            assert {a:str(v) for a,v in r.items()}==ref[len(proof)]
            proof.append(r);kk,ee,_,dep,b=bank[i]
            assert np.array_equal(k,kk) and np.array_equal(e,ee)
            assert all(r[f]==kprev[i][f] for f in ("z","alpha"))
            empty=torch.as_tensor(z,device=dep.device)
            fg=b["fg"][0];valid=(fg&(dep>0))[empty]
            assert int(valid.sum())==int(orig[i]["void_n"]) and torch.isfinite(dep).all()
            truth=dep[empty].double()
            masks={s:torch.as_tensor(v,device=dep.device)&valid for s,v in groups.items()}
            assert torch.equal(masks["all"],valid) and not (masks["close"]&masks["far"]).any()
            assert torch.equal(masks["close"]|masks["far"],valid)
            for model,u in values.items():
                depth=depths(torch.as_tensor(u,device=dep.device))
                out=G.depth(depth,truth,masks)
                for part,m in masks.items():
                    total=int(m.sum());assert out[part+"_n"]==total
                    stats={k[len(part)+1:]:v for k,v in out.items() if k.startswith(part+"_")}
                    valid_depth=depth[m]
                    for mm in (5,20):
                        num=int(((valid_depth-truth[m]).abs()<=mm).sum())
                        if total:assert abs(num/total-stats["hit"+str(mm)])<1.e-9
                        stats["hits"+str(mm)]=num
                    stats["sse200"]=float((valid_depth-truth[m]).clamp(-200.,200.).square().sum())
                    rows.append(dict(scan=n,camera=i,method=model,part=part,pixels=int(groups[part].sum()),**stats))
            print("REL_READ",n,i,int(valid.sum()),int(masks["far"].sum()),int(masks["stable"].sum()),flush=True)
        assert len(rows)==4*len(L.NAMES)*len(L.BELTS) and len(proof)==len(ref)==4
        rec.table(dest/"replay.csv",proof);rec.table(dest/"depths.csv",rows)
        rec.seal(dest,req,[dest/z for z in ("request.json","replay.csv","depths.csv")],seconds=time.monotonic()-start)
    rec.verify(dest,req);print("REL_SCORE",n,rec.sha(dest/"verified.json"),flush=True)
OLD={"24":"f2892a30db72cb204208fc0ef0a875cc46f3bddfb4f5d8acb6898b6a43912741","37":"14803a178ddc9f1f23814616927f861fc6a73ed1540959cb4676bd43241c0fc8","40":"60f6f073a2779f99fe210d4ea9f91d3af5c280a2c505d602b0689de20984fc6f","106":"1cc378cad8adac44e63540d69bd07506f12d1f2242d2a8a13fd762e293ee9634"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=D.W.PART);p.add_argument("pin")
    a=p.parse_args();assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
    cv2.setNumThreads(1);R.setup()
    for n in D.W.PART[a.gpu]:
        score(a.tag,a.pin,n,a.gpu);gc.collect();torch.cuda.empty_cache()
