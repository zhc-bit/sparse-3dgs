"""F1. Separate held-view measurements of a locked batch. No fitting or scene selection."""
from . import r46_foutb as H,r46_hullread as U
from .r46_foutb import F,R,sh,rec,torch,np,cv2,Path,table,gc,argparse,os
from .r46_hull import V,D,io,DEV
import math
def frozen(t,lock,n):
    root=H.folder(t,"lock");rec.match(root/"verified.json",lock);doc=rec.verify(root)["request"]
    assert doc["tag"]==t and H.prooflist(t,doc["pins"])==doc["goals"]
    for s in F.SCANS:
        p=H.folder(t,"pred",s);rec.match(p/"verified.json",doc["preds"][str(s)])
        rec.verify(p,doc["goals"][str(s)])
    return doc
def truth(n):
    src=D.root("time1","read")/f"scan{n}";rec.match(src/"verified.json",U.PINS[str(n)])
    base=rec.verify(src)["request"];assert base["source"]==F.P.SRC
    book=V.target(DEV);assert V.ready(DEV)==io.read(book/"eligibility.json")
    bank,_,_,sig=V.bank34(n,DEV,book)
    assert base["truth"]==sig and len(bank)==25
    return {v:(k,e,im,parts["fg"][0]) for v,k,e,im,_,parts in bank},sig
def psnr(m,r):
    assert m>0 and r>0
    return 10.*math.log10(m/r)
def audit(mask,target):
    k,e,im,fg=target
    assert all(np.array_equal(a,b) for a,b in zip((k,e),mask["pose"]))
    fg=sh.numpy(fg);y=sh.numpy(im)
    z=mask["z"];x=mask["x"]
    assert fg.dtype==np.bool_ and z.dtype==np.bool_ and fg.shape==z.shape==(1200,1600)
    assert y.dtype==np.float32 and y.shape==x.shape and y.min()>=0 and y.max()<=1
    band=z & cv2.dilate((~z).astype("u1"),np.ones((5,5),"u1"),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    d=H.up(mask["d"][:,:,0])
    reg=dict(full=np.ones_like(z),zero=z,rim=band,deep=z&~band,fg=fg,object0=fg&z,known=~z,weighted=z&(abs(d)>.02))
    assert reg["rim"].any() and reg["deep"].any() and int(reg["deep"].sum()+reg["rim"].sum())==int(z.sum())
    return y,reg
def measure(f,raw,full,x,y,regions):
    err=np.mean((full.astype("f8")-y)**2,axis=2)
    vals={}
    for key,m in regions.items():
        count=int(m.sum())
        s=float(err[m].sum())
        vals[key+"_n"]=count
        vals[key+"_sse"]=s
        vals[key+"_psnr"]=psnr(count,s) if count and s>0 else ""
    assert abs(vals["full_sse"]-vals["known_sse"]-vals["zero_sse"])<1.e-8
    assert abs(vals["zero_sse"]-vals["rim_sse"]-vals["deep_sse"])<1.e-8
    known=regions["known"]
    vals.update(unpasted=float(np.abs(raw[known].astype("f8")-y[known]).mean()*255.),
        drift=float(np.abs(raw[known].astype("f8")-x[known]).mean()*255.),
        unpasted_psnr=psnr(x.shape[0]*x.shape[1]*3,float(((raw.astype("f8")-y)**2).sum())))
    return {**{k:f[k] for k in ("scan","part","camera","seed","method")},**vals}
def saveimage(p,v):
    ok,x=cv2.imencode(".png",np.rint(v[:,:,::-1]*255.).clip(0,255).astype("u1"),[cv2.IMWRITE_PNG_COMPRESSION,3])
    assert ok
    with rec.produce(p) as o:o.write(x.tobytes())
    return p
def preview(p,name,raw):
    small=cv2.resize(raw,(480,360),interpolation=cv2.INTER_AREA)
    return saveimage(p/(name+".png"),small)
@torch.no_grad()
def score(t,lock,g):
    n,=[x for x in D.W.PART[g] if x in F.SCANS]
    doc=frozen(t,lock,n);p=H.folder(t,"pred",n)
    a=table(p/"forecast.csv");au=table(p/"audit.csv")
    bank,h=truth(n);dest=H.folder(t,"score",n)
    req=dict(tag=t,scan=n,gpu=g,lock=lock,video=doc["pins"],prediction=doc["preds"][str(n)],truth=h,
            prior=U.PINS[str(n)],script=rec.sha(Path(__file__).resolve()))
    if not (dest/"verified.json").exists():
        rec.put(dest/"request.json",req);records=[];j=0;files=[dest/"request.json"]
        for i,(row,video,mask,items) in enumerate(H.maps(n,g,t,doc["pins"])):
            assert [{k:str(b) for k,b in w.items()} for w in video]==au[i*10:i*10+10]
            y,parts=audit(mask,bank[row["camera"]]);k0=mask["x"];start=j;stem=row["part"]+"-"
            files+=[preview(dest,stem+"actual",y),preview(dest,stem+"K",k0),preview(dest,stem+"zeros",np.repeat(mask["z"][:,:,None],3,axis=2).astype("f4"))]
            for f,raw,full in items:
                assert {k:str(x) for k,x in f.items()}==a[j];j+=1
                records.append(measure(f,raw,full,k0,y,parts))
                if f["seed"]==0:files.append(preview(dest,stem+f["method"],full))
            v=records[start:j];assert len(v)==28
            assert abs(max(x["known_sse"] for x in v)-min(x["known_sse"] for x in v))<1.e-10
            ss=[r for r in v if r["seed"]==0]
            print("F1_VIEW",n,row["camera"],ss[0]["zero_n"],ss[0]["object0_n"],
                  *[round(x["full_psnr"],6) for x in ss],flush=True)
        assert len(records)==j==len(a)==56
        rec.table(dest/"results.csv",records);files.append(dest/"results.csv")
        rec.seal(dest,req,files)
    rec.verify(dest,req);print("F1_SCORE",n,rec.sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=["0","1"]);p.add_argument("pin")
    a=p.parse_args();assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
    R.setup();cv2.setNumThreads(1);score(a.tag,a.pin,a.gpu)
