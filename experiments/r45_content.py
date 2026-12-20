"""45B6. Image prediction and content scoring are separate invocations. No refitting or search."""
from . import r45_descscore as S
from .r45_descscore import Z,T,V,B,np,cv2,sha,Path,json,csv,time,gc,argparse
import hashlib
ROOT=B.ROOT/"motion/mast1"
POL=("Black","Plane","Native","Extend","Flip16","Flip20")
def offsets(radius):
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    return np.stack([x,y],-1).reshape(-1,2)
XY=offsets(4)
RING=offsets(11)
RING=RING[(np.sum(RING**2,1)>=49)&(np.sum(RING**2,1)<=121)]
grid=np.column_stack([np.ones(len(XY)),XY])
def index(a):
    meta=[];plane=[];stats=[]
    K=a["K"].astype("f8")
    for i in range(1,16):
        e=a["E"][i];xy,d=V.proj(a["anchor"],K,e[:3,:3],e[:3,3])
        pos=np.rint(xy).astype("i8")
        pick=np.flatnonzero(a["eligible"][i]&~a["fit"])
        n=allvis=0
        hold=a["hold"][i];mask=a["visible"][i]
        assert (a["src"][i][hold]==0).all()
        for j in pick:
            x,y=pos[j];u,v=(XY+pos[j]).T
            assert d[j]>0 and hold[v,u].all()
            if not mask[v,u].all():continue
            allvis+=1
            p,q=(RING+pos[j]).T;keep=(p>=128)&(p<896)&(q>=0)&(q<576)
            use=np.flatnonzero(keep)
            good=use[(~hold[q[use],p[use]])&mask[q[use],p[use]]]
            if len(good)<32:continue
            X=np.column_stack([np.ones(len(good)),RING[good]])
            Y=a["src"][i,q[good],p[good]].astype("f8")
            w,_,r,_=np.linalg.lstsq(X,Y,rcond=None);assert r==3
            plane.append(np.clip(grid@w,0.,255.));meta.append((i,j,x,y,len(good)));n+=1
        stats.append(dict(frame=i+1,independent=len(pick),visible=allvis,kept=n))
    return np.array(meta,dtype="i8").reshape(-1,5),np.array(plane,dtype="f4").reshape(-1,81,3),stats
def crop(v,ix):
    u,b=(ix[:,None,2:4]+XY[None]).transpose(2,0,1)
    return v[ix[:,0,None],b,u]
def seal(d):
    assert d.resolve()==d;d.mkdir(parents=True,exist_ok=False)
    req=dict(code=sha(Path(__file__).resolve()),source={str(k):v for k,v in S.PINS.items()},models=list(POL))
    B.write(d/"request.json",req);audit=[];stats=[]
    for n in B.SCANS:
        _,I=S.prove(n);T.base(n)
        for arm in B.ARMS[:2]:
            a=V.get(n,arm)
            ix,plane,q=index(a)
            stats.extend([dict(scan=n,arm=arm,**z) for z in q])
            for seed in B.SEEDS:
                f,g,h,_=T.pair(n,arm,seed,a,None,"extend1")
                assert h==I[arm,"Extend",seed]["sign"]
                assert Z.rgbhash(f)==I[arm,"Native",seed]["video"] and Z.rgbhash(g[:16])==I[arm,"Extend",seed]["video"]
                nf=crop(f,ix);ng=crop(g,ix)
                path=d/f"{n}-{arm}-{seed}.npz"
                with path.open("xb") as out:np.savez_compressed(out,meta=ix,Plane=plane,Native=nf,Extend=ng)
                audit.append(dict(scan=n,arm=arm,seed=seed,patches=len(nf),metadata=Z.rgbhash(ix),native=Z.rgbhash(nf),extend=Z.rgbhash(ng)))
                del f,g
    assert len(stats)==60 and len(audit)==8
    V.table(d/"audit.csv",audit);V.table(d/"support.csv",stats)
    B.write(d/"verified.json",dict(request=req,files={z.name:sha(z) for z in d.iterdir()}))
    print("CONTENT_INPUT",sum(r["kept"] for r in stats),sum(not r["kept"] for r in stats),sha(d/"verified.json"),flush=True)
def metric(y,g):
    center=lambda x:x-x.mean(1,keepdims=True)
    u=center(y);v=center(g)
    mean=lambda z:z.mean((1,2))
    scale=np.sqrt(mean(u**2)*mean(v**2))
    return dict(mae=mean(abs(y-g)),ac=mean(abs(u-v)),corr=mean(u*v)/np.maximum(1.e-8,scale),
                sd=np.sqrt(mean(u**2)),target=np.sqrt(mean(v**2)),flat=(scale<1.e-8).astype("f8"))
def group(r,names):
    out=[];lookup={}
    for z in r:lookup.setdefault(tuple(z[k] for k in names),[]).append(z)
    for key,vals in lookup.items():
        d={k:v for k,v in zip(names,key)}
        d["n"]=len(vals)
        for k in ("mae","ac","corr","sd","target","flat","beat","flip","flipcorr"):d[k]=float(np.mean([t[k] for t in vals]))
        out.append(d)
    return out
def score(d,pin):
    v=B.read(d/"verified.json",pin);assert v["request"]["code"]==sha(Path(__file__).resolve())
    for k,h in v["files"].items():assert sha(d/k)==h
    s=d/"read";s.mkdir(exist_ok=False);rows=[];gt={}
    for n in B.SCANS:
        _,I=S.prove(n);chart=V.chart(n)
        for arm in B.ARMS[:2]:
            a=V.get(n,arm);full,h,_,_=V.raw(n,arm,a,"Geometry",0,chart)
            assert h==I[arm,"Geometry",0]["sign"] and Z.rgbhash(full)==I[arm,"Geometry",0]["video"]
            gt[str(n)+arm]=h
            for seed in B.SEEDS:
                with np.load(d/f"{n}-{arm}-{seed}.npz") as obj:
                    ix=obj["meta"];x={k:obj[k].astype("f8") for k in POL[1:4]}
                y=crop(full,ix).astype("f8");x["Black"]=np.zeros_like(y)
                assert not crop(a["src"],ix).any()
                for t,m in zip(("Flip16","Flip20"),("Native","Extend")):
                    x[t]=x[m].reshape(-1,9,9,3)[:,:,::-1].reshape(-1,81,3)
                r={k:metric(x[k],y) for k in POL}
                for k in POL:
                    q=r[k]
                    flip={"Native":"Flip16","Extend":"Flip20"}.get(k,k)
                    for j,(i,idx,cx,cy,nr) in enumerate(ix):
                        rows.append(dict(scan=n,arm=arm,seed=seed,name=k,frame=i+1,point=idx,ring=nr,
                            **{key:val[j] for key,val in q.items()},beat=int(q["mae"][j]<r["Plane"]["mae"][j]),
                            flip=int(q["ac"][j]<r[flip]["ac"][j]),flipcorr=q["corr"][j]-r[flip]["corr"][j]))
    keys=("scan","arm","seed","name")
    frames=group(rows,keys+("frame",));clips=[]
    for stage,a,b in (("early",2,10),("late",11,16),("end",16,16)):
        clips.extend([dict(stage=stage,**z) for z in group([v for v in frames if a<=v["frame"]<=b],keys)])
    summary=group(clips,("stage","name"))
    for name,data in zip(("patches","frames","paths","summary"),(rows,frames,clips,summary)):
        V.table(s/(name+".csv"),data)
    B.write(s/"verified.json",dict(request=dict(pin=pin,gt=gt,code=sha(Path(__file__).resolve())),files={z.name:sha(z) for z in s.iterdir()}))
    print("CONTENT_SCORE",len(rows),len(frames),len(clips),len(summary),sha(s/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="content1");p.add_argument("--pin")
    a=p.parse_args();assert a.tag.isalnum() and __debug__
    cv2.setNumThreads(1);Z.torch.set_num_threads(1);d=ROOT/a.tag
    if a.pin:score(d,a.pin)
    else:seal(d)
