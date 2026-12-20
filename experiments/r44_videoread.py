"""44G21 / 45E1. Independent frame, noise and provenance checks, then reference-only scoring."""
from . import r44_mipphotoread as O,r44_mippath as V
from .r44_mipphotoread import X,W,U,D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
import json
SD={"bonsai3":"57ed2ac0de8d9134afa75cc79be6f85407ec8cc79c840f34b93150fd2b2d583d","bonsai5":"c5c9f89b3abaace1c379c1d6654f38e150e270d875540f25c8eee9aebef6801a","garden3":"c0ba0cbfd5901f287aba2fa08f0e2c180942869213d368af00f021d8b94e3254","garden5":"28ac6281e15fc9d6696b00f381de3572e47829935c7a9c0439bd1c6af3b96f6c"}
COMMIT="8f85fd26417158f46432ee8a7a9c18924e5c8c14"
VIDEO="ca624751f893dabb4906c665f9d137ac569ea44fde6d58b7601d6b87f5b83d9a"
ORD=("Native","Extend","Still20")
SEEDS=(452101,452107)
NAMES=("Low","Pair",*ORD,*(f"{m}{s}" for m in ORD for s in (1,2)))
def code():
    return {Path(f).name:rec.sha(Path(f).resolve()) for f in
           (__file__,V.__file__,O.__file__,W.__file__,X.__file__,D.__file__,P.__file__,H.__file__,B.__file__)}
def state(sc,pin):
    key=sc+str(N);d=rec.checked(rec.base(45)/"results/45E1-mip/video1"/key)
    q=rec.read(d/"verified.json",pin);c=q["request"]
    assert rec.sha(d/"config.json")==q["config"] and json.loads((d/"config.json").read_bytes())==c
    assert c["key"]==key and c["tag"]=="vcroute1" and c["steps"]==50 and c["commit"]==COMMIT
    assert c["code"]["r45_mipvideo.py"]==VIDEO and c["code"]["r45_longvideo.py"]=="7ea9aca785eb7140e7b24cb81d3a66ded1386c111f533213fa5cd1bf2fe3c203"
    assert set(q["clips"])=={f"{part}-{s}-{m}" for part in ("near","wide") for s in SEEDS for m in ORD}
    route=P.root(sc,c["tag"]);rec.match(route/"verified.json",c["pin"]);a=rec.verify(route)["request"]
    assert a["inputs"]==N and a["scene"]==sc and a["targets"]==V.TARGET[key] and a["canvas"]==V.CANVAS[key]
    for f,h in a["code"].items():rec.match(Path(__file__).parent/f,h)
    s=O.state(sc,SD[key]);assert s[1]==V.prepare(sc)[1]
    return d,q,route,H.U.table(route/"selected.csv"),s
def samples(d,q,j,g,r):
    f=P.load(g/f"guide{j}.npz");z=f["rgb"];grid=f["grid"]
    assert z.shape==(20,576,1024,3) and z.dtype==np.uint8 and grid[15]==1. and grid[19]==1.25
    assert [B.sha(v) for v in (z,z[:16],z[0],z[15])]==[r[k] for k in ("full","prefix","first","target")]
    still=z.copy();still[1:]=z[15];assert not np.array_equal(still,z)
    result={};checks=[]
    for s in SEEDS:
        rng={}
        for m in ORD:
            n=16 if m=="Native" else 20
            stem=r["part"]+"-"+str(s)+"-"+m;p=d/stem
            v=rec.read(p/"verified.json",q["clips"][stem])
            assert set(v["files"])=={"all.npy","target.npy","request.json","rng.json"}
            for file,h in v["files"].items():rec.match(p/file,h)
            assert json.loads((p/"request.json").read_bytes())==dict(**q["request"],pose=r,mode=m,seed=s,length=n,
                  guide=B.sha((still if m=="Still20" else z)[:n]))
            assert v["index"]==15 and v["drop"]==n-16 and v["keep"]==16
            y=np.load(p/"target.npy",allow_pickle=False);vid=np.load(p/"all.npy",allow_pickle=False,mmap_mode="r")
            assert list(vid.shape)==v["shape"]==[n,576,1024,3] and vid.dtype==np.uint8
            assert y.dtype==np.float32 and np.isfinite(y).all() and y.min()>=0. and y.max()<=1. and B.sha(y)==v["target"]
            assert np.array_equal(vid[15],np.rint(y*255.).astype("u1"))
            rng[m]=json.loads((p/"rng.json").read_bytes());a=rng[m]
            assert len(a["prefix"])==51 and len(a["extra"])==(0 if m=="Native" else 51)
            checks.append(dict(index=j,idx=r["idx"],mode=m,seed=s,n=n,drop=n-16,kept=v["index"]+1,
                outside=v["outside"],seconds=v["seconds"],peak=v["peak"],clip=q["clips"][stem],target=v["target"]))
            result[m,s]=y
        ma,b,c=[rng[m] for m in ORD]
        assert all(ma[k]==b[k] for k in ("prefix","tokens","condition","latent"))
        assert all(b[k]==c[k] for k in ("prefix","tokens","extra"))
        assert b["condition"]!=c["condition"] and b["latent"]!=c["latent"]
    return result,checks
def versions(state,i):
    d,q,route,rows,s=state;r=rows[i];j=int(r["index"])
    prior,x,z,low,o=O.versions(s,i)
    assert j==prior["index"] and int(r["idx"])==prior["idx"] and r["part"]==prior["part"]
    assert prior["zero"]==int(z.sum())==int(r["pixels"]) and not prior["blocked"]
    y,checks=samples(d,q,j,route,r)
    h,w,left,top,width,height=[int(r[k]) for k in ("H","W","left","top","width","height")]
    assert (h,w)==z.shape and width+left<=1024 and height+top<=576 and left>=0 and top>=0
    def up(t):
        return cv2.resize(t[top:top+height,left:left+width],(w,h),interpolation=cv2.INTER_LINEAR)
    keep={k:up(.5*(y[k,SEEDS[0]]+y[k,SEEDS[1]])) for k in ORD}
    out=dict(Low=low[z],Pair=o["Pair"])
    out.update({k:t[z] for k,t in keep.items()})
    for k in ORD:
        for u,seed in enumerate(SEEDS,1):out[k+str(u)]=up(y[k,seed])[z]
        assert np.max(np.abs(.5*(out[k+"1"]+out[k+"2"])-out[k]))<2.e-6
    assert tuple(out)==NAMES
    info=dict(index=j,idx=int(r["idx"]),part=r["part"],zero=int(z.sum()),mask=B.sha(z),preserve=B.sha(x[~z]))
    for k,t in out.items():
        assert np.isfinite(t).all() and t.min()>=0. and t.max()<=1. and t.dtype==np.float32
        img=x.copy();img[z]=t;assert np.array_equal(img[~z],low[~z])
        info[k]=B.sha(img)
        if k in ORD:info[k+"Unmasked"]=B.sha(keep[k])
    return info,checks,x,z,low,out,keep
def freeze(sc,t,pin):
    d=P.root(sc,t);s=state(sc,pin);q=s[1];key=sc+str(N)
    req=dict(tag=t,scene=sc,inputs=N,video=pin,route=q["request"]["pin"],sd=SD[key],code=code(),modes=list(NAMES))
    if not (d/"verified.json").exists():
        rows=[];chk=[]
        for i in range(2):
            info,checks=versions(s,i)[:2];rows.append(info);chk+=checks
        assert len(chk)==12 and abs(sum(a["seconds"] for a in chk)-q["seconds"])<1.e-5
        assert max(a["peak"] for a in chk)==q["peak"]
        files=[d/"images.csv",d/"audit.csv"];rec.table(files[0],rows);rec.table(files[1],chk)
        rec.seal(d,req,files)
    rec.verify(d,req);print("E1_MASKED",key,rec.sha(d/"verified.json"),flush=True)
@torch.no_grad()
def score(sc,t,pin,out):
    T.setup();cv2.setNumThreads(1);st=time.monotonic()
    d=P.root(sc,t);rec.match(d/"verified.json",pin);doc=rec.verify(d)["request"];key=sc+str(N)
    assert doc["code"]==code() and doc["scene"]==sc and doc["tag"]==t and doc["inputs"]==N and doc["sd"]==SD[key]
    s=state(sc,doc["video"]);rows=H.U.table(d/"images.csv");chk=H.U.table(d/"audit.csv")
    for i in range(2):
        now,check=versions(s,i)[:2]
        assert {k:str(v) for k,v in now.items()}==rows[i]
        assert [{k:str(v) for k,v in w.items()} for w in check]==chk[6*i:6*i+6]
    p,_,test,cams,_,_,_=W.prior(sc,"band2",X.PINS[key]);a=B.folder(sc,"band2")
    rec.match(a/"verified.json",O.BASE[key]);assert rec.verify(a)["request"]["lock"]==X.PINS[key]
    old={int(r["index"]):float(r["psnr"]) for r in H.U.table(a/"views.csv") if r["method"]=="Low" and r["region"]=="Full"}
    assert len(old)==10
    folder=B.folder(sc,out);req=dict(scene=sc,inputs=N,out=out,pin=pin,prior=O.BASE[key],code=code(),test=rec.sha(test/"verified.json"))
    torch.cuda.reset_peak_memory_stats()
    if not (folder/"verified.json").exists():
        files=[folder/"request.json"];rec.put(files[0],req);table=[];known=[]
        for i in range(2):
            now,_,x,z,low,options,full=versions(s,i);assert {k:str(v) for k,v in now.items()}==rows[i]
            j=now["index"];cam,hw=cams[j];assert int(cam["idx"])==now["idx"] and cam["part"]==now["part"]
            im=B.imgread(test/cam["name"]);assert im.shape[:2]==tuple(hw) and im.shape==low.shape
            q,fs=O.compare(folder,j,now["idx"],now["part"],x,z,low,options,im,old[j]);table+=q;files+=fs
            for k,pred in dict(K=x,**full).items():
                r=pred[~z].astype(np.float64);diff=r-im[~z].astype(np.float64)/255.
                known.append(dict(index=j,idx=now["idx"],part=now["part"],method=k,N=len(r),
                       psnr=U.stat(float(np.mean(diff*diff))),mae=float(np.mean(abs(diff))*255.),
                       drift=float(np.mean(abs(r-x[~z]))*255.)))
                if k!="K":
                    img=x.copy();img[z]=options[k];assert B.sha(img)==now[k]
                    assert img[~z].tobytes()==x[~z].tobytes()
                    f=folder/"frames"/f"v{j:02d}-{k}.png";U.write(f,img);files.append(f)
            print("E1_VIEW",key,now["idx"],*[round(r["psnr"],6) for r in q if r["region"]=="Full" and r["method"] in NAMES[:5]],flush=True)
            del x,z,low,options,full,im;gc.collect()
        assert len(table)==2*4*len(NAMES) and len(known)==8
        for title,items in (("views",table),("known",known)):
            files.append(folder/(title+".csv"));rec.table(files[-1],items)
        rec.seal(folder,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(folder,req);print("E1_SCORE",key,rec.sha(folder/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cmd",choices=("compose","score"));p.add_argument("scene",choices=SCENES)
    p.add_argument("pin");p.add_argument("--tag",default="vcfill1");p.add_argument("--out",default="vcfill1");a=p.parse_args()
    assert __debug__ and len(a.pin)==64
    if a.cmd=="compose":freeze(a.scene,a.tag,a.pin)
    else:score(a.scene,a.tag,a.pin,a.out)
