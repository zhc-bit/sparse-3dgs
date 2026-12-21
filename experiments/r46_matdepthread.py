"""45G4. Verify and read the sealed four-arm G1 comparison in a fresh process."""
from . import r46_matdepthgen as X
from .r46_matdepthgen import S,L,G,R,D,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time,SETS,BRANCH
from .r46_matrelayread import OLD
import math
def reference(h):
    p=S.folder("lock");rec.match(p/"verified.json",h);q=rec.verify(p)["request"]
    assert q==dict(root=q["root"],pins=q["pins"],**X.alg())==rec.read(p/"request.json")
    assert set(q["pins"])==set(map(str,DEV))
    for g,ns in D.W.PART.items():
        for n in ns:
            pp=S.folder("pred",n);rec.match(pp/"verified.json",q["pins"][str(n)])
            req=rec.verify(pp)["request"]
            assert req["scan"]==n and req["gpu"]==g and req["root"]==q["root"]
            assert all(req[k]==v for k,v in X.alg().items())
    return q
def measure(x,y):
    assert x.shape==y.shape and y.ndim==1 and np.all(y>0.) and np.isfinite(y).all()
    e=np.where((x>.01)&np.isfinite(x),np.abs(x*1000.-y),np.inf)
    n=len(e);d=dict(n=n,h5=int((e<=5.).sum()),h20=int((e<=20.).sum()),bad=int((e>20.).sum()),miss=int(np.isinf(e).sum()),
          s5=float(np.minimum(e,5.).sum()),s200=float(np.minimum(e,200.).sum()))
    assert d["h20"]+d["bad"]==n and d["miss"]<=d["bad"]
    return d
def color(x,y,fg,z):
    assert x.shape==y.shape==fg.shape+(3,)
    v=np.square(x.astype("f8")-y).mean(-1)
    o={}
    for key,take in [("whole",np.ones_like(fg)),("fg",fg),("void",z&fg),("allblank",z)]:
        n=int(take.sum());s=float(v[take].sum())
        o[key+"_n"]=n;o[key+"_s"]=s;o[key+"_db"]=-10.*math.log10(s/n) if n and s>0 else ""
    return o
@torch.no_grad()
def score(n,g,h,q):
    pred=S.folder("pred",n);rows=table(pred/"digest.csv")
    sig,bank,prior,metrics=G.truth(n)
    old=U.S.path("ctrl1",n,"score");rec.match(old/"verified.json",OLD[str(n)])
    root=rec.verify(old)["request"];assert root["truth"]==sig and root["lock"]==L.SEAL
    count={int(x["camera"]):x for x in table(old/"depths.csv") if x["method"]=="K"}
    d=S.folder("score",n)
    request=dict(scan=n,lock=h,old=OLD[str(n)],pred=q["pins"][str(n)],truth=sig,reader=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",request);res=[];rgb=[];replay=[];start=time.monotonic();last=None
        for row,out,relay,col,near,z,k,e in X.scene(n,g,q["root"]):
            assert rows[len(replay)]=={a:str(x) for a,x in row.items()}
            replay.append(row);i=row["camera"];entry=dict(scan=n,camera=i,arm=row["arm"],case=row["set"])
            assert all(prior[i][a]==row[a] for a in ("alpha","z"))
            if last!=i:
                kk,ee,img,y,b=bank[i];assert np.array_equal(kk,k) and np.array_equal(ee,e)
                fg=b["fg"][0].cpu().numpy();depth=y.double().cpu().numpy()
                im=img.double().cpu().numpy()
                valid=fg&(depth>0.);validvoid=valid[z]
                assert int(valid.sum())==int(metrics[i,"fg"]["n"])
                assert int(validvoid.sum())==int(count[i]["void_n"])
                assert int((valid&~z).sum())==int(count[i]["kept_n"])
                truth=depth[z][validvoid]
                res.append(dict(scan=n,camera=i,arm="Nearest",case="All",part="void",**measure(near[validvoid],truth)))
                print("DGEN_VIEW",n,i,len(truth),int(valid.sum()),flush=True)
                last=i
            res.append(dict(**entry,part="void",**measure(out[z][validvoid],truth)))
            if row["set"] in ("All","Wrong"):
                keep=valid&~z
                res.append(dict(**entry,part="kept",**measure(out[keep],depth[keep])))
                rgb.append(dict(**entry,**color(col,im,fg,z)))
            res.append(dict(**entry,part="relay",**measure(relay[validvoid],truth)))
        assert len(replay)==len(rows)==64 and len(rgb)==32 and len(res)==164
        rec.table(d/"results.csv",res);rec.table(d/"colors.csv",rgb);rec.table(d/"replay.csv",replay)
        rec.seal(d,request,[d/v for v in ("request.json","results.csv","colors.csv","replay.csv")],seconds=time.monotonic()-start)
    rec.verify(d,request);print("DGEN_SCORE",n,rec.sha(d/"verified.json"),flush=True)
def test():
    x=np.array([.7,.71,.74,0.,.01,2.,.699,.68,.705])
    y=np.full(len(x),700.)
    v=measure(x,y)
    assert v["n"]==9 and v["h5"]==3 and v["h20"]==5 and v["miss"]==2 and v["bad"]==4
    assert measure(x[:0],y[:0])["s200"]==0
    a=np.zeros((9,11,3));m=np.zeros(a.shape[:2],bool)
    c=color(a,a+.4,m,~m)
    assert c["fg_n"]==0 and c["whole_db"]==c["allblank_db"] and c["void_db"]==""
    y,x=np.indices((73,58));real=.6+x*.0005+y*.002;z=x>15
    yy,xx=np.nonzero(z);anchor=(yy,np.full(len(xx),15))
    pred=real[None]*np.array([.7,.8,1.2,1.5])[:,None,None]
    original=np.log(real[anchor])
    for i in [0,1,2]:
        v=pred if not i else pred[2*(i-1):2*i]
        out,d=X.assemble(v,np.flatnonzero(z),z,anchor,original)
        assert np.max(abs(real[z]-d))<1.e-13
        assert np.max(abs(np.log(out/real)-np.median(np.log(v[:,0,0]/real[0,0]))))<1.e-13
    pred[0,1,17]=0.
    out,d=X.assemble(pred,np.flatnonzero(z),z,anchor,original)
    assert out[1,17]==0 and (out==0).sum()==(d==0).sum()==1
    print("DGEN_READTEST",3,9,rec.sha(Path(__file__)),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("action",choices=("score","test"));a.add_argument("--gpu",choices=D.W.PART);a.add_argument("--pin")
    t=a.parse_args();assert __debug__;cv2.setNumThreads(1)
    if t.action=="test":test()
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==t.gpu
        q=reference(t.pin);R.setup()
        for n in D.W.PART[t.gpu]:score(n,t.gpu,t.pin,q);gc.collect();torch.cuda.empty_cache()
