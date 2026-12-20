"""44G22 / 45E2. Dirichlet boundary and video-gradient intervention on the existing narrow band."""
from . import r44_videoread as E
from .r44_videoread import O,X,W,U,D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
NAME=("Low","Direct","Flat","LowGuide","Native","Extend","Still20","Negative","Shift")
WEIGHT=.25
def code():
    return dict(E.code(),**{Path(E.__file__).name:rec.sha(Path(E.__file__)),Path(__file__).name:rec.sha(Path(__file__))})
def state(sc,pin):
    d=P.root(sc,"vcfill1");rec.match(d/"verified.json",pin)
    m=rec.verify(d)["request"];assert m["code"]==E.code() and m["inputs"]==N and m["scene"]==sc
    s=E.state(sc,m["video"]);return s,H.U.table(d/"images.csv")
def band(z):
    assert z.ndim==2 and z.dtype==bool
    dil=cv2.dilate((~z).astype("u1"),np.ones((5,5),"u1"),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return z&(dil>0)
class Matrix:
    def __init__(self,mask,base):
        h,w=mask.shape
        yy,xx=np.nonzero(mask);n=len(yy);self.n=n;assert 0<n<h*w
        self.index=yy*w+xx
        flat=base.reshape(-1,3)
        self.prior=flat[self.index].astype("f8")
        self.B=self.prior*WEIGHT
        deg=np.zeros(n,np.float64);J=np.arange(n)
        ids=np.full(h*w,-1,np.int32);ids[self.index]=J
        yy=yy[:,None]+np.array([-1,1,0,0])[None]
        xx=xx[:,None]+np.array([0,0,-1,1])[None]
        row,k=np.nonzero((xx>=0)&(xx<w)&(yy>=0)&(yy<h))
        pix=yy[row,k]*w+xx[row,k];col=ids[pix];inside=col>=0
        np.add.at(deg,row,1.);assert (deg>=2.).all() and (deg<=4.).all()
        np.add.at(self.B,row[~inside],flat[pix[~inside]].astype("f8"))
        ii,jj=row[inside],col[inside]
        self.pix=pix;self.row=row;self.deg=deg
        self.M=coo_matrix((np.r_[-np.ones(len(ii)),WEIGHT+deg],
             (np.r_[ii,J],np.r_[jj,J])),shape=(n,n)).tocsc()
        assert (self.M-self.M.T).nnz==0
        assert np.max(abs(np.asarray(self.M.sum(1)).ravel()-(WEIGHT+deg-np.bincount(ii,minlength=n))))<1.e-12
        self.solver=splu(self.M,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.)
    def grad(self,a):
        x=a.reshape(-1,3);b=self.deg[:,None]*x[self.index].astype("f8")
        np.add.at(b,self.row,-x[self.pix].astype("f8"))
        return b
    def solve(self,g):
        rhs=self.B+g;out=self.solver.solve(rhs)
        err=np.linalg.norm(self.M@out-rhs,axis=0)/np.maximum(np.linalg.norm(rhs,axis=0),1.e-30)
        assert np.isfinite(out).all() and max(err)<1.e-7
        return out,float(max(err))
def derive(s,i):
    state,metadata=s
    seed,_,x,z,low,vals,gen=E.versions(state,i)
    assert {k:str(v) for k,v in seed.items()}==metadata[i]
    mask=band(z)
    mix=Matrix(mask,low)
    selected=mask[z];assert int(selected.sum())==mix.n
    assert np.array_equal(low[z][selected],low[mask])
    rhs={"Flat":0.,"LowGuide":mix.grad(low)}
    rhs.update({k:mix.grad(gen[k]) for k in E.ORD})
    rhs.update(Negative=-rhs["Extend"],Shift=mix.grad(np.roll(gen["Extend"],z.shape[1]//2,axis=1)))
    original=low[z]
    out=dict(Low=original,Direct=original.copy())
    out["Direct"][selected]=gen["Extend"][mask]
    checks=[];book={}
    for k,b in rhs.items():
        a,rel=mix.solve(b);book[k]=a
        if k=="LowGuide":assert np.max(abs(a-mix.prior))<1.e-10
        y=a.clip(0.,1.).astype("f4")
        out[k]=original.copy();out[k][selected]=y
        checks.append(dict(index=seed["index"],idx=seed["idx"],part=seed["part"],method=k,n=mix.n,relative=rel,
                clip=int(np.count_nonzero((a<0.)|(a>1.))),maxchange=float(abs(y-mix.prior).max()),
                raw=B.sha(a),pixels=B.sha(y)))
    assert tuple(out)==NAME and np.max(abs(book["Extend"]+book["Negative"]-2.*book["Flat"]))<1.e-10
    assert abs(out["LowGuide"]-out["Low"]).max()<1.e-12
    out["LowGuide"]=out["Low"].copy()
    row=dict(index=seed["index"],idx=seed["idx"],part=seed["part"],N=mix.n,edges=len(mix.pix),mask=B.sha(mask),outside=B.sha(low[~mask]))
    for name,val in out.items():
        a=x.copy();a[z]=val
        assert a[~mask].tobytes()==low[~mask].tobytes() and np.isfinite(a).all() and a.dtype==np.float32
        row[name]=B.sha(a)
    return row,checks,x,z,low,out
def seal(sc,tag,pin):
    key=sc+str(N);s=state(sc,pin);d=P.root(sc,tag)
    req=dict(scene=sc,inputs=N,tag=tag,e1=pin,code=code(),weight=WEIGHT,modes=list(NAME),shift="halfwidth")
    if not (d/"verified.json").exists():
        rows=[];audit=[]
        for i in range(2):
            a,b=derive(s,i)[:2];rows.append(a);audit+=b
        files=[d/"request.json",d/"images.csv",d/"solver.csv"]
        rec.put(files[0],req);rec.table(files[1],rows);rec.table(files[2],audit)
        rec.seal(d,req,files)
    rec.verify(d,req);print("E2_READY",key,rec.sha(d/"verified.json"),flush=True)
@torch.no_grad()
def score(sc,tag,pin,prior):
    T.setup();cv2.setNumThreads(1);st=time.monotonic()
    key=sc+str(N);d=P.root(sc,tag);rec.match(d/"verified.json",pin);q=rec.verify(d)["request"]
    assert q["code"]==code() and q["scene"]==sc and q["inputs"]==N and q["tag"]==tag and q["weight"]==WEIGHT
    s=state(sc,q["e1"]);meta=H.U.table(d/"images.csv");audit=H.U.table(d/"solver.csv")
    prev=B.folder(sc,"vcfill1");rec.match(prev/"verified.json",prior)
    h=rec.verify(prev)["request"];assert h["pin"]==q["e1"] and h["code"]==E.code()
    oldrows=H.U.table(prev/"views.csv")
    def past(j,m,r):
        z,=[x for x in oldrows if int(x["index"])==j and x["region"]==r and x["method"]==m];return z
    _,_,test,cams,_,_,_=W.prior(sc,"band2",X.PINS[key]);assert rec.sha(test/"verified.json")==h["test"]
    f=B.folder(sc,tag)
    req=dict(scene=sc,inputs=N,tag=tag,seal=pin,prior=prior,code=code(),test=h["test"])
    if not (f/"verified.json").exists():
        files=[f/"request.json"];rec.put(files[0],req);rows=[]
        for i in range(2):
            a,b,x,z,low,out=derive(s,i)
            assert {k:str(v) for k,v in a.items()}==meta[i]
            assert [{k:str(v) for k,v in c.items()} for c in b]==audit[7*i:7*i+7]
            j=a["index"];cam,hw=cams[j];assert int(cam["idx"])==a["idx"] and cam["part"]==a["part"]
            im=B.imgread(test/cam["name"]);assert im.shape[:2]==tuple(hw) and im.shape==low.shape
            inside=band(z);assert a["N"]==int(past(j,"Low","Rim")["N"]) and a["mask"]==B.sha(inside)
            t,fs=O.compare(f,j,a["idx"],a["part"],x,z,low,out,im,float(past(j,"Low","Full")["psnr"]))
            for r in t:
                k=r["method"];reg=r["region"];base=past(j,"Low",reg)
                if k in ("Low","LowGuide") or reg=="Deep":
                    assert abs(r["rgb"]-float(base["rgb"]))<1.e-7
                if k=="Direct" and reg=="Rim":assert abs(r["rgb"]-float(past(j,"Extend",reg)["rgb"]))<1.e-7
                if reg=="Rim":
                    direct=out[k][inside[z]].astype("f8")-im[inside].astype("f8")/255.
                    assert abs((direct**2).sum()/3.-r["rgb"])<1.e-7
                if reg=="Full" and k in ("Flat","Extend"):
                    img=x.copy();img[z]=out[k];assert B.sha(img)==a[k] and B.sha(img[~inside])==a["outside"]
                    pic=f/"frames"/f"v{j:02d}-{k}.png";U.write(pic,img);fs.append(pic)
            rows+=t;files+=fs
            print("BAND_VIDEO",key,a["idx"],a["N"],*[round(v["psnr"],6) for v in t if v["region"]=="Full" and v["method"] in ("Low","Direct","Flat","Extend")],flush=True)
            del im,x,z,low,out;gc.collect()
        assert len(rows)==2*4*len(NAME)
        rec.table(f/"views.csv",rows);files.append(f/"views.csv")
        rec.seal(f,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(f,req);print("E2_SCORE",key,rec.sha(f/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["seal","score"]);p.add_argument("scene",choices=SCENES)
    p.add_argument("pin");p.add_argument("--prior");p.add_argument("--tag",default="vcrim1")
    a=p.parse_args();assert __debug__ and a.tag.isalnum()
    cv2.setNumThreads(1)
    if a.phase=="seal":assert not a.prior;seal(a.scene,a.tag,a.pin)
    else:assert a.prior;score(a.scene,a.tag,a.pin,a.prior)
