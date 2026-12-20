"""44G13-M. Derive all alternatives, seal final images and only then evaluate independently."""
from . import r44_mipcanvas as X,r44_mipbandread as W
from .r44_mipcanvas import D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from .r44_mipbandread import U,metric
from torch.nn import functional as F
INPUTS={"bonsai5":"9fec16581ccbd064dd9f6af0689be97d7da4edcaacaa71c10c85040c056cf766","garden5":"218e81731c397f0d150036ffb61f0294c8dee65d422a0afdd95bc74dad1772cd","bonsai3":"7c24a971558c37e5eeb1057f6f71329fae93056dae9ce0c1345511d19799a600","garden3":"f8b628c3ee0c11e954bde89bea4375311ac5537d48b10e2662d8cea956d65acc"}
BASE={"bonsai5":"98f1da94536f85f668d82c75206008158a1da02dc21c7a12f6deaefa1c533c53","garden5":"ded49e6ffc2c940408d3ec0036adace4d239c2b630197ed15a583f26fe6a330a","bonsai3":"59abbe5aae216d588568b42444542e2c817919ec9060a7e508a95e7ab2747f1c","garden3":"5ff29888e6a26558eac328de94fdca5941ad5868932f110f421c75daec9cad83"}
SEED=(441301,441307);NAMES=("Low","Resize","VAE","SD1","SD2","Pair","Quarter","Agree","Opposite")
def combine(z,low,base,vae,one,two,top,dim):
    def up(x):
        return cv2.resize(x[top:top+dim],(z.shape[1],z.shape[0]),interpolation=cv2.INTER_LINEAR)[z]
    def hi(x):
        return x-cv2.GaussianBlur(x,(17,17),3.,borderType=cv2.BORDER_REFLECT_101)
    a,b=hi(one),hi(two);consensus=np.where(a*b>0.,np.sign(a)*np.minimum(np.abs(a),np.abs(b)),0.)
    pair=up((one+two)*.5);res=up(consensus)*.25;ref=low[z]
    return dict(Low=ref,Resize=up(base),VAE=up(vae),SD1=up(one),SD2=up(two),Pair=pair,
         Quarter=ref+.25*(pair-ref),Agree=np.clip(ref+res,0.,1.),Opposite=np.clip(ref-res,0.,1.))
def state(sc,h):
    key=sc+str(N);cache=X.get(sc);sel=X.median(cache[2],cache[3])
    ctx=P.root(sc,"canvas1");rec.match(ctx/"verified.json",INPUTS[key])
    claim=rec.verify(ctx)["request"]
    assert claim["choice"]==sel and claim["source"]==X.PINS[key]
    for file,sha in claim["code"].items():rec.match(Path(__file__).parent/file,sha)
    source=rec.checked(rec.base(45)/"results/44G13-photo/photo1"/key)
    rec.match(source/"verified.json",h);book=rec.verify(source)["request"]
    assert book["scene"]==sc and book["inputs"]==N and book["source"]==INPUTS[key]
    assert set(book["pins"])==set(map(str,sel)) and book["seeds"]==list(SEED)
    return cache,sel,ctx,source,book,H.U.table(ctx/"selected.csv")
def versions(state,ii):
    cache,sel,ctx,source,book,meta=state
    j=sel[ii];m=meta[ii];assert int(m["index"])==j
    o=source/f"image{j}";rec.match(o/"verified.json",book["pins"][str(j)])
    c=rec.verify(o);req=c["request"]
    assert req["index"]==j and req["source"]==book["source"] and req["model"]["iterations"]==50
    assert req["model"]["seeds"]==list(SEED) and req["model"]["prompt"]=="" and req["model"]["checker"]
    x,z,low=X.field(cache,j)
    canvas,base,top,dim=X.canvas(x,z,low)
    assert B.sha(low)==m["low"] and B.sha(base)==m["base"] and B.sha(canvas["mask"])==m["mask"]
    assert B.sha(canvas["context"])==m["context"]
    vae=P.load(o/"roundtrip.npz")["vae"];pair=[];flags=[];times=[];peak=[]
    for seed,pin in zip(SEED,c["seeds"]):
        g=o/f"seed{seed}";rec.match(g/"verified.json",pin);q=rec.verify(g,dict(**req,seed=seed))
        y=P.load(g/"prediction.npz")["raw"]
        assert y.shape==base.shape and B.sha(y)==q["frame"]
        flags.append(int(q["blocked"]));times.append(q["seconds"]);peak.append(q["peak"])
        pair.append(y)
    assert len(pair)==len(flags)==2
    out=combine(z,low,base,vae,*pair,top,dim)
    if any(flags):
        for nm in NAMES[3:]:
            if nm in ("SD1","SD2") and not flags[int(nm[-1])-1]:continue
            out[nm]=out["Low"]
    assert tuple(out)==NAMES and all(a.dtype==np.float32 and np.isfinite(a).all() and a.min()>=0. and a.max()<=1. for a in out.values())
    row=dict(index=j,idx=int(m["idx"]),part=m["part"],zero=int(z.sum()),blocked=sum(flags),sec=sum(times),peak=max(peak))
    row.update({k:B.sha(v) for k,v in out.items()})
    return row,x,z,low,out
def code():
    return {Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,W.__file__,X.__file__,D.__file__)}
def freeze(sc,t,pin):
    s=state(sc,pin);d=P.root(sc,t)
    req=dict(scene=sc,inputs=N,sd=pin,code=code(),tag=t,modes=list(NAMES))
    rows=[versions(s,i)[0] for i in range(2)];path=d/"images.csv"
    rec.table(path,rows);rec.seal(d,req,[path]);rec.verify(d,req)
    print("COMPOSED",sc,N,rec.sha(d/"verified.json"),flush=True)
def compare(d,j,idx,part,x,z,low,out,im,target):
    expected=torch.as_tensor(im,device="cuda").double()/255.
    zero=torch.as_tensor(z,device="cuda")
    rim=zero&(F.max_pool2d((~zero).float()[None,None],5,1,2)[0,0]>0)
    masks=dict(Full=torch.ones_like(zero),Zero=zero,Rim=rim,Deep=zero&~rim)
    mat=torch.stack([a.double().flatten() for a in masks.values()])
    ns=mat.sum(1).tolist();assert ns[2]+ns[3]==ns[1]
    mu=torch.as_tensor(low,device="cuda").double();res=expected-mu
    err=res.square().mean(-1);darkloss=expected.square().mean(-1)
    hit=zero&(expected.amax(-1)>10./255.)
    rows=[];files=[]
    for k,val in out.items():
        a=x.copy();a[z]=val;assert np.array_equal(a[~z],low[~z])
        pred=torch.as_tensor(a,device="cuda").double();v=metric(pred-expected)
        rgb=v[0];change=pred-mu;dot=(change*res).mean(-1);norm=change.square().mean(-1)
        better=rgb-err < -1.e-14;worse=rgb-err > 1.e-14;filled=pred.amax(-1)>1./255.
        extra=torch.stack([hit,hit&filled&(rgb<darkloss-1.e-14),hit&filled&(rgb>darkloss+1.e-14),hit&~filled,
                           zero&worse,zero&better,zero&~hit&worse,dot,norm])
        sums=(mat@torch.cat([v,extra]).flatten(1).T).tolist()
        psnr=U.stat(sums[0][0]/ns[0]);assert abs(psnr-H.psnr(a,im))<1.e-8
        if k=="Low":
            assert np.array_equal(a,low) and abs(psnr-target)<1.e-8
            base=sums
        if k in ("Low","SD1","SD2","Pair","Agree"):
            f=d/"frames"/f"v{j:02d}-{k}.png";U.write(f,a);files.append(f)
        for pos,(region,count,s0) in enumerate(zip(masks,ns,sums)):
            err0,hi,grad,num,fix,bad,still,nw,nb,off,cor,power=s0
            assert abs(err0-base[pos][0]+2*cor-power)<1.e-7
            rows.append(dict(index=j,idx=idx,part=part,method=k,region=region,N=int(count),rgb=err0,high=hi,grad=grad,
                target=int(num),fixed=int(fix),wrong=int(bad),still=int(still),worse=int(nw),better=int(nb),off=int(off),
                corr=cor,power=power,psnr=psnr,delta=psnr-target))
        del v,extra,pred
    return rows,files
@torch.no_grad()
def score(sc,t,pin,out):
    T.setup();cv2.setNumThreads(1)
    d=P.root(sc,t);rec.match(d/"verified.json",pin);doc=rec.verify(d)["request"]
    assert doc["code"]==code() and doc["scene"]==sc and doc["tag"]==t and doc["inputs"]==N
    s=state(sc,doc["sd"]);rows=H.U.table(d/"images.csv")
    p,_,test,cams,_,_,_=W.prior(sc,"band2",X.PINS[sc+str(N)])
    a=B.folder(sc,"band2");rec.match(a/"verified.json",BASE[sc+str(N)])
    assert rec.verify(a)["request"]["lock"]==X.PINS[sc+str(N)]
    old={int(r["index"]):float(r["psnr"]) for r in H.U.table(a/"views.csv") if r["method"]=="Low" and r["region"]=="Full"}
    assert len(old)==10
    folder=B.folder(sc,out)
    req=dict(scene=sc,inputs=N,out=out,pin=pin,prior=BASE[sc+str(N)],code=code(),test=rec.sha(test/"verified.json"))
    torch.cuda.reset_peak_memory_stats();st=time.monotonic()
    if not (folder/"verified.json").exists():
        files=[folder/"request.json"];rec.put(files[0],req);table=[]
        for i in range(2):
            now,x,z,low,options=versions(s,i);assert {k:str(v) for k,v in now.items()}==rows[i]
            j=now["index"];cam,hw=cams[j];assert int(cam["idx"])==now["idx"] and cam["part"]==now["part"]
            im=B.imgread(test/cam["name"]);assert im.shape[:2]==tuple(hw) and im.shape==low.shape
            q,fs=compare(folder,j,now["idx"],now["part"],x,z,low,options,im,old[j]);table+=q;files+=fs
            print("PHOTO_VIEW",sc,N,now["idx"],*[round(r["psnr"],5) for r in q if r["region"]=="Full"],flush=True)
        assert len(table)==72
        files.append(folder/"views.csv");rec.table(files[-1],table)
        rec.seal(folder,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(folder,req);print("PHOTO_SCORE",sc,N,rec.sha(folder/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cmd",choices=("compose","score"));p.add_argument("hashes",nargs=2)
    p.add_argument("--tag",default="sdphoto1");p.add_argument("--out",default="sdphoto1");a=p.parse_args()
    assert __debug__ and len(a.hashes)==2
    for sc,h in zip(SCENES,a.hashes):
        if a.cmd=="compose":freeze(sc,a.tag,h)
        else:score(sc,a.tag,h,a.out)
