"""44G13-M. Construct condition-only full-frame canvases from 44G8+10. No test photos."""
from . import r44_mipband as D
from .r44_mipband import P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
import cv2
PINS={"bonsai5":"5304ececed999e61def8e7981848c1cc8ed9ae6550f49c549de15b29044cd0de","garden5":"7541c3aa87d2a6192a14dd5190485b00567dd0a7432e96a2d767a11ec7775e47","bonsai3":"58d461eb8e8a1e4eef5bc48cc8f57c3e4cd2c550c3667bccbc01ae2bc0fe7995","garden3":"35e9d702f1cdaeb25440adc8d13d384318d831d52147a2305aae416a5654fe27"}
SIZE=512
cv2.setNumThreads(1)
def get(sc):
    p=P.root(sc,"band2");lock=PINS[sc+str(N)]
    rec.match(p/"verified.json",lock);r=rec.verify(p)["request"]
    assert (r["inputs"],r["scene"],r["tag"])==(N,sc,"band2")
    for name,h in r["code"].items():rec.match(Path(__file__).parent/name,h)
    prev=D.previous(sc,r["prior"],r["pin"]);a=H.U.table(p/"sealed.csv")
    cam=P.record(sc,rec.verify(prev[3])["request"]["source"])
    assert len(a)==len(cam)==10
    for j,(f,(m,hw)) in enumerate(zip(a,cam)):
        assert int(f["idx"])==int(m["idx"]) and int(f["index"])==j and m["part"] in ("near","wide")
    return p,prev,a,cam
def median(table,cams):
    out=[]
    for part in ("near","wide"):
        q=[(int(a["pixels"]),int(a["idx"]),i) for i,(a,(v,_)) in enumerate(zip(table,cams)) if v["part"]==part]
        assert len(q)==5
        out.append(sorted(q)[2][2])
    return out
def field(cache,j):
    p,prev,a,cam=cache
    x,z,c,mu,idx=D.state(j,prev);b=P.load(p/f"base{j}.npz")
    assert idx==int(a[j]["idx"]) and G.R.L.digest(b)==a[j]["base"] and z.shape==tuple(cam[j][1])
    assert B.sha(b["smooth"])==a[j]["Low"] and int(z.sum())==int(a[j]["pixels"])
    assert (x[z]==0.).all()
    low=x.copy();low[z]=b["smooth"]
    return x,z,low
def resize(v,h):
    return cv2.resize(v,(SIZE,h),interpolation=cv2.INTER_AREA)
def canvas(x,z,low):
    H,W=z.shape;h=round(H*SIZE/W);pad=(SIZE-h)//2
    assert 0<h<=SIZE and W>H
    keep=(~z).astype("f4")
    known=resize(x*keep[...,None],h)
    mass=resize(keep,h);valid=mass>=.5
    obs=known/np.maximum(mass[...,None],1.e-7)
    mask=np.zeros((SIZE,SIZE),bool);mask[pad:pad+h]=~valid
    assert mask.any() and valid.any()
    ctx=np.full((SIZE,SIZE,3),.5,"f4")
    ctx[pad:pad+h][valid]=np.clip(obs[valid],0.,1.)
    base=np.full_like(ctx,.5)
    base[pad:pad+h]=np.clip(resize(low,h),0.,1.)
    # The mask context is invariant to arbitrary values inserted into a hole.
    assert np.array_equal(resize(np.where(z[...,None],1.,x)*keep[...,None],h),known)
    return dict(context=ctx,mask=mask),base,pad,h
def freeze(sc,t):
    cache=get(sc);p,_,a,cams=cache;sel=median(a,cams)
    d=P.root(sc,t)
    req=dict(tag=t,scene=sc,inputs=N,source=PINS[sc+str(N)],side=SIZE,choice=sel,
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,D.__file__,P.__file__)})
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];rows=[]
        for j in sel:
            x,z,low=field(cache,j);ctx,base,pad,h=canvas(x,z,low)
            cam=cams[j][0];mask=ctx["mask"]
            names=[d/f"input{j}.npz",d/f"resize{j}.npz"];files+=names
            P.deposit(names[0],**ctx);P.deposit(names[1],base=base)
            q=dict(index=j,idx=int(cam["idx"]),part=cam["part"],pixels=int(z.sum()),total=z.size,
             H=z.shape[0],W=z.shape[1],scaled=h,top=pad,masked=int(mask.sum()),
             context=B.sha(ctx["context"]),mask=B.sha(mask),base=B.sha(base),low=B.sha(low))
            rows.append(q)
            print("G13_COND",sc,N,j,q["idx"],q["part"],q["pixels"],q["masked"],flush=True)
        files.append(d/"selected.csv");rec.table(files[-1],rows);rec.seal(d,req,files)
    rec.verify(d,req);print("G13_PIN",sc,N,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="canvas1");a=p.parse_args()
    assert __debug__ and N in (3,5)
    for sc in SCENES:freeze(sc,a.tag)
