"""45B4c. Fixed-motion residuals. Fit 2D biases on one set and read another. Never modify recovered 3D poses."""
from . import r45_sameanchors as S
from .r45_sameanchors import T,V,B,np,Path,cv2,sha,json,csv,argparse,time,gc
CONTROL={"37":"902fc2f0e4ab093db2f32766cf0d069bfcee012eaedbc3a20375b5676a8466d3","40":"b12ad1dc58549cf7f71118faf594cd5049a5985b84f3eed7117237f3113623e7"}
def camera(a,i):
    k=a["K"].astype("f8");r=a["E"][0];e=a["E"][i]
    world=a["anchor"];x=world@r[:3,:3].T+r[:3,3]
    rel=e@np.linalg.inv(r)
    u,w=V.proj(x,k,rel[:3,:3],rel[:3,3])
    v,t=V.proj(x,k,rel[:3,:3],np.zeros(3))
    a0=w>.01;a1=t>.01
    delta=u-v;d=np.linalg.norm(delta,axis=1);valid=(d>2.)&a0&a1
    return u,delta/np.maximum(d,1.e-12)[:,None],d,valid
def fit(src,tgt):
    # IRLS similarity. Calibration anchors only, independent anchors never passed.
    x=(src-[512,288])/256.
    mat=np.zeros((len(x),2,4))
    mat[:,0,0]=mat[:,1,1]=1.
    mat[:,0,2:]=np.c_[x[:,0],-x[:,1]]
    mat[:,1,2:]=np.c_[x[:,1],x[:,0]]
    b=tgt-src;wt=np.ones(len(x))
    for j in range(8):
        y=(mat*wt[:,None,None]).reshape(-1,4)
        p=np.linalg.lstsq(y,(b*wt[:,None]).ravel(),rcond=None)[0]
        err=np.linalg.norm(mat@p-b,axis=1)
        wt=np.sqrt(np.minimum(1.,3./np.maximum(err,1.e-9)))
    assert np.isfinite(p).all()
    return p
def apply(uv,p):
    x,y=((uv-[512,288])/256.).T
    return np.column_stack([x*p[2]-y*p[3],x*p[3]+y*p[2]])+p[:2]
def review(a,flow,i,k,n,arm,sd,same):
    u,d,L,ok=camera(a,i);g=a["eligible"][i]&ok
    target=flow["uv"][i];delta=target-u;prior=flow["keep"][i]&g
    f=prior&a["fit"];z=prior&~a["fit"]
    t=delta[f];good=f.sum()>=12 and len(np.unique(a["cell"][f],axis=0))>=4 and z.sum()>=8
    p=fit(u[f],target[f]) if good else np.zeros(4)
    shift=np.median(t,axis=0) if good else np.zeros(2)
    along=np.sum(d*delta,axis=1);bias=np.abs(d[:,0]*delta[:,1]-d[:,1]*delta[:,0])
    base=np.linalg.norm(delta,axis=1);off=np.linalg.norm(delta-shift,axis=1);sim=np.linalg.norm(delta-apply(u,p),axis=1)
    summary=dict(scan=n,arm=arm,seed=sd,model=k,frame=i+1,eligible=int((g&~a["fit"]).sum()),tracks=int(z.sum()),fit=int(f.sum()),usable=int(good))
    obs=[]
    for j in np.flatnonzero(z):
        obs.append(dict(**summary,id=j,common=int(same[j]),along=along[j],across=bias[j],magnitude=L[j],
                  ratio=1.+along[j]/L[j],error=base[j],shift=off[j] if good else -1.,sim=sim[j] if good else -1.))
    return summary,obs
def read(d,pin):
    v=B.read(d/"verified.json",pin)
    for f,h in v["files"].items():assert sha(d/f)==h
    return v
def extract(f):
    with np.load(f,allow_pickle=False) as a:return {k:a[k] for k in ("uv","keep")}
def collect(n):
    native,_=T.base(n);aud=B.ROOT/"motion/graph1"/f"scan{n}"/"control"
    added=B.ROOT/"extend1/track"/f"scan{n}"
    read(aud,CONTROL[str(n)]);w=read(added,S.PINS[str(n)])
    assert w["request"]["code"]==sha(Path(T.__file__).resolve())
    for arm in B.ARMS[:2]:
        a=V.get(n,arm)
        for sd in B.SEEDS:
            f=extract(native/f"viewcrafter-{arm}-{sd}.npz")
            h=extract(added/f"{arm}-{sd}.npz")
            for i in range(1,16):
                common=f["keep"][i]&h["keep"][i]
                for kind,x in (("Native",f),("Extend",h)):
                    yield review(a,x,i,kind,n,arm,sd,common)
        for name in ("Geometry","Reference","Replayed"):
            h=extract(aud/f"{name}-{arm}-0.npz")
            for i in range(1,16):yield review(a,h,i,name,n,arm,0,h["keep"][i])
def summarize(frames,obs):
    for group,idx in [("early",range(2,11)),("late",range(11,17)),("end",[16])]:
        for key in ("Native","Extend","Geometry","Reference","Replayed"):
            ii=[r for r in frames if r["model"]==key and r["frame"] in idx]
            o=[r for r in obs if r["model"]==key and r["frame"] in idx]
            assert sum(r["tracks"] for r in ii)==len(o)
            for subset in ("all","common") if key in ("Native","Extend") else ("all",):
                v=[r for r in o if subset=="all" or r["common"]]
                a=[r for r in v if r["usable"]]
                def med(v,k):return float(np.median([abs(r[k]) if k=="along" else r[k] for r in v])) if v else -999.
                def hit(v,k):return sum(r[k]<=3. for r in v)
                yield dict(part=group,model=key,subset=subset,all=sum(r["eligible"] for r in ii),tracks=len(v),
                    close=hit(v,"error"),px=med(v,"error"),along=med(v,"along"),across=med(v,"across"),ratio=med(v,"ratio"),
                    lateral=sum(r["across"]>3. for r in v),frames=len(ii),valid=sum(r["usable"] for r in ii),fit=len(a),
                    **{q:med(a,k) for q,k in [("base","error"),("shift","shift"),("similar","sim")]},
                    **{q:hit(a,k) for q,k in [("B","error"),("T","shift"),("S","sim")]})
def run(t):
    assert t.isalnum()
    d=B.ROOT/"extend1"/t;d.mkdir(parents=True,exist_ok=False)
    q=dict(tag=t,ctrl=CONTROL,native=T.LOCK,extended=S.PINS,code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,T.__file__,V.__file__,S.__file__)})
    files=[d/"request.json"];B.write(files[0],q)
    frames=[];obs=[]
    for n in B.SCANS:
        for r,z in collect(n):frames.append(r);obs+=z
    assert len(frames)==420
    for k,v in [("summary",list(summarize(frames,obs))),("frames",frames),("held",obs)]:
        p=d/(k+".csv");V.table(p,v);files.append(p)
    B.write(d/"verified.json",dict(request=q,files={f.name:sha(f) for f in files}))
    print("PAD_DIAG",len(obs),sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="epi1");assert __debug__;run(p.parse_args().tag)
