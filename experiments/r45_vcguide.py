"""45B3c. Native 4:3 K guide from only the withheld-input pre-motion reference depth.
First view exactly equals the reference. Strictly isolate tracking anchors from later conditions."""
from . import r45_blindclean as C
from .r45_blindclean import Y,F,k,A,S,LOCK,PILOT,rec,L,rk,np,Path,torch,cv2,gc,argparse,cal,MODEL
from .r45_pilotpick import P,TYPES
from scipy.spatial import cKDTree
import time
CLEAN={"37_64":"606a48fa1117642f4e9860654abbebe9c0e4c8d6a4209fe4beeaf447fe0d0b5f","37_96":"45445fc104525dfec3a66a98de764253596a57465c98aec6d48b5f26f4339c03","40_64":"d6905bc8d12580092288a7b19d2909dc46187361bdbb7ef947b71b239033cca5","40_96":"83cb94c483ab734f1007bbabc205c6ca881b90e5889dd6c2190482d20a317dae"}
def base(t,n):
    assert n in PILOT and t.isalnum()
    return S.root("trial1")/"guides"/t/f"scan{n}"
def raw(n,rad):
    p,d,x,h=Y.primary("trial1",n,rad)
    key=f"{n}_{rad}"
    data=[x]
    for nm,sig in [("altered",C.CHG[key]),("repeat",CLEAN[key])]:
        f=S.root("trial1")/nm/f"scan{n}"/f"r{rad}"
        rec.match(f/"verified.json",sig);c=rec.verify(f)
        assert c["request"]["original"]==h
        y=rk.arr(f/"reference.npz");assert L.digest(y)==c["identity"]
        assert c["request"]["masked"]==d["request"]["masked"] and c["request"]["post"]==d["request"]["post"]
        for z in ["rgb","sensor","k","e","depth","valid"]:assert np.array_equal(x[z],y[z])
        data.append(y)
    assert x["depth"].shape==(504,672) and x["rgb"].shape==(1200,1600,3)
    assert np.isfinite(x["depth"]).all() and x["depth"].min()>.01
    assert abs(cal.resize(x["sensor"],(1200,1600),(504,672))-x["k"]).max()<.0005
    return data
def prep(x,g):
    K=x["sensor"].astype("f8")
    tr=P.resize(np.eye(3),.48);tr[0,2]+=128.
    k=tr@K
    e=g["poses"][0,0];assert np.allclose(x["e"],e,atol=1.e-6)
    im=cv2.resize(x["rgb"],(768,576),interpolation=cv2.INTER_AREA)
    im=cv2.copyMakeBorder(im,0,0,128,128,cv2.BORDER_CONSTANT)
    grid=np.stack(np.meshgrid(np.linspace(0,1599,20),np.linspace(0,1199,16)),-1).reshape(-1,2)
    pt=P.unproject(grid,np.full(len(grid),.75),K,e)
    uv,_=P.project(pt,k,e)
    err=np.abs((np.column_stack((uv,np.ones(len(uv))))@np.linalg.inv(tr).T)[:,:2]-grid).max()
    assert err<.004 and im.shape==(576,1024,3)
    return k,im,float(err)
def plane(x,w,h):
    # Only interpolate inside a smooth depth neighbourhood. At boundaries use the closest pixel.
    z=x["depth"].astype("f4")
    val=cv2.resize(z,(w,h),interpolation=cv2.INTER_LINEAR)
    nearest=cv2.resize(z,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    kernel=np.ones((3,3),np.uint8)
    jump=cv2.resize(cv2.dilate(z,kernel)-cv2.erode(z,kernel),(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    val[jump>.008]=nearest[jump>.008]
    return val,jump
def anchors(x,g,K,im):
    z,jump=plane(x,768,576)
    mask=np.zeros(im.shape[:2],"u1");mask[18:-18,146:878]=(jump[18:-18,18:-18]<.008)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    uv=cv2.goodFeaturesToTrack(gray,1200,.0004,10.,mask=mask,blockSize=7).reshape(-1,2).round().astype("i4")
    dep=z[uv[:,1],uv[:,0]-128].astype("f8")
    orig=P.unproject(uv,dep,K,g["poses"][0,0]);remaining=np.ones(len(uv),bool)
    protected=np.concatenate([g["points"][:,0],g["ct"]])
    # No anchor may lie within a calibration / target neighbourhood in any planned projection.
    for e in g["poses"].reshape(-1,4,4):
        a,j=P.project(orig,K,e);q,y=P.project(protected,K,e)
        remaining&=cKDTree(q[y>.01]).query(a)[0]>=24.
    chosen=[];filled={};dist=np.full(len(uv),1.e10)
    cell=np.floor((uv-[128,0])/96).astype(int)
    for step in range(6):
        for j in np.flatnonzero(remaining):
            b=tuple(cell[j])
            if dist[j]<30. or filled.get(b,0)>step:continue
            chosen.append(j);filled[b]=filled.get(b,0)+1
            dist=np.minimum(dist,np.linalg.norm(uv-uv[j],axis=1))
            if len(chosen)>=128:break
        if len(chosen)>=128:break
    idx=np.array(chosen,dtype="i8")
    # Deterministic assignment fixed before any generated response.
    gen=np.random.default_rng(452201);idx=gen.permutation(idx)
    assert len(idx)>=32 and len(filled)>=6
    return dict(anchor=orig[idx],anchorUV=uv[idx],fit=(np.arange(len(idx))%2==0),cell=cell[idx])
def device(a):return torch.as_tensor(a,device="cuda")
def chart(x):
    w,h=1600,1200
    z,_=plane(x,w,h);q=device(z).double().view(-1)
    loc=torch.arange(w*h,device="cuda")
    rays=torch.stack([loc%w,loc//w,torch.ones_like(loc)],1).double()@device(np.linalg.inv(x["sensor"].astype("f8"))).T
    return rays*q[:,None]
def frame(src,k0,e0,K,e,l):
    if l==0:
        z=np.full((576,1024),np.inf,"f4");return None,z
    # Full-resolution point rasterization with a z-buffer. Inverse map the front depth to reference RGB.
    R=e[:3,:3]@np.linalg.inv(e0[:3,:3]);offset=e[:3,3]-R@e0[:3,3]
    h=576;w=1024;maxpix=h*w
    if np.linalg.norm(offset)<1.e-6:offset=np.zeros_like(offset)
    a=src@device(R.T.copy())+device(offset)
    xy=a@device(K.T.copy());v=(xy[:,:2]/xy[:,2:]).round().long();u,y=v[:,0],v[:,1]
    good=(a[:,2]>.01)&(u>=128)&(u<896)&(y>=0)&(y<h);idx=y[good]*w+u[good]
    z=a.new_full((maxpix,),float("inf"))
    z.scatter_reduce_(0,idx,a[good,2],reduce="amin",include_self=True)
    ids=torch.nonzero(z.isfinite(),as_tuple=False)[:,0]
    ray=torch.stack((ids%w,ids//w,torch.ones_like(ids)),1).double()@device(np.linalg.inv(K).T.copy())
    x=((ray*z[ids,None]-device(offset))@device(np.linalg.inv(R).T.copy()))@device(k0.T.copy())
    uv=x[:,:2]/x[:,2:]
    field=torch.full((maxpix,2),-10.,device="cuda");field[ids]=uv.float()
    return field.reshape(h,w,2).cpu().numpy(),z.reshape(h,w).float().cpu().numpy()
def build(x,g,k,im,an,group):
    E=g["poses"][group];src=chart(x);rgb=[];known=[];unsure=[];anchor=[];task=[];cuv=[];xyz=np.vstack([g["points"][:,0],g["ct"]])
    first=E[0]
    for l,e in enumerate(E):
        map0,z=frame(src,x["sensor"].astype("f8"),first,k,e,l)
        if l==0 or group==2:
            image=im.copy();z[:,128:896]=plane(x,768,576)[0];ok=np.isfinite(z)
        else:
            image=cv2.remap(x["rgb"],map0,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            ok=np.isfinite(z)
        uv,d=P.project(an["anchor"],k,e);p=np.rint(uv).astype(int)
        hide=np.zeros(z.shape,"u1");valid=[]
        for (i,j),dep in zip(p,d):
            yes=dep>.01 and 137<=i<887 and 9<=j<567
            valid.append(yes and ok[j,i] and abs(z[j,i]-dep)<.008)
            if l and yes:cv2.circle(hide,(int(i),int(j)),6,1,-1)
        if l:assert all(not v or hide[j,i] for v,(i,j) in zip(valid,p))
        v,w=P.project(xyz,k,e);a0,b0=np.rint(v).astype(int).T
        opening=(a0>=128)&(a0<896)&(b0>=0)&(b0<576)&(w>.01)
        opening&=(w<=z[b0.clip(0,575),a0.clip(0,1023)]+.005)
        image[~ok|(hide>0)]=0
        assert not image[:,:128].any() and not image[:,896:].any()
        if l==0:assert np.array_equal(image,im)
        rgb.append(image);known.append(ok);unsure.append(hide.astype(bool));anchor.append(valid);task.append(opening);cuv.append(v)
    return dict(rgb=np.stack(rgb),visible=np.packbits(known,axis=-1),hold=np.packbits(unsure,axis=-1),
                eligible=np.array(anchor),exposed=np.array(task),uv=np.stack(cuv))
@torch.no_grad()
def run(n,t):
    st=time.monotonic();torch.cuda.reset_peak_memory_stats()
    d=base(t,n);selection,g=S.load("trial1",LOCK,n)
    req=dict(scan=n,tag=t,routes=LOCK,source=MODEL,select=selection,twins=C.CHG,clean=CLEAN,
         **A.meta(__file__,Y.__file__,F.__file__,S.__file__,C.__file__))
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req);files=[d/"request.json"];stats=[]
    slots={};maskstats=[]
    for rad in (64,96):
        versions=raw(n,rad);x=versions[0];K,im,err=prep(x,g)
        if rad==64:
            an=anchors(x,g,K,im);index=dict(**an,K=K,original=g["K"],poses=g["poses"],ct=g["ct"],points=g["points"],before=g["double"])
            h=d/"camera.npz";rk.pack(h,**index);files.append(h)
            assert L.digest(index)==L.digest(rk.arr(h))
        for j,arm in enumerate(TYPES):
            out=build(x,g,K,im,an,j)
            # Recreate the full tensor, not only a model input checksum.
            other=versions[1];k2,rgb2,_=prep(other,g)
            replica=build(other,g,k2,rgb2,an,j)
            assert all(np.array_equal(out[k0],replica[k0]) for k0 in out)
            ref=out["rgb"];h=k.rawsha(ref)
            if rad==64:
                path=d/(arm+".npz");rk.pack(path,**out);files.append(path)
                assert L.digest(out)==L.digest(rk.arr(path));slots[arm]=L.digest(out)
                delta=0.;changed=0
            else:
                prev=rk.arr(d/(arm+".npz"))["rgb"]
                err0=np.abs(ref.astype('i2')-prev.astype('i2'))
                delta=err0[:, :,128:896].mean();changed=int(np.any(err0!=0,axis=3).sum())
            V0=out["eligible"];fit=an["fit"];a0=out["exposed"][:,:24];z0=out["exposed"][:,24:]
            passed=(a0[1:10].sum(0)>=2)&a0[10:].any(0)&g["behind"][:,0]
            def overlap(a):
                yz=a0[:,:,None]&a[:,None,:]
                good=(a[1:10].sum(0)>=2)&a[10:].any(0)&~a[0]
                return (yz[1:10].any(0)&yz[10:].any(0)&good[None]).any(1)
            common=passed&overlap(z0[:,::2])&overlap(z0[:,1::2])
            seen=np.unpackbits(out["visible"],axis=-1)[:,:,128:896]
            hold=np.unpackbits(out["hold"],axis=-1)[:,:,128:896]
            s=dict(scan=n,rad=rad,path=arm,pixels=h,identical=1,anchor=len(fit),fit=int(V0[:,fit].sum(1).min()),
               test=int(V0[:,~fit].sum(1).min()),potential=int(passed.sum()),ct=int(common.sum()),zero=float(1.-seen[1:].mean()),
               held=float(hold[1:].mean()),diff=float(delta),changed=changed,error=err,baseline=g["base"][j,-1])
            stats.append(s);print("GUIDE",n,rad,arm,s["fit"],s["test"],s["potential"],s["ct"],round(s["zero"],5),flush=True)
    files.append(d/"stats.csv");rec.table(files[-1],stats)
    rec.seal(d,req,files,identity=slots,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print("GUIDE_OK",n,rec.sha(d/"verified.json"),flush=True)
def seal(t):
    pins={}
    for n in PILOT:
        d=base(t,n);v=rec.verify(d);assert v["request"]["source"]==MODEL and v["request"]["code"]["r45_vcguide.py"]==rec.sha(Path(__file__).resolve())
        pins[str(n)]=rec.sha(d/"verified.json")
    r=dict(tag=t,routes=LOCK,pins=pins,types=list(TYPES),**A.meta(__file__))
    q=base(t,PILOT[0]).parent/"sealed";rec.put(q/"book.json",r);rec.seal(q,r,[q/"book.json"]);rec.verify(q,r)
    print("GUIDE_LOCK",rec.sha(q/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="guided1");p.add_argument("--scan",type=int,choices=PILOT)
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if a.scan:A.R.setup();run(a.scan,a.tag)
    else:seal(a.tag)
