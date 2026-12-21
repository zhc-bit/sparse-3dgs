"""45G3. Hold out eight additional camera positions from G1/G2, separate three real frames and calibration-only poses. No evaluation RGB or depth."""
from . import r46_hull as P,r41_triplet as K,r46_matsetup as Old
from .r46_hull import B,M,R,Q,V,D,rec,io,torch,np,Path,argparse,gc,DEV,INDEX
import cv2,json,math,os
import torch.nn.functional as fn
HOME=rec.checked(rec.base(45)/"results/45G3-repeat")
LEVELS=(4,8,16,32,64,128,256,512)
def path(t,n,stage):
    assert t.isalnum() and n in DEV and stage in ("sources","k5","sample","pred","score")
    return rec.checked(HOME/t/stage/f"scan{n}")
def calib(n):
    m=D.locked("time1",P.SRC)[str(n)]["K"]
    folder=D.artifact(n,"K",m,"triplet.json")
    name,trip,meta=K.read_inputs(folder)
    assert name==f"scan{n}" and meta["aperture"]=="rectified" and len(trip[2])==3
    bank=list(P.cameras(n));assert [v for v,_,_ in bank]==list(INDEX)+list(P.Cal.ALL)
    for i,(_,k,e) in enumerate(bank[:3]):
        assert np.allclose(k,trip[0][i],atol=1.e-5,rtol=0.) and np.allclose(e,trip[1][i],atol=1.e-6,rtol=0.)
    photos=np.stack(trip[2])
    assert photos.shape==(3,1200,1600,3) and photos.dtype==np.uint8
    def cen(e):return np.linalg.inv(e)[:3,3]
    centers=np.stack([cen(e) for _,k,e in bank[:3]])
    rank=sorted((float(np.linalg.norm(centers-cen(e),axis=1).min()),v) for v,k,e in bank[3:] if v not in P.Cal.SIDE)
    assert len(rank)==21
    old,_,_,photo0=Old.inputs("ctrl1",n,"e2ee398667522ef4a3d4a3476075b1a2bbf610c41b20818d88844cfa5cbf877b")
    assert old["rank"]==[list(r) for r in rank] and np.array_equal(photos,photo0)
    assert old["field"]==m["files"]["field.json"]["sha"]
    idx=[rank[j][1] for j in (1,19,3,17,7,13,9,11)]
    assert idx==[31,1,34,46,30,45,12,9] and not set(idx)&set(sum(old["pairs"],[]))
    cameras=list(INDEX)+idx
    def get(v):
        c,=[r for r in bank if r[0]==v]
        return c
    k=np.stack([get(i)[1] for i in cameras]);e=np.stack([get(i)[2] for i in cameras])
    req=dict(scan=n,inputs=list(INDEX),manifest=meta["manifest"],photo=meta["rgb"],source=P.SRC,
        stage=rec.sha(Path(__file__)),context=rec.sha(Path(P.__file__)),rank=[list(x) for x in rank],pairs=[idx[j:j+2] for j in range(0,len(idx),2)],
        shape=list(photos.shape),geometry=m["geometry"],field=m["files"]["field.json"]["sha"])
    return req,k,e,photos
def stage(t,n):
    req,k,e,rgb=calib(n);d=path(t,n,"sources")
    if not (d/"verified.json").exists():
        with rec.produce(d/"three.npz") as out:np.savez(out,K=k,E=e,rgb=rgb)
        rec.put(d/"request.json",req);rec.seal(d,req,[d/"request.json",d/"three.npz"])
    rec.verify(d,req)
    with np.load(d/"three.npz",allow_pickle=False) as a:
        assert np.array_equal(a["K"],k) and np.array_equal(a["E"],e) and np.array_equal(a["rgb"],rgb)
        assert set(a.files)=={"K","E","rgb"}
    pin=rec.sha(d/"verified.json")
    print("M3_SOURCE",n,pin,req["pairs"],flush=True)
    return pin
def freeze(t):
    pins={str(n):stage(t,n) for n in DEV}
    d=HOME/t/"sources"/"lock";req=dict(tag=t,pins=pins,source=P.SRC,stage=rec.sha(Path(__file__)))
    rec.put(d/"request.json",req);rec.seal(d,req,[d/"request.json"]);rec.verify(d,req)
    print("M3_READY",rec.sha(d/"verified.json"),flush=True)
def inputs(t,n,h):
    d=HOME/t/"sources"/"lock";rec.match(d/"verified.json",h);reg=rec.verify(d)["request"]
    assert set(reg["pins"])==set(map(str,DEV)) and reg["tag"]==t and reg["source"]==P.SRC
    d=path(t,n,"sources");rec.match(d/"verified.json",reg["pins"][str(n)]);q=rec.verify(d)["request"]
    assert q["scan"]==n and q["inputs"]==list(INDEX)
    with np.load(d/"three.npz",allow_pickle=False) as a:return q,a["K"],a["E"],a["rgb"]
def low(y,z,mu):
    # Same area-average and occupied-mass recursion as r44_mipband.low smooth.
    h,w=z.shape
    assert y.shape==(h,w,3) and not (y[z]!=0).any()
    q=torch.cat([y,y.square(),(~z).float()[...,None]],-1).permute(2,0,1).contiguous()[None]
    avg=torch.as_tensor(mu,dtype=y.dtype,device=y.device)
    a=avg.expand(int(z.sum()),3).clone();rest=a.new_ones((len(a),1))
    for level in LEVELS:
        y0=fn.interpolate(q,size=(math.ceil(h/level),math.ceil(w/level)),mode="area")
        val=fn.interpolate(y0,size=(h,w),mode="bilinear",align_corners=False)[0].permute(1,2,0)[z]
        mass=val[:,6:7].clamp(0.,1.);x=val[:,:3]/mass.clamp_min(1.e-8)
        a.add_(rest*mass*(x-avg));rest*=1.-mass
    assert torch.isfinite(a).all()
    return a.clamp(0.,1.)
@torch.no_grad()
def field(t,n,h,g):
    q,k,e,rgb=inputs(t,n,h)
    f,model=B.get(n,g,"time1",P.SRC,"K");assert model["files"]["field.json"]["sha"]==q["field"]
    mu=(rgb.mean((0,1,2))/255.).astype("f4")
    d=path(t,n,"k5")
    req=dict(scan=n,tag=t,source=h,cfg=q,mu=mu.tolist(),levels=list(LEVELS),stage=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];rows=[]
        for j,i in enumerate(sum(q["pairs"],[]),3):
            view=R.P.View("score",k[j],e[j],1200,1600,"readout",-1)
            with M.strict():u=R.render(Q.uniform(f.geo,f.run(Q.center(view))),view)
            hashes={key:V.msha(u[key]) for key in ("z","id","alpha","rgb")}
            x=u["rgb"].clamp(0.,1.);alpha=u["alpha"].squeeze();z=alpha==0
            assert alpha.shape==z.shape==(1200,1600) and torch.isfinite(alpha).all()
            base=low(x,z,mu)
            arrays=dict(row=np.flatnonzero(z.cpu().numpy()).astype("i4"),base=base.cpu().numpy())
            p=d/f"empty{i}.npz"
            with rec.produce(p) as out:np.savez(out,**arrays)
            files.append(p);rows.append(dict(scan=n,camera=i,pixels=len(base),**hashes))
        rec.table(d/"hash.csv",rows);files.append(d/"hash.csv");rec.seal(d,req,files)
    rec.verify(d,req)
    print("M3_K",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("stage","k5"));p.add_argument("tag")
    p.add_argument("--pin");p.add_argument("--gpu",choices=D.W.PART)
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if a.mode=="stage":freeze(a.tag)
    else:
        assert a.gpu==os.environ["CUDA_VISIBLE_DEVICES"];R.setup()
        for n in D.W.PART[a.gpu]:field(a.tag,n,a.pin,a.gpu);gc.collect();torch.cuda.empty_cache()
