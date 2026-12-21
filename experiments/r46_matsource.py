"""45G4. Render and lock only source depths from a fixed real three-camera model."""
from . import r46_matrelay as L
from .r46_matrelay import G,R,Q,P,D,B,M,V,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time
T="cond1"
HOME=rec.checked(rec.base(45)/"results/45G4-source")
ARMS=("Metric","Flat","Flip")
def folder(kind,n=None,t=T):
    assert t.isalnum() and kind in ("source","input","sample","pred","lock","score")
    assert (kind in ("input","lock"))==(n is None)
    if n is not None:assert n in DEV
    d=HOME/t/kind
    return rec.checked(d if n is None else d/f"scan{n}")
def proof():
    return dict(tag=T,g1=L.SEAL,history=L.proof(),arm=list(ARMS),size=[96,128],pad=16,
                source=list(U.INDEX),sourcecode=rec.sha(Path(__file__)))
def down(alpha,kz):
    assert alpha.shape==kz.shape==(1200,1600)
    ok=L.select(alpha,kz)
    iy=((np.arange(96)*2+1)*1200)//192
    ix=((np.arange(128)*2+1)*1600)//256
    v=np.ix_(iy,ix)
    out=np.zeros((128,128),"f4")
    out[16:112]=np.where(ok[v],kz[v],0.)
    assert np.isfinite(out).all() and out.min()>=0
    return out,int(ok.sum())
def test():
    x=np.arange(1600);y=np.arange(1200)
    k=1.+x[None,:]*1.e-4+y[:,None]*1.e-4
    a=np.ones_like(k);a[:,:800]=.9
    for j in range(4):
        if j==1:a[:,799:801]=0.
        if j==2:k[556:610,150:210]=np.nan
        if j==3:a[:]=0.
        out,t=down(a,k)
        for u in range(96):
            for v in range(128):
                yy,xx=int((u+.5)*12.5),int((v+.5)*12.5)
                b=k[yy-1:yy+2,xx-1:xx+2];c=a[yy-1:yy+2,xx-1:xx+2]
                val=k[yy,xx] if c.min()>=.9 and b.min()>.01 and np.isfinite(b).all() and np.ptp(b)<=.005 else 0.
                assert out[u+16,v]==np.float32(val)
        assert not out[:16].any() and not out[112:].any()
        if j==3:assert not out.any() and not t
    print("KDEPTH_TEST",4,4*96*128,rec.sha(Path(__file__)),flush=True)
def spec(n,g):
    q,k,e,photos=U.S.inputs("ctrl1",n,U.SRC)
    m=D.locked("time1",P.SRC)[str(n)]["K"]
    assert q["field"]==m["files"]["field.json"]["sha"] and q["inputs"]==list(U.INDEX)
    assert len(k)==len(e)==7 and len(photos)==3
    src=U.S.path("ctrl1",n,"sources")
    return dict(scan=n,gpu=g,cfg=q,original=rec.sha(src/"verified.json"),**proof()),k[:3],e[:3]
def validate(n,g):
    req,k,e=spec(n,g)
    d=folder("source",n)
    meta=rec.verify(d,req)
    info=table(d/"views.csv")
    assert [int(u["camera"]) for u in info]==list(U.INDEX)
    with np.load(d/"depth.npz",allow_pickle=False) as f:
        assert set(f.files)=={"z"};z=f["z"]
    assert z.shape==(3,128,128) and z.dtype==np.float32
    for a,b in zip(info,z):
        assert a["depth"]==U.tag(b) and int(a["valid"])==np.count_nonzero(b)
        assert int(a["reliable"])>=np.count_nonzero(b)>0
        assert not b[:16].any() and not b[112:].any()
    assert U.tag(z)==meta["signature"]
    return rec.sha(d/"verified.json")
@torch.no_grad()
def export(n,g):
    q,k,e=spec(n,g)
    d=folder("source",n);req=q["cfg"]
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",q)
        f,model=B.get(n,g,"time1",P.SRC,"K");assert model["files"]["field.json"]["sha"]==req["field"]
        rows=[];array=[]
        for i,cam in enumerate(U.INDEX):
            view=R.P.View("score",k[i],e[i],1200,1600,"readout",-1)
            with M.strict():m=R.render(Q.uniform(f.geo,f.run(Q.center(view))),view)
            def pull(key):return m[key].squeeze().double().cpu().numpy()
            a,z=pull("alpha"),pull("z")
            assert np.isfinite(a).all() and np.isfinite(z).all()
            pred,count=down(a,z);good=pred>0
            assert not pred[:16].any() and not pred[112:].any() and good.any()
            info=dict(scan=n,camera=cam,alpha=V.msha(m["alpha"]),z=V.msha(m["z"]),id=V.msha(m["id"]),
                    reliable=count,valid=int(good.sum()),lo=float(pred[good].min()),hi=float(pred.max()),
                    median=float(np.median(pred[good])),depth=U.tag(pred))
            rows.append(info);array.append(pred)
            print("KDEPTH_SRC",n,cam,count,info["valid"],round(info["median"],6),flush=True)
        z=np.stack(array)
        with rec.produce(d/"depth.npz") as h:np.savez(h,z=z)
        rec.table(d/"views.csv",rows)
        rec.seal(d,q,[d/f for f in ("request.json","depth.npz","views.csv")],signature=U.tag(z))
    print("KDEPTH_SCAN",n,validate(n,g),flush=True)
def freeze():
    pins={str(n):validate(n,g) for g,ns in D.W.PART.items() for n in ns}
    assert set(pins)==set(map(str,DEV))
    p=folder("input");q=dict(pins=pins,**proof())
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("KDEPTH_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["test","export","lock"]);p.add_argument("--gpu",choices=D.W.PART)
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if a.mode=="test":test()
    elif a.mode=="lock":freeze()
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu;R.setup()
        for n in D.W.PART[a.gpu]:export(n,a.gpu);gc.collect();torch.cuda.empty_cache()
