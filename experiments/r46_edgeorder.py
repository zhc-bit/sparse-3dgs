"""Fixed-mesh stability check. Only vary the permutation of the native radius stage."""
from . import r46_edgegridcross as X,r43_record as rec,r10_eval as ev
from .r46_edgegridcross import S,B,E,Engine,sys,torch,o,gc,Path,np,time,loadmat,fingerprint,PIN
SEEDS=(23,71,149,293)
BASE=rec.checked(rec.base(46)/"results/46S3F-order/v1")
def run(n):
    d=BASE/f"scan{n}";d.mkdir(exist_ok=True,parents=True);tic=time.monotonic()
    B.get(n,PIN);gt=E.ground(n)
    path=E.dataset(n);obs=loadmat(path/f"ObsMask/ObsMask{n}_10.mat");plane=loadmat(path/f"ObsMask/Plane{n}.mat")["P"]
    cloud=o.io.read_point_cloud(str(path/f"Points/stl/stl{n:03d}_total.ply"));stl=np.array(cloud.points);del cloud
    valid=((plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0)
    arms=("K5","Half");bank={k:X.readout(n,k) for k in arms}
    assert np.array_equal(bank["K5"]["t"],bank["Half"]["t"])
    req=dict(scan=n,lock=PIN,truth=gt,arms=list(arms),seeds=list(SEEDS),packs={k:rec.sha(v["comp"]) for k,v in bank.items()},
        script=rec.sha(Path(__file__)),cross=rec.sha(Path(X.__file__)))
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req);files=[d/"request.json"]
    engine=Engine("cuda",d);mask,_=ev.kernel(d/"native");rows=[];counts=[]
    for j,arm in enumerate(arms):
        v=bank[arm];raw,moved=X.pairgrid(v["x"],v["t"],bank[arms[1-j]]["x"])
        assert len(raw)==v["trace"]["raw_sample_count"]
        diff=np.any(raw!=moved,axis=1);del moved
        for seed in SEEDS:
            index=np.arange(len(raw),dtype=np.int64);np.random.default_rng(seed).shuffle(index,axis=0)
            sel=mask(np.ascontiguousarray(raw[index]),.2);bits=np.packbits(sel)
            saved=index[sel];del index,sel
            if seed==23:
                with np.load(v["comp"],allow_pickle=False) as u:assert np.array_equal(bits,u["bits"])
                assert fingerprint(raw[saved])==v["trace"]["data_down"]
            else:
                f=d/f"{arm}-{seed}.bits"
                if f.exists():assert f.read_bytes()==bits.tobytes()
                else:
                    with rec.produce(f) as w:w.write(bits.tobytes())
                files.append(f)
            a=X.score(engine,raw[saved],obs,stl,valid,diff[saved],v["trace"] if seed==23 else None)
            for u in a:rows.append(dict(scan=n,arm=arm,seed=seed,**u))
            counts.append(dict(scan=n,arm=arm,seed=seed,total=len(raw),kept=len(saved),touched=int(diff[saved].sum()),bits=S.digest(bits),samples=fingerprint(raw[saved])["sha256"]))
            print("S3F_CELL",n,arm,seed,.5*(a[0]["keep"]+a[1]["keep"]),len(saved),flush=True)
            del saved
        del raw,diff;gc.collect()
    for k,m in [("scores",rows),("pools",counts)]:
        f=d/(k+".csv");rec.table(f,m);files.append(f)
    rec.seal(d,req,files,seconds=time.monotonic()-tic);rec.verify(d,req)
    print("S3F_VERIFIED",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__ and B.GPU in S.A.GP
    torch.set_num_threads(2)
    for n in S.A.GP[B.GPU]:run(n)
