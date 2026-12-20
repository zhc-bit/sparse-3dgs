"""45B8 confirm the physical indexing of each clip and freeze independent pair matches before content scoring."""
from . import r45_content as C
from .r45_content import S,Z,T,V,B,np,cv2,sha,Path,json,csv,time,gc,argparse,ROOT
from .r45_pairdesc import torch
ORDER=[0,2,4,6,8,10,12,14,15,13,11,9,7,5,3,1]
FOLD=B.ROOT/"fold1"
def verified(d,pin):
    assert d==d.resolve()
    v=B.read(d/"verified.json",pin)
    for k,h in v["files"].items():assert sha(d/k)==h
    return v
def incoming(n,arm,seed,h,a,I):
    d=FOLD/"video"/f"scan{n}"/f"{arm}-{seed}"
    prev=B.ROOT/"extend1/video"/f"scan{n}"/f"{arm}-{seed}"
    v=verified(d,h)
    q=json.loads((d/"request.json").read_bytes())
    assert q["code"]["r45_fold.py"]==sha(Path(__file__).with_name("r45_fold.py").resolve())=="16f114e245b4df7307cc8852a4f22a962237d3695343a5927ec90aed8aa332ed"
    assert q["order"]==ORDER and (q["scan"],q["arm"],q["seed"])==(n,arm,seed)
    assert all(q[k]==v for k,v in a["meta"].items())
    assert q["code"]["r45_longvideo.py"]==T.SAMPLER and q["baseline"]==I[arm,"Native",seed]["sign"]
    assert q["pair20"]==I[arm,"Extend",seed]["sign"]==sha(prev/"verified.json")
    assert sha(prev/"rng.json")==B.read(prev/"verified.json",q["pair20"])["files"]["rng.json"]
    rnd=json.loads((d/"rng.json").read_bytes());u=rnd["shifted"]
    assert u["order"]==ORDER and u["inverse"]==np.argsort(ORDER).tolist()
    assert rnd["canonical"]==json.loads((prev/"rng.json").read_bytes())["prefix_control"]
    assert [z[0] for z in u["draws"]]==rnd["canonical"]["prefix"] and len(u["draws"])==51
    assert all(t!=z for t,z in u["draws"])
    f=np.load(d/"frames.npy");assert f.shape==(16,576,1024,3) and f.dtype=="uint8"
    assert np.array_equal(f[ORDER],np.load(d/"sample_order.npy"))
    f[:,:,:128]=0;f[:,:,896:]=0
    return f,v["seconds"],v["peak"]
def match(n,seed,pins):
    st=time.monotonic();cv2.setNumThreads(1);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats();net,proof=Z.model();T.base(n)
    _,I=S.prove(n);d=FOLD/f"pairs/scan{n}-{seed}"
    assert d==d.resolve() and not d.exists()
    req=dict(code=sha(Path(__file__).resolve()),matcher=sha(Path(Z.__file__).resolve()),base=S.PINS[n],
             weight=Z.DIGEST,meta=proof,pins=pins,scan=n,seed=seed,version=Path("source-commit.txt").read_text().strip())
    d.mkdir(exist_ok=False,parents=True);B.write(d/"request.json",req)
    rows=[]
    for arm,h in zip(B.ARMS[:2],pins):
        a=V.get(n,arm);f,dt,pk=incoming(n,arm,seed,h,a,I)
        g=a["src"][0];uv=a["anchorUV"]
        assert Z.rgbhash(g)==I[arm,"Native",seed]["source"] and Z.rgbhash(uv)==I[arm,"Native",seed]["anchors"]
        start=time.monotonic();items=[Z.pair(net,g,image,uv) for image in f]
        data={k:np.stack([z[k] for z in items]) for k in items[0]}
        assert all(np.isfinite(x).all() for x in data.values())
        with (d/(arm+".npz")).open("xb") as z:np.savez_compressed(z,**data)
        rows.append(dict(scan=n,arm=arm,seed=seed,pin=h,video=Z.rgbhash(f),keep=int(data["keep"].sum()),n=len(uv),
                         seconds=time.monotonic()-start,gen_sec=dt,gen_peak=pk))
        gc.collect();torch.cuda.empty_cache()
    V.table(d/"index.csv",rows)
    B.write(d/"verified.json",dict(request=req,files={f.name:sha(f) for f in d.iterdir()},
                                  elapsed=time.monotonic()-st,peak=torch.cuda.max_memory_allocated()))
    print("FOLD_MATCH",n,seed,sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scan",type=int,choices=B.SCANS);p.add_argument("seed",type=int,choices=B.SEEDS)
    p.add_argument("pins",nargs=2);q=p.parse_args();assert __debug__;match(q.scan,q.seed,q.pins)
