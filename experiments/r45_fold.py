"""45B8. One variable: permute temporal order during denoising while binding conditions and noise to each physical pose."""
from . import r45_longvideo as L
from .r45_longvideo import M,B,Path,sha,np,time,traceback,hashlib,json,argparse,patch,DDIMSampler,gc,torch
ORDER=[0,2,4,6,8,10,12,14,15,13,11,9,7,5,3,1]
INV=np.argsort(ORDER).tolist()
assert [ORDER[i] for i in INV]==list(range(16)) and ORDER[0]==0 and ORDER[8]==15
def move(x,axis):
    assert x.shape[axis]==16
    y=x.index_select(axis,torch.tensor(ORDER,device=x.device))
    assert torch.equal(x,y.index_select(axis,torch.tensor(INV,device=x.device)))
    return y
def cond(d):
    assert len(d["c_concat"])==len(d["c_crossattn"])==1 and set(d)=={"c_crossattn","c_concat"}
    u=d["c_concat"][0];c=d["c_crossattn"][0]
    assert u.shape==(1,4,16,72,128) and c.shape==(1,333,1024)
    z=move(c[:,77:].reshape(1,16,16,1024),1)
    return dict(c_concat=[move(u,2)],c_crossattn=[torch.cat((c[:,:77],z.flatten(1,2)),dim=1)])
def sample_route(model,z,seed):
    old=DDIMSampler.sample
    audit=dict(order=ORDER,inverse=INV,draws=[],conditions=[])
    def sample(self,*args,**kw):
        for key in ("conditioning","unconditional_conditioning","unconditional_conditioning_img_nonetext"):
            if kw.get(key) is not None:
                v=cond(kw[key]);kw[key]=v
                audit["conditions"].append([key,L.digest(v["c_concat"][0]),L.digest(v["c_crossattn"][0])])
        assert len(audit["conditions"]) in (2,3) and kw.get("x_T") is None
        rand=torch.randn
        def draw(*a,**b):
            q=rand(*a,**b)
            if q.ndim!=5:return q
            assert q.shape==(1,4,16,72,128)
            v=move(q,2)
            audit["draws"].append([L.digest(q),L.digest(v)])
            return v
        with patch.object(torch,"randn",draw):y,info=old(self,*args,**kw)
        assert tuple(y.shape)==(1,4,16,72,128)
        yy=y.index_select(2,torch.tensor(INV,device=y.device))
        assert torch.equal(y,move(yy,2))
        audit["latent"]=[L.digest(y),L.digest(yy)]
        return yy,info
    with patch.object(DDIMSampler,"sample",sample):
        y,seen=L.synth(model,z,seed,16)
    assert len(audit["draws"])==51 and seen["prefix"]==[p[0] for p in audit["draws"]]
    return y,seen,audit
def verify(n,arm,seed):
    d=L.dest("extend1",n,arm,seed);v=B.read(d/"verified.json",sha(d/"verified.json"))
    assert v["keep"]==16 and v["drop"]==4
    for k in ["request.json","rng.json"]:assert sha(d/k)==v["files"][k]
    req=json.loads((d/"request.json").read_bytes())
    assert req["code"]["r45_longvideo.py"]==sha(Path(L.__file__)) and req["code"]["r45_vcmodel.py"]==sha(Path(M.__file__))
    assert req["arm"]==arm and req["seed"]==seed and req["scan"]==n
    trace=json.loads((d/"rng.json").read_bytes())["prefix_control"]
    return trace,req,sha(d/"verified.json")
@torch.no_grad()
def run(n,seed):
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    cond(dict(c_concat=[torch.zeros(1,4,16,72,128)],c_crossattn=[torch.zeros(1,333,1024)]))
    for arm in B.ARMS[:2]:
        d=L.dest("fold1",n,arm,seed);assert not d.exists()
        guide,_,m=B.guide(n,arm);ref,prev,baseline=verify(n,arm,seed)
        meta=dict(model="viewcrafter16fold",weight=h,scan=n,arm=arm,seed=seed,fs=10,cfg=7.5,steps=50,spacing="uniform_trailing",
              rescale=.7,eta=1.,prompt=M.PROMPT,torch=str(torch.__version__),commit=Path("source-commit.txt").read_text().strip(),
              code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,L.__file__,M.__file__,B.__file__)},
              order=ORDER,pair20=baseline,**m)
        _,code=L.check_baseline(n,arm,seed,meta);assert code==prev["baseline"];meta["baseline"]=code
        _,test=L.synth(model,guide,seed,16,True)
        assert test==ref
        print("FOLD_PREFLIGHT",n,arm,seed,flush=True)
        d.mkdir(parents=True,exist_ok=False);B.write(d/"request.json",meta)
        torch.cuda.synchronize();st=time.monotonic();torch.cuda.reset_peak_memory_stats()
        try:
            y,seen,audit=sample_route(model,guide,seed);torch.cuda.synchronize()
            elapsed=time.monotonic()-st;assert seen==ref and y.shape==(16,576,1024,3) and torch.isfinite(y).all()
            B.write(d/"rng.json",dict(canonical=seen,shifted=audit))
            clipped=y.float().clamp(-1.,1.);a=((clipped+1.)*127.5).round().byte().cpu().numpy()
            for key,value in (("frames",a),("sample_order",a[ORDER]),("clipped",clipped.half().cpu().numpy())):
                f=d/(key+".npy")
                with f.open("xb") as p:np.save(p,value,allow_pickle=False)
                assert np.array_equal(np.load(f,allow_pickle=False),value)
            B.write(d/"verified.json",dict(files={f.name:sha(f) for f in d.iterdir()},seconds=elapsed,peak=torch.cuda.max_memory_allocated(),
                 shape=list(a.shape),raw_min=float(y.min()),raw_max=float(y.max()),outside=float((abs(y)>1).float().mean())))
            print("FOLD_DONE",n,arm,seed,round(elapsed,2),sha(d/"verified.json"),flush=True)
            del y,clipped,a
        except BaseException:
            B.write(d/"failed.json",dict(failure=traceback.format_exc(),seconds=time.monotonic()-st))
            raise
        gc.collect();torch.cuda.empty_cache()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scan",type=int,choices=B.SCANS);p.add_argument("seed",type=int,choices=B.SEEDS)
    a=p.parse_args();assert __debug__;run(a.scan,a.seed)
