"""47K. Freeze a single K5 model and the complete DTU 15-scan list before new inputs.
Only the launch directory, scan routing and input manifest are changed from 46K5.
"""
import os,sys,time,json,hashlib,subprocess,shutil,re,tempfile,argparse
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from . import r46_kmonitor as W
from .r46_kmonitor import sha,read,ROOT,GPU
BASE=ROOT/"sparse-round47/job-18193332"
OUT=BASE/"results/47K-k5"
IN=BASE/"data"
SRC=IN/"handoff/inputs"
HERE=Path(__file__).resolve()
CODE=HERE.parents[1]
DEV=(24,37,40,106)
SIX=(55,63,65,69,83,97)
NEW=(105,110,114,118,122)
ALL=DEV+SIX+NEW
PART={"0":ALL[::2],"1":ALL[1::2]}
VIEWS=(22,25,28)
TEST=(1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47)
REV="70ec15cd824556d17493e1c18e7e6c8b79f3ad94"
OLD="14258018dc826a336e88c785137790626fc0b2d8"
PLAN=OUT/"plan.json"
AUTH=Path(os.environ["W46"])/"results/46Q-author/native1"
QHASH="85c11f253ddfb76188be948c3b0a970577161118b600ce8ed95ea960d9dcb6f7"
TAG="fixed"
assert __debug__ and len(set(ALL))==15 and len(TEST)==25 and not set(VIEWS)&set(TEST)
assert HERE.parents[3]==Path(os.environ["W46"]) and ROOT in HERE.parents and OUT.resolve()==OUT
def safe(f):
    assert BASE.resolve()==BASE and f.resolve()==f and BASE in f.parents
    return f
def put(f,obj):
    safe(f);f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():assert read(f)==obj,f
    else:
        tmp=f.with_suffix(".draft")
        with tmp.open("x") as w:json.dump(obj,w,sort_keys=True,indent=2,allow_nan=False)
        os.replace(tmp,f)
    assert read(f)==obj
def fixed():
    old=W.BASE/"build1-55-c1"
    files=W.code();q=read(old/"monitor.json")
    assert q["request"]["commit"]==OLD and files==q["request"]["files"] and q["exclusive"]
    profile=read(old/"cold/request.json")["config"]
    assert profile["sh_degree"]==3 and profile["traj"]==24 and profile["native"]==[1600,1200]
    assert profile["reg"]==.035 and not profile["extension"] and profile["sources"]==list(VIEWS) and profile["solver"]==files["r46_rowengine"]
    extra={k:sha(HERE.with_name(k+".py")) for k in ("r42_camera","r39_input","r39_measure","r39_repeat","r39_field","r32_sources","dtu")}
    weights=read(old/"cold/request.json")["weights"]
    return dict(version=1,base=OLD,files=files,other=extra,weights=weights,k5=profile,launch=sha(HERE),
          commit=(CODE/"source-commit.txt").read_text().strip(),gpu={k:list(v) for k,v in PART.items()},
          scans=list(ALL),views=list(VIEWS),test=list(TEST),new=list(NEW),source=REV,author=QHASH,
          protocol="K5-Native-SH3-rows-24-reg0.035",seed=601,repeats=1,video=0,truth="after seal",
          metrics=["native CD mm, d2s, s2d","F1, F5, clipped distances","full and fg PSNR, SSIM","time, bytes, peak"])
def freeze():
    assert GPU=="" and not (OUT/"sealed.json").exists()
    for p in (OUT,IN,SRC,BASE/"logs",BASE/"reports"):safe(p).mkdir(parents=True,exist_ok=True)
    put(PLAN,fixed())
    print("K15_PLAN",sha(PLAN),len(W.code()),flush=True)
def guard(pin):
    assert sha(PLAN)==pin and read(PLAN)==fixed()
    assert sha(AUTH/"plan.json")==QHASH
    for n in SIX:
        d=AUTH/f"receipt/scan{n}"
        a=read(d/"evaluated.json")
        assert a["plan"]==QHASH and a["scan"]==n and len(a["metrics"])==3
        assert sha(d/"evaluate.status.json")==a["files"]["evaluate.status.json"]
def asset(n,rel,d=IN,training=True):
    assert n in NEW and d in [IN,BASE/"truth"]
    assert (training and d==IN and rel in ["cameras.npz",*[f"image/{v:06d}.png" for v in VIEWS]]) or (
        not training and d==BASE/"truth" and rel in [*[f"image/{v:06d}.png" for v in TEST],*[f"mask/{v:03d}.png" for v in TEST]])
    f=safe(d/f"scan{n}"/rel);f.parent.mkdir(parents=True,exist_ok=True)
    m=f.with_suffix(".info.json");suffix=f"{REV}/scan{n}/{rel}"
    if m.is_file():
        q=read(m);assert q["source"]==suffix and q["sha256"]==sha(f) and q["size"]==f.stat().st_size
        return q
    cmd=["curl","-q","-fsS","--connect-timeout","12","--max-time","75","--proto","=https","--proto-redir","=https"]
    for i,host in enumerate(("hf-mirror.com","hf-mirror.com","huggingface.co","hf-mirror.com")):
        url=f"https://{host}/datasets/turandai/gaussian-surfels-dtu/resolve/{suffix}"
        tmp=None
        try:
            head=subprocess.check_output(cmd+["-I",url],text=True,stderr=subprocess.DEVNULL)
            hdr={x.strip().lower():y.strip().strip('"') for x,y in (r.split(":",1) for r in head.splitlines() if ":" in r)}
            h=hdr["x-linked-etag"];size=int(hdr["x-linked-size"])
            assert re.fullmatch("[0-9a-f]{64}",h) and hdr["x-repo-commit"]==REV and 600<size<16000000
            if not f.exists():
                with tempfile.NamedTemporaryFile(dir=f.parent,delete=False) as z:tmp=Path(z.name)
                subprocess.run(cmd+["--max-filesize",str(size),"-L",url,"-o",str(tmp)],check=True,stderr=subprocess.DEVNULL)
                assert tmp.stat().st_size==size and sha(tmp)==h
                os.replace(tmp,f)
            assert sha(f)==h and f.stat().st_size==size
            q=dict(source=suffix,host=host,size=size,sha256=h);put(m,q)
            print("K15_FILE",n,rel,h[:12],flush=True)
            return q
        except Exception as e:
            print("K15_RETRY",n,rel,host,i,type(e).__name__,getattr(e,"returncode",None),flush=True)
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)
    raise RuntimeError((n,rel))
def fetchnew(n):
    with ThreadPoolExecutor(4) as ex:return list(ex.map(lambda a:asset(n,a),["cameras.npz",*[f"image/{v:06d}.png" for v in VIEWS]]))
def prepare(n):
    from . import r32_sources as S
    import numpy as np
    from e1.prepare import _calibration
    from .r41_triplet import read_inputs
    assert tuple(S.SOURCES)==VIEWS and n in ALL
    dst=safe(SRC/f"scan{n}.json")
    if n in NEW:
        q=fetchnew(n);base=IN/f"scan{n}";hs=[a["sha256"] for a in q]
    else:
        original=S.folder("R41")/f"handoff/inputs/scan{n}.json"
        base=S.openroot(n)/f"scan{n}"
        K,E,paths,hs=S.raw(n,VIEWS)
    assert hs[0]==sha(base/"cameras.npz")
    photos=[]
    with np.load(base/"cameras.npz",allow_pickle=False) as b:
        for j,v in enumerate(VIEWS):
            k,e,_,_=_calibration(dict(camera_id=v,size=[1600,1200]),b)
            e[:3,3]*=.001;f=base/f"image/{v:06d}.png"
            assert f.resolve()==f and sha(f)==hs[j+1]
            if n not in NEW:
                assert np.array_equal(k,K[j]) and np.array_equal(e,E[j]) and str(f)==paths[j]
            photos.append(dict(K=k.tolist(),w2c=e.tolist(),file=str(f),sha256=hs[j+1]))
    record=dict(name=f"scan{n}",units="m",aperture="matched",photos=photos)
    if n in NEW:put(dst,record)
    else:
        prev=read(original)
        assert {z:prev[z] for z in ("name","units","aperture")}=={z:record[z] for z in ("name","units","aperture")}
        assert [p["sha256"] for p in prev["photos"]]==hs[1:]
        for u,v in zip(photos,prev["photos"]):
            for r in ("K","w2c"):np.testing.assert_allclose(u[r],v[r],rtol=0,atol=1.e-6)
        if not dst.exists():shutil.copyfile(original,dst)
        assert sha(dst)==sha(original)
    name,trip,meta=read_inputs(dst)
    assert name==f"scan{n}" and meta["rgb"]==hs[1:] and len(trip[2])==3
    result=dict(scan=n,views=list(VIEWS),camera=hs[0],rgb=hs[1:],manifest=sha(dst))
    put(SRC/f"scan{n}.checks.json",result)
    print("K15_SOURCE",n,sha(dst),flush=True)
def setup(n):
    assert GPU in PART and n in PART[GPU]
    src=SRC/f"scan{n}.json";assert sha(src)==read(SRC/f"scan{n}.checks.json")["manifest"]
def worker(a):
    from . import r46_kclock as Z
    setup(a.scan)
    assert a.tag==f"{TAG}-{a.scan}-c1" and a.warm==0
    assert Z.D.identity()==read(PLAN)["k5"]
    assert Z.GPU==GPU and Z.torch.cuda.get_device_name().startswith("NVIDIA A100")
    original=Z.C.folder
    def mapped(key,*args,**kw):
        return IN if key=="R41" else original(key,*args,**kw)
    Z.BASE=OUT;Z.LOG=safe(OUT/a.tag)
    assert Z.LOG.is_dir() and not (Z.LOG/"cold").exists()
    a.arm="Native";a.front=False
    with ExitStack() as ctx:
        for module in (Z.C,Z.cal,Z.native):ctx.enter_context(patch.object(module,"DEV",ALL))
        for module in (Z.C,Z.cal):ctx.enter_context(patch.object(module,"folder",mapped))
        for attr,what in (("LAB",OUT),("SCRIPT",Z.HERE),("ktime",Z.measured),("stamp",Z.record)):
            ctx.enter_context(patch.object(Z.C,attr,what))
        Z.C.run(a)
    Z.rec.put(Z.LOG/"identity.json",Z.verify())
def once(n,pin):
    setup(n)
    launch=subprocess.Popen
    def capture(cmd,*args,**kw):
        if isinstance(cmd,list) and "experiments.r46_kclock" in cmd:
            assert cmd[1:5]==["-B","-u","-m","experiments.r46_kclock"] and int(cmd[5])==n
            cmd=cmd[:4]+["experiments.r46_fifteen","worker","--pin",pin]+cmd[5:]
        return launch(cmd,*args,**kw)
    with patch.object(W,"PART",PART),patch.object(W,"BASE",OUT),patch.object(W.subprocess,"Popen",capture):
        W.run(TAG,n,1)
def inspect(n):
    assert n in ALL
    with patch.object(W,"PART",PART),patch.object(W,"BASE",OUT):
        d=W.folder(TAG,n,1);r=W.recheck(d)
    a=read(d/"cold/verified.json");m=read(d/"cold/products/complete.json");q=a["request"];b=a["result"]
    assert b["profile"]==q["config"]==read(PLAN)["k5"] and q["weights"]==read(PLAN)["weights"]
    assert q["scan"]==n and q["seed"]==601 and q["input"]==sha(SRC/f"scan{n}.json")
    assert q["source"]==read(PLAN)["commit"] and q["device"]==r["request"]["gpu"]
    assert read(d/"cold/products/triplet.json")==dict(read(SRC/f"scan{n}.json"),aperture="rectified")
    assert m["video"]==0 and m["field"]["count"]==1016064 and m["field"]["degree"]==3
    assert b["mesh"]==sha(d/"cold/products/surface.ply") and b["model"]==sha(d/"cold/products/field.json")
    return dict(scan=n,monitor=sha(d/"monitor.json"),mesh=b["mesh"],model=b["model"],input=q["input"],
        bytes=b["model_bytes"],mesh_bytes=b["mesh_bytes"],vertices=b["vertices"],seconds=a["elapsed"],
        peak=b["peak_b"],peak_mib=r["peak"],geometry=b["geometry"],gpu=q["device"],field=a["events"]["field"]["elapsed"])
def seal(pin):
    report={str(n):inspect(n) for n in ALL}
    put(OUT/"sealed.json",dict(plan=pin,trials=report))
    print("K15_SEAL",len(ALL),sha(OUT/"sealed.json"),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("plan","preflight","run","worker","fetch","seal"))
    p.add_argument("scan",nargs="?",type=int,choices=ALL);p.add_argument("tag",nargs="?")
    p.add_argument("--warm",type=int);p.add_argument("--start",type=float);p.add_argument("--pin")
    a=p.parse_args()
    if a.action=="plan":return freeze()
    if a.action=="preflight":
        assert GPU=="" and read(PLAN)==fixed() and not (OUT/"sealed.json").exists()
        for n in DEV+SIX:prepare(n)
        return
    if a.action=="worker":
        assert sha(PLAN)==a.pin
        return worker(a)
    guard(a.pin)
    if a.action=="seal":return seal(a.pin)
    if a.action=="fetch":
        assert GPU==""
        for n in NEW:prepare(n)
        return
    assert GPU in PART and a.action=="run"
    for n in PART[GPU]:
        f=SRC/f"scan{n}.checks.json"
        for _ in range(450):
            if f.exists():break
            time.sleep(2)
        assert f.exists(),n
        once(n,a.pin)
        print("K15_DONE",n,inspect(n)["monitor"],flush=True)
if __name__=="__main__":main()
