"""46Q. Verify author commands, restrict the scene list, dispatch original programs with no hooks."""
import sys,os,time,hashlib,subprocess,ast,shlex,re,math,json,argparse,platform
from pathlib import Path
from types import SimpleNamespace
ROOT=Path("/UNICOMFS/sysu_xdliang_5/VRLab")
BASE=ROOT/"sparse-round46/job-18193332"
DP=BASE/"external/dp-gs-dc1ce835"
HOME=BASE/"results/46Q-author"
DATA=HOME/"release/small_overlap"
GT=ROOT/"sparse-round2/job-911430/eval-dtu"
QA=BASE/"cache/46Q"
CODE="dc1ce835ea3c6bb7887333c50df7a13497a45c09"
INPUT="f9da241012556a0ab0706c1cd1110bb2339ed1d32a81b79d2fedba70f11c628a"
SIX=(55,63,65,69,83,97)
CLOUD=(456994,399891,430202,431453,385325,416151)
ARG="mast3r_sfm"
TRAIN="scripts/run_dtu_sparse_parallel.py"
EVAL="scripts/run_dtu_eval.py"
SCRIPTS=(TRAIN,EVAL,"train.py","render_and_mesh_extract.py","scripts/dtu_eval/evaluate_single_scene.py","scripts/dtu_eval/eval.py","scene/dataset_readers.py","scene/__init__.py","scene/gaussian_model.py","arguments/__init__.py","utils/mesh_utils.py")
def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as fp:
        for b in iter(lambda:fp.read(4<<20),b""):h.update(b)
    return h.hexdigest()
def write(f,x):
    assert HOME in f.parents and f.resolve()==f
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open("x") as t:json.dump(x,t,sort_keys=True,indent=1,allow_nan=False)
def paths(n,t):
    assert n in SIX and re.fullmatch("[A-Za-z][A-Za-z0-9]*",t)
    r=HOME/t;src=DATA/f"scan{n}";m=r/"output/DTU"/f"scan{n}_{ARG}_small_overlap"
    return r,src,m,m/"train/ours_10000",r/"receipt"/f"scan{n}"
def commands(n,t,g,srcroot=DP):
    assert g in ("0","1") and n in SIX
    r,s,m,y,d=paths(n,t);k=4 if n in (55,63,97) else 1
    cmds=[]
    # Capture only the shell strings from the pinned public launcher. It invokes no learning code.
    scope={"os":SimpleNamespace(path=os.path,system=cmds.append),"argparse":argparse,"print":lambda *a,**kw:None}
    items=ast.parse((srcroot/TRAIN).read_text()).body
    i=next(i for i,q in enumerate(items) if isinstance(q,ast.FunctionDef) and q.name=="train_block")
    pre=ast.Module(body=[z for z in items[:i+1] if not isinstance(z,(ast.Import,ast.ImportFrom))],type_ignores=[])
    old=sys.argv
    try:
        sys.argv=[TRAIN,"--data_path",str(DATA),"--data_type","small_overlap","--sfm_type",ARG,"--output_path",str(r/"output")]
        exec(compile(pre,TRAIN,"exec"),scope)
        assert n in scope["scenes"] and scope["train_block"](int(g),n)
    finally:sys.argv=old
    scope.update(DTU_DATA_ROOT=str(DATA.parent),Path_to_the_GT_DTU_point_clouds=str(GT))
    items=ast.parse((srcroot/EVAL).read_text()).body
    scope["scans"]=[n];scope["sfm_type"]=ARG
    ev=ast.Module(body=[a for a in items if not isinstance(a,(ast.Import,ast.ImportFrom)) and not (isinstance(a,ast.Assign) and a.targets[0].id in ("scans","sfm_type"))],type_ignores=[])
    exec(compile(ev,EVAL,"exec"),scope)
    train,mesh,evaluate=map(shlex.split,cmds)
    assert train==[f"CUDA_VISIBLE_DEVICES={g}","python","train.py","-s",str(s),"-m",str(m),"--dataset_name","DTU","--resolution","2","--iterations","10000","--sfm_type",ARG,"--opacity_decay","--depth_smooth_weight","0.03","--depth_propagation_iters","10"]
    assert mesh==[f"CUDA_VISIBLE_DEVICES={g}","python","render_and_mesh_extract.py","--model_path",str(m),"--dataset_name","DTU","--skip_test","--skip_train","--num_cluster",str(k),"--voxel_size","0.002"]
    assert evaluate[2]=="--input_mesh" and r/evaluate[3]==y/"fuse_post.ply"
    evaluate[3]=str(y/"fuse_post.ply")
    assert evaluate==["python","scripts/dtu_eval/evaluate_single_scene.py","--input_mesh",str(y/"fuse_post.ply"),"--scan_id",str(n),"--dataset_dir",str(DATA),"--DTU",str(GT),"--data_type","small_overlap"]
    return {"from_script":cmds,"train":train[1:],"mesh":mesh[1:],"evaluate":evaluate}
def inputs(n):
    l=HOME/"release-seal.json";assert sha(l)==INPUT
    q=json.loads(l.read_bytes());assert q["repo"]==CODE
    src=DATA/f"scan{n}"
    files={k:h for k,h in q["files"].items() if k.startswith(f"small_overlap/scan{n}/")};assert len(files)==18
    for k,(u,h,crc) in files.items():
        f=DATA.parent/k
        assert f.resolve(strict=True)==f and f.stat().st_size==u and sha(f)==h
    with (src/"mast3r/points.ply").open("rb") as f:
        assert int(re.search(b"element vertex ([0-9]+)",f.read(240)).group(1))==CLOUD[SIX.index(n)]
    return files
def source():
    tr=BASE/"results/46P-dpgs/dp-source.json"
    assert sha(tr)=="32946bf14a02f591e15922f70a46494f687ca1910b9b556fe25a733b36e54a87"
    tree=dict(json.loads(tr.read_bytes()));assert len(tree)==2068
    for name in SCRIPTS:
        f=DP/name;assert f.resolve(strict=True)==f
        b=f.read_bytes()
        assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==tree[name]
    return {k:sha(DP/k) for k in SCRIPTS}
def runpart(n,step,cmd,d,t):
    dest=d/(step+".log")
    assert dest.resolve()==dest and not dest.exists()
    print("AUTH_START",n,step,flush=True)
    start=time.monotonic();date=time.time()
    with dest.open("xb") as f:
        r=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,cwd=DP)
    result=dict(returncode=r.returncode,cmd=cmd,wall=time.monotonic()-start,log=sha(dest),start=date,stop=time.time())
    write(d/(step+".status.json"),result)
    print("AUTH_EXIT",n,step,r.returncode,round(result["wall"],2),flush=True)
    if r.returncode:raise RuntimeError((n,step,r.returncode))
    return dest
def runtime():
    import torch,torchvision,numpy as np,open3d,pytorch3d,cv2,sklearn,skimage,scipy,trimesh,shutil
    from pytorch3d.transforms import quaternion_to_matrix
    import simple_knn._C,diff_plane_rasterization._C,importlib.metadata as meta
    modules=[torch,torchvision,np,open3d,pytorch3d,cv2,sklearn,skimage,scipy,trimesh,simple_knn._C,diff_plane_rasterization._C]
    assert Path(sys.prefix)==QA/"runtime" and sys.version_info[:2]==(3,10)
    assert Path(shutil.which("python")).resolve()==Path(sys.executable).resolve()
    assert torch.version.cuda=="12.4" and torch.__version__=="2.4.1+cu124" and torchvision.__version__=="0.19.1+cu124"
    assert torch.allclose(quaternion_to_matrix(torch.tensor([[1.,0.,0.,0.]]))[0],torch.eye(3))
    origins={m.__name__:str(Path(m.__file__).resolve()) for m in modules}
    assert all(QA in Path(p).parents for p in origins.values())
    assert all("buildA" in str(m.__file__) for m in modules[-2:])
    actual={k:meta.version(k) for k in "torch torchvision numpy open3d scipy scikit-image scikit-learn opencv-python plyfile mediapy einops imageio tqdm trimesh matplotlib".split()}
    actual["pytorch3d"]=pytorch3d.__version__
    assert all(k+"=="+v in (DP/"requirements.txt").read_text().splitlines() for k,v in actual.items() if k not in {"torch","torchvision","scipy","matplotlib"})
    return dict(versions=actual,python=sys.version,origins=origins,extension={m.__name__:sha(Path(m.__file__)) for m in modules[-2:]},p3d=sha(Path(sys.modules[quaternion_to_matrix.__module__].__file__)),cuda=torch.version.cuda)
def plan(t):
    r=HOME/t
    assert __debug__ and ROOT in r.resolve().parents and r.resolve()==r
    env=runtime();info={}
    for j,n in enumerate(SIX):
        g=str(j%2);info[str(n)]=dict(gpu=g,cmd=commands(n,t,g),source=inputs(n))
    q=dict(tag=t,commit=CODE,inputs=INPUT,script=sha(Path(__file__)),source=source(),runtime=env,plans=info)
    f=r/"plan.json"
    if not f.exists():write(f,q)
    assert json.loads(f.read_bytes())==q
    print("AUTH_PLAN",len(info),sha(f),flush=True)
def pcdata(f,mesh=False):
    from plyfile import PlyData
    import numpy as np
    assert f.resolve(strict=True)==f and HOME in f.parents and f.is_file() and f.stat().st_size>0
    p=PlyData.read(str(f));v=p["vertex"].data;count=len(v)
    assert count>0 and all(k in v.dtype.names for k in ["x","y","z"])
    for k in v.dtype.names:
        if v[k].dtype.kind in "fc":assert np.isfinite(v[k]).all(),(f,k)
    out={"sha":sha(f),"bytes":f.stat().st_size,"vertices":count,"fields":list(v.dtype.names)}
    if mesh:
        assert len(p["face"].data)>0
        out["faces"]=len(p["face"].data)
    return out
def begin(n,t,g,h):
    assert __debug__ and g==os.environ["CUDA_VISIBLE_DEVICES"] and os.environ.get("PYTHONHASHSEED") is None
    r,s,m,y,d=paths(n,t)
    assert r.resolve()==r and HOME in r.parents and sha(r/"plan.json")==h
    p=json.loads((r/"plan.json").read_bytes())
    assert p["tag"]==t and p["source"]==source() and p["commit"]==CODE and p["script"]==sha(Path(__file__))
    assert p["inputs"]==INPUT and p["plans"][str(n)]==dict(gpu=g,cmd=commands(n,t,g),source=inputs(n))
    assert p["runtime"]==runtime()
    return p["plans"][str(n)]["cmd"]
def fit(n,t,g,h):
    cmd=begin(n,t,g,h);r,s,m,y,d=paths(n,t)
    assert not m.exists() and not d.exists()
    write(d/"fit.request.json",dict(scan=n,gpu=g,plan=h))
    log=runpart(n,"train",cmd["train"],d,t)
    data=log.read_bytes().decode("utf8","replace")
    assert "Training complete." in data and "[ITER 10000] Saving Gaussians" in data
    assert sha(m/"input.ply")==sha(s/"mast3r/points.ply")
    assert (m/"input.ply").read_bytes()==(s/"mast3r/points.ply").read_bytes()
    cloud=pcdata(m/"point_cloud/iteration_10000/point_cloud.ply")
    cameras=json.loads((m/"cameras.json").read_bytes())
    assert len(cameras)==3
    # Report all observed numeric exceptions. Never modify the optimizer or clear a logged anomaly.
    bad=re.findall(r"(?i)(?:Loss|depth_prop|gt_normal|depth_smooth)=[+-]?(?:nan|inf)",data)
    entry=dict(scan=n,plan=h,initial=sha(m/"input.ply"),count=CLOUD[SIX.index(n)],point=cloud,
               cameras=cameras,numeric=len(bad),first=bad[:5],status=sha(d/"train.status.json"),cfg=sha(m/"cfg_args"))
    write(d/"trained.json",entry)
    print("AUTH_TRAINED",n,cloud["vertices"],len(bad),entry["initial"],flush=True)
    extract(n,t,g,h,cmd)
def extract(n,t,g,h,cmd):
    r,s,m,y,d=paths(n,t);q=json.loads((d/"trained.json").read_text())
    assert q["plan"]==h and q["scan"]==n and sha(m/"point_cloud/iteration_10000/point_cloud.ply")==q["point"]["sha"]
    assert not (y/"fuse_post.ply").exists()
    log=runpart(n,"mesh",cmd["mesh"],d,t)
    assert "Loading trained model at iteration 10000" in log.read_text(errors="replace")
    a=pcdata(y/"fuse.ply",True);b=pcdata(y/"fuse_post.ply",True)
    inputs(n)
    write(d/"mesh.json",dict(scan=n,trained=sha(d/"trained.json"),plan=h,pre=a,post=b,status=sha(d/"mesh.status.json")))
    print("AUTH_MESH",n,b["vertices"],b["faces"],sha(d/"mesh.json"),flush=True)
def evaluate(n,t,g,h):
    cmd=begin(n,t,g,h);r,s,m,y,d=paths(n,t)
    j=json.loads((d/"mesh.json").read_bytes())
    assert j["scan"]==n and j["plan"]==h and j["post"]["sha"]==sha(y/"fuse_post.ply")
    assert not (y/"results.json").exists() and not (y/"culled_mesh.ply").exists()
    truth={f:sha(GT/f) for f in (f"ObsMask/ObsMask{n}_10.mat",f"ObsMask/Plane{n}.mat",f"Points/stl/stl{n:03d}_total.ply")}
    write(d/"gt.json",truth)
    log=runpart(n,"evaluate",cmd["evaluate"],d,t)
    assert "Traceback (most recent call last)" not in log.read_text(errors="replace")
    b=pcdata(y/"culled_mesh.ply",True)
    scores=json.loads((y/"results.json").read_bytes())
    assert set(scores)=={"mean_d2s","mean_s2d","overall"} and all(math.isfinite(x) and 0<=x<=20 for x in scores.values())
    assert abs(scores["overall"]-(scores["mean_d2s"]+scores["mean_s2d"])*.5)<1.e-10
    v={f.name:sha(f) for f in y.glob("vis_*.ply")};assert len(v)==2
    files={k:sha(d/k) for k in ("gt.json","mesh.json","trained.json","train.status.json","mesh.status.json","evaluate.status.json","fit.request.json")}
    q=json.loads((d/"trained.json").read_bytes())
    assert j["trained"]==files["trained.json"] and j["post"]["sha"]==sha(y/"fuse_post.ply")
    for key in ("train","mesh","evaluate"):
        assert sha(d/(key+".log"))==json.loads((d/(key+".status.json")).read_text())["log"]
    inputs(n)
    v=dict(scan=n,plan=h,metrics=scores,world=b,files=files,vis=v,results=sha(y/"results.json"),numeric=q["numeric"])
    write(d/"evaluated.json",v)
    print("AUTH_RESULT",n,scores["mean_d2s"],scores["mean_s2d"],scores["overall"],q["numeric"],sha(d/"evaluated.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("action",choices=["plan","fit","mesh","eval"]);a.add_argument("--scan",type=int,choices=SIX)
    a.add_argument("--tag",default="native1");a.add_argument("--plan")
    u=a.parse_args()
    assert __debug__ and re.fullmatch("[a-zA-Z0-9]+",u.tag)
    if u.action=="plan":plan(u.tag)
    else:
        n=u.scan;t=u.tag;g=str(SIX.index(n)%2);h=u.plan
        if u.action=="fit":fit(n,t,g,h)
        elif u.action=="mesh":extract(n,t,g,h,begin(n,t,g,h))
        else:evaluate(n,t,g,h)
