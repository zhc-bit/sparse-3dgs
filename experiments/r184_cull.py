"""DTU 3-view FatesGS author evaluation on sealed R184 meshes only.
With VRLab job environment, PYTHONPATH=cull184a/pin:FatesGS/eval/eval_dtu:...,
python -Bu r184_cull.py all. No image or mask enters the reconstruction.
"""
import concurrent.futures as cf
import csv, functools, hashlib, json, math, multiprocessing as mp, os, shutil
import subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

R=Path(os.environ["R"])
J=Path(os.environ["J"])
V=Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab")
assert __debug__ and R==V/"final-31184735" and J==V/"r173-2915348" and R.resolve()==R and J.resolve()==J
Q=R/"cull184a"
T=R/"cull184full"
assert T==T.resolve() and Q==Q.resolve() and R in Path(__file__).resolve().parents
T.mkdir(exist_ok=True)
P=R/"FatesGS/eval/eval_dtu"
IDS=[22,25,28]
HASHES={
 "scan24/mask/022.png": "907f2f5f400fe2c0d04259544b237af0855385e2338a4bade4cd3180eae8c436",
 "scan24/mask/025.png": "d0736537bdd2f1bd3be0519d45f91fd37b7a1961fefd45198b4a7c548eb209ff",
 "scan24/mask/028.png": "026124e194423a18e604727b877fed751c43be251cb67d93669a9b94080eabd6",
 "scan37/mask/022.png": "6489823f7200935384597dfeef8569ffd6cef5b02c5c479f0c7df4e61dbd51b1",
 "scan37/mask/025.png": "2d77de24726ca2ef04eb59287545a7dde066c25a3bdc207dbd64a4514a92eda3",
 "scan37/mask/028.png": "f8d75b5ae0571876933c779ef454d802df0f67593f48bd1da2cf524e5f6b89b4",
 "scan40/mask/022.png": "d0531bc04d4081a13de56a7740ca40fccfe241bbb1e84d39498239e4dab1a97b",
 "scan40/mask/025.png": "05a397bdbc177593e3c85630724a925470586da21a14d9f0a7ca9f58da2c05dc",
 "scan40/mask/028.png": "bf65e8a121cb6a6fc476ed4fc39f347ebf817d7b5ff666a9467092c6db75b279",
 "scan55/mask/022.png": "3635ac5cfb6e647d81bd302d50eac418713bc41f1a7c9efb694ae5024b9c0245",
 "scan55/mask/025.png": "d13e40291bfc7ee75885e41d3d554d21077223b98cf5ebdbfd8bf2c0df2ba1a2",
 "scan55/mask/028.png": "4b3fc92d1ff766306c9c4404ead38b2a54ee7adfab24cb27977f66ac78ff0940",
 "scan63/mask/022.png": "467df702e46cfcac8806ab2e6badaaa4ef61b342d3b4e9a5809b52ebe9b5c4d9",
 "scan63/mask/025.png": "b8264a4fe8a3d5bde8563db551d8eadb90b038c9ece51fc2d60ac79cc553606d",
 "scan63/mask/028.png": "046d5fc224b16c3766240e61a4c61a6417052159a39b4bac26d7207ed11a241a",
 "scan65/mask/022.png": "31199e4a6780712a8c0d033cd35c69e386581d7b171dcf533c26f8e43551358a",
 "scan65/mask/025.png": "9e69770b5a9372ee717cc72723c152e7107fe50549b631b42b76fb3f8c356d0a",
 "scan65/mask/028.png": "41985ac3bdfc5182644b077145049feee0af0e1be7e58733113beea3e66a1e0e",
 "scan69/mask/022.png": "a047a4da1a31ff4cd6a00f93b405944dd4b63f23403bb343b3db73a1906f4a22",
 "scan69/mask/025.png": "e9b704f70b7b5a1849f41e78b1311ccde7f1e8cd56d7eb2b7ebf9d2c76f2bc7b",
 "scan69/mask/028.png": "e199deaca9ebbf0697c75c6669cdfb4338cf9f3a3ab5ec0a9e2020fa65a3033b",
 "scan83/mask/022.png": "a139e3e9786238f30bc91113bc3d6e44184cc6435a88e43e0b1dcf69c4a598e7",
 "scan83/mask/025.png": "44216446ab0dc6a7f959ceb02b5d0a49cf668d7c1b85d358421837e9ec785608",
 "scan83/mask/028.png": "d2e523a33486cc9528446f804c0d6c280dba6079f9d41889cd3de1e12d9bc698",
 "scan97/mask/022.png": "2cb7c430dbdce13483198e961f11f252fd18755e9b1e36c143a15e15dae72bf8",
 "scan97/mask/025.png": "cea3e98687fdfc0c092efe74eb30c9ea8c4d568b91b61df967a3d2e499d07b22",
 "scan97/mask/028.png": "ca0efff2017c3d239d278b64f7041f2d3cf2b90734dad82d3363cd7d8cf9c2d3",
 "scan105/mask/022.png": "6eb9f22a007fe358b3bf4672596a3c568785e5c5cfde161f2c832cdc481802c2",
 "scan105/mask/025.png": "3a8e2957b164ccac2fb5a11a602e7eaa4651e52418cb07e9dd621f5ea07065c9",
 "scan105/mask/028.png": "329a1d613dde5aacdff70ca8672e83337cc805b3fec1fd12a03bb811929daad7",
 "scan106/mask/022.png": "57e2acc4c1cdaf7631741fee114531382ad6b7343768ec142effb7f11d961b4f",
 "scan106/mask/025.png": "af6b17227be9ca8498f65a49b39b83e70b48606e4114cded849d9fb2e07815c4",
 "scan106/mask/028.png": "bbb95ac08bc60e301aac3631dc6ef5c010df271b3e488b9394c5729db4c490ba",
 "scan110/mask/022.png": "a07b70bd19090651473dfe2e8ec0098aebb10ed7252294da01ff790a5cfdd17f",
 "scan110/mask/025.png": "062de705d82bf2d9e3bc88986b89ff2ec39325df7d370265fac9c446bc81e8d2",
 "scan110/mask/028.png": "bd43411ddd0e82144b6b0e33b5b94ce679051a3d3395e325d31f23557010d3cd",
 "scan114/mask/022.png": "d2b2d280e9c337c168c349db73c1f36e6e2f25ded8d4c6bf1a37b16d3efb523a",
 "scan114/mask/025.png": "1730bbcbb9d107ceb6cef88c1f593d09b2bde2519be8b10c55481fa989615e70",
 "scan114/mask/028.png": "bb623e759f4a6e645f585bc5bf53b63ab7ebfff714f23df82e6acc8ffa03932f",
 "scan118/mask/022.png": "cad9b4b9c022302ae54a6c1a6c99d2f7e57c7691db3de96d4a378147735a0fee",
 "scan118/mask/025.png": "8531eb1a004bddc3b3e5b4cbeaa3695ec3a56103e01fa0888ffa1c61fe827edf",
 "scan118/mask/028.png": "a704f8149456abbdf5d3a928caf30f581a8e79de94446ded127a025e8af15ab4",
 "scan122/mask/022.png": "7280049d96c0922385c99f7241968f4581aba922df539e2c81508e20aba5580e",
 "scan122/mask/025.png": "d8d9cc65862a02b0da05f477ea803b2747543cbbe3e9720cdb784f45f8b91feb",
 "scan122/mask/028.png": "255e189136dd0c6561fee4e49df72a57529f398f2a90cb7fc609d37108a875db"
}
N=[24,37,40,55,63,65,69,83,97,105,106,110,114,118,122]
def sha(p):
    assert p.resolve()==p and V in p.parents
    return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):
    if p.exists():
        assert json.loads(p.read_text())==x
        return
    tmp=p.with_suffix(".draft")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    os.replace(tmp,p)

s=R/"reports184/full15-1798728406494414301/summary.json"
assert sha(s).startswith("8f98a932a8e943f4bfe16")
batch=json.loads(s.read_bytes())
assert batch["full15"] and batch["scans"]==N
refs={q["scan"]:q["receipt_row"]["mesh"] for q in batch["rows"]}
def mesh(n):
    p=R/f"full{n}/train/ours_15000/fuse_post.ply"
    assert sha(p)==refs[n]
    return p
def mask(k):
    out=T/k
    assert out==out.resolve()
    out.parent.mkdir(exist_ok=True,parents=True)
    if not out.exists():
        if (Q/k).exists():
            assert sha(Q/k)==HASHES[k]
            os.link(Q/k,out)
        else:
            tmp=out.with_suffix(".part")
            for host in ("hf-mirror.com","hf-mirror.net","hf-mirror.com"):
                url="https://"+host+"/datasets/turandai/gaussian-surfels-dtu/resolve/70ec15cd824556d17493e1c18e7e6c8b79f3ad94/"+k
                a=subprocess.run(["curl","-q","-fsSL","--max-time","24","--connect-timeout","8","--max-filesize","1000000","-o",str(tmp),url])
                if a.returncode==0 and sha(tmp)==HASHES[k]:
                    os.replace(tmp,out)
                    break
    assert sha(out)==HASHES[k],k
    print("MASK",k,HASHES[k],flush=True)

def modules():
    import cv2, numpy as np, dtu_eval as d, eval as e
    assert d.eval_scene is e.eval_scene and d.trimesh.__version__=="3.23.5"
    assert Path(d.__file__)==P/"dtu_eval.py" and Path(e.__file__)==P/"eval.py"
    assert sha(Path(d.__file__)).startswith("ba45cb0a62b22c4356") and sha(Path(e.__file__)).startswith("ad2900c3ad5962de3")
    cv2.setNumThreads(1)
    d.torch.set_num_threads(2)
    return np,cv2,d,e
def make(n,mods):
    np,cv,d,e=mods
    root=T/f"scan{n}"
    src=J/f"data/small_overlap/scan{n}"
    f=mesh(n)
    a=np.load(src/"cameras.npz",allow_pickle=False)
    keys={key+str(i):a[key+str(v)] for i,v in enumerate(IDS) for key in ("world_mat_","scale_mat_")}
    assert len(list((root/"mask").glob("*.png")))==3
    masks=[]
    for v in IDS:
        m=root/f"mask/{v:03d}.png"
        fg=cv.imread(str(m),cv.IMREAD_COLOR)[:,:,0]
        alpha=cv.imread(str(src/f"images/{v:04d}.png"),-1)[:,:,3]
        assert fg.shape==(1200,1600) and 0<fg.mean()<255
        match=np.mean((fg[38:,46:]>0)==(alpha>0))
        assert match==1.,(v,n,match)
        masks.append(sha(m))
    out=root/"culled_mesh.ply"
    meta=root/"cull.json"
    if not meta.exists():
        np.savez(root/"cameras.npz",**keys)
        d.cull_scan(str(f),str(out),IDS,str(root))
        before=len(d.trimesh.load(f).faces)
        after=len(d.trimesh.load(out).faces)
        assert 0<after<=before
        put(meta,dict(n=n,original=refs[n],culled=sha(out),source_K=sha(src/"cameras.npz"),K=sha(root/"cameras.npz"),mask=masks,views=IDS,faces=[before,after],code=sha(Path(d.__file__))))
    seal=json.loads(meta.read_bytes())
    assert seal["original"]==refs[n] and seal["mask"]==masks and sha(out)==seal["culled"]
    if n in (24,40):
        assert sha(Q/f"scan{n}/culled_mesh.ply")==sha(out)
    print("CULLED",n,seal["faces"],flush=True)
def score(n):
    np,cv,d,e=modules()
    root=T/f"scan{n}"
    info=json.loads((root/"cull.json").read_bytes())
    f=root/"culled_mesh.ply"
    assert sha(f)==info["culled"] and refs[n]==info["original"]
    a=NS(data=str(f),scan=n,mode="mesh",dataset_dir=str(J/"data/dtu_mesh_eval"),vis_out_dir=str(root),
         downsample_density=.2,patch_size=60,max_dist=20,visualize_threshold=10)
    rng=np.random.default_rng
    captured=[]
    # Read the two distance arrays when the upstream evaluator returns.
    def collect(frame,event,arg):
        if event=="return" and frame.f_code is e.eval_scene.__code__ and arg is not None:
            for key in ("dist_d2s","dist_s2d"):
                z=frame.f_locals[key].reshape(-1)
                captured.append([int(len(z)),int((z<1).sum()),int((z<5).sum()),float(z[z<20].mean())])
    with patch.object(mp,"Pool",functools.partial(mp.Pool,processes=2)),patch.object(np.random,"default_rng",lambda seed=None:rng(23 if seed is None else seed)),patch.object(e,"write_vis_pcd",lambda *args,**kwargs:None):
        sys.setprofile(collect)
        try:
            x,y,cd=map(float,e.eval_scene(a))
        finally:
            sys.setprofile(None)
    assert abs((x+y)/2-cd)<1e-9 and [r[3] for r in captured]==[x,y]
    if n in (24,40):
        assert abs(cd-json.loads((Q/f"scan{n}/culled_mesh/metrics.json").read_bytes())["CD"])<.00001
    def f1(i):
        p,r=[z[i]/z[0] for z in captured]
        return 200*p*r/(p+r) if p+r else 0.
    z=dict(n=n,A=x,C=y,CD=cd,F1=f1(1),F5=f1(2),counts=captured,params=vars(a),seed=23,workers=2,
           cull=sha(root/"cull.json"),evaluation=sha(Path(e.__file__)),trimesh=d.trimesh.__version__,driver=sha(Path(__file__)))
    put(root/"result.json",z)
    print("SCORE",n,cd,z["F1"],z["F5"],flush=True)

def report():
    rows=[]
    for n in N:
        root=T/f"scan{n}"
        if not (root/"result.json").exists():continue
        row=json.loads((root/"result.json").read_bytes())
        assert row["n"]==n and row["cull"]==sha(root/"cull.json") and row["driver"]==sha(Path(__file__))
        assert sha(root/"culled_mesh.ply")==json.loads((root/"cull.json").read_bytes())["culled"]
        rows.append(row)
        print(n,*(round(row[k],7) for k in ("CD","A","C","F1","F5")))
    assert len(rows)==15
    keys=["CD","A","C","F1","F5"]
    means={k:math.fsum(r[k] for r in rows)/15 for k in keys}
    put(T/"summary.json",dict(source=sha(s),results=rows,mean=means))
    with (T/"table.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["scan",*keys])
        for row in rows:w.writerow([row["n"],*[row[k] for k in keys]])
        w.writerow(["mean15",*[means[k] for k in keys]])
    print("FINAL",means,sha(T/"summary.json"))
def main():
    assert shutil.disk_usage(R).free>1100*10**6
    with cf.ThreadPoolExecutor(5) as pool:
        jobs=list(pool.map(mask,HASHES))
    todo=[n for n in N if not (T/f"scan{n}/result.json").exists()]
    failed=[]
    with cf.ThreadPoolExecutor(3) as pool:
        futures={}
        mods=modules()
        for n in todo:
            assert shutil.disk_usage(R).free>650*10**6
            try:make(n,mods)
            except Exception as exc:
                print("CULL_ERROR",n,repr(exc),flush=True)
                failed.append(n)
                continue
            dst=T/f"scan{n}/score-{time.time_ns()}.log"
            def one(v,path):
                with path.open("xb") as log:
                    return subprocess.call([sys.executable,"-Bu",__file__,str(v)],stdout=log,stderr=log,env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2"))
            futures[pool.submit(one,n,dst)]=n
        for f in cf.as_completed(futures):
            n=futures[f]
            if f.result():failed.append(n)
            print("DONE",n,f.result(),flush=True)
    print("INCOMPLETE",failed)
    report()
if __name__=="__main__":
    if sys.argv[1]=="all":main()
    elif sys.argv[1]=="report":report()
    else:score(int(sys.argv[1]))

