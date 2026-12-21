"""46P. Stage only the three calibrated, full resolution K5 photographs. No score bank is read."""
from pathlib import Path
import json,hashlib,struct,os,sys,time,argparse
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from . import r43_record as rec
ROOT=rec.ROOT
W=rec.base(46)
SRC=rec.checked(W/"external/dp-gs-dc1ce835")
HOME=rec.checked(W/"results/46P-dpgs")
CODE="dc1ce835ea3c6bb7887333c50df7a13497a45c09"
TREE="32946bf14a02f591e15922f70a46494f687ca1910b9b556fe25a733b36e54a87"
K5=rec.checked(W/"results/46K5-rebuild")
SIX=(55,63,65,69,83,97)
IDS=(22,25,28)
LOCK=["f8b05dde2448cf2f1cfab085223b98cd4f5ad407fbd55bc5333e14deceb8a514","d0ae87ac6de27cc0d0b600da7a6055eb8764f4f8fc668f9814f523759265d414"]
READ={"55":"d5ee807c3161acac713e24ff39b6bdd18c94e93916a25dd56a624b69a4215118","63":"78769496b12dc5868326b08729b195214285b51a6477f727f60233fbf372a9a2","65":"09d4bb0a3b08a6516c30d21d85bc728158755bf6969a545b9febcab7989d7a35","69":"5f379e9727dc2e49b71b76719b863e165333f764a7fc7e8aaad38dd06d6ddb3c","83":"552631104cb094c6327587ea35c62301fe642ce3e441233208bd515bc6bb39e1","97":"386aff914d494482c07ef42e7df15434a2d527e134acf7f4f89c4d5de9ae72cc"}
S2=rec.checked(ROOT/"sparse-round2/job-911430")
PREFIX="MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
MAST=rec.checked(ROOT/"sparse-e1-20261208/models"/(PREFIX+".pth"))
RET=rec.checked(S2/"models"/(PREFIX+"_retrieval_trainingfree.pth"))
BOOK=rec.checked(S2/"models"/(PREFIX+"_retrieval_codebook.pkl"))
MET=rec.checked(W/"models/dp46/metric_depth_vit_large_800k.pth")
WEIGHTS={MAST:"e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2",
 RET:"000a324f06f9369ab3e32d03dd4b8a838d48e98e3f3bf9d7dd034dce1bfd4c50",
 BOOK:"700af9e31ad0ca6159955dc80b4fd6e14234780b52f5c91884f6553991933c1a",
 MET:"15328ffc42b528b95f188687418f6f03b3f123eb34ccdbd686c112abbea6d972"}
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def external(full=False):
    assert __debug__ and Path(os.environ["DP"])==SRC and Path(os.environ["DPR"])==HOME
    m=rec.read(HOME/"dp-source.json",TREE);assert len(m)==2068
    if full:
        assert set(str(p.relative_to(SRC)) for p in SRC.rglob("*") if p.is_file())=={a for a,h in m}
        for name,h in m:
            p=rec.checked(SRC/name);assert SRC in p.parents
            b=p.read_bytes();assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==h
        for p,h in WEIGHTS.items():rec.match(p,h)
    return dict(tree=TREE,commit=CODE,weights={p.name:h for p,h in WEIGHTS.items()})
def scene(n):
    assert n in SIX
    return rec.checked(HOME/"sources"/f"scan{n}")
def original(n,verify=True):
    assert n in SIX
    g=SIX.index(n)%2
    f=K5/"build1/lock"/str(g)
    q=rec.read(f/"verified.json",LOCK[g])["request"]
    assert rec.verify(f)["request"]==q and q["tag"]=="build1" and q["device"]==str(g)
    assert q["source"]=="14258018dc826a336e88c785137790626fc0b2d8"
    u=q["models"][str(n)]["Native"];d=K5/f"build1-{n}-c1"
    assert u["scan"]==n and u["tag"]=="build1" and u["gpu"]==str(g)
    mon=rec.read(d/"monitor.json",u["monitor"])
    assert mon["exclusive"] and mon["errors"]==0 and mon["request"]["cold"]==1
    p=d/"cold/products"
    if verify:
        for key,v in u["files"].items():
            file=rec.match(p/key,v["sha"]);assert file.stat().st_size==v["bytes"]
        status=rec.read(p/"complete.json")
        assert status["video"]==0 and status["field"]["degree"]==3
        assert status["mesh"]["sha"]==u["files"]["surface.ply"]["sha"]
    a=rec.read(p/"triplet.json",u["files"]["triplet.json"]["sha"])
    assert a["units"]=="m" and a["aperture"]=="rectified" and a["name"]==f"scan{n}" and len(a["photos"])==3
    return a,u,p
def calibrated(n,verify=True):
    doc,u,p=original(n,verify)
    X=S2/f"e2/data/scan{n}";ka=[];ex=[];cams=[];photos=[];errors=[]
    with np.load(rec.checked(X/"cameras.npz"),allow_pickle=False) as cal:
        scales=[cal["scale_mat_"+str(idx)].astype("f8") for idx in IDS]
        world=[cal["world_mat_"+str(idx)] for idx in IDS]
    a=scales[0]
    assert all(np.allclose(x,a,atol=1.e-6,rtol=0) for x in scales)
    unit=float(a[0,0])/1000.;origin=a[:3,3]/1000.
    assert np.array_equal(a[:3,:3],np.eye(3)*a[0,0]) and unit>0 and list(a[3])==[0.,0.,0.,1.]
    for idx,x,P in zip(IDS,doc["photos"],world):
        K=np.array(x["K"],"f8");E=np.asarray(x["w2c"],"f8")
        assert E.shape==(4,4) and K.shape==(3,3)
        img=rec.checked(X/f"image/{idx:06d}.png");assert str(img)==x["file"]
        rec.match(img,x["sha256"]);b=cv2.imread(str(img),cv2.IMREAD_UNCHANGED)
        assert b.shape==(1200,1600,3) and b.dtype==np.uint8
        H,R,C,*_=cv2.decomposeProjectionMatrix(P[:3,:4]);H=H/H[2,2]
        assert np.max(np.abs(H-K))<.002 and abs(E[:3,:3]-R).max()<2.e-6
        c=np.linalg.inv(E)[:3,3];assert abs(c-C[:3,0]/C[3,0]/1000.).max()<2.e-6
        F=E.copy();F[:3,3]=(E[:3,:3]@origin+E[:3,3])/unit
        # Same calibrated cameras in the unit frame expected by the author mesh converter.
        assert abs(np.linalg.inv(F)[:3,3]*unit+origin-c).max()<1.e-8
        pts=np.array([[0,0,0],[.1,.1,-.15],[-.3,.2,.3]])
        def project(X,e):
            h=(X@e[:3,:3].T+e[:3,3])@K.T
            return h[:,:2]/h[:,2:]
        err=float(abs(project(pts,F)-project(pts*unit+origin,E)).max())
        assert err<1.e-7
        ka.append(K);ex.append(E);cams.append(F);photos.append(img);errors.append(err)
    out=dict(scan=n,inputs=list(IDS),K=np.stack(ka).tolist(),E=np.stack(ex).tolist(),unitE=np.stack(cams).tolist(),
          unit=unit,origin=origin.tolist(),pixel=max(errors),reference=u["files"]["triplet.json"]["sha"],
          images={x.name:rec.sha(x) for x in photos},field=u["files"]["field.json"]["sha"],mesh=u["files"]["surface.ply"]["sha"])
    return out,photos
def stage(n):
    z,photos=calibrated(n);d=scene(n);k=np.asarray(z["K"]);e=np.asarray(z["unitE"])
    # OpenCV centre convention in K. The COLMAP boundary convention has (+0.5,+0.5).
    cams=bytearray(struct.pack("<Q",3));imgs=bytearray(struct.pack("<Q",3))
    files=[]
    for i,(f,K,E) in enumerate(zip(photos,k,e),1):
        c=Rotation.from_matrix(E[:3,:3]).as_quat()[[3,0,1,2]]
        cams+=struct.pack("<iiQQdddd",i,1,1600,1200,K[0,0],K[1,1],K[0,2]+.5,K[1,2]+.5)
        imgs+=struct.pack("<idddddddi",i,*c,*E[:3,3],i)+f.name.encode()+b"\0"+struct.pack("<Q",0)
        dest=d/"images"/f.name
        with rec.produce(dest) as o:o.write(f.read_bytes())
        rec.match(dest,z["images"][f.name]);files.append(dest)
    ss=d/"sparse/0"
    for name,b in (("cameras.bin",cams),("images.bin",imgs),("points3D.bin",struct.pack("<Q",0))):
        with rec.produce(ss/name) as out:out.write(b)
        files.append(ss/name)
    assert set(u.name for u in (d/"images").iterdir())==set(z["images"])
    sys.path.insert(0,str(SRC/"mast3r"))
    from colmap.read_write_model import read_cameras_binary,read_images_binary,qvec2rotmat
    kk=read_cameras_binary(str(ss/"cameras.bin"));ee=read_images_binary(str(ss/"images.bin"))
    assert len(kk)==len(ee)==3
    for j,(u,x,y) in enumerate(zip(photos,k,e),1):
        assert kk[j].model=="PINHOLE" and ee[j].name==u.name and ee[j].camera_id==j
        assert np.allclose(kk[j].params,[x[0,0],x[1,1],x[0,2]+.5,x[1,2]+.5],atol=0,rtol=0)
        assert abs(qvec2rotmat(ee[j].qvec)-y[:3,:3]).max()<2.e-6 and np.array_equal(ee[j].tvec,y[:3,3])
    rec.put(d/"mapping.json",z);files.append(d/"mapping.json")
    q=dict(scan=n,locked=LOCK[SIX.index(n)%2],source=z["reference"],external=external(),code=rec.sha(Path(__file__)))
    rec.seal(d,q,files);rec.verify(d,q)
    h=rec.sha(d/"verified.json")
    print("DP_SOURCE",n,h,z["unit"],z["pixel"],flush=True)
    return h
def sealed(n):
    t=HOME/"source-lock";d=scene(n)
    q=rec.verify(t)["request"]
    assert q["external"]==external() and set(q["scenes"])==set(map(str,SIX))
    assert q["code"]==rec.sha(Path(__file__))
    rec.match(d/"verified.json",q["scenes"][str(n)])
    x=rec.verify(d);a=rec.read(d/"mapping.json")
    assert x["request"]["scan"]==n and x["request"]["source"]==a["reference"]
    assert sorted(p.name for p in (d/"images").iterdir())==sorted(a["images"])
    return d,a,q["scenes"][str(n)]
if __name__=="__main__":
    assert __debug__;cv2.setNumThreads(1)
    origin=external(True);print("DP_ASSETS",TREE,flush=True)
    states={str(n):stage(n) for n in SIX}
    t=HOME/"source-lock";q=dict(scenes=states,external=origin,code=rec.sha(Path(__file__)))
    rec.put(t/"request.json",q)
    rec.seal(t,q,[t/"request.json"])
    for n in SIX:sealed(n)
    print("DP_SIX",rec.sha(t/"verified.json"),flush=True)
