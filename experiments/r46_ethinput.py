"""46V1. Input-only ETH3D camera calibration and preparation. Never open depth or scan data."""
from . import r46_ethget as T,r43_record as rec,r46_ethcam as C
from pathlib import Path
import numpy as np,cv2,subprocess,sys,os,json,time,re,hashlib
from functools import lru_cache
ROOT=rec.checked(rec.base(46)/"results/46V1-eth/p1")
PINS={"pipes":{"jpg":"e2f81386e24dbefcd7090b02431e510b288f61df69591c04fb483056ad0f6ab6","depth":"12300888d47911d453727c439072ea1da309f307ed443a5c43abb53bdee6c628","scan_eval":"d900ecf9ab3bfda3dddbd78174f1ef90103aa8060d1f403253ad7c9e3dc54f4c","undistorted":"718981351c14e84759fcc73215e7251fce93d6e9ea1fe24f9e15f1028232c12c"}}
TOOL="0b58a64e71ebdf53751cd954cad1cc552c6a11ef51336bee6acafbdc54c28c1f"
def src(d):
    key=rec.checked(d/"verified.json")
    return rec.sha(key)
def here(scene):
    assert scene in PINS
    return rec.checked(ROOT/scene/"input")
@lru_cache(None)
def safe_archive(scene,kind):
    tool=rec.match(T.ROOT/"engineC/7zzs",TOOL)
    p=rec.match(T.loc(scene,kind),PINS[scene][kind])
    r=rec.read(p.with_suffix(".7z.receipt.json"))
    assert r["hash"]==PINS[scene][kind] and r["bytes"]==p.stat().st_size and r["url"]=="https://www.eth3d.net/data/"+p.name
    return tool,p
def extract(scene,kind,name,allowed=("jpg","undistorted")):
    assert scene in PINS and kind in allowed
    tool,p=safe_archive(scene,kind)
    assert all(re.fullmatch("[A-Za-z0-9_+-]+([.][a-zA-Z0-9]+)?",t) for t in name.split("/"))
    out=subprocess.check_output([tool,"x","-so","-bd","-bsp0","-mmt=2",p,scene+"/"+name],timeout=150)
    assert len(out)>50
    return out
def cameras(scene,kind,d):
    assert kind in ("jpg","undistorted")
    names=[]
    for f in ("cameras.txt","images.txt"):
        key="dslr_calibration_"+kind+"/"+f
        p=d/(kind+"_"+f)
        with rec.produce(p) as h:h.write(extract(scene,kind,key))
        names.append(p)
    cal=C.parse(names[0]);poses=C.poses(names[1],cal)
    return cal,poses,names
def rgb(scene,kind,name,hw):
    prefix="images/dslr_images"+("_undistorted" if kind=="undistorted" else "")
    buf=extract(scene,kind,prefix+"/"+name)
    b=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_UNCHANGED)
    assert b.shape==(*hw,3) and b.dtype==np.uint8
    return b,T.D(buf)
def choose(scene):
    tic=time.monotonic()
    d=here(scene);raw,e,p=cameras(scene,"jpg",d);cam,v,t=cameras(scene,"undistorted",d)
    assert set(v)==set(e) and raw["model"]=="THIN_PRISM_FISHEYE" and cam["model"]=="PINHOLE"
    err=max(float(abs(v[k]-e[k]).max()) for k in v);assert err<2.e-5,err
    sel=C.ranking(cam,v)
    if scene=="pipes":assert sel["source"]==[f"DSC_{i:04d}.JPG" for i in (634,635,636)]
    req=dict(normalization="one scene meter becomes choice.unit solver meters for unit, one solver meter for meter",scene=scene,raw=raw,camera=cam,choice=sel,delta=err,tool=TOOL,
        inputs={k:PINS[scene][k] for k in ("jpg","undistorted")},code={Path(m).name:rec.sha(Path(m)) for m in (__file__,T.__file__,C.__file__)})
    rec.put(d/"request.json",req)
    files=[d/"request.json",*p,*t];rows=[];photos=[]
    for i,name in enumerate(sel["source"]):
        rect,h0=rgb(scene,"undistorted",name,(cam["h"],cam["w"]))
        old,h1=rgb(scene,"jpg",name,(raw["h"],raw["w"]))
        key=cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY)[::12,::12].astype(float)
        gray=cv2.cvtColor(old,cv2.COLOR_BGR2GRAY).astype(np.float32)
        errors=[]
        for offset in (0.,-.5,.5):
            x,y,ok=C.mapgrid(cam,raw,cam["w"],cam["h"],12,offset)
            a=cv2.remap(gray,x.astype("f4"),y.astype("f4"),cv2.INTER_LINEAR)
            val=abs(a-key)[ok]
            errors.append(float(val.mean()))
            rows.append(dict(name=name,offset=offset,n=int(ok.sum()),ratio=float(ok.mean()),mean=errors[-1],
                p95=float(np.quantile(val,.95)),p99=float(np.quantile(val,.99)),rect=h0,raw=h1))
        assert errors[0]<min(errors[1:]) and errors[0]<2. and rows[-3]["ratio"]>.99,errors
        image=cv2.resize(rect,(1600,1200),interpolation=cv2.INTER_AREA)
        dst=d/f"src{i}.png";yes,encoded=cv2.imencode(".png",image,[cv2.IMWRITE_PNG_COMPRESSION,2]);assert yes
        with rec.produce(dst) as h:h.write(encoded)
        assert np.array_equal(cv2.imread(str(dst),cv2.IMREAD_UNCHANGED),image)
        files.append(dst);photos.append(dict(file=str(dst),sha256=rec.sha(dst),K=C.matrix(cam,1600,1200).tolist(),w2c=v[name].tolist()))
        print("ETH_ALIGN",name,*[round(m,5) for m in errors],flush=True)
    rec.table(d/"alignment.csv",rows);files.append(d/"alignment.csv")
    for variant,u in (("unit",sel["unit"]),("meter",1.)):
        q=dict(sel,unit=u)
        images=[dict(img,w2c=C.norm(np.array(img["w2c"]),q).tolist()) for img in photos]
        doc=dict(name=scene.replace("_","")+variant,aperture="rectified",units="m",photos=images)
        # Coordinates are in solver units. Manifest has the native K unit convention.
        j=d/(variant+".json");rec.put(j,doc);files.append(j)
        E=np.array([y["w2c"] for y in images]);cen=C.centers(E)
        assert np.linalg.norm(cen.mean(0))<1.e-7
        if variant=="unit":assert abs(np.median([np.linalg.norm(cen[a]-cen[b]) for a,b in [(0,1),(0,2),(1,2)]])-.383673)<1.e-7
    rec.seal(d,req,files,seconds=time.monotonic()-tic);rec.verify(d,req)
    print("ETH_INPUT",scene,src(d),sel["unit"],sel["quality"],flush=True)
if __name__=="__main__":
    assert __debug__;cv2.setNumThreads(1);choose(sys.argv[1])
