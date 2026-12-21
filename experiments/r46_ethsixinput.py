"""47C2 / 46VEX. Input-only ETH3D camera calibration and preparation. Never open depth or scan data."""
from . import r46_ethget as T,r43_record as rec,r46_ethpercam as C
from pathlib import Path
import numpy as np,cv2,subprocess,sys,os,json,time,re,hashlib
from functools import lru_cache
ROOT=rec.checked(rec.base(46)/"results/46VEX-six/p1")
PLAN={"meadow":{"pins":{"depth":"0aebdaecfa131cd4a2a445de2364b3544b6461e88ee6c1d6ada0d41f5c1a2559","jpg":"5dd76061acfa812e2cc3620fd092942a8564cf175e4faebe6148920565815fd2","undistorted":"3632586ca96b63d0a62acce3ec8cd3bea3046ffa8d4d3ef1f616362e5781708e"},"tags":{"meadow/dslr_calibration_jpg/cameras.txt":"8256e1160d28e9475c9b9783c4c165f9151d6e14f63f1a89556936daacec16dc","meadow/dslr_calibration_jpg/images.txt":"055883c8d76a9fa9f8aa379b5c47988fb91bd284589162384a9a5aedff5abbe3","meadow/dslr_calibration_undistorted/cameras.txt":"47a0e243dc460e2e994ba313d7cce480066e9d7fe868e1431c7d64ac09fd4a25","meadow/dslr_calibration_undistorted/images.txt":"250520e9a40f6de208af1be11f8911b81e5a81232eabe68629eed42bac0f697d"},"source":["DSC_6536.JPG","DSC_6537.JPG","DSC_6538.JPG"],"all":15,"near":9,"unit":0.15552322916891764,"quality":0.6596955305872529,"inframe":1,"delta":0,"calibs":1,"ids":[0,0,0],"hash":"5236c25205d68463ac54a7943d2482dfc09af7acb07f6a50e60d09cf23b3f39f"},"office":{"pins":{"depth":"aa2e421079eff69a25332e41c81f2f7ecfea54de97bd30f49e2435cc7c700d8b","jpg":"bc2bfdf784b0cb8139832b8339ad533be022901a635969fefe9d8bc2b9fff07d","undistorted":"316c0c10c79cc173e4b5c26102fed3caedbde7e1865fd896ae15423f0f8cf04c"},"tags":{"office/dslr_calibration_jpg/cameras.txt":"90b925ec5e634ed2c72b05bb173b43976e321596643b3d48f82eca69a3ba93af","office/dslr_calibration_jpg/images.txt":"591d5d980fd1ad22426371f65e1e0802af0790bef1d92aacb8ceda9745b2417d","office/dslr_calibration_undistorted/cameras.txt":"de1e94b7bb93b3e9a84d1a184ad6f62122695edad531a89d0dd86823fea580c4","office/dslr_calibration_undistorted/images.txt":"7b78519282090cbb920286d661c609724a86888b6b2abcf2c1f70392bf0a5dd0"},"source":["DSC_0221.JPG","DSC_0222.JPG","DSC_0223.JPG"],"all":26,"near":5,"unit":1.3405537500147704,"quality":0.4586352414906725,"inframe":1,"delta":0,"calibs":1,"ids":[0,0,0],"hash":"4aaa78d225639e4814c92e5a2597c44327d482133837b04135d25809415ae371"},"terrace":{"pins":{"depth":"eadb9463742d3fcf8824938804c91f0e43591b775f6feb7ccfede770ee4819ea","jpg":"7b0e31d726fe2d085f5b17b58fb73faa38bfcda1ff00367e841b492fc3192afb","undistorted":"586980a32f660bbe1f5107f031246440347ad4ce8d0d0e863e829e818c66d957"},"tags":{"terrace/dslr_calibration_jpg/cameras.txt":"7242124fc1d8efd8fbd9adcf4fdeaf8c83a7d0c74227695c6d6059ca521edf8e","terrace/dslr_calibration_jpg/images.txt":"d39ba86d1a9cd0e921c30e14c0593b0e4e277a0e4e218626c26578c2798c90e2","terrace/dslr_calibration_undistorted/cameras.txt":"20b377825dac44a3fc4cdcb46715b6bb8be71eff7d76bac900e94c2b8423cbfd","terrace/dslr_calibration_undistorted/images.txt":"48ed5ec4af850b8b857d0dbb0a38957495716a9d0ae8e2d54e9be5835b773636"},"source":["DSC_0275.JPG","DSC_0276.JPG","DSC_0277.JPG"],"all":23,"near":10,"unit":0.44683396795336705,"quality":0.6499883109491731,"inframe":1,"delta":0,"calibs":4,"ids":[0,2,2],"hash":"f010086f3dd764c3dab5aac25031c0f8efdbde57be03a868c22dd9d41dd49531"},"delivery_area":{"pins":{"depth":"e6edc65b5b6de343876382040c839405eef79abed33319aa377883f4ddc5775a","jpg":"f8190ebdf670935fb93ed2a6e66210a2bcc4633b6f698033855a75cac254f973","undistorted":"9acf5efec4b99a69b89ebb87b403259730756c1a510307c92e5f2ce2d22658f3"},"tags":{"delivery_area/dslr_calibration_jpg/cameras.txt":"dab2abb65d2b1f171c10adea5350594c997e9ac1ab6a91a0b1a50427be37ee36","delivery_area/dslr_calibration_jpg/images.txt":"2b7449bdb827314d612ba0237860202f946e1fcc0329be1f5a219d707d948496","delivery_area/dslr_calibration_undistorted/cameras.txt":"2119d96da9bf30228138d5e86c174e0b87e446e2de7aef7409115a769b8e6a83","delivery_area/dslr_calibration_undistorted/images.txt":"55e67f9b4ef5092bb1c38cf5b500e39370d56d828fdc71ace91710acb427844c"},"source":["DSC_0697.JPG","DSC_0698.JPG","DSC_0699.JPG"],"all":44,"near":2,"unit":0.4750526296494118,"quality":0.6640938250752204,"inframe":1,"delta":0,"calibs":1,"ids":[0,0,0],"hash":"fc8bfd678094be98f6ec038aeb23745387a33471ea6cf42baa5ba5c136a5ecfd"},"courtyard":{"pins":{"depth":"c0a149fd43c3f3aaad2ea12cd070613ceb8b4835f115eeb2557cd8212c862639","jpg":"91addd6e1f8be6d68ebac1c967ca934c06e8acaeee002d7cd9480fc223a37aef","undistorted":"9dc3126363bc89b229e2b564c7725f1b858a52b46a5452ccfb9e9eb8e72ba26d"},"tags":{"courtyard/dslr_calibration_jpg/cameras.txt":"524be8ab2b245a602a3ab465ed8d0d8de948da3473742301b20c8bb6c38057e5","courtyard/dslr_calibration_jpg/images.txt":"107f553220dc1528db97b2cd058c8f035066b0e94527eb3147c974db273ed181","courtyard/dslr_calibration_undistorted/cameras.txt":"0cf9d1f1615b89eed8e48a92ef0ee44352f0fbadbb1be0c00b12f15d01c1f83c","courtyard/dslr_calibration_undistorted/images.txt":"1afcc917c0538cf7168ca9c045574a786402553712be0ad2ae5affdc52b87f02"},"source":["DSC_0290.JPG","DSC_0292.JPG","DSC_0293.JPG"],"all":38,"near":6,"unit":0.35887184903701963,"quality":0.6923595105197717,"inframe":1,"delta":0,"calibs":4,"ids":[1,1,3],"hash":"c2a54505423ba5a5d8c3bd02341b2bf5869a16013dfd281fe4e5df6c865a94bc"},"kicker":{"pins":{"depth":"fbb7f269604edf78a3f28733d6aa4153d829c41d0fc3dc325d7d4d0c93d0325f","jpg":"b0d0d73accc6fc8fa87db81fc8053d4c27ca5cbb776982533f30149d929fe493","undistorted":"cc4ee2c119f296dc8f8fbce97fd76a25ce2f21d983bf81b2ca0f7849949fc070"},"tags":{"kicker/dslr_calibration_jpg/cameras.txt":"171823de1d152a9f1e1ab661f6633bdd9f8574b31757010afba4c3f8f2c230d7","kicker/dslr_calibration_jpg/images.txt":"c3b7b729e1953b28c7b3a437a8774894be927c5420bdef4e17a5ed53cfe97360","kicker/dslr_calibration_undistorted/cameras.txt":"beef38e6f4c9881ec27c3ef482e3a466604548ff8a1a088e7e9f737c9d3efe40","kicker/dslr_calibration_undistorted/images.txt":"b1237afb257f20e277591f0ccc29b2d0048443aa8991c8c9953ae28c5139c2c6"},"source":["DSC_6511.JPG","DSC_6512.JPG","DSC_6513.JPG"],"all":31,"near":5,"unit":0.7559933505849186,"quality":0.6700363241683427,"inframe":1,"delta":0,"calibs":1,"ids":[0,0,0],"hash":"da84e217b978d717257d200442feb8b23d85e6f4d0652448db686bb50115701d"}}
PINS={name:r["pins"] for name,r in PLAN.items()}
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
        rec.match(p,PLAN[scene]["tags"][scene+"/"+key])
        names.append(p)
    cal,poses=C.cameras(names[1],C.catalog(names[0]))
    return cal,poses,names
def rgb(scene,kind,name,hw):
    prefix="images/dslr_images"+("_undistorted" if kind=="undistorted" else "")
    buf=extract(scene,kind,prefix+"/"+name)
    b=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_UNCHANGED)
    assert b.shape==(*hw,3) and b.dtype==np.uint8
    return b,T.D(buf)
def choose(scene):
    tic=time.monotonic()
    d=here(scene);s=PLAN[scene]
    raws,e,p=cameras(scene,"jpg",d);cams,v,t=cameras(scene,"undistorted",d)
    assert set(v)==set(e) and len(e)==s["all"]
    assert all(raws[k]["model"]=="THIN_PRISM_FISHEYE" and cams[k]["model"]=="PINHOLE" for k in v)
    err=max(float(abs(v[k]-e[k]).max()) for k in v);assert err<2.e-5,err
    sel=C.ranking(cams,v)
    assert sel["source"]==s["source"] and err==s["delta"]
    assert [cams[t]["id"] for t in sel["source"]]==s["ids"]
    assert len(set(g["id"] for g in cams.values()))==s["calibs"]
    assert sum(x>=.5 for x,_ in sel["held"])==s["near"]
    assert abs(sel["quality"]-s["quality"])<1.e-10 and abs(sel["unit"]-s["unit"])<1.e-10
    assert min(float(C.mapgrid(cams[k],raws[k],1600,1200,12)[2].mean()) for k in v)==s["inframe"]
    req=dict(normalization="one scene meter becomes choice.unit solver meters for unit, one solver meter for meter",scene=scene,raw=raws,camera=cams,choice=sel,local=s["hash"],delta=err,tool=TOOL,
        inputs={k:PINS[scene][k] for k in ("jpg","undistorted")},code={Path(m).name:rec.sha(Path(m)) for m in (__file__,T.__file__,C.__file__,C.C.__file__)})
    rec.put(d/"request.json",req)
    files=[d/"request.json",*p,*t];rows=[];photos=[]
    for i,name in enumerate(sel["source"]):
        cam,raw=cams[name],raws[name]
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
