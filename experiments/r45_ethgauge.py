"""45G6. Matrix3D, original five-camera normalization and an independent three-source K5 metric scale."""
from . import r45_matsrc as G
from .r45_matsrc import A,M,N,rec,Path,np,torch,os,cv2,time,ENC,SEEDS
import sys
from scipy.spatial.transform import Rotation
SRC="bda985aa33350a67c45bd65e92d90e4c014123979429c4ba0dc70367aa3bed77"
UP="2948118abfe0afb9e91e26c1c5a5592e127aee2e01d312bf1d2f9cc3a03ee3f9"
ROOT=rec.checked(rec.base(45)/"results/45G6-eth/axis1")
DATA=rec.checked(rec.base(46)/"results/46V1-eth/p1/pipes")
PAIRS=[(3,4),(5,6),(7,8),(9,10),(11,12),(13,12)]
ARMS=("Base","Flat","Metric","FixedBase","FixedFlat","FixedMetric")
def inputs():
    d=DATA/"input";meta=rec.read(d/"verified.json",SRC)["request"];rec.verify(d,meta)
    h=rec.read(DATA/"unit/verified.json",UP)
    assert h["request"]["input"]==SRC and h["request"]["variant"]=="unit"
    q=meta["choice"];names=q["source"]+[s[1] for s in q["held"]]
    w={}
    with (d/"undistorted_images.txt").open() as file:
        for s in file:
            if not s.strip() or s.startswith("#"):continue
            p=s.split();next(file)
            r=np.array(p[1:8],float);e=np.eye(4)
            e[:3,:3]=Rotation.from_quat(r[[1,2,3,0]]).as_matrix();e[:3,3]=r[4:]
            w[Path(p[-1]).name]=e
    assert set(w)==set(names) and len(names)==14
    E=np.stack([w[n] for n in names]);doc=rec.read(d/"unit.json")
    rgb=[];Ks=[]
    for i,r in enumerate(doc["photos"]):
        cam,t=A.canvas(np.array(r["K"]),1200,1600)
        assert t==(64,0,384,512)
        p=rec.match(d/f"src{i}.png",r["sha256"])
        assert str(p)==r["file"]
        im=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
        assert im.shape==(1200,1600,3)
        rgb.append(A.image(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),t));Ks.append(cam)
    assert np.array_equal(Ks[0],Ks[1]) and np.array_equal(Ks[0],Ks[2])
    K=np.stack([Ks[0]]*len(names));src=np.stack(rgb)
    m=rec.match(DATA/"unit/median.npz",h["files"]["median.npz"])
    with np.load(m,allow_pickle=False) as f:
        z=f["z"].astype("f8")/q["unit"]
        e0=E[:3].copy();e0[:,:3,3]=(e0[:,:3,:3]@q["center"]+e0[:,:3,3])*q["unit"]
        np.testing.assert_allclose(e0,f["E"],atol=1.e-7,rtol=0.)
    assert z.shape==(3,504,672) and z.min()>=0.
    b=np.zeros((3,128,128),"f4")
    iy=((np.arange(96)*2+1)*504)//192;ix=((np.arange(128)*2+1)*672)//256
    b[:,16:112]=z[:,iy[:,None],ix[None,:]]
    assert all((v>0).sum()>1000 for v in b)
    fixed=float(np.median([np.median(v[v>0]) for v in b]))
    info=dict(source=SRC,up=UP,version=N.PIN,images=N.tag(src),Z=N.tag(b),K=N.tag(K),E=N.tag(E),
        names=names,fixed=fixed,seeds=list(SEEDS),enc=ENC,pairs=[list(t) for t in PAIRS],arms=list(ARMS),steps=50,cfg=1.5,
        code={Path(f).name:rec.sha(Path(f)) for f in (__file__,G.__file__,M.__file__,N.__file__,A.__file__)})
    return info,K,E,src,b
def scale(K,E,fixed):
    ray,D,c,err,cond=A.directions(K,E)
    R=E[:,:3,:3];centers=-np.einsum("bi,bij->bj",E[:,:3,3],R)
    F=np.diag([-1.,-1.,1.])@R[0]
    def rebuild(s):
        origins=(centers-centers[:1])@F.T/s-np.array([0.,0.,1.])
        dirs=ray[:,:3].transpose(0,2,3,1).reshape(len(R),-1,3).astype(float)
        mom=np.cross(origins[:,None],dirs)
        assert abs((mom*dirs).sum(-1)).max()<1.e-8
        P=(origins[:,None]+dirs*.65+np.array([0.,0.,1.]))@np.linalg.inv(F.T)*s+centers[:1]
        pix=(P@R.transpose(0,2,1)+E[:,None,:3,3])@K.transpose(0,2,1)
        u,v=np.meshgrid(np.arange(32)*16+8.,np.arange(32)*16+8.)
        diff=abs(pix[:,:,:2]/pix[:,:,2:]-np.stack([u,v],-1).reshape(1,-1,2)).max()
        assert diff<.0003,diff
        a=ray.copy();a[:,3:]=mom.transpose(0,2,1).reshape(len(R),3,32,32)
        return a,float(diff)
    base,_=rebuild(D);np.testing.assert_allclose(base,ray,atol=1.e-5,rtol=2.e-6)
    new,other=rebuild(fixed)
    assert np.array_equal(new[:,:3],ray[:,:3]) and not np.array_equal(new[:,3:],ray[:,3:])
    return ((ray,D),(new,fixed)),dict(err=err,check=other,cond=cond)
def plan():
    info,K,E,src,z=inputs()
    for j,(u,v) in enumerate(PAIRS):
        idx=[0,1,2,u,v]
        pair,check=scale(K[idx],E[idx],info["fixed"])
        print("G6_AXES",j,u,v,pair[0][1],pair[1][1],check["check"],flush=True)
    G.test();print("G6_PLAN",N.tag(src),N.tag(z),flush=True)
def run(g):
    assert g in (0,1) and str(g)==os.environ["CUDA_VISIBLE_DEVICES"]
    info,K,E,src,z=inputs()
    d=ROOT/("g"+str(g));req=dict(info,slot=g)
    rec.put(d/"request.json",req)
    if not (d/"verified.json").exists():
        start=time.monotonic();net=G.Runner()
        features=net.encode(src,ENC);encoded=N.tag(features)
        rows=[];files=[d/"request.json"]
        for j in range(g,len(PAIRS),2):
            u,v=PAIRS[j];ix=[0,1,2,u,v]
            raysets,checks=scale(K[ix],E[ix],info["fixed"])
            for seed in SEEDS:
                stand={}
                for swap in (0,1):
                    cur=[]
                    for arm in ARMS:
                        fixed=arm.startswith("Fixed");key=arm[5:] if fixed else arm
                        y,D=raysets[int(fixed)]
                        rays=y[[0,1,2,4,3]] if swap else y
                        net.source=None if key=="Base" else G.conds(z,D)[key]
                        pin,neutral=M.cond(net,features,rays,seed,swap)
                        if not swap:stand[arm]=neutral
                        else:assert stand[arm]==neutral
                        folder=f"pair{j}-{seed}-{swap}-{arm}"
                        p=d/folder
                        r=dict(request=req,feature=encoded,arm=arm,seed=seed,swap=swap,pair=j,D=D,condition=pin)
                        if not (p/"verified.json").exists():
                            rgb,disp,result=net.infer(features,rays,seed,joint=True,steps=50)
                            assert result["pin"]==pin and N.tag(features)==encoded
                            with rec.produce(p/"prediction.npz") as h:np.savez_compressed(h,rgb=rgb,disp=disp)
                            rec.seal(p,r,[p/"prediction.npz"],result=result)
                        result=rec.verify(p,r)["result"]
                        assert result["pin"]==pin
                        with np.load(p/"prediction.npz",allow_pickle=False) as f:
                            assert N.tag(f["rgb"])==result["rgb"] and N.tag(f["disp"])==result["disp"]
                        cur.append(dict(pair=j,seed=seed,swap=swap,arm=arm,first=v if swap else u,second=u if swap else v,
                            D=D,neutral=neutral,folder=folder,**checks,**result))
                        files.extend([p/"prediction.npz",p/"verified.json"])
                        print("G6_ONE",j,seed,swap,arm,round(result["seconds"],3),result["peak"],flush=True)
                    assert len({a["pin"] for a in cur})==6 and len({(a["rng"],a["finish"]) for a in cur})==1
                    rows.extend(cur)
        assert len(rows)==72
        rec.table(d/"calls.csv",rows);files.append(d/"calls.csv")
        rec.seal(d,req,files,encoder=encoded,seconds=time.monotonic()-start)
    rec.verify(d,req)
    print("G6_GROUP",g,rec.sha(d/"verified.json"),flush=True)
def lock(pins):
    assert len(pins)==2 and len(set(pins))==2
    info,*_=inputs();enc=[]
    for i,h in enumerate(pins):
        d=ROOT/("g"+str(i));rec.match(d/"verified.json",h)
        u=rec.verify(d,dict(info,slot=i));enc.append(u["encoder"])
        assert len(G.table(d))==72
    assert len(set(enc))==1
    d=ROOT/"lock";req=dict(info,pins=pins,encoded=enc[0])
    rec.put(d/"request.json",req);rec.seal(d,req,[d/"request.json"]);rec.verify(d,req)
    print("G6_LOCK",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1);torch.set_num_threads(2)
    if sys.argv[1]=="plan":plan()
    elif sys.argv[1]=="run":run(int(sys.argv[2]))
    else:
        assert sys.argv[1]=="lock";lock(sys.argv[2:])
