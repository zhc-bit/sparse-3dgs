"""45B3h. Post-seal camera-depth referee, interior matches, temporal pairing and nulls.
All 3D measurements are diagnostics, strictly downstream of the generation budget."""
from . import r45_stereoread as S,r45_localpick as G
from .r45_localpick import B,V,cv2,sha,Path,np,time
from .r45_stereoread import rec
from scipy.spatial import cKDTree
import csv,json
LOCK={"37":"7b9100097862dbca5ddb32fdff5979590baf859d0311340547b47fa8251af260","40":"352b527ad36ddbf89935da62362cc3e57c56aa72d86b4b8adda50a52bda4a131"}
SOURCE={"37":"3dc68a23008e0488b091327b19261829cce01f24fcc58a3c7395e47f05399145","40":"6c2adb94333b85d5226487fa00d4d3ca4cc7ce2741a299d363634f51eeaf49e4"}
def truth(n,a):
    cams=S.SOURCES
    idx=cams.index(22);k,e=S.R.src.camera(n,cams)
    assert np.allclose(a["E"][0],e[idx],atol=1.e-6)
    x=a["ct"];aux=[S.Y.Q.referee(n,i) for i in cams]
    b=[S.project(x,b[0],u,v) for b,u,v in zip(aux,k,e)]
    j,l=[z for z in range(len(cams)) if z!=idx]
    seen=b[idx][1]&b[j][1]&b[l][1]
    pair=b[j][1]&b[l][1]&(np.abs(b[j][0])<=5.)&(np.abs(b[l][0])<=5.)
    verified=pair&seen&(b[idx][0]>=8.)
    rows=[dict(scan=n,index=i,role="T" if i%2 else "C",valid=int(seen[i]),pair=int(pair[i]),hidden=int(verified[i]),
            left=float(b[j][0][i]),right=float(b[l][0][i]),front=float(b[idx][0][i])) for i in range(len(x))]
    return verified,rows,[v[1] for v in aux]
def count(a,behind,hidden):
    mask=a["exposed"][:,:24];ct=a["exposed"][:,24:]
    passed=(mask[1:10].sum(0)>=2)&mask[10:].any(0)&behind
    values=[]
    for good in [np.ones_like(hidden),hidden]:
        both=passed.copy()
        for b in [0,1]:
            z=ct[:,b::2];item=mask[:,:,None]&z[:,None,:]
            ready=(z[1:10].sum(0)>=2)&z[10:].any(0)&~z[0]&good[b::2]
            both&=(item[1:10].any(0)&item[10:].any(0)&ready[None]).any(1)
        values.append(int(both.sum()))
    return [int(passed.sum())]+values
def data(d,o,r,a,hidden):
    i=r["index"]
    with np.load(d/f"input{i}.npz") as v:p={k:v[k] for k in v.files}
    m=p["mask"];assert G.digest(m)==r["mask"]
    uv=a["uv"][r["frame"]-1,24:]-[r["x"],r["y"]]
    ix,iy=np.rint(uv).astype(int).T
    cut=(ix>=0)&(ix<512)&(iy>=0)&(iy<512)
    eligible=hidden&cut&m[iy.clip(0,511),ix.clip(0,511)]
    p["eligible"]=eligible
    x=o/f"local{i}";v={}
    for seed in B.SEEDS:
        q=x/f"seed{seed}";proof=rec.verify(q)
        assert not proof["blocked"] and proof["request"]["anchor_seed"]==seed
        with np.load(q/"prediction.npz") as raw:src=raw["raw"]
        assert proof["frame"]==G.digest(src)
        v[str(seed)]=np.rint(255.*src).clip(0,255).astype("u1")
    with np.load(x/"cycle.npz") as raw:v["VAE"]=np.rint(raw["vae"]*255.).clip(0,255).astype("u1")
    v["Nearest"]=p["raw"].copy()
    dist,idx=cv2.distanceTransformWithLabels((~p["known"]).astype("u1"),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    dest=np.zeros((int(idx.max())+1,3),"u1");dest[idx[p["known"]]]=p["raw"][p["known"]]
    v["Nearest"][m]=dest[idx[m]]
    p["colors"]=v;p["row"]=r
    return p
def features(a,name):
    img=a["colors"][name];assert img.shape==(512,512,3)
    gray=V.mono(img);mask=a["mask"]
    dist=cv2.distanceTransform(mask.astype("u1"),cv2.DIST_L2,5)
    k,d=cv2.SIFT_create(contrastThreshold=.015).detectAndCompute(gray,mask.astype("u1"))
    valid=[i for i,p in enumerate(k) if dist[min(511,round(p.pt[1])),min(511,round(p.pt[0]))]>=max(6.,6.*p.size)]
    uv=np.array([k[i].pt for i in valid],"f8").reshape(-1,2)
    core=dist>=6.
    texture=float(np.mean(abs(cv2.Laplacian(gray,cv2.CV_32F))[core])) if core.any() else 0.
    return uv,d[valid] if valid else None,len(k),int(core.sum()),texture
def match(a,b,u,v):
    x,y=features(a,u),features(b,v);c=dict(pre1=x[2],pre2=y[2],valid1=len(x[0]),valid2=len(y[0]),
        area1=x[3],area2=y[3],texture1=x[4],texture2=y[4],mutual=0,legal=0,near=0)
    empty=np.empty((0,3))
    if min(len(x[0]),len(y[0]))<2:return c,empty
    def query(dx,dy):
        z=cv2.BFMatcher(cv2.NORM_L2).knnMatch(dx,dy,k=2)
        return {a.queryIdx:a.trainIdx for a,b in z if a.distance<.8*b.distance}
    fw=query(x[1],y[1]);bk=query(y[1],x[1])
    hits=[(i,j) for i,j in fw.items() if bk.get(j)==i];c["mutual"]=len(hits)
    if not hits:return c,empty
    l,r=np.array(hits).T;p=x[0][l];q=y[0][r]
    A=a["K"]@a["E"][:3];D=b["K"]@b["E"][:3]
    Z=cv2.triangulatePoints(A,D,p.T,q.T).T
    Z=Z[:,:3]/Z[:,3:]
    def check(s,pt):
        uv,z=V.proj(Z,s["K"],s["E"][:3,:3],s["E"][:3,3])
        r=Z-V.invert(s["E"]);r/=np.linalg.norm(r,axis=1)[:,None]
        return (z>.01)&(np.linalg.norm(uv-pt,axis=1)<=2.),r
    ok,sx=check(a,p);other,sy=check(b,q)
    angle=np.degrees(np.arccos((sx*sy).sum(1).clip(-1,1)))
    good=ok&other&(angle>=2.)
    t=Z[good&(np.linalg.norm(Z-a["point"],axis=1)<=.015)]
    c.update(legal=int(good.sum()),near=len(t))
    return c,t
def run(t):
    dest=B.ROOT/"local"/t
    req=dict(tag=t,photos=LOCK,art=SOURCE,guide=B.LOCK,
        code={Path(q).name:sha(Path(q).resolve()) for q in (__file__,G.__file__,V.__file__,S.__file__)})
    assert dest.resolve()==dest and not dest.exists()
    rec.put(dest/"request.json",req);files=[dest/"request.json"]
    st=time.monotonic();cal=[];sources={};allrows=[];photos=[];cross=[];noise=set();tot=0
    for n in B.SCANS:
        d,rows=G.read(n,"stage1",SOURCE[str(n)])
        o=G.root("inpaint1",n);rec.match(o/"verified.json",LOCK[str(n)])
        rec.verify(o);shots=list(csv.DictReader((o/"calls.csv").open()))
        assert len(shots)==2*len(rows)
        for v in shots:
            assert v["noise"] not in noise;noise.add(v["noise"])
        seed=V.get(n,"Left");hidden,ct,sign=truth(n,seed)
        sources[str(n)]=sign;cal+=ct
        print("CT",n,len(ct),sum(v["valid"] for v in ct),hidden[::2].sum(),hidden[1::2].sum(),flush=True)
        behind,_=G.routes(n);arms={}
        for arm in B.ARMS[:2]:
            a=V.get(n,arm)
            selected=[v for v in rows if v["arm"]==arm]
            old=count(a,behind,hidden)
            m=dict(scan=n,arm=arm,projected=old[0],opportunity=old[1],check=old[2],frames=len(selected),
                   task=-1,inC=0,inT=0,repeated=0)
            allrows.append(m)
            if not selected:continue
            assert len(selected)==2 and selected[0]["task"]==selected[1]["task"]
            b,z=[data(d,o,r,a,hidden) for r in selected];arms[arm]=(b,z)
            c=b["eligible"]&z["eligible"]
            m.update(task=selected[0]["task"],inC=int(c[::2].sum()),inT=int(c[1::2].sum()))
            hits=[]
            for method in ("440031","440047","Nearest","VAE"):
                item,pos=match(b,z,method,method)
                photos.append(dict(scan=n,arm=arm,method=method,**item));hits.append(pos)
            if len(hits[0]) and len(hits[1]):m["repeated"]=int((cKDTree(hits[1]).query(hits[0])[0]<=.005).sum())
            tot+=int(m["repeated"])
            print("INTERIOR",n,arm,*old,m["inC"],m["inT"],sum(len(i) for i in hits),m["repeated"],flush=True)
        if len(arms)==2:
            for key,rhs in [("Left","Right"),("Right","Left")]:
                for method in ("440031","440047"):
                    v,_=match(arms[key][0],arms[rhs][1],method,method)
                    cross.append(dict(scan=n,arm=key,method=method,**v))
    # A local window cannot by itself authorize a write.
    for key,tab in [("calibration",cal),("routes",allrows),("matches",photos),("wrongside",cross)]:
        if not tab:continue
        f=dest/(key+".csv");rec.table(f,tab);files.append(f)
    rec.seal(dest,req,files,depths=sources,unique_noise=len(noise),seconds=time.monotonic()-st,count=tot)
    rec.verify(dest,req)
    print("LOCAL_READ",rec.sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;cv2.setNumThreads(1);run("audit1")
