"""45F14 / 44G36. Second-closest measured camera, unchanged endpoint, no held-out RGB."""
from . import r44_mippath as V
from .r44_mippath import X,D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,path,shrink,CANVAS
TARGET={"bonsai":[1,147,218,178,109,281],"garden":[33,167,158,16,29,89]}
from .r44_mippath import Rotation,pdist,center
OLD={"bonsai5":"bacd6dd81dc714ed1cfd63a99e057113f04e77edac6a3884bbeea0c7a83a8d5c","garden5":"0568aca0385ece17d85577c6541f644f9a1b0b4c382775d0e16976a942268595","bonsai3":"9c42fd07019fb37c0ed05def37242180c2f4ea17d7b729e3d78e71d8f51f27cc","garden3":"067bac84284488fff94136681b9725688c0c0ef23800dfc30dca9b0777743ec9"}
def second(k,e,c,v):
    loc=np.stack([center(a) for a in e]);target=center(v)
    assert np.allclose(np.stack([np.linalg.inv(x)[:3,3] for x in e]),loc,atol=1.e-7)
    length=float(np.median(pdist(loc)));assert length>.0001
    metric=np.sum(((loc-target)/length)**2,1)+np.sum((e[:,2,:3]-v[2,:3])**2,1)
    rank=np.argsort(metric,kind="stable");j=int(rank[1]);base=e[j]
    assert int(rank[0])==np.argmin(metric) and j!=rank[0] and np.isfinite(metric).all()
    camera=np.array([base,v])
    q=np.array([loc[j],target]);radius=np.linalg.norm(q,axis=1)
    assert min(radius)>.005 and np.isclose(np.median(np.linalg.norm(loc,axis=1)),1.,atol=1.e-7)
    a,b=q/radius[:,None];angle=float(np.arccos(np.clip(a@b,-1.,1.)))
    assert angle<np.pi-1.e-6
    # Relative world-to-camera rotation, including the last four frames.
    rv=Rotation.from_matrix(v[:3,:3]@base[:3,:3].T).as_rotvec()
    tt=np.r_[np.linspace(0.,1.,16),1.+np.arange(1,5)*.25/4]
    assert len(tt)==20 and tt[15]==1. and tt[-1]==1.25
    art=[];intr=[]
    for t in tt:
        if angle<1.e-7:axis=(1.-t)*a+t*b
        else:axis=(np.sin((1.-t)*angle)*a+np.sin(t*angle)*b)/np.sin(angle)
        axis/=np.linalg.norm(axis)
        r=float(radius[0]+(radius[1]-radius[0])*t);assert r>.005
        rot=Rotation.from_rotvec(rv*t).as_matrix()@base[:3,:3]
        u=np.eye(4);u[:3,:3]=rot;u[:3,3]=-rot@(axis*r)
        art.append(u);intr.append((1.-t)*k[j]+t*c)
    art=np.stack(art);intr=np.stack(intr)
    assert abs(art[[0,15]]-camera).max()<1.e-6
    art[[0,15]]=camera;intr[[0,15]]=np.stack([k[j],c])
    assert np.isfinite(art).all() and np.isfinite(intr).all() and (intr[:,[0,1],[0,1]]>0.).all()
    assert abs(np.linalg.det(art[:,:3,:3])-1).max()<1.e-6
    return art,intr,j,tt,dict(nearest=int(rank[0]),prior_metric=float(metric[rank[0]]),distance=float(np.linalg.norm(q[0]-q[1])),metric=float(metric[j]),angle=float(np.rad2deg(angle)),rotation=float(np.rad2deg(np.linalg.norm(rv))))
def prepare(sc):
    cache,old,prev=V.prepare(sc)
    excluded=set(V.TARGET[sc+"3"]+V.TARGET[sc+"5"])
    cams=cache[3];ids=[int(c["idx"]) for c,h in cams]
    assert len(ids)==len(set(ids))==10 and len(excluded)==4 and excluded<=set(ids)
    sel=[j for j,x in enumerate(ids) if x not in excluded]
    assert [ids[j] for j in sel]==TARGET[sc] and not set(sel).intersection(old)
    assert [cams[j][0]["part"] for j in sel]==["near"]*3+["wide"]*3
    rows=[]
    for j in sel:
        cam,(h,w)=cams[j];x,z,low=X.field(cache,j)
        assert z.any() and (~z).any() and tuple(z.shape)==(h,w)
        rows.append(dict(index=j,H=h,W=w,low=B.sha(low),pixels=int(z.sum())))
    return cache,sel,rows
@torch.no_grad()
def run(sc,t):
    assert __debug__ and sc in SCENES and t.isalnum()
    T.setup();cv2.setNumThreads(1);torch.cuda.reset_peak_memory_stats();st=time.monotonic()
    cache,sel,rows=prepare(sc);key=sc+str(N)
    orig=P.root(sc,"vcnew2");rec.match(orig/"verified.json",OLD[key])
    prev=rec.verify(orig)["request"];assert prev["targets"]==TARGET[sc] and prev["scene"]==sc
    assert prev["code"]["r44_newroute.py"]=="6adf56045d885a403f3f2fdcded33ecf8af0cef49ba267573114e67986e1fc05"
    firsts=H.U.table(orig/"selected.csv")
    assert len(firsts)==6
    previous=rec.verify(cache[1][3])["request"]
    lock=previous["lock"];pin,meta,geo,draw=P.model(sc,lock)
    assert pin==previous["source"]
    (k,e,photos,inp),pr=Q.read(sc,pin)
    assert pr==meta and len(photos)==N and inp==pr["train"]
    # Source coordinates are already centered at the least-squares intersection of the camera axes.
    req=dict(ancestor=OLD[key],rank=2,tag=t,scene=sc,inputs=N,canvas=CANVAS[key],field=lock,condition=X.PINS[key],source=pin,
          guide=meta,excluded=sorted(set(V.TARGET[sc+"3"]+V.TARGET[sc+"5"])),targets=TARGET[sc],code={Path(f).name:rec.sha(Path(f).resolve()) for f in
             (__file__,V.__file__,X.__file__,P.__file__,H.__file__,Q.__file__,B.__file__,G.__file__)})
    assert all(req[m]==a for m,a in prev.items() if m not in ("tag","code"))
    assert all(req["code"][m]==a for m,a in prev["code"].items() if m!="r44_newroute.py")
    d=P.root(sc,t)
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];index=[];trace=[]
        for m,j in zip(rows,sel):
            cam,hw=cache[3][j];h,w=map(int,hw)
            assert int(m["index"])==j and (int(m["H"]),int(m["W"]))==(h,w)
            kt,ew=B.camera(cam,w,h);et=Q.invert_unit(ew,meta["unit"])
            ks=np.array([Q.cal.resize(ki,img.shape[:2],(h,w)) for ki,img in zip(k,photos)])
            poses,mats,ref,grid,r=second(ks,e,kt,et)
            base=firsts[len(index)];orig0=P.load(orig/f"guide{j}.npz")
            assert int(base["ref"])==r["nearest"] and int(base["idx"])==int(cam["idx"])
            assert np.isclose(float(base["metric"]),r["prior_metric"]) and r["metric"]>=r["prior_metric"]
            assert np.array_equal(orig0["E"][15],poses[15]) and np.array_equal(orig0["K"][15],mats[15])
            assert np.array_equal(grid,orig0["grid"])
            x,z,low=X.field(cache,j)
            assert B.sha(low)==m["low"] and np.array_equal(poses[15],et) and np.array_equal(mats[15],kt)
            assert int(z.sum())==int(m["pixels"])
            first=photos[ref];source=first.copy() if first.shape[:2]==(h,w) else cv2.resize(first,(w,h),interpolation=cv2.INTER_AREA)
            f,box=shrink(source,h,w);samples=[f];checks=[]
            for i in range(1,20):
                c,frame=H.direct(geo,draw,mats[i],poses[i],h,w)
                alpha=frame["alpha"];rgb=frame["rgb"]
                assert rgb.shape==(h,w,3) and torch.isfinite(rgb).all() and torch.isfinite(alpha).all()
                u=alpha>0.
                info=dict(index=j,frame=i+1,time=float(grid[i]),valid=int(u.sum()),empty=int((~u).sum()),
                          shot=B.sha(sh.numpy(rgb.clamp(0.,1.))),alpha=B.sha(sh.numpy(alpha)))
                if i==15:
                    old=cache[1][4][j]
                    assert info["shot"]==old["rgb"] and info["alpha"]==old["attenuation"]
                    assert np.array_equal(sh.numpy(~u),z)
                y=torch.where(u[:,:,None],rgb/alpha.clamp_min(1.e-12)[:,:,None],torch.zeros_like(rgb)).clamp(0.,1.)
                assert torch.isfinite(y).all()
                a,rect=shrink(B.u8(sh.numpy(y)),h,w);assert rect==box
                samples.append(a);info["condition"]=B.sha(a);checks.append(info)
                del c,frame,alpha,rgb,y,u
            seq=np.stack(samples);assert seq.shape==(20,576,1024,3)
            assert np.array_equal(seq[0],shrink(source,h,w)[0])
            assert base["target"]==B.sha(seq[15]) and base["first"]!=B.sha(seq[0])
            assert np.array_equal(seq[15],orig0["rgb"][15]) and not np.array_equal(seq[1:15],orig0["rgb"][1:15])
            index.append(dict(index=j,idx=int(cam["idx"]),part=cam["part"],ref=ref,src=meta["names"][ref],
                  source_image=B.sha(first),H=h,W=w,left=box[0],top=box[1],width=box[2],height=box[3],
                  pixels=int(z.sum()),prefix=B.sha(seq[:16]),full=B.sha(seq),first=B.sha(seq[0]),target=B.sha(seq[15]),**r))
            trace+=checks
            a=d/f"guide{j}.npz";P.deposit(a,rgb=seq,K=mats,E=poses,grid=grid);files.append(a)
            reread=P.load(a);assert all(np.array_equal(x,reread[key0]) for key0,x in (("K",mats),("E",poses),("rgb",seq),("grid",grid)))
            print("F14_PATH",key,cam["part"],j,int(cam["idx"]),ref,round(r["angle"],3),round(r["rotation"],3),box,flush=True)
        for name,items in (("selected",index),("trace",trace)):
            a=d/(name+".csv");rec.table(a,items);files.append(a)
        assert len(trace)==114 and len(index)==6
        rec.seal(d,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print("F14_GUIDE",key,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scene",choices=SCENES);p.add_argument("--tag",default="vcsecond1")
    a=p.parse_args();run(a.scene,a.tag)
