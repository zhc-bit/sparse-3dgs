"""45E1 / 44G21. Fixed K camera path to a registered Mip-NeRF 360 pose. Source pixels only."""
from . import r44_mipcanvas as X
from .r44_mipcanvas import D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist
TARGET={"bonsai5":[74,45],"garden5":[80,6],"bonsai3":[290,32],"garden3":[61,116]}
CANVAS={"bonsai5":"9fec16581ccbd064dd9f6af0689be97d7da4edcaacaa71c10c85040c056cf766","garden5":"218e81731c397f0d150036ffb61f0294c8dee65d422a0afdd95bc74dad1772cd","bonsai3":"7c24a971558c37e5eeb1057f6f71329fae93056dae9ce0c1345511d19799a600","garden3":"f8b628c3ee0c11e954bde89bea4375311ac5537d48b10e2662d8cea956d65acc"}
def center(e):return -e[:3,:3].T@e[:3,3]
def path(k,e,c,v):
    loc=np.stack([center(a) for a in e]);target=center(v)
    assert np.allclose(np.stack([np.linalg.inv(x)[:3,3] for x in e]),loc,atol=1.e-7)
    length=float(np.median(pdist(loc)));assert length>.0001
    metric=np.sum(((loc-target)/length)**2,1)+np.sum((e[:,2,:3]-v[2,:3])**2,1)
    j=int(np.argmin(metric));base=e[j]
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
    return art,intr,j,tt,dict(distance=float(np.linalg.norm(q[0]-q[1])),metric=float(metric[j]),angle=float(np.rad2deg(angle)),rotation=float(np.rad2deg(np.linalg.norm(rv))))
def shrink(x,h,w):
    # Image extends to the image sample boundaries. Symmetric black padding is excluded from all metrics.
    assert x.shape[:2]==(h,w) and x.dtype==np.uint8
    height=576;width=int(round(w*576/h))
    if width>1024:width=1024;height=int(round(h*1024/w))
    assert h>=height and w>=width and height>0
    left,top=(1024-width)//2,(576-height)//2
    out=np.zeros((576,1024,3),dtype=np.uint8);out[top:top+height,left:left+width]=cv2.resize(x,(width,height),interpolation=cv2.INTER_AREA)
    return out,(left,top,width,height)
def prepare(sc):
    key=sc+str(N);canvas=P.root(sc,"canvas1")
    rec.match(canvas/"verified.json",CANVAS[key]);v=rec.verify(canvas)["request"]
    cache=X.get(sc);sel=X.median(cache[2],cache[3]);assert sel==v["choice"]
    rows=H.U.table(canvas/"selected.csv")
    assert [int(z["idx"]) for z in rows]==TARGET[key] and [z["part"] for z in rows]==["near","wide"]
    for f,h in v["code"].items():rec.match(Path(__file__).parent/f,h)
    return cache,sel,rows
@torch.no_grad()
def run(sc,t):
    assert __debug__ and sc in SCENES and t.isalnum()
    T.setup();cv2.setNumThreads(1);torch.cuda.reset_peak_memory_stats();st=time.monotonic()
    cache,sel,rows=prepare(sc);key=sc+str(N)
    previous=rec.verify(cache[1][3])["request"]
    lock=previous["lock"];pin,meta,geo,draw=P.model(sc,lock)
    assert pin==previous["source"]
    (k,e,photos,inp),pr=Q.read(sc,pin)
    assert pr==meta and len(photos)==N and inp==pr["train"]
    # Source coordinates are already centered at the least-squares intersection of the camera axes.
    req=dict(tag=t,scene=sc,inputs=N,canvas=CANVAS[key],field=lock,condition=X.PINS[key],source=pin,
          guide=meta,targets=TARGET[key],code={Path(f).name:rec.sha(Path(f).resolve()) for f in
             (__file__,X.__file__,P.__file__,H.__file__,Q.__file__,B.__file__,G.__file__)})
    d=P.root(sc,t)
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];index=[];trace=[]
        for m,j in zip(rows,sel):
            cam,hw=cache[3][j];h,w=map(int,hw)
            assert int(m["index"])==j and (int(m["H"]),int(m["W"]))==(h,w)
            kt,ew=B.camera(cam,w,h);et=Q.invert_unit(ew,meta["unit"])
            ks=np.array([Q.cal.resize(ki,img.shape[:2],(h,w)) for ki,img in zip(k,photos)])
            poses,mats,ref,grid,r=path(ks,e,kt,et)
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
            index.append(dict(index=j,idx=int(cam["idx"]),part=cam["part"],ref=ref,src=meta["names"][ref],
                  source_image=B.sha(first),H=h,W=w,left=box[0],top=box[1],width=box[2],height=box[3],
                  pixels=int(z.sum()),prefix=B.sha(seq[:16]),full=B.sha(seq),first=B.sha(seq[0]),target=B.sha(seq[15]),**r))
            trace+=checks
            a=d/f"guide{j}.npz";P.deposit(a,rgb=seq,K=mats,E=poses,grid=grid);files.append(a)
            reread=P.load(a);assert all(np.array_equal(x,reread[key0]) for key0,x in (("K",mats),("E",poses),("rgb",seq),("grid",grid)))
            print("MIP_ROUTE",key,m["part"],j,int(cam["idx"]),ref,round(r["angle"],3),round(r["rotation"],3),box,flush=True)
        for name,items in (("selected",index),("trace",trace)):
            a=d/(name+".csv");rec.table(a,items);files.append(a)
        rec.seal(d,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print("MIP_GUIDE",key,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scene",choices=SCENES);p.add_argument("--tag",default="vcroute1")
    a=p.parse_args();run(a.scene,a.tag)
