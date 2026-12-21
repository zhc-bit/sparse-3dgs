"""45F4 / 44G26. Six new physical poses per scene. Freeze the union exclusion before any new movie."""
from . import r44_mippath as V
from .r44_mippath import X,D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2,path,shrink,CANVAS
TARGET={"bonsai":[1,147,218,178,109,281],"garden":[33,167,158,16,29,89]}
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
    previous=rec.verify(cache[1][3])["request"]
    lock=previous["lock"];pin,meta,geo,draw=P.model(sc,lock)
    assert pin==previous["source"]
    (k,e,photos,inp),pr=Q.read(sc,pin)
    assert pr==meta and len(photos)==N and inp==pr["train"]
    # Source coordinates are already centered at the least-squares intersection of the camera axes.
    req=dict(tag=t,scene=sc,inputs=N,canvas=CANVAS[key],field=lock,condition=X.PINS[key],source=pin,
          guide=meta,excluded=sorted(set(V.TARGET[sc+"3"]+V.TARGET[sc+"5"])),targets=TARGET[sc],code={Path(f).name:rec.sha(Path(f).resolve()) for f in
             (__file__,V.__file__,X.__file__,P.__file__,H.__file__,Q.__file__,B.__file__,G.__file__)})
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
            print("F4_PATH",key,cam["part"],j,int(cam["idx"]),ref,round(r["angle"],3),round(r["rotation"],3),box,flush=True)
        for name,items in (("selected",index),("trace",trace)):
            a=d/(name+".csv");rec.table(a,items);files.append(a)
        assert len(trace)==114 and len(index)==6
        rec.seal(d,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print("F4_GUIDE",key,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scene",choices=SCENES);p.add_argument("--tag",default="vcnew1")
    a=p.parse_args();run(a.scene,a.tag)
