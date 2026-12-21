"""45F3 / 44G25. Factor the target and other-frame Low interventions at sensor resolution."""
from . import r44_mippath as V,r44_videorim as M
from .r44_mippath import X,D,P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,cv2
from types import SimpleNamespace as NS
PINS={"bonsai5":"35e0bb8d93d30cfe5664020f5bd49dcc237f143b13c4aba8157289e8e2e0568c","garden5":"0172b61fef9a27656e20b819810f90ed8cdd8ed16c89b389c8941ff0b9b98bce","bonsai3":"356749ed9b633467e65f466004d4f11b9b2e77aae0a1f976258bc0a4c36ae9bc","garden3":"47c1db321bbe044c0a748a09b1de23846781a60aabf929554e01467fb73f42cb"}
def make(geo,draw,k,E,h,w,dev):
    color,frame=H.direct(geo,draw,k,E,h,w)
    z=frame['z'];alpha=frame['alpha'];rgb=frame['rgb'];blank=z<=0.
    assert rgb.shape==(h,w,3) and torch.isfinite(rgb).all() and torch.isfinite(z).all() and torch.isfinite(alpha).all()
    view=NS(k=k,e=E,height=h,width=w)
    obj=dict(geo,color=color,origin=color.new_empty((len(color),0)),coeff=color.new_empty((len(color),0,3)))
    raster,stack=G.R.forward(obj,view)
    permit=blank&(alpha<.5)
    # G.condition only queries the sign of id, never the identity. This is the missing-depth mask.
    frame['id']=torch.where(permit,-1,0)
    if bool((permit&(alpha>0.)).any()):
        match,mz,cond,s,frac,peak=G.condition(view,dev,raster,stack,frame)
    else:
        match=torch.zeros_like(permit);mz=torch.zeros_like(z);cond=rgb.clone()
        s=dict(active=0,fail=0);frac=alpha.new_zeros((0,2));peak=alpha.new_zeros(0)
    assert torch.all(~match|((alpha>0.)&blank&(alpha<.5)&(mz>.01)))
    x=rgb.clamp(0.,1.).contiguous().clone();x[match]=cond[match]
    mask=alpha<=0.;assert torch.equal(mask,mask&blank)
    assert not (x[mask]!=0).any()
    original=torch.where((alpha>0.)[:,:,None],rgb/alpha.clamp_min(1.e-12)[:,:,None],torch.zeros_like(rgb)).clamp(0.,1.)
    return sh.numpy(original),sh.numpy(x),sh.numpy(mask),dict(shot=B.sha(sh.numpy(rgb.clamp(0.,1.))),alpha=B.sha(sh.numpy(alpha)))
def sets(raw,allframes):
    assert raw.shape==allframes.shape==(20,576,1024,3) and np.array_equal(raw[0],allframes[0])
    tgt=raw.copy();tgt[15]=allframes[15]
    rest=allframes.copy();rest[15]=raw[15]
    assert not np.array_equal(raw,tgt) and not np.array_equal(raw,rest)
    assert np.array_equal(tgt[15],allframes[15]) and np.array_equal(rest[15],raw[15])
    assert np.array_equal(allframes.astype("i2")-tgt,rest.astype("i2")-raw)
    return dict(Black=raw,Target=tgt,Other=rest,All=allframes)
@torch.no_grad()
def run(sc,t):
    assert __debug__ and sc in SCENES and t.isalnum()
    key=sc+str(N);T.setup();cv2.setNumThreads(1);torch.cuda.reset_peak_memory_stats();st=time.monotonic()
    cache,sel,cams=V.prepare(sc);s,images=M.state(sc,PINS[key])
    _,q,route,rows,_=s
    assert q["request"]["tag"]=="vcroute1"
    pin,meta,geo,draw=P.model(sc,rec.verify(cache[1][3])["request"]["lock"])
    mu=np.asarray(cache[1][1]["mu"],"f4");assert np.array_equal(mu,D.X.color_prior(sc,pin))
    dev=G.O.Device(P.root(sc,t+"cuda"),G.KERNEL,("collect","confidence"))
    req=dict(tag=t,key=key,seal=PINS[key],route=q["request"]["pin"],field=V.CANVAS[key],source=pin,mu=mu.tolist(),
         kernel=dev.sha,code={Path(f).name:rec.sha(Path(f).resolve()) for f in
             (__file__,V.__file__,M.__file__,M.E.__file__,D.__file__,X.__file__,P.__file__,G.__file__,H.__file__)})
    d=P.root(sc,t)
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];trace=[];proof=[]
        hist={(int(u["index"]),int(u["frame"])):u for u in H.U.table(route/"trace.csv")}
        for i,(r,j) in enumerate(zip(rows,sel)):
            h,w=int(r["H"]),int(r["W"]);assert j==int(r["index"])
            path=P.load(route/f"guide{j}.npz");raw=path["rgb"];filled=raw.copy()
            assert B.sha(raw)==r["full"] and B.sha(raw[0])==r["first"]
            cx,cz,clow=X.field(cache,j)
            assert B.sha(clow)==images[i]["Low"] and cz.any() and not cx[cz].any()
            for step in range(1,20):
                original,x,z,stamp=make(geo,draw,path["K"][step],path["E"][step],h,w,dev)
                old=hist[j,step+1]
                assert all(old[k]==u for k,u in stamp.items())
                oldguide,box=V.shrink(B.u8(original),h,w)
                assert np.array_equal(oldguide,raw[step]) and B.sha(oldguide)==old["condition"]
                assert int(z.sum())==int(old["empty"]) and not original[z].any()
                y=original.copy()
                if z.any():y[z]=D.low(x,z,mu)["smooth"]
                assert np.array_equal(y[~z],original[~z])
                if step==15:
                    assert np.array_equal(cx,x) and np.array_equal(cz,z)
                    assert np.array_equal(y[z],clow[z])
                filled[step]=V.shrink(B.u8(y),h,w)[0]
                trace.append(dict(index=j,frame=step+1,zero=int(z.sum()),masked=B.sha(z),outside=B.sha(y[~z]),
                    low=B.sha(y[z]),before=B.sha(oldguide),after=B.sha(filled[step]),changed=int((filled[step]!=oldguide).sum()),**stamp))
            versions=sets(raw,filled)
            f=d/f"all{j}.npz";P.deposit(f,rgb=filled);files.append(f)
            assert np.array_equal(P.load(f)["rgb"],filled)
            proof.append(dict(index=j,idx=r["idx"],part=r["part"],target=B.sha(filled[15]),previous=images[i]["Low"],
                         **{m:B.sha(a) for m,a in versions.items()}))
            print("F3_PATH",key,r["part"],r["idx"],len(trace),flush=True)
        for k,a in [("trace",trace),("sequences",proof)]:
            f=d/(k+".csv");rec.table(f,a);files.append(f)
        assert len(trace)==38 and len(proof)==2
        rec.seal(d,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print("F3_GUIDE",key,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scene",choices=SCENES);p.add_argument("tag");a=p.parse_args();run(a.scene,a.tag)
