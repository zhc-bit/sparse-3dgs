"""44G16-M fixed views. Seal all layers and reconstructed raster results before observing target photos."""
from . import r44_sharedfit as A,r44_mipmask as F
from .r44_sharedfit import U,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp,C
from .r44_colorop import D
from statistics import mean
REF={"bonsai5":"5eb2f0c3a97102df374998f52b05be5df3c095ef959530592dfc56a2e8e49b04","bonsai3":"17c732c38c8ec510d9c82989faf56897606495fe40178ba4e54c8bd881f5b810","garden5":"00bd09e78bc7448edd92bbbe23e2eba057ccedb60092c47ec1f872a1f121cfc0","garden3":"475cd2cb2c52efa98a43513624a28e98e2bdbafcd39b8dc25f664a502442702c"}
MODELS=["M0","K"]
HEADS=["AsIs","MeanDC","MeanSH3"]
MODES=["Raw","Both"]
def load(sc,tag,pin):
    d=U.dest(sc,tag,"all");rec.match(d/"verified.json",pin);q=rec.verify(d)["request"]
    assert q["scene"]==sc and q["inputs"]==N and q["tag"]==tag
    prior=REF[sc+str(N)]
    pc=P.root(sc,"common1");rec.match(pc/"verified.json",prior)
    r=rec.verify(pc)["request"];assert r==D.proof(sc,r["m0"],"common1")
    state=D.load(sc,r["m0"]);old=H.U.table(pc/"sealed.csv");assert len(old)==10
    m,F0,draw,meta,cams,records,cert,mu=state
    heads={}
    for k in MODELS:
        p=U.dest(sc,tag,k);rec.match(p/"verified.json",q["arms"][k])
        req,_=A.ticket(sc,k,tag,q["pin"]);rec.verify(p,req)
        info=req["source"];g=info["geometry"]
        assert np.array_equal(np.array(info["mu"],"f4"),mu) and info["meta"]==meta
        assert info["model"]==(r["m0"] if k=="M0" else r["k"])
        x=m.get_xyz if k=="M0" else F0["xyz"]
        count=len(x);assert count==info["n"]
        base=torch.as_tensor(np.load(p/"base.npy",allow_pickle=False),device="cuda")
        assert base.shape==x.shape and base.is_contiguous() and base.min()>=0 and base.max()<=1.
        heads[k]=(base,C.runner(C.load(),x,C.stream(p/"angles.bin",count,g)))
    return state,old,heads
def runview(state,old,heads,j):
    pc,geo,draw,meta,cams,_,_,mu=state
    cam,hw=cams[j];h,w=hw;k,e=B.camera(cam,w,h)
    ref,out=D.draw(state,j);assert {v:str(x) for v,x in ref.items()}==old[j]
    answer={};proof=dict(index=j,idx=cam["idx"])
    for label in MODELS:
        dc,fun=heads[label];base,z,_,alpha=out[label]
        if label=="M0":
            original,view,opaq,_=U.call(pc,k,e,h,w,dc)
            assert B.sha(sh.numpy(opaq))==ref["M0alpha"]
            def render(x):
                a=S0.render(view,*S0.set_rgb(original,x.clamp(0.,1.).contiguous()))
                return a["rgb"],a["alpha"]
        else:
            mat=Q.invert_unit(e,meta["unit"]);view=S0.calibration(k,mat,h,w)
            def render(x):
                data=dict(geo,color=x,origin=x.new_empty((len(x),0)),coeff=x.new_empty((len(x),0,3)))
                r=sh.rays(data,k,mat,h,w)
                return r["rgb"],r["alpha"]
        bank={}
        for name in HEADS:
            if name=="AsIs":arms=base
            else:
                x=dc if name=="MeanDC" else fun(view.raster_settings.campos)
                y,a=render(x)
                assert B.sha(sh.numpy(a))==ref[label+"alpha"]
                arms,z0,_,_=D.options(y,a,mu)
                assert np.array_equal(z0,z)
            for key in MODES:
                bank[name,key]=arms[key]
                proof[label+name+key]=B.sha(arms[key])
        proof[label+"alpha"]=ref[label+"alpha"]
        answer[label]=bank
    strong=(out["M0"][3]>=.9)&(out["K"][3]>=.9)
    joint=~(out["M0"][1]|out["K"][1])
    return cam,proof,answer,strong,joint
def request(sc,t,pin,source):
    return dict(scene=sc,inputs=N,source=source,tag=t,pin=pin,prior=REF[sc+str(N)],heads=HEADS,modes=MODES,
         code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,A.__file__,D.__file__,U.__file__,B.__file__,S0.__file__)})
@torch.no_grad()
def lock(sc,t,pin,source):
    req=request(sc,t,pin,source);dest=P.root(sc,t)
    if not (dest/"verified.json").exists():
        st=timestamp();rec.put(dest/"request.json",req);torch.cuda.reset_peak_memory_stats()
        state,old,heads=load(sc,source,pin);rows=[]
        for j in range(10):
            cam,proof,ans,s,u=runview(state,old,heads,j)
            rows.append(proof)
            print("FIXED",sc,N,j,int(s.sum()),int(u.sum()),flush=True)
            del ans;gc.collect()
        f=dest/"sealed.csv";rec.table(f,rows)
        rec.seal(dest,req,[dest/"request.json",f],seconds=timestamp()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(dest,req)
    print("FIXED_LOCK",sc,N,rec.sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="shared1");p.add_argument("--tag",default="same1")
    p.add_argument("--bonsai",required=True);p.add_argument("--garden",required=True)
    a=p.parse_args();assert __debug__;T.setup()
    for sc,h in zip(SCENES,[a.bonsai,a.garden]):
        lock(sc,a.tag,h,a.source);gc.collect();torch.cuda.empty_cache()
