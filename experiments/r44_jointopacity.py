"""G15-M. Assess shared nonzero opacity, independent of any proposed output changes."""
from . import r44_mipmaskread as A
from .r44_mipmaskread import F,P,H,T,B,N,rec,Path,torch,np,argparse,math,gc,time,SCENES,fn,mean
PINS={"PINbonsai3":"dcf3ef85518fdfdb4b10de7b9bac3c0dca447872b3f19077bd673c617a1e6437","PINgarden3":"944511bb1f387cb5cbad70c818a05cca6302f3940e1151ceb40c518f0b4c116b","PINbonsai5":"f71c33a948ad6b446d9df0c35afcff3b422feb80783b4e3404a5071b503f69c2","PINgarden5":"3e0f934a8da63202ff72495f4a8851254ae3c4756509c060f2d3f44c1819e274","RESULTbonsai3":"f050a956ed65dac197e1ed17136c39e204fb442d8dd366ee2a8c37197fbc83e5","RESULTbonsai5":"20a3a50c93ae26dc5dffa578b5c08480914f83d0f8f81761b629f92781d21b34","RESULTgarden5":"44192a28d5d3cf49bb2cd94ab428830897c0a03a45c5c7a4c20e8c0f95085268","RESULTgarden3":"aa7a7e451a18993622751b44bb89d32c05f7c80ba90d13aca7e2c813e88a2195"}
GROUP=("M0","K")
def tensor(a):return torch.as_tensor(a,device="cuda").double()
def masks(out,gt):
    am,ak=[tensor(out[k][3]) for k in GROUP]
    cm,ck=[a>0 for a in [am,ak]]
    for v,q in zip(GROUP,[cm,ck]):assert np.array_equal((~q).cpu().numpy(),out[v][1])
    h,w=am.shape
    yy=(torch.arange(h,device="cuda").double()+.5)/h
    xx=(torch.arange(w,device="cuda").double()+.5)/w
    core=((xx>=.15)&(xx<=.85))[None]&((yy>=.15)&(yy<=.85))[:,None]
    shared=cm&ck;good=(am>=.5)&(ak>=.5)
    high=(am>=.9)&(ak>=.9)
    gray=gt.mean(2)[None,None]
    dil=lambda a:fn.max_pool2d(a,3,1,1)[0,0]
    strong=dil(gray)+dil(-gray)>=.08
    groups=dict(Full=torch.ones_like(cm),BothHit=shared,Both50=good,Both90=high,
         Mweak=shared&(am<.5)&(ak>=.5),Kweak=shared&(ak<.5)&(am>=.5),Low=shared&(am<.5)&(ak<.5))
    for prefix,z in [("Hit",shared),("High",high),("Good",good)]:
        for name,m in [("Edge",strong),("Flat",~strong),("Center",core),("Periphery",~core)]:
            groups[prefix+name]=z&m
    def bins(a):return [(a>0)&(a<=.1),(a>.1)&(a<.5),(a>=.5)&(a<.9),a>=.9]
    for i,u in enumerate(bins(am)):
        for j,v in enumerate(bins(ak)):groups[f"M{i}K{j}"]=u&v
    return groups
def analyze(j,cam,im,arms,pred,old):
    y=tensor(im)/255.;g=masks(arms,y)
    mask=torch.stack([z.flatten() for z in g.values()]).double()
    sizes=mask.sum(1).tolist()
    assert sizes[0]==im.shape[0]*im.shape[1] and sum(sizes[-16:])==sizes[1]==sum(sizes[4:7])+sizes[2]
    results=[]
    for mode,key in [("Raw","Raw"),("Both","Conditional")]:
        # Both uses conditional colors everywhere inside the shared support.
        err=[]
        for v in GROUP:
            if mode=="Both":assert np.array_equal(pred[v]["Both"][g["BothHit"].cpu().numpy()],pred[v]["Cond"][g["BothHit"].cpu().numpy()])
            x=tensor(pred[v][mode])-y;c=x.mean(2)
            err.extend([x.square().mean(2),c.square(),(x-c[...,None]).square().mean(2)])
        s=(mask@torch.stack(err).flatten(1).T).tolist()
        real=old[j,mode]
        assert int(real["N"])==sizes[1]
        for v,e in zip(GROUP,[s[1][0],s[1][3]]):assert abs(float(real[v])-e)<1.e-5
        M,K=s[0][0],s[0][3];delta=M-K
        scale=math.log1p(delta/K)*10./(math.log(10.)*delta) if delta!=0. else 10./(M*math.log(10.))
        assert abs(scale*(s[1][0]-s[1][3])-float(real["contribution"]))<1.e-8
        for name,n,r in zip(g,sizes,s):
            m,b,c,k,d,e=r
            assert abs(m-b-c)<1.e-5 and abs(k-d-e)<1.e-5
            row=dict(index=j,idx=cam["idx"],part=cam["part"],mode=key,group=name,N=int(n),M0=m,K=k,Mlight=b,Klight=d,
                     Mcolor=c,Kcolor=e,db=(m-k)*scale,light=(b-d)*scale,color=(c-e)*scale,full=scale*delta)
            results.append(row)
        assert abs(sum(x["db"] for x in results[-16:])-float(real["contribution"]))<1.e-8
    return results
def total(scene,rows):
    ans=[]
    for key in ["Raw","Conditional"]:
        for v in dict.fromkeys(r["group"] for r in rows):
            base=[r for r in rows if r["mode"]==key and r["group"]==v]
            assert len(base)==10
            for part in ["all","near","wide"]:
                g=[r for r in base if part=="all" or r["part"]==part]
                assert len(g)==(10 if part=="all" else 5)
                t=dict(scene=scene,inputs=N,part=part,mode=key,group=v,views=sum(z["N"]>0 for z in g),
                 wins=sum(z["M0"]>z["K"]+1.e-10 for z in g))
                t.update({k:sum(z[k] for z in g) for k in ["N","M0","K","Mlight","Klight","Mcolor","Kcolor"]})
                t.update({k:mean(z[k] for z in g) for k in ["db","light","color","full"]})
                ans.append(t)
    return ans
@torch.no_grad()
def run(sc):
    h=PINS["PIN"+sc+str(N)];r=PINS["RESULT"+sc+str(N)]
    p=P.root(sc,"mask1");rec.match(p/"verified.json",h);req=rec.verify(p)["request"]
    state,obs,m=F.state(sc,"mask1");assert m==req
    sealed=H.U.table(p/"sealed.csv");assert len(sealed)==10
    b=B.folder(sc,"mask1");rec.match(b/"verified.json",r);assert rec.verify(b)["request"]["pin"]==h
    old={(int(x["index"]),x["method"]):x for x in H.U.table(b/"decomposition.csv") if x["region"]=="BothHit"}
    assert len(old)==100
    test=P.dest(sc)/"test";assert rec.verify(test)["request"]["lock"]==state[3]["lock"]
    target=B.folder(sc,"joint1")
    req=dict(scene=sc,inputs=N,pin=h,prior=r,test=rec.sha(test/"verified.json"),
         code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,A.__file__,F.__file__)})
    if not (target/"verified.json").exists():
        st=time.monotonic();torch.cuda.reset_peak_memory_stats();rec.put(target/"request.json",req)
        rows=[]
        for j,(cam,hw) in enumerate(state[4]):
            record,pred,out=F.draw(state,j,obs[j])
            assert {k:str(v) for k,v in record.items()}==sealed[j]
            im=B.imgread(test/cam["name"]);assert tuple(hw)==im.shape[:2]
            rows+=analyze(j,cam,im,out,pred,old)
            print("JOINT",sc,N,j,len(rows),flush=True)
            del pred,im,out;gc.collect()
        bins=total(sc,rows);assert len(rows)==700 and len(bins)==210
        rec.table(target/"views.csv",rows);rec.table(target/"bins.csv",bins)
        rec.seal(target,req,[target/q for q in ["request.json","views.csv","bins.csv"]],seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(target,req);print("JOINT_LOCK",sc,N,rec.sha(target/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;T.setup()
    for sc in SCENES:run(sc);gc.collect();torch.cuda.empty_cache()
