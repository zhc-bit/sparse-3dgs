"""46M4c. Keep the three approved trajectories. Record both the fresh and reference 24-step readouts on scan106.
The saved reference changes no optimizer state, and every camera is replayed without observing a target image.
"""
from . import r46_stepsfit as Z
from .r46_stepsfit import *
from unittest.mock import patch
CHECK="d5de581faaa5725db3098cf521febc322b3ac49cceae665d1db875ade26a700f"
FINISHED={"24":"edb4d585f31c0f92423088f9f5817014ad90c14db08f7187b395b4f8080f946e","37":"91fa1d186ee6da10add329daa4809f8c589ee93e44f1cbca6e8e24424f9fbab9","40":"baf9d726bb850e31a407896eb25e2499a1478a191764962c3f4396a8cb2ccc7d"}
def proof():
    q=Z.proof();q["code"][Path(__file__).name]=rec.sha(Path(__file__))
    q["reuse"]=FINISHED;q["checkpoint"]="M3-strict-at-24"
    return q
def folder(t,n,phase):
    assert t=="trial3"
    return Z.folder("trial2" if phase=="pred" and str(n) in FINISHED else t,n,phase)
def request(t,n,g,h):
    if str(n) in FINISHED:return Z.request("trial2",n,g,h)
    assert n==106 and t=="trial3"
    return dict(tag=t,scan=n,gpu=g,algebra=h,**proof())
def algebra_check(t,h):
    assert t=="trial3" and h==CHECK
    Z.algebra_check("trial2",h)
def dual(n,g,p,check,rendered):
    old,states,history,rows=Z.previous(n,g)
    f,S,c0,dirs,v,meta=J.inputs(n,g);d=fn.normalize(dirs.double(),dim=-1);s=v>0.
    def draw(a,c):
        q=fn.normalize(c[None]-f.geo["xyz"],dim=1)
        return T.target(d,fn.normalize(q.double(),dim=-1),a,c0.double(),False).float().contiguous()
    views=list(P.cameras(n))[3:]
    assert [k for k,_,_ in views]==list(P.Cal.ALL)
    for name in ("GP24","GZ24","NP24","NZ24"):
        a=pull(p,name,s,states)
        b=difference(p,name,s,states)
        assert R.digest(a)==history[old[name]]["state"]
        fresh=R.digest(b);base=R.digest(a)
        for i,k,e in views:
            view=R.P.View("score",k,e,1200,1600,"readout",-1)
            c=Q.center(view);x=draw(a,c);y=draw(b,c)
            row=rows[old[name],i];assert V.msha(x)==row["color"]
            actual=rendered[name,i]
            assert all(str(actual[key])==row[key] for key in ("color","id","alpha","z","rgb"))
            assert history[old[name]]["sourceHash"]==check[name]["sourceHash"]
            nc,nr,dc,dr=0,0,0.,0.;rgb=row["rgb"];hx=V.msha(y)
            if hx!=row["color"]:
                with M.strict():
                    a0=R.render(Q.uniform(f.geo,x),view);b0=R.render(Q.uniform(f.geo,y),view)
                for key in ("alpha","id","z","rgb"):
                    assert V.msha(a0[key])==row[key]
                    if key!="rgb":assert V.msha(b0[key])==row[key]
                nc=int((x!=y).sum());nr=int((a0["rgb"]!=b0["rgb"]).sum())
                dc=float((x-y).abs().max());dr=float((a0["rgb"]-b0["rgb"]).abs().max());rgb=V.msha(b0["rgb"])
            yield dict(scan=n,method=name,camera=i,prior=base,fresh=fresh,color=hx,rgb=rgb,
                       fields=nc,pixels=nr,peakColor=dc,peakImage=dr)
def bridge(trajectory):
    def invoke(S,d,v,prior,active,p,states,m,read):
        for i,pair in trajectory(S,d,v,prior,active,p,states,m,read):
            if i==24:
                # Emit the old snapshot only at the readout. The generator retains the fresh internal continuation state.
                pair=[(name,pull(p,name,active,states),x,inv,drift,update) for name,a,x,inv,drift,update in pair]
            yield i,pair
    return invoke
def allviews(n,g,p,read=False):
    if str(n) in FINISHED:
        assert read;rec.match(p/"verified.json",FINISHED[str(n)])
        yield from Z.allviews(n,g,p,True)
        return
    assert n==106
    check={};output={}
    with patch.object(Z,"trajectory",bridge(Z.trajectory)):
        for item in Z.allviews(n,g,p,read):
            s,meta,row,_a,_k,_e=item
            if s["steps"]==24:
                check[s["method"]]=s;output[s["method"],row["camera"]]=row
            yield item
    assert len(check)==4 and len(output)==100
    detail=list(dual(n,g,p,check,output));assert len(detail)==100
    if read:assert [{k:str(v) for k,v in r.items()} for r in detail]==table(p/"dual.csv")
    else:rec.table(p/"dual.csv",detail)
    print("STEPS_DUAL",n,sum(x["fields"] for x in detail),sum(x["pixels"] for x in detail),
          max(x["peakColor"] for x in detail),max(x["peakImage"] for x in detail),flush=True)
@torch.no_grad()
def seal(t,n,g,h):
    p=folder(t,n,"pred");req=request(t,n,g,h);st=R.now()
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);train=[];rows=[]
        for s,z,w,a,_,_ in allviews(n,g,p):
            if len(rows)%25==0:
                train.append(s)
                print("STEPS_SOURCE",n,s["method"],round(s["deployed"],5),round(s["update"],7),flush=True)
            rows.append(w)
        assert len(rows)==25*len(NAMES) and [r["method"] for r in train]==list(NAMES)
        rec.table(p/"source.csv",train);rec.table(p/"predictions.csv",rows);rec.put(p/"inputs.json",z)
        files=[p/y for y in ("request.json","source.csv","predictions.csv","inputs.json","dual.csv")]
        files.extend(p/(m+c+str(i)+".npz") for m in MODES for i in STEPS if i!=24 for c in INIT)
        files.extend(p/(m+c+"24-delta.npz") for m in MODES for c in INIT)
        rec.seal(p,req,files,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
    rec.verify(p,req)
    print("STEPS_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,h):
    algebra_check(t,h);pins={}
    for g,ns in D.W.PART.items():
        for n in ns:
            p=folder(t,n,"pred");rec.verify(p,request(t,n,g,h))
            pins[str(n)]=rec.sha(p/"verified.json")
            if str(n) in FINISHED:assert FINISHED[str(n)]==pins[str(n)]
    assert set(pins)==set(map(str,DEV))
    p=home(t)/"lock";req=dict(tag=t,pins=pins,algebra=h,**proof())
    rec.put(p/"request.json",req);rec.seal(p,req,[p/"request.json"]);rec.verify(p,req)
    print("STEPS_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("mode",choices=("check","pred","lock"));a=cli.parse_args()
    t="trial3";algebra_check(t,CHECK)
    if a.mode=="check":
        for g,ns in D.W.PART.items():
            for n in ns:
                if n==106:continue
                p=folder(t,n,"pred");rec.match(p/"verified.json",FINISHED[str(n)]);rec.verify(p,request(t,n,g,CHECK))
                assert len(table(p/"predictions.csv"))==625
                print("STEPS_REUSE",n,FINISHED[str(n)],flush=True)
    elif a.mode=="pred":
        assert os.environ["CUDA_VISIBLE_DEVICES"]=="1" and 106 in D.W.PART["1"]
        R.setup();torch.cuda.reset_peak_memory_stats();seal(t,106,"1",CHECK)
    else:lock(t,CHECK)
