"""45B4a. Causal multihop RAFT from real frame zero with the exact 45B3g graph.
The four discarded frames are audited separately. Use only images for tracking."""
from . import r45_vgraph as G,r45_graphpair as Audit
from .r45_vgraph import B,V,Q,Path,np,cv2,torch,sha,time,getnet,gc,image,sample,step,direct_batch
from .r45_trackref import argparse,csv,json
import hashlib
LOCK={"37":"0b090c5ffd508e418030c802c1f41ad19965e9f0e6dd30075143787ae4491369","40":"bcad569ca0b1687d096a63e0c48ac7dfdd6d95cfc4181dc6d269b3669c83bf64"}
EXT={"37":"9f2ad4f285492ebf0735751acdb3603d4310963eef5d3747feddbb064da353ba","40":"69245dfaf91705e886d0afb9c9e33b133cf95f840a27c2102efad053e40af1a3"}
SAMPLER="7ea9aca785eb7140e7b24cb81d3a66ded1386c111f533213fa5cd1bf2fe3c203"
def graph(net):
    def follow(seq,a):
        ref=a["src"][0];xy=a["anchorUV"].astype("f4").copy();xy[:,0]-=128
        uv={-1:xy};ok={-1:np.ones(len(xy),bool)}
        frames=[V.mono(v)[:,128:896].copy() for v in list(seq)+[ref]]
        inputs=[image(v) for v in list(seq)+[ref]]
        offset=np.stack(np.meshgrid(np.arange(-4,5),np.arange(-4,5)),-1).reshape(1,81,2)
        gaps=[];scores=[];counts=[];strict=[];paths=[]
        for j in range(len(seq)):
            origins=[-1]+[j-d for d in [1,2,4,8] if j>=d]
            proposals=[]
            for k in range(0,len(origins),3):
                t=origins[k:k+3]
                flows=direct_batch(net,[item for i in t for item in (inputs[i],inputs[j])])
                for i,f,b in zip(t,flows[::2],flows[1::2]):
                    proposals.append(step(frames,i,j,uv[i],ok[i],f,b,offset))
            loc,valid,ncc,fb=(np.stack(q,axis=1) for q in zip(*proposals))
            pair=(np.linalg.norm(loc[:,:,None]-loc[:,None],axis=-1)<=3.)&valid[:,None,:]&valid[:,:,None]
            size=pair.sum(2)
            winner=(size+.05*ncc-.01*fb.clip(0,2)).argmax(1)
            take=pair[np.arange(len(xy)),winner]
            chosen=xy.copy()
            ct=take.sum(1)
            for row in np.where(ct)[0]:
                chosen[row]=np.median(loc[row,take[row]],axis=0)
                assert ct[row]==size[row].max()
            uv[j]=chosen;ok[j]=ct>0
            gaps.append(fb[np.arange(len(xy)),winner]);scores.append(ncc[np.arange(len(xy)),winner]);counts.append(ct)
            paths.append(chosen+[128,0]);strict.append(ct>=(2 if j else 1))
        return {k:np.stack(v) for k,v in dict(uv=paths,fb=gaps,ncc=scores,count=counts,keep=[ok[j] for j in range(len(seq))],keep2=strict).items()}
    return follow

def base(n):
    p=B.ROOT/"motion"/"graph1"/f"scan{n}"/"viewcrafter"
    v=B.read(p/"verified.json",LOCK[str(n)])
    for f,h in v["files"].items():assert sha(p/f)==h
    for f in [G.__file__,Q.__file__,V.__file__,B.__file__]:
        k=Path(f).resolve();assert sha(k)==Audit.PIN[k.name]
    with (p/"frames.csv").open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==128
    return p,rows
def inputs(n,arm):
    a=V.get(n,arm);d=B.ROOT/"extend1/guides"/f"scan{n}"
    v=B.read(d/"verified.json",EXT[str(n)])
    f=d/(arm+".npz");assert sha(f)==v["files"][f.name]
    with np.load(f,allow_pickle=False) as z:
        b=dict(a)
        for k in ["E","eligible","rgb","visible","hold","uv","exposed"]:
            x=z[k]
            if k in ["visible","hold"]:x=np.unpackbits(x,axis=-1).astype(bool)
            name="src" if k=="rgb" else k
            assert np.array_equal(a[name],x[:16])
            b[name]=x
    return a,b
def pair(n,arm,seed,a,b,t):
    d=B.ROOT/t/"video"/f"scan{n}"/f"{arm}-{seed}";p=d/"verified.json";pin=sha(p)
    z=B.read(p,pin)
    assert z["keep"]==16 and z["drop"]==4
    for f,h in z["files"].items():assert sha(d/f)==h
    q=json.loads((d/"request.json").read_bytes());rng=json.loads((d/"rng.json").read_bytes())
    assert q["extend"]==EXT[str(n)] and q["seed"]==seed and q["arm"]==arm and q["scan"]==n
    assert q["code"]["r45_longvideo.py"]==SAMPLER
    assert all(q[k]==v for k,v in a["meta"].items())
    for k in ("prefix","condition","tokens","latent"):assert rng["observed"][k]==rng["prefix_control"][k]
    assert len(rng["observed"]["prefix"])==len(rng["observed"]["extra"])==51
    x=np.load(d/"all20.npy",allow_pickle=False)
    assert x.shape==(20,576,1024,3) and np.array_equal(x[:16],np.load(d/"frames.npy",allow_pickle=False))
    y,ref,sec,peak=V.generated("viewcrafter",n,arm,seed,a);assert q["baseline"]==ref
    x[:,:,:128]=0;x[:,:,896:]=0
    return y,x,pin,dict(seconds=z["seconds"],peak=z["peak"],origTime=sec,origPeak=peak)
def evaluate(n,arm,seed,kind,a,im,flow):
    assert len(im)==len(flow["uv"])==len(a["E"])
    assert np.array_equal(flow["keep"],flow["count"]>0)
    assert np.array_equal(flow["keep2"][1:],flow["count"][1:]>=2)
    rows=[];poses=[]
    for i in range(len(im)):
        mask=a["visible"][i]&~a["hold"][i]
        mask[:,:128]=False;mask[:,896:]=False
        assert mask.any()
        diff=np.abs(im[i].astype("i2")-a["src"][i])
        mae=float(diff[mask].mean())
        for tag in ("keep","keep2"):
            f=dict(flow,keep=flow[tag]);r,e=V.pose(a,i,f)
            if tag=="keep":poses.append(e)
            valid=f["keep"][i]&a["eligible"][i]
            c=a["E"][i];X=a["anchor"]
            expect,dep=V.proj(X,a["K"],c[:3,:3],c[:3,3])
            d=np.linalg.norm(expect-flow["uv"][i],axis=1)
            assert np.all(dep[valid]>.01)
            r.update(scan=n,arm=arm,seed=seed,model=kind,trackmode=tag,kept=int(i<16),
               close=int((valid&(d<=3.)).sum()),checks=int((valid&(~a["fit"])&(d<=3.)).sum()),
               match=int(valid.sum()),known=mae,refArea=int(mask.sum()),ready=int(r["fit"]>=12 and r["test"]>=8))
            rows.append(r)
    return rows,np.stack(poses)
def summary(rows):
    k=rows[0];z={u:k[u] for u in ("scan","arm","seed","model","trackmode")}
    for name,idx in [("start",range(2,11)),("late",range(11,17)),("end",[16]),("trim",range(17,21))]:
        u=[r for r in rows if r["frame"] in idx]
        z[name+"N"]=len(u)
        z[name+"OK"]=sum(r["good"] for r in u)
        z[name+"Ready"]=sum(r["ready"] for r in u)
        for p in ("expectedpx","holdmed","inliers","fit","test","track","close","checks","known","ratio","rotation","transverse"):
            b=[r[p] for r in u if (r[p]>=0. if p in ("expectedpx","holdmed") else r["good"] if p in ("ratio","rotation","transverse") else True)]
            z[name+p]=float(np.median(b)) if b else -999.
    return z
@torch.no_grad()
def run(n,t,out):
    assert n in B.SCANS and t.isalnum() and out.isalnum()
    cv2.setNumThreads(1);start=time.monotonic();p,old=base(n)
    net=getnet().requires_grad_(False)
    dest=B.ROOT/out/"track"/f"scan{n}";dest.mkdir(parents=True,exist_ok=False)
    req=dict(input=t,output=out,scan=n,original=LOCK[str(n)],extend=EXT[str(n)],sampler=SAMPLER,
            code=sha(Path(__file__).resolve()),graph=Audit.PIN,raft=G.SHA)
    assert G.SHA=="ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322"
    B.write(dest/"request.json",req);files=[dest/"request.json"];report=[];frames=[];videos=[]
    for arm in B.ARMS[:2]:
        a,b=inputs(n,arm)
        for seed in B.SEEDS:
            y,x,h,detail=pair(n,arm,seed,a,b,t)
            delta=np.abs(y[:,:,128:896].astype("i2")-x[:16,:,128:896])
            detail.update(scan=n,arm=arm,seed=seed,pin=h,first=float(delta[0].mean()),last=float(delta[-1].mean()),
                whole=float(delta.mean()),early=float(delta[1:10].mean()),late=float(delta[10:].mean()))
            videos.append(detail)
            with np.load(p/f"viewcrafter-{arm}-{seed}.npz",allow_pickle=False) as data:orig={k:data[k] for k in data.files}
            ref,_=evaluate(n,arm,seed,"Native",a,y,orig)
            lookup={int(q["frame"]):q for q in old if q["arm"]==arm and int(q["seed"])==seed}
            assert len(lookup)==16
            for r in ref:
                if r["trackmode"]=="keep":
                    assert all(r[k]==int(lookup[r["frame"]][k]) for k in ("good","fit","test","inliers","cells","track"))
            # Primary endpoints are read from the original function using the trimmed 16 only.
            f=G.graph(net)(x[:16],a)
            u,e=evaluate(n,arm,seed,"Extend",a,x[:16],f)
            full=graph(net)(x,b)
            for k,v in f.items():assert np.array_equal(v,full[k][:16]),k
            tail,poses=evaluate(n,arm,seed,"Extend",b,x,full)
            assert [r for r in tail if r["kept"]]==u
            d=dest/f"{arm}-{seed}.npz"
            with d.open("xb") as stream:np.savez_compressed(stream,**full,estimate=poses)
            files.append(d);frames+=ref+tail
            for group in (ref,tail):
                for mode in ("keep","keep2"):report.append(summary([r for r in group if r["trackmode"]==mode]))
            print("TRIM_CHECK",n,arm,seed,*[r["lateOK"] for r in report[-4:]],flush=True)
            del y,x,full,f;gc.collect()
    assert len(frames)==288 and len(report)==16
    for key,rows in [("summary",report),("frames",frames),("clips",videos)]:
        z=dest/(key+".csv");V.table(z,rows);files.append(z)
    B.write(dest/"verified.json",dict(request=req,files={p.name:sha(p) for p in files},seconds=time.monotonic()-start))
    print("TRIM_LOCK",n,sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scan",type=int,choices=B.SCANS,required=True)
    p.add_argument("--tag",default="extend1");p.add_argument("--out",default="extend1")
    a=p.parse_args();assert __debug__;run(a.scan,a.tag,a.out)
