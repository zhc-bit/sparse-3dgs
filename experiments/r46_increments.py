"""46M5. Query-adaptive use of late colour increments under fixed three-observation surface geometry."""
from . import r46_stepsbridge as J
from .r46_stepsfit import P,B,M,R,V,D,Q,C,T,fn,io,rec,Path,torch,np,table,argparse,gc,os,DEV
import math
LOCK="e70a0467897587930a83a3e5234ed9ad71ea331408dbecae2543db7d8a78200f"
ROOT=rec.checked(rec.base(46)/"results/46M5-support")
NAMES=("KFree","GZ12","GZ24","Support","Reverse","Half","Energy","Shuffle","Mass")
K0=sum(T.scale(False))
def home(t):
    assert t.isalnum() and __debug__
    return rec.checked(ROOT/t)
def path(t,n,key):
    assert n in DEV and key in ("pred","read")
    return home(t)/key/f"scan{n}"
def proof():
    return dict(previous=LOCK,methods=list(NAMES),kernel=list(T.W),code={**J.proof()["code"],Path(__file__).name:rec.sha(Path(__file__))})
def matrix(d,v):
    assert d.dtype==v.dtype==torch.float64 and torch.isfinite(v).all() and v.min()>=0
    h=torch.empty_like(d);eye=torch.eye(3,device=v.device,dtype=v.dtype)[None]
    for sl in C.slices(len(v)):
        g=T.kernel(d[sl],d[sl],False)
        p=v[sl].sqrt();a=eye+p[:,:,None]*g*p[:,None]
        h[sl]=p[:,:,None]*torch.linalg.solve(a,torch.diag_embed(p))
    assert torch.isfinite(h).all()
    return h
def weight(d,e,h):
    k=T.kernel(e[:,None,:],d,False)
    return ((k@h@k.transpose(1,2))[:,0,0]/K0)
def mass(v):
    s=v.double().sum(1)*K0
    return s/(1.+s)
def shift(v):
    a=(v>0).long()
    group=a[:,0]+2*a[:,1]+4*a[:,2]
    out=torch.arange(len(a),device=a.device)
    for i in range(8):
        mask=group==i;ids=out[mask].clone()
        if len(ids)>1:out[mask]=torch.roll(ids,len(ids)//2)
    assert torch.equal(group,group[out]) and torch.equal(out.sort()[0],torch.arange(len(a),device=a.device))
    return out
def weights(delta,q,ids,big):
    small=delta.double().square().sum(1)
    target=(small*q.square()).sum()
    s=(target/small.sum().clamp_min(1.e-50)).sqrt()
    assert torch.isfinite(s) and s>=0 and s<=1.+1.e-12
    return dict(Support=q,Reverse=1.-q,Half=q.new_full(q.shape,.5),Energy=s.expand_as(q),Shuffle=q[ids],Mass=big)
def unit():
    torch.manual_seed(461305);torch.set_num_threads(2)
    records=[]
    for i in range(12):
        m=192
        d=fn.normalize(torch.randn((m,3,3),dtype=torch.float64),dim=-1)
        if i%4==1:d[:,1:]=d[:,:1].clone()
        if i%4==2:d[:,1]=-d[:,0]
        if i%4==3:d[:,2]=fn.normalize(d[:,0]+1.e-8*d[:,1],dim=1)
        v=torch.rand((m,3),dtype=torch.float64)*10
        flags=torch.arange(m)%8
        for j in range(3):v[(flags&(1<<j))==0,j]=0.
        e=fn.normalize(torch.randn((m,3),dtype=torch.float64),dim=-1)
        if 4<=i<8:e=d[:,0].clone()
        if i>=8:e=-d[:,1].clone()
        X=T.explicit(d,False);y=T.explicit(e[:,None],False)
        diag=torch.tensor([x for j,x in enumerate(T.W) for _ in range(2*j+1)],dtype=v.dtype)
        post=torch.diag(diag)[None]+X.transpose(1,2)@(v[:,:,None]*X)
        frac=1.-(y@torch.linalg.solve(post,y.transpose(1,2)))[:,0,0]/K0
        q=weight(d,e,matrix(d,v));cap=mass(v);ids=shift(v)
        err=float((q-frac).abs().max())
        assert err<1.e-8 and (q<=cap+1.e-8).all() and (q>=-1.e-10).all()
        assert (q[flags==0]==0).all()
        if i==5:assert (cap-q).abs().max()<1.e-8
        change=torch.randn((m,3),dtype=q.dtype)
        w=weights(change,q,ids,cap)
        a=(w["Support"][:,None]*change).square().sum();b=(w["Energy"][:,None]*change).square().sum()
        assert abs(float(a-b))<1.e-9
        records.append(dict(test=i,rows=m,min=float(q.min()),max=float(q.max()),error=err,energy=float((a-b).abs())))
    return records
def algebra(t):
    p=home(t)/"algebra";rows=unit()
    rec.table(p/"checks.csv",rows);rec.seal(p,proof(),[p/"checks.csv"]);rec.verify(p,proof())
    print("SUPPORT_TEST",rec.sha(p/"verified.json"),max(r["error"] for r in rows),flush=True)
def certify(t,h):
    p=home(t)/"algebra";rec.match(p/"verified.json",h);rec.verify(p,proof())
def inputs(n,g):
    lock=J.home("trial3")/"lock";rec.match(lock/"verified.json",LOCK);q=rec.verify(lock)["request"]
    assert q==dict(tag="trial3",algebra=q["algebra"],pins=q["pins"],**J.proof())
    p=J.folder("trial3",n,"pred")
    rec.match(p/"verified.json",q["pins"][str(n)]);rec.verify(p,J.request("trial3",n,g,q["algebra"]))
    rows={(x["method"],int(x["camera"])):x for x in table(p/"predictions.csv")}
    logs={x["method"]:x for x in table(p/"source.csv")}
    _,states,_,_=J.Z.previous(n,g)
    f,S,c0,dirs,v,meta=J.Z.J.inputs(n,g);s=v>0.
    assert torch.isfinite(v).all() and (v>=0).all()
    d=fn.normalize(dirs.double(),dim=-1)
    def get(m):
        # Replay exactly the state chosen at the M4c readout. The three reused
        # trials retain their sealed sparse deltas. Only 106 used the M3 bridge.
        if m=="GZ24" and str(n) in J.FINISHED:
            a=J.Z.difference(p,m,s,states)
        else:
            a=J.Z.pull(p,m,s,states)
        assert R.digest(a)==logs[m]["state"]
        return a
    op=get("GZ12");en=get("GZ24")
    inp=rec.read(p/"inputs.json")
    assert inp["support"]==meta["support"] and inp["directions"]==meta["directions"]
    return f,c0,d,v.double(),op,en,rows
def per_view(f,c0,d,v,op,en,h,z,ids,c):
    e=fn.normalize(fn.normalize(c[None]-f.geo["xyz"],dim=1).double(),dim=-1)
    a=T.target(d,e,op,c0.double(),False).float().contiguous()
    b=T.target(d,e,en,c0.double(),False).float().contiguous()
    q=weight(d,e,h);assert torch.isfinite(q).all() and q.min()>=-1.e-8 and (q<=z+1.e-7).all()
    q=q.clamp(0.,1.)
    assert not q[v.sum(1)==0].any()
    delta=b.double()-a.double()
    w=weights(delta,q,ids,z)
    change=delta.square().sum(1);energy=(change*q.square()).sum()
    same=(change*w["Energy"].square()).sum()
    assert abs(float(same-energy))<1.e-10*max(1.,float(energy))
    band=q.mul(3.).long().clamp(0,2)
    for name in NAMES:
        if name=="KFree":x=f.run(c)
        elif name=="GZ12":x=a
        elif name=="GZ24":x=b
        else:x=(a.double()+w[name][:,None]*delta).float().contiguous()
        if name!="KFree":assert torch.equal(x[v.sum(1)==0],a[v.sum(1)==0])
        assert torch.isfinite(x).all()
        diff=x.double()-a.double();clip=((x<0)|(x>1))
        info=dict(mean=float(q.mean()),proxy=float(z.mean()),energy_weight=float(w["Energy"][0]),energy=float(energy),
                  actual=float(diff.square().sum()),clipped=int(clip.sum()),n=x.numel(),
                  low=int((band==0).sum()),high=int((band==2).sum()),q=R.digest(q))
        yield name,x,info,band
@torch.no_grad()
def images(n,g):
    f,c0,d,v,op,en,refs=inputs(n,g);h=matrix(d,v);z=mass(v);ids=shift(v)
    for i,k,e in list(P.cameras(n))[3:]:
        view=R.P.View("score",k,e,1200,1600,"readout",-1);c=Q.center(view)
        for name,x,extra,band in per_view(f,c0,d,v,op,en,h,z,ids,c):
            with M.strict():a=R.render(Q.uniform(f.geo,x),view)
            row=dict(scan=n,method=name,camera=i,color=V.msha(x),**{k:V.msha(a[k]) for k in ("id","alpha","z","rgb")},**extra)
            ref=refs.get((name,i),refs["KFree",i])
            keys=["id","alpha","z"]+(["color","rgb"] if name in NAMES[:3] else [])
            assert all(row[key]==ref[key] for key in keys),(n,i,name)
            yield row,a,band,k,e
def spec(t,n,g,h):
    return dict(tag=t,scan=n,gpu=g,algebra=h,**proof())
@torch.no_grad()
def pred(t,n,g,h):
    certify(t,h);d=path(t,n,"pred");req=spec(t,n,g,h);start=R.now()
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);rows=[]
        for row,*_ in images(n,g):rows.append(row)
        assert len(rows)==25*len(NAMES)
        rec.table(d/"predictions.csv",rows)
        rec.seal(d,req,[d/"request.json",d/"predictions.csv"],seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print("SUPPORT_PRED",n,rec.sha(d/"verified.json"),flush=True)
def lock(t,h):
    certify(t,h);root=home(t)/"lock";pins={}
    for g,part in D.W.PART.items():
        for n in part:
            p=path(t,n,"pred");rec.verify(p,spec(t,n,g,h));pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    q=dict(tag=t,pins=pins,algebra=h,**proof())
    rec.put(root/"request.json",q);rec.seal(root,q,[root/"request.json"]);rec.verify(root,q)
    print("SUPPORT_LOCK",rec.sha(root/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("test","pred","lock"));p.add_argument("tag")
    p.add_argument("--gpu",choices=D.W.PART);p.add_argument("--pin");a=p.parse_args()
    assert __debug__
    if a.phase=="test":algebra(a.tag)
    elif a.phase=="lock":lock(a.tag,a.pin)
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu;R.setup()
        for n in D.W.PART[a.gpu]:
            torch.cuda.reset_peak_memory_stats();pred(a.tag,n,a.gpu,a.pin);gc.collect();torch.cuda.empty_cache()
