"""46P4. A common RGB readout applied ONLY where rendered transmittance is exactly one.
No novel-photo, reference depth or evaluation mask is used here. K5 and DPS run in separate processes.
"""
from . import r46_dplock as D, r46_kviews as K, r46_matsetup as A
from .r46_dplock import V as B,T,I,rec,SIX,IDS,Path,table,np,argparse
from .r46_kviews import R,Q,M,V,torch,gc
from scipy.ndimage import distance_transform_edt
import time,cv2,os
H="e8f77cf17fd2ccdd1df2c0eaab66fee0629153fd21e50c5894b4ced7bb9b5c9e"
BASE=rec.checked(rec.base(46)/"results/46P4-readout")
TAGS=("K5","DPS")
METHODS=("Black","Gray","Source","Nearest","Low","Shift")
GROUP={"0":(55,65,83),"1":(63,69,97)}
def where(t,stage,n=None,tag=None):
    assert t.isalnum() and stage in ("pred","score","lock")
    if stage=="lock":
        assert n is tag is None
        return rec.checked(BASE/t/stage)
    assert n in SIX and tag in TAGS
    return rec.checked(BASE/t/stage/f"scan{n}"/tag)
def spec(t):
    return dict(tag=t,lock=H,arms=list(TAGS),modes=list(METHODS),levels=list(A.LEVELS),ids=list(IDS),
        code={Path(p).name:rec.sha(Path(p)) for p in (__file__,A.__file__,K.__file__,M.__file__,D.__file__,B.__file__)})
def config(t,n,tag,g):
    assert n in GROUP[g] and tag in TAGS
    q=D.locked("paired1",H)[str(n)]
    raw,photos=I.calibrated(n);assert raw["field"]==q["K5"]["field"]
    src=np.stack([cv2.imread(str(p),cv2.IMREAD_COLOR)[:,:,::-1] for p in photos])
    assert src.dtype==np.uint8 and src.shape==(3,1200,1600,3)
    mean=(src.mean((0,1,2))/255.).astype("f4")
    ref=q["K5"] if tag=="K5" else q["DPP"]
    args=dict(scan=n,model=tag,gpu=g,reference=ref,mu=mean.tolist(),source=raw["images"],**spec(t))
    return args
def nearest(x,z,mu):
    assert z.dtype==torch.bool and x.shape==tuple(z.shape)+(3,)
    if not z.any():return x.new_empty((0,3))
    if z.all():return mu.expand(int(z.sum()),3).clone()
    blank=z.cpu().numpy()
    iy,ix=distance_transform_edt(blank,return_indices=True,return_distances=False)
    idx=torch.tensor((iy[blank].astype("i8")*z.shape[1]+ix[blank]),device=x.device)
    assert not z.flatten()[idx].any()
    return x.reshape(-1,3)[idx]
def edits(rgb,alpha,mu):
    x=rgb.clamp(0.,1.);z=alpha.squeeze()==0
    assert torch.isfinite(x).all() and x.shape==z.shape+(3,) and not x[z].any()
    avg=x.new_tensor(mu)
    count=int(z.sum())
    low=A.low(x,z,mu) if count else x.new_empty((0,3))
    assert low.shape==(count,3)
    values=dict(Black=x.new_zeros((count,3)),Gray=x.new_full((count,3),.5),Source=avg.expand(count,3),
        Nearest=nearest(x,z,avg),Low=low,Shift=torch.roll(low,count//2,dims=0))
    assert torch.equal(torch.roll(values["Shift"],-(count//2),dims=0),low)
    assert tuple(values)==METHODS
    for c in values.values():
        assert c.shape==(count,3) and torch.isfinite(c).all() and not ((c<0)|(c>1)).any()
    return x,z,values
def apply(x,z,c):
    w=x.clone();w[z]=c
    assert torch.equal(w[~z],x[~z]) and torch.equal(w[z],c)
    return w
def test(device):
    h,w=61,85
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing="ij")
    mu=[.26,.375,.8]
    for j in range(6):
        alpha=(xx%3>0).float()
        if j==1:alpha.fill_(1.)
        if j==2:alpha.zero_()
        if j==3:alpha[0,0]=1.e-12
        if j==4:alpha=(yy>21).float()
        if j==5:alpha=(yy+xx>0).float()
        rgb=torch.stack([xx.float()/w,yy.float()/h,(xx%11).float()/10.],dim=2)
        if j in (2,4):rgb[:]=rgb.new_tensor(mu)
        rgb[alpha==0]=0.
        x,z,d=edits(rgb,alpha,mu)
        assert torch.equal(z,alpha==0.) and torch.equal(apply(x,z,d["Black"]),rgb)
        for k,y in d.items():
            t=apply(x,z,y)
            if j in (2,4) and k in ("Source","Nearest","Low","Shift"):
                assert (t-t.new_tensor(mu)).abs().max()<1.e-5
        if j==3:assert not z[0,0]
        if j==5:assert len(d["Low"])==1
    print("FILL_TEST",device,6,rec.sha(Path(__file__)),flush=True)
def init(tag):
    if tag=="K5":R.setup()
    else:
        assert tag=="DPS"
        T.entry("DPP");torch.set_num_threads(2)
def load(n,tag,q):
    v=q["reference"]
    if tag=="K5":
        _,b,p=I.original(n);assert v["field"]==b["files"]["field.json"]["sha"]
        f=M.fetched(p,v["field"]);assert f.manifest["geometry"]==b["geometry"]
        return f,None
    assert tag=="DPS" and v["fit"]=="paired1"
    tr,r,src,m=T.verify(n,v["fit"],"DPP",v["model"])
    field=B.load_model(tr/"model"/T.POINT,v["observed"]["gaussians"])
    return field,m
@torch.no_grad()
def scene(q):
    n=q["scan"];tag=q["model"]
    model,meta=load(n,tag,q)
    for i,k,e in B.rig(n):
        if tag=="K5":
            view=R.P.View("score",k,e,1200,1600,"readout",-1)
            with M.strict():p=R.render(Q.uniform(model.geo,model.run(Q.center(view))),view)
            hashes={a:V.msha(p[a]) for a in ("z","id","alpha","rgb")}
        else:
            p,old=B.render(model,i,k,e,meta,1600,1200)
            hashes={a:old[a] for a in ("z","alpha","rgb")}
        x,z,values=edits(p["rgb"],p["alpha"],q["mu"])
        bits=np.packbits(z.cpu().numpy().ravel(),bitorder="little")
        row=dict(scan=n,camera=i,model=tag,empty=int(z.sum()),mask=I.sha(bits),**hashes)
        for name,c in values.items():
            row["output_"+name]=I.sha(apply(x,z,c).cpu().numpy())
        yield row,bits,x,z,values,k,e,p
@torch.no_grad()
def predict(t,n,tag,g):
    q=config(t,n,tag,g);p=where(t,"pred",n,tag)
    if not (p/"verified.json").exists():
        start=time.monotonic();rec.put(p/"request.json",q)
        rows=[];masks=[]
        for row,a,*_ in scene(q):
            rows.append(row);masks.append(a)
        assert len(rows)==len(set(x["camera"] for x in rows))==25
        rec.table(p/"digest.csv",rows)
        with rec.produce(p/"empty.npz") as f:np.savez_compressed(f,bits=np.stack(masks))
        rec.seal(p,q,[p/u for u in ("request.json","digest.csv","empty.npz")],seconds=time.monotonic()-start)
    rec.verify(p,q)
    print("FILL_PRED",n,tag,rec.sha(p/"verified.json"),sum(int(x["empty"]) for x in table(p/"digest.csv")),flush=True)
def freeze(t):
    pins={}
    for g,scans in GROUP.items():
        for n in scans:
            pair={}
            for tag in TAGS:
                p=where(t,"pred",n,tag);rec.verify(p,config(t,n,tag,g))
                pair[tag]=rec.sha(p/"verified.json")
            pins[str(n)]=pair
    assert set(pins)==set(map(str,SIX))
    d=where(t,"lock");q=dict(pins=pins,**spec(t))
    rec.put(d/"request.json",q);rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
    print("FILL_LOCK",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("pred","test","lock"))
    p.add_argument("--tag",default="read1");p.add_argument("--gpu",choices=GROUP);p.add_argument("--model",choices=TAGS)
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if a.command=="lock":freeze(a.tag)
    elif a.command=="test":test("cpu" if a.gpu is None else "cuda")
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu;init(a.model)
        for n in GROUP[a.gpu]:
            predict(a.tag,n,a.model,a.gpu);gc.collect();torch.cuda.empty_cache()
