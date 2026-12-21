"""46P2. Paired numerical variants of DPO and DPP. The only change in the trainer is the last binary-mask divisor.
All original DPO/DPP products stay separate. Record every zero final count, including the source camera.
"""
from . import r46_dptrain as T
from .r46_dptrain import Path,rec,torch,HOME,SIX,IDS,np,os,sys,argparse
from unittest.mock import patch
import runpy,hashlib,math
TRAIN="473bc983627b67783febeb0114dc1b5d9591abfd82c6c8eabfadf8e9b0a6e298"
OLD="normal_guided_depth_loss = torch.sum(torch.abs(depth - depth_pred) * depth_mask_tmp) / torch.sum(depth_mask_tmp)"
NEW="normal_guided_depth_loss = torch.sum(torch.abs(depth - depth_pred) * depth_mask_tmp) / dps_final_count(depth_mask_tmp, depth_mask, iteration, viewpoint_cam.image_name)"
def code(arm="DPP"):
    assert arm in T.CAL
    f=T.W/"external/dp-center1/train.py" if arm=="DPP" else T.SRC/"train.py"
    rec.match(f,TRAIN);rec.match(T.SRC/"train.py",TRAIN)
    before=f.read_bytes()
    assert before.count(OLD.encode())==1 and b"dps_final_count" not in before
    after=before.replace(OLD.encode(),NEW.encode())
    compile(after,str(f),"exec")
    assert after.replace(NEW.encode(),OLD.encode())==before
    return f,after
def bound(count):
    return count.clamp_min(1.)
def tests(device):
    g=torch.Generator(device="cpu").manual_seed(462004)
    out=[]
    for shape in ((1,9,17),(1,600,800)):
        z=torch.rand(shape,generator=g).to(device).requires_grad_(True)
        y=torch.rand(shape,generator=g).to(device)
        for kind in ("none","one","four","sparse","full"):
            m=torch.zeros_like(z)
            if kind=="one":m.view(-1)[0]=1.
            if kind=="four":m.view(-1)[:4]=1.
            if kind=="sparse":m=(y>.9).float()
            if kind=="full":m.fill_(1.)
            num=torch.sum(torch.abs(z-y)*m);cnt=torch.sum(m)
            a=num/cnt;b=num/bound(cnt)
            ga,=torch.autograd.grad(a,z,retain_graph=True)
            gb,=torch.autograd.grad(b,z)
            assert torch.isfinite(gb).all() and torch.isfinite(b)
            if kind=="none":
                assert cnt==0 and a.isnan() and ga.isnan().all() and b==0 and (gb==0).all()
            else:
                assert cnt>=1 and torch.equal(a,b) and torch.equal(ga,gb)
            out.append(dict(device=device,H=shape[1],case=kind,count=int(cnt),nonfinite=int((~ga.isfinite()).sum()),value=float(b)))
    return out
def spec():
    f,src=code()
    return dict(base=TRAIN,edited=hashlib.sha256(src).hexdigest(),old=OLD,new=NEW,code=rec.sha(Path(__file__)),entry=rec.sha(Path(T.__file__)))
def proof(tag):
    assert tag.isalnum()
    return rec.checked(HOME/"guard"/tag)
def check(tag):
    d=proof(tag)/"test";cfg=spec()
    assert code("DPO")[1]==code("DPP")[1]
    rows=tests("cpu")
    rec.table(d/"test.csv",rows);rec.seal(d,cfg,[d/"test.csv"]);rec.verify(d,cfg)
    print("DPS_TEST",rec.sha(d/"verified.json"),cfg["edited"],len(rows),flush=True)
def run(tag,n,h,arm):
    assert tag=="paired1" and n in SIX and arm in T.CAL
    a=proof(tag)/"test";rec.match(a/"verified.json",h);rec.verify(a,spec())
    tests_gpu=tests("cuda")
    d=proof(tag)/f"scan{n}"/arm;assert not d.exists()
    cfg=dict(test=h,method=("DPS" if arm=="DPP" else "DPG"),scan=n,tag=tag,arm=arm,**spec())
    rec.put(d/"request.json",cfg);rec.table(d/"gpu.csv",tests_gpu)
    source,txt=code(arm);adapt=d/"train_guarded.py"
    with rec.produce(adapt) as f:f.write(txt)
    rec.match(adapt,cfg["edited"])
    events=[];counts=[];calls=0
    def guard(m,before,i,camera):
        den=torch.sum(m)
        val=float(den.detach())
        assert 0<=val<=480000 and val.is_integer()
        assert int(camera) in IDS and 4000<int(i)<=10000
        if not val:
            first=int(before.sum());assert first>0
            row=dict(iteration=int(i),camera=camera,initial=first,final=0)
            events.append(row);print("\nDPS_EMPTY",n,i,camera,first,flush=True)
        counts.append((int(i),int(camera),int(val)))
        return bound(den)
    def invoke(path,args):
        nonlocal calls
        assert path==source and not calls;calls+=1
        rec.match(adapt,cfg["edited"])
        print("DPS_CALL",n,TRAIN,cfg["edited"],flush=True)
        sys.path.insert(0,str(source.parent));sys.argv=[str(adapt),*map(str,args)]
        runpy.run_path(str(adapt),init_globals={"dps_final_count":guard},run_name="__main__")
    with patch.object(T.P,"invoke",invoke):T.train(n,tag,arm,False)
    tr=T.location(n,tag,arm)
    q=rec.verify(tr);fit=rec.sha(tr/"verified.json")
    assert calls==1 and len(counts)==q["checks"][0]["propagations"]
    assert all(x[0]<y[0] for x,y in zip(counts,counts[1:]))
    assert len(events)==sum(x[2]==0 for x in counts)
    rec.put(d/"empties.json",events)
    with rec.produce(d/"counts.npy") as fp:np.save(fp,np.array(counts,dtype="<i4").reshape(-1,3),allow_pickle=False)
    files=[d/s for s in ("request.json","gpu.csv","train_guarded.py","empties.json","counts.npy")]
    rec.seal(d,cfg,files,fit=fit,active=len(counts),empty=len(events))
    rec.verify(d,cfg);print("DPS_DONE",n,fit,rec.sha(d/"verified.json"),len(counts),len(events),flush=True)
def validate(n,arm,tag,fit,key):
    a=proof(tag)/"test";rec.verify(a,spec());h=rec.sha(a/"verified.json")
    d=proof(tag)/f"scan{n}"/arm;rec.match(d/"verified.json",key)
    cfg=dict(test=h,method=("DPS" if arm=="DPP" else "DPG"),scan=n,tag=tag,arm=arm,**spec())
    reg=rec.verify(d,cfg)
    vals=np.load(d/"counts.npy",allow_pickle=False)
    ev=rec.read(d/"empties.json")
    assert reg["fit"]==fit and vals.shape==(reg["active"],3)
    assert reg["empty"]==len(ev)==int((vals[:,2]==0).sum())
    assert [(r["iteration"],int(r["camera"])) for r in ev]==[(int(i),int(c)) for i,c,v in vals if not v]
    assert np.all(np.diff(vals[:,0])>0) and (vals[:,2]>=0).all()
    return dict(guard=key,active=reg["active"],empty=reg["empty"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["test","run"]);p.add_argument("tag")
    p.add_argument("--scan",type=int,choices=SIX);p.add_argument("--pin");p.add_argument("--arm",choices=T.CAL)
    a=p.parse_args();assert __debug__
    if a.stage=="test":check(a.tag)
    else:run(a.tag,a.scan,a.pin,a.arm)
