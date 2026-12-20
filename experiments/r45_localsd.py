"""Evidentiary local repairs. Only authorized two-seed pairs, each image gets distinct Gaussian noise."""
from . import r45_localpick as G,r45_mipphoto as S
from .r45_mipphoto import R,torch,np,rec,Path,argparse,cv2,sha
from .r45_localpick import B
import json,traceback
PINS={"37":"3dc68a23008e0488b091327b19261829cce01f24fcc58a3c7395e47f05399145","40":"6c2adb94333b85d5226487fa00d4d3ca4cc7ce2741a299d363634f51eeaf49e4"}
def run(n,model,test):
    p,rows=G.read(n,"stage1",PINS[str(n)])
    d=G.root("inpaint1",n)
    req=dict(guide=B.LOCK,tag="inpaint1",source=PINS[str(n)],scan=n,model=model[-1],
             seed0=B.SEEDS,code={Path(f).name:B.sha(Path(f).resolve()) for f in (__file__,S.__file__,S.F.__file__,G.__file__)})
    if not test:
        assert not d.exists();rec.put(d/"request.json",req)
    items=[];files=[d/"request.json"];draws=set()
    for r in rows:
        i=r["index"];c=S.condition(p,dict(r,index=str(i)),model[0])
        if test:
            print("LOCAL_INPUT",n,i,r["arm"],r["frame"],int(c[:,0].sum()),sha(c.cpu().numpy())[:12],flush=True)
            continue
        x=d/f"local{i}"
        with np.load(p/f"input{i}.npz") as a:
            b=a["raw"].astype("f4")/255.
            y=S.decode(model[0].encode(S.image(b)).latent_dist.mode()*model[0].config.scaling_factor,model[0])
            f=x/"cycle.npz";S.save(f,vae=y);files.append(f)
        for root in B.SEEDS:
            seed=root*1000+100*B.SCANS.index(n)+20*B.ARMS.index(r["arm"])+int(r["frame"])
            g=x/f"seed{root}"
            ticket=dict(**req,index=i,anchor_seed=root,seed=seed,context=sha(c.cpu().numpy()))
            assert not (g/"start.json").exists()
            rec.put(g/"start.json",ticket)
            try:
                t=R.now();torch.cuda.reset_peak_memory_stats()
                img,flag,h=S.sample(model,c,seed)
                sec=R.now()-t;peak=torch.cuda.max_memory_allocated()
                assert h not in draws;draws.add(h)
                f=g/"prediction.npz";S.save(f,raw=img)
                rec.seal(g,ticket,[f,g/"start.json"],seconds=sec,peak=peak,noise=h,blocked=flag,frame=sha(img))
                rec.verify(g,ticket);files.append(g/"verified.json")
                items.append(dict(scan=n,index=i,task=r["task"],arm=r["arm"],frame=r["frame"],anchor=root,
                   seed=seed,noise=h,img=sha(img),seconds=sec,peak=peak,blocked=int(flag)))
                print("SD_LOCAL",n,i,root,seed,flag,round(sec,3),flush=True)
            except BaseException:
                rec.put(g/"failed.json",dict(error=traceback.format_exc()));raise
    if test:return
    assert len(items)<=8 and len(items)==len(rows)*2
    if items:files.append(d/"calls.csv");rec.table(files[-1],items)
    rec.seal(d,req,files,attempts=len(items));rec.verify(d,req)
    print("SD_LOCK",n,len(items),rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--test",action="store_true")
    p.add_argument("--scan",type=int,choices=B.SCANS,required=True);a=p.parse_args();assert __debug__
    R.setup();cv2.setNumThreads(1)
    with torch.no_grad():
        model=S.setup()
        model[-1]["seeds"]=list(B.SEEDS)
        run(a.scan,model,True)
        if not a.test:run(a.scan,model,False)
