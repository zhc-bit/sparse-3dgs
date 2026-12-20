"""Frozen 45B3 reference-guided route experiment. No output compositing or resampling."""
from . import r45_vcmodel as M
from . import r45_vbook as B
from .r45_vbook import Path,sha,np,time,traceback
torch=M.torch
@torch.no_grad()
def run():
    n,pairs=B.slots(B.argparse.ArgumentParser())
    for arm,seed in pairs:
        assert not B.dest("viewcrafter",n,arm,seed).exists()
        B.guide(n,arm)
    M.M.check(M.M.path("model.ckpt"),*M.M.FILES[0][1:])
    model,h=M.build();M.seed(440030)
    # Shape-only synthetic zero input. No scheduler and no video generated.
    with torch.autocast("cuda"):
        z=torch.zeros(1,4,16,72,128,device="cuda")
        c=torch.zeros(1,333,1024,device="cuda")
        y=model.apply_model(z,torch.full((1,),500,device="cuda"),{"c_concat":[z],"c_crossattn":[c]},fs=torch.tensor([10],device="cuda"))
        assert y.shape==z.shape and torch.isfinite(y).all()
        del y,c,z
    print("VC_SHAPE_OK",n,torch.cuda.max_memory_allocated(),flush=True)
    for arm,seed in pairs:
        t=time.monotonic();d=B.dest("viewcrafter",n,arm,seed)
        x,_,p=B.guide(n,arm);M.seed(seed)
        torch.cuda.reset_peak_memory_stats()
        x=(torch.as_tensor(x,device="cuda").float()/255.*2.-1.).permute(3,0,1,2)[None].contiguous()
        req=dict(model="viewcrafter",weight=h,scan=n,arm=arm,seed=seed,prompt=M.PROMPT,fs=10,eta=1.,cfg=7.5,steps=50,
                 spacing="uniform_trailing",rescale=.7,first=[0],tensor=list(x.shape),torch=str(torch.__version__),
                 code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,M.__file__,B.__file__)},**p)
        d.mkdir(parents=True,exist_ok=False);B.write(d/"request.json",req)
        print("VC_BEGIN",n,arm,seed,flush=True)
        try:
            torch.cuda.synchronize();t1=time.monotonic()
            with torch.autocast("cuda"):
                a=M.image_guided_synthesis(model,[M.PROMPT],x,[1,4,16,72,128],1,50,1.,7.5,None,10,True,False,"uniform_trailing",.7,[0])
            torch.cuda.synchronize();t2=time.monotonic()
            assert a.shape==(1,1,3,16,576,1024)
            peak=torch.cuda.max_memory_allocated()
            sig=B.output(d,a[0,0].permute(1,2,3,0),dict(seconds=t2-t1,prepare=t1-t,peak=peak),torch)
            print("VC_DONE",n,arm,seed,round(t2-t1,2),peak,sig,flush=True)
            del x,a
        except BaseException:
            B.write(d/"failed.json",dict(failure=traceback.format_exc(),seconds=time.monotonic()-t))
            raise
if __name__=="__main__":
    assert __debug__;run()
