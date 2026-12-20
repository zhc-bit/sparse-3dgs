"""Direct reference-to-frame RAFT, independent of command. Separate unwarped and warped photometric checks."""
from . import r45_trackref as V
from .r45_trackref import B,np,Path,cv2,time,sha
from .r27_match import getnet,SHA,torch
def sample(t,xy):
    h,w=t.shape[:2]
    q=np.asarray(xy,dtype="f4")
    shape=q.shape[:-1]
    v=cv2.remap(t,q.reshape(-1,1,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return v.reshape(shape+t.shape[2:])
def image(a):
    return torch.as_tensor(np.ascontiguousarray(a[:,128:896]),device="cuda").float().permute(2,0,1)/127.5-1.
def worker(net):
    def direct(img,a):
        g=a["src"][0]
        ref=image(g)
        z=a["anchorUV"].astype("f4")
        uv=z-[128,0]
        offset=np.stack(np.meshgrid(np.arange(-4,5),np.arange(-4,5)),-1).reshape(1,81,2)
        small=uv[:,None,:]+offset
        T=V.normpatch(V.mono(g),z)
        path=[];scores=[];gap=[];raw=[];warp=[];scores2=[]
        for im in img:
            x=image(im);c=V.mono(im)
            seq=torch.stack([ref,x])
            flows=net(seq,seq.flip(0),num_flow_updates=12)[-1]
            assert torch.isfinite(flows).all()
            f,b=flows.permute(0,2,3,1).contiguous().cpu().numpy()
            forward=sample(f,uv)
            y=z+forward
            fb=np.linalg.norm(forward+sample(b,uv+forward),axis=1)
            ok=(y[:,0]>=133)&(y[:,0]<891)&(y[:,1]>=5)&(y[:,1]<571)&(fb<=1.5)
            sim=(T*V.normpatch(c,y)).sum(1)
            aligned=sample(c[:,128:896],small+sample(f,small)).astype("f4")
            aligned-=aligned.mean(1,keepdims=True)
            aligned/=np.linalg.norm(aligned,axis=1,keepdims=True).clip(.005)
            alt=(T*aligned).sum(1)
            path.append(y);gap.append(fb);scores.append(sim);scores2.append(alt)
            raw.append(ok&(sim>=.55));warp.append(ok&(alt>=.55))
        return {k:np.stack(v) for k,v in dict(uv=path,fb=gap,ncc=scores,ncc2=scores2,keep=raw,keep2=warp).items()}
    return direct
def second(tag,n,kind):
    d=B.ROOT/"motion"/tag/f"scan{n}"/kind
    q=B.read(d/"verified.json",sha(d/"verified.json"))
    assert q["request"]["codes"][Path(__file__).name]==sha(Path(__file__).resolve())
    import csv
    rows=list(csv.DictReader((d/"summary.csv").open()))
    def warped(im,a):
        x=rows.pop(0)
        name="{model}-{arm}-{seed}.npz".format(**x)
        p=d/name;assert sha(p)==q["files"][name]
        with np.load(p) as archive:r={k:archive[k] for k in archive.files if k!="E"}
        r["keep"]=r["keep2"]
        return r
    return warped
@torch.no_grad()
def run():
    n,kind,tag,m=V.args();assert SHA=="ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322"
    t=time.monotonic()
    print("START_RAFT",n,kind,tag,SHA,flush=True)
    net=getnet().requires_grad_(False)
    V.run(n,kind,tag,m,worker(net),__file__)
    print("WARPED",n,kind,round(time.monotonic()-t,2),torch.cuda.max_memory_allocated(),flush=True)
    V.run(n,kind,tag+"w",m,second(tag,n,kind),__file__)
if __name__=="__main__":
    assert __debug__;run()
