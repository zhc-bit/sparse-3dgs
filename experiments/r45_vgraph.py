"""R45B3g temporal correspondence graph. Estimation never receives commanded positions."""
from . import r45_vraft as Q
from .r45_vraft import V,B,np,Path,cv2,time,sha,getnet,SHA,torch,sample,image
import gc
def direct_batch(net,ims):
    t=torch.stack(ims)
    z=t.reshape(-1,2,*t.shape[1:]).flip(1).reshape_as(t)
    d=net(t,z,num_flow_updates=12)[-1]
    assert torch.isfinite(d).all()
    return d.permute(0,2,3,1).contiguous().cpu().numpy()
def step(frames,source,goal,pts,ok,f,b,offset):
    out=pts+sample(f,pts);err=np.linalg.norm(sample(b,out)+out-pts,axis=1)
    valid=ok&(out[:,0]>=5)&(out[:,0]<763)&(out[:,1]>=5)&(out[:,1]<571)&(err<=1.5)
    v=pts[:,None,:]+offset
    target=sample(frames[goal],v+sample(f,v)).astype("f4")
    T=V.normpatch(frames[source],pts)
    target-=target.mean(1,keepdims=True)
    target/=np.linalg.norm(target,axis=1,keepdims=True).clip(.005)
    ncc=(T*target).sum(1);valid&=ncc>=.55
    out[~valid]=pts[~valid]
    return out,valid,ncc,err
def graph(net):
    def follow(seq,a):
        ref=a["src"][0];xy=a["anchorUV"].astype("f4").copy();xy[:,0]-=128
        uv={-1:xy};ok={-1:np.ones(len(xy),bool)}
        frames=[V.mono(v)[:,128:896].copy() for v in list(seq)+[ref]]
        inputs=[image(v) for v in list(seq)+[ref]]
        offset=np.stack(np.meshgrid(np.arange(-4,5),np.arange(-4,5)),-1).reshape(1,81,2)
        gaps=[];scores=[];counts=[];strict=[];paths=[]
        for j in range(16):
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
        return {k:np.stack(v) for k,v in dict(uv=paths,fb=gaps,ncc=scores,count=counts,keep=[ok[j] for j in range(16)],keep2=strict).items()}
    return follow
@torch.no_grad()
def run():
    n,kind,tag,m=V.args();assert SHA=="ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322"
    st=time.monotonic()
    print("START_GRAPH",n,kind,tag,flush=True)
    net=getnet().requires_grad_(False)
    V.run(n,kind,tag,m,graph(net),__file__)
    print("DOUBLE",n,kind,round(time.monotonic()-st,2),torch.cuda.max_memory_allocated(),flush=True)
    V.run(n,kind,tag+"d",m,Q.second(tag,n,kind),__file__)
if __name__=="__main__":
    assert __debug__;run()
