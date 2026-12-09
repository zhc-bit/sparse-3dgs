"""Fixed, symmetric two-depth appearance test on reference-visible candidate surfaces."""
import cv2
import numpy as np

from e1.io import backproject,project


OFFSETS=np.stack(np.meshgrid(np.arange(-3,4),np.arange(-3,4)),-1).reshape(-1,2)
SHIFTS=[(x,y) for y in (-1,0,1) for x in (-1,0,1)]


def gray(im):
    return cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)


def seed_bank(weak,old):
    yy,xx=np.indices((256,256))
    grid=(xx>=8)&(yy>=8)&(xx<=247)&(yy<=247)&((xx-8)%8==0)&((yy-8)%8==0)
    local=weak&((xx%2)==0)&((yy%2)==0)&(xx>=4)&(xx<=251)&(yy>=4)&(yy<=251)
    sparse=np.zeros_like(grid);ij=np.rint(old).astype(int)
    if not np.allclose(ij,old) or len(np.unique(ij,axis=0))!=len(old):
        raise ValueError("Expected unique integer frozen corner locations")
    sparse[ij[:,1],ij[:,0]]=True
    y,x=np.nonzero(grid|local|sparse)
    return np.c_[x,y].astype(float),dict(global_grid=grid[y,x],weak_dense=local[y,x],original_sparse=sparse[y,x])


def sample(image,xy):
    maps=np.clip(np.nan_to_num(xy,nan=-1000.),-1000.,1400.).astype(np.float32)
    return cv2.remap(image,maps[:,:,0],maps[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def hypotheses(ref_image,image,uv,z,K,E,*,extra_shift=(0,0)):
    """Seven-pixel plane warp with an identical one-pixel translation search for either candidate."""
    patches=uv[:,None]+OFFSETS[None]
    source=sample(ref_image,patches)
    valid_ref=((patches>=0)&(patches<=255)).all((1,2))
    source-=source.mean(1,keepdims=True);rs=source.std(1)
    geometry=backproject(patches.reshape(-1,2),np.repeat(z,len(OFFSETS)),K)
    q,depth=project(geometry,K,E)
    q=q.reshape(len(uv),len(OFFSETS),2)+extra_shift
    valid=valid_ref&(depth.reshape(len(uv),len(OFFSETS))>0).all(1)&((q>=1)&(q<=254)).all((1,2))
    accepted=valid&(rs>=5.)
    best=np.full(len(uv),-np.inf)
    for dx,dy in SHIFTS:
        target=sample(image,q+[dx,dy])
        target-=target.mean(1,keepdims=True);ts=target.std(1)
        use=accepted&(ts>=5.)
        corr=np.mean(source[use]*target[use],axis=1)/(rs[use]*ts[use])
        best[use]=np.maximum(best[use],corr)
    best[~np.isfinite(best)]=np.nan
    return q[:,24],best,valid,rs


def classify(reference,frames,uv,z,K,poses,noise,input_state):
    n=len(uv);scores=np.full((n,4,2),np.nan);gaps=np.full((n,4),np.nan)
    texture=sample(reference,uv[:,None]+OFFSETS[None]).std(1)
    if len(frames)!=4 or poses.shape!=(4,4,4) or noise.shape!=(4,):
        raise ValueError("Expected four prespecified exposures and corresponding poses")
    threshold=np.maximum(2.,2.5*noise)
    for j,(im,E) in enumerate(zip(frames,poses)):
        if not np.isfinite(E).all():continue
        if not np.isfinite(noise[j]) or noise[j]<0:raise ValueError("Invalid accepted-pose uncertainty")
        a,sa,va,texture=hypotheses(reference,im,uv,z[:,0],K,E)
        b,sb,vb,_=hypotheses(reference,im,uv,z[:,1],K,E)
        scores[:,j]=np.stack([sa,sb],-1);ok=va&vb
        gaps[ok,j]=np.linalg.norm(a[ok]-b[ok],axis=1)
    separable=gaps>=2*threshold
    finite=np.isfinite(scores).all(2)
    votes=np.zeros((n,4),np.int8)
    for k,v in ((0,-1),(1,1)):
        winner=scores[:,:,k];loser=scores[:,:,1-k]
        votes[separable&finite&(winner>=.80)&(loser<.80)&((winner-loser)>=.10)]=v
    a=(votes==-1).sum(1);b=(votes==1).sum(1)
    verdict=np.zeros(n,np.int8);verdict[(a>=2)&(b==0)]=-1;verdict[(b>=2)&(a==0)]=1
    veto=(input_state[:,:,1]<0).any(1)
    return dict(uv=uv,candidates_m=z,zncc=scores,center_gap_px=gaps,reference_std=texture,
        eps_px=threshold,votes=votes,verdict=verdict,original_input_state=input_state,
        joint_input_contradiction=veto,certified_pair=(input_state==1).all((1,2)),select_joint=(verdict==1)&~veto)
