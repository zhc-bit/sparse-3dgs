"""Nominate two continuations of independently supported local surfaces using just three photos."""
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

from e1.io import project


def stereo_tracks(matches, k, e, camera):
    ids=np.flatnonzero(np.isfinite(matches).all(1)&(matches[:,0]==camera)&
                       (matches[:,1:]>=0).all(1)&(matches[:,1:]<=255).all(1))
    if not len(ids):
        return dict(uv=np.empty((0,2)),z=np.empty(0),ids=ids)
    uv=matches[ids,1:3];side=matches[ids,3:5]
    h=cv2.triangulatePoints(k[0]@e[0,:3],k[camera]@e[camera,:3],uv.T.copy(),side.T.copy()).T
    xyz=np.divide(h[:,:3],h[:,3:],out=np.full_like(h[:,:3],np.nan),where=np.abs(h[:,3:])>1e-12)
    a,z=project(xyz,k[0],e[0]);b,z2=project(xyz,k[camera],e[camera])
    err=np.maximum(np.linalg.norm(a-uv,axis=1),np.linalg.norm(b-side,axis=1))
    center=-e[camera,:3,:3].T@e[camera,:3,3]
    den=np.linalg.norm(xyz,axis=1)*np.linalg.norm(xyz-center,axis=1)
    sine=np.divide(np.linalg.norm(np.cross(xyz,xyz-center),axis=1),den,out=np.zeros_like(z),where=den>0)
    good=np.isfinite(xyz).all(1)&(z>0)&(z2>0)&(err<=1.)&(sine>=np.sin(np.deg2rad(1.)))
    px=np.rint(uv).astype(int);key=px[:,1]*256+px[:,0]
    order=np.lexsort((ids,err,key));order=order[good[order]]
    _,first=np.unique(key[order],return_index=True);take=order[first]
    return dict(uv=uv[take],z=z[take],ids=ids[take])


def split_axes(image, uv):
    grey=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float64)
    gy,gx=np.gradient(grey)
    out=[];std=[]
    for x,y in uv.astype(int):
        sl=np.s_[y-3:y+4,x-3:x+4]
        g=np.stack([gx[sl].ravel(),gy[sl].ravel()])
        eig,vec=np.linalg.eigh(g@g.T)
        axis=vec[:,-1].copy() if eig[-1]-eig[0]>1e-9 else np.array([1.,0.])
        if axis[np.argmax(abs(axis))]<0:axis*=-1
        out.append(axis);std.append(grey[sl].std())
    return np.array(out),np.array(std)


@lru_cache(maxsize=17)
def triples(n):
    return np.array(list(combinations(range(n),3)),int)


def depth_residuals(x, coef, z):
    inv=x@coef
    return abs(np.divide(1.,inv,out=np.full_like(inv,np.inf),where=inv>0)-z)


def fit_sheet(track, center, axis, positive):
    uv=track["uv"];off=uv-center
    distance=np.linalg.norm(off,axis=1)
    # Same rounded reference pixel always belongs to the same side, even
    # when cameras 22 and 28 supplied different subpixel matches inside it.
    side=((np.rint(uv)-center)@axis)>=0
    ok=(distance>=2)&(distance<=24)&(side==positive)
    ii=np.flatnonzero(ok)
    ii=ii[np.lexsort((track["ids"][ii],uv[ii,1],uv[ii,0],distance[ii]))[:24]]
    train=ii[np.arange(len(ii))%3!=2]; held=ii[np.arange(len(ii))%3==2]
    if len(train)<4 or len(held)<2:return None
    x=np.c_[off[train],np.ones(len(train))];z=track["z"][train]
    points=np.c_[off[train],1/z];t=points[triples(len(train))]
    normals=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    nn=abs(normals[:,2])>1e-9
    if not nn.any():return None
    t=t[nn];normals=normals[nn]
    coef=np.c_[-normals[:,:2],(normals*t[:,0]).sum(1)]/normals[:,2:]
    residual=depth_residuals(x,coef.T,z[:,None])
    support=(residual<=.003).sum(0)
    # All triplets drawn from training only; deterministically refit the
    # largest consensus, breaking ties by median metric training residual.
    best=np.lexsort((np.arange(len(coef)),np.median(residual,axis=0),-support))[0]
    use=residual[:,best]<=.003
    if use.sum()<4 or 3*use.sum()<2*len(train):return None
    plane,_,rank,_=np.linalg.lstsq(x[use],1/z[use],rcond=None)
    if rank!=3 or plane[2]<=0:return None
    tr=depth_residuals(x,plane,z);tgood=tr<=.003
    hh=np.c_[off[held],np.ones(len(held))]
    hr=depth_residuals(hh,plane,track["z"][held]);hgood=hr<=.003
    if tgood.sum()<4 or hgood.sum()<2 or 3*tgood.sum()<2*len(train) or 3*hgood.sum()<2*len(held):return None
    scatter=off[train[tgood]];sing=np.linalg.svd(scatter-scatter.mean(0),compute_uv=False)
    if sing[-1]/np.sqrt(len(scatter))<1 or min(distance[np.r_[train[tgood],held[hgood]]])>8:return None
    return dict(z=1/plane[2],coef=plane,train=track["ids"][train[tgood]],held=track["ids"][held[hgood]],
                train_total=len(train),held_total=len(held),median=float(np.median(np.r_[tr[tgood],hr[hgood]])))


def nominate(data, uv):
    k,e=data["K"],data["w2c"];matches=np.array(data["matches"],dtype=float)
    if not np.allclose(e[0],np.eye(4),atol=1e-7):raise ValueError("Expected reference coordinates")
    tracks=[stereo_tracks(matches,k,e,j) for j in (1,2)]
    axes,std=split_axes(data["images"][0],uv);n=len(uv)
    z=np.full((n,2),np.nan);coeff=np.full((n,2,3),np.nan)
    cam=np.full((n,2),-1,int);training=np.full((n,2,16),-1,int);held=np.full((n,2,8),-1,int)
    counts=np.zeros((n,2,2),int);med=np.full((n,2),np.nan)
    for j,(px,axis) in enumerate(zip(uv,axes)):
        options=[]
        for i in (0,1):
            left=fit_sheet(tracks[i],px,axis,False);right=fit_sheet(tracks[1-i],px,axis,True)
            if left is None or right is None:continue
            # Assignment is chosen by weakest-side support before depth gaps are calculated.
            key=(min(len(left["held"]),len(right["held"])),min(len(left["train"]),len(right["train"])),
                 -max(left["median"],right["median"]),-i)
            options.append((key,i,(left,right)))
        if not options:continue
        _,i,sheets=max(options,key=lambda q:q[0]);cam[j]=[i+1,2-i]
        for side,s in enumerate(sheets):
            z[j,side]=s["z"];coeff[j,side]=s["coef"];med[j,side]=s["median"]
            training[j,side,:len(s["train"])]=s["train"];held[j,side,:len(s["held"])]=s["held"]
            counts[j,side]=[s["train_total"],s["held_total"]]
    return dict(uv=uv,candidates_m=z,plane_invz=coeff,side_camera=cam,training_match_rows=training,
                held_match_rows=held,all_support_pool_sizes=counts,median_inlier_residual_m=med,
                axes=axes,reference_std=std,triangulated_by_camera=np.array([len(t["z"]) for t in tracks]))
