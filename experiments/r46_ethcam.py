"""Geometry-only ETH3D source choice. No RGB, tracks, points or depth read by this module."""
from pathlib import Path
from itertools import combinations
import re,math
import numpy as np
from scipy.spatial.transform import Rotation

def parse(f):
    rows=[s.split() for s in f.read_text().splitlines() if s.strip() and not s.startswith("#")]
    assert len(rows)==1
    i,model,w,h,*p=rows[0]
    assert model in ("PINHOLE","THIN_PRISM_FISHEYE") and len(p)==(4 if model=="PINHOLE" else 12)
    p=list(map(float,p));w,h=int(w),int(h)
    assert 0<p[2]<w and 0<p[3]<h and min(p[:2])>0.
    return dict(id=int(i),model=model,w=w,h=h,p=p)
def poses(f,cam):
    result={}
    with f.open() as inp:
        for s in inp:
            if not s.strip() or s.startswith("#"):continue
            row=s.split();assert len(row)==10 and int(row[8])==cam["id"]
            next(inp) # Do not parse feature tracks.
            name=Path(row[-1]).name
            assert name not in result and re.fullmatch("[A-Za-z0-9_-]+[.](?:JPG|jpg)",name)
            u=np.array(row[1:8],float);norm=np.linalg.norm(u[:4])
            assert abs(norm-1)<.00002
            e=np.eye(4);e[:3,:3]=Rotation.from_quat(u[[1,2,3,0]]).as_matrix();e[:3,3]=u[4:]
            result[name]=e
    assert len(result)>=5
    return {k:result[k] for k in sorted(result)}
def matrix(cam,w,h,edge=False):
    fx,fy,cx,cy=cam["p"][:4];kx=w/cam["w"];ky=h/cam["h"]
    b=0. if edge else .5
    return np.array([[fx*kx,0.,cx*kx-b],[0.,fy*ky,cy*ky-b],[0.,0.,1.]],float)
def distort(x,y,raw):
    assert raw["model"]=="THIN_PRISM_FISHEYE"
    fx,fy,cx,cy,k1,k2,p1,p2,k3,k4,a,b=raw["p"]
    r=np.hypot(x,y);theta=np.arctan(r)
    scale=np.divide(theta,r,out=np.ones_like(theta),where=r>1.e-14)
    u=x*scale;v=y*scale;d=theta**2
    c=1.+d*(k1+d*(k2+d*(k3+d*k4)))
    X=u*c+2.*p1*u*v+p2*(d+2.*u*u)+a*d
    Y=v*c+2.*p2*u*v+p1*(d+2.*v*v)+b*d
    return X*fx+cx-.5,Y*fy+cy-.5
def mapgrid(cam,raw,w,h,step=1,offset=0.):
    k=matrix(cam,w,h)
    y,x=np.mgrid[:h:step,:w:step]
    u,v=distort((x+offset-k[0,2])/k[0,0],(y+offset-k[1,2])/k[1,1],raw)
    ok=(u>=0.)&(u<=raw["w"]-1)&(v>=0.)&(v<=raw["h"]-1)
    return u,v,ok
def centers(e):return -np.einsum("bi,bij->bj",e[:,:3,3],e[:,:3,:3])
def ranking(cam,shots):
    assert cam["model"]=="PINHOLE"
    keys=list(shots);e=np.stack(list(shots.values()));c=centers(e)
    dist=np.linalg.norm(c[:,None]-c[None],axis=2);span=np.median(np.sort(dist,axis=1)[:,3])
    assert np.isfinite(span) and span>1.e-6
    k=matrix(cam,90,60);a,b=np.mgrid[4.5:60:10.,4.5:90:10.]
    ray=np.stack([b,a,np.ones_like(a)],-1).reshape(-1,3)@np.linalg.inv(k).T
    samples=(ray[None]*np.array([1.5,3.,6.])[:,None,None]*span).reshape(-1,3)
    assert len(samples)==162
    scores=np.empty_like(dist);over=np.empty_like(dist)
    for i,u in enumerate(e):
        world=samples@u[:3,:3]+c[i]
        view=np.einsum("ijk,sk->isj",e[:,:3,:3],world)+e[:,None,:3,3]
        z=view[:,:,2];pix=view@k.T;xy=pix[:,:,:2]/np.maximum(z[:,:,None],1.e-9)
        valid=(z>0)&(xy>=-.5).all(2)&(xy<np.array([89.5,59.5])).all(2)
        v=world[None]-c[:,None];v/=np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True))
        cos=np.einsum("isk,sk->is",v,v[i]);sin=np.sqrt(np.maximum(0.,1.-cos*cos))
        score=np.minimum(1.,sin/np.sin(np.deg2rad(10.)))*np.clip((cos-.5)/.34,0.,1.)
        over[i]=valid.mean(1);scores[i]=(valid*score).mean(1)
    mutual=np.minimum(scores,scores.T)
    data=[]
    for ids in combinations(range(len(keys)),3):
        ii,jj=map(np.array,zip(*combinations(ids,2)))
        d=dist[ii,jj]
        if d.min()<.18*span or d.max()>3.0*span:continue
        v=mutual[ii,jj]
        key=.5*(float(v.min())+float(v.mean()))
        data.append((key,ids))
    data.sort(key=lambda x:(-x[0],x[1]))
    assert data
    quality,triple=data[0]
    mid=min(triple,key=lambda j:(float(dist[j,list(triple)].sum()),j))
    first,last=sorted(set(triple)-{mid});ids=[first,mid,last]
    ds=[dist[i,j] for i,j in combinations(ids,2)]
    delta=.383673/np.median(ds)
    near=[]
    for i in range(len(keys)):
        if i in triple:continue
        support=np.sort(over[i,ids]);q=float((support[-1]+support[-2])*.5)
        near.append((q,keys[i]))
    near.sort(key=lambda t:(-t[0],t[1]))
    return dict(views=len(keys),span=float(span),source=[keys[i] for i in ids],quality=quality,valid=len(data),distances=[float(x) for x in ds],
        unit=float(delta),center=c[ids].mean(0).tolist(),overlap=over[np.ix_(ids,ids)].tolist(),held=[list(t) for t in near])
def norm(e,sel):
    m=e.copy();m[:3,3]=(e[:3,:3]@np.array(sel["center"])+e[:3,3])*sel["unit"]
    return m
