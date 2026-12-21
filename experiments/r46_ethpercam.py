"""47C2. Resolve every pose's actual calibration. The score and sampling grid are unchanged from 46V1a."""
from . import r46_ethcam as C
from .r46_ethcam import Path,combinations,re,math,np,Rotation,matrix,centers,distort,mapgrid,norm
def catalog(path):
    rows={}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):continue
        i,model,w,h,*p=line.split();idx=int(i)
        assert idx not in rows and model in ("PINHOLE","THIN_PRISM_FISHEYE") and len(p)==(4 if model=="PINHOLE" else 12)
        p=list(map(float,p));w,h=int(w),int(h)
        assert 0<p[2]<w and 0<p[3]<h and min(p[:2])>0.
        rows[idx]=dict(id=idx,model=model,w=w,h=h,p=p)
    assert rows
    return rows
def cameras(path,database):
    result={};models={}
    with path.open() as inp:
        for line in inp:
            if not line.strip() or line.startswith("#"):continue
            fields=line.split();assert len(fields)==10
            next(inp) # Skip any tracks, observations and identifiers.
            name=Path(fields[-1]).name
            assert name not in result and re.fullmatch("[A-Za-z0-9_-]+[.](?:JPG|jpg)",name)
            v=np.array(fields[1:8],float)
            assert abs(np.linalg.norm(v[:4])-1)<.00002
            e=np.eye(4);e[:3,:3]=Rotation.from_quat(v[[1,2,3,0]]).as_matrix();e[:3,3]=v[4:]
            result[name]=e;models[name]=database[int(fields[8])]
    assert len(result)>=5
    keys=sorted(result)
    return {k:models[k] for k in keys},{k:result[k] for k in keys}
def ranking(cams,shots):
    assert set(shots)==set(cams) and all(c["model"]=="PINHOLE" for c in cams.values())
    if len({v["id"] for v in cams.values()})==1:
        assert all(x==next(iter(cams.values())) for x in cams.values())
        return C.ranking(next(iter(cams.values())),shots)
    keys=list(shots);e=np.stack(list(shots.values()));c=centers(e)
    dist=np.linalg.norm(c[:,None]-c[None],axis=2);span=np.median(np.sort(dist,axis=1)[:,3])
    assert np.isfinite(span) and span>1.e-6
    k=np.stack([matrix(cams[n],90,60) for n in keys]);a,b=np.mgrid[4.5:60:10.,4.5:90:10.]
    pix0=np.stack([b,a,np.ones_like(a)],-1).reshape(-1,3)
    scores=np.empty_like(dist);over=np.empty_like(dist)
    for i,u in enumerate(e):
        ray=pix0@np.linalg.inv(k[i]).T
        samples=(ray[None]*np.array([1.5,3.,6.])[:,None,None]*span).reshape(-1,3)
        assert len(samples)==162
        world=samples@u[:3,:3]+c[i]
        view=np.einsum("ijk,sk->isj",e[:,:3,:3],world)+e[:,None,:3,3]
        z=view[:,:,2];pix=view@k.transpose(0,2,1);xy=pix[:,:,:2]/np.maximum(z[:,:,None],1.e-9)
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
