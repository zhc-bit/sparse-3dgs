"""46T0. Partition original K5 samples by source observations before reading evaluation masks and scans."""
from . import r46_tiltcross as U,r46_readorigin as R,r43_record as rec
from .dtu_fast_samples import pattern
from pathlib import Path
import sys,torch,numpy as np,cv2,gc,hashlib,time,open3d as o
from scipy.spatial import cKDTree
A=R.A;S=R.T.S;E=U.E
ROOT=rec.checked(rec.base(46)/"results/46T0-roles/v1")
PIN="03adae90ef5eb9780d612f9a87f6c3e79f0597ad2846c5921897b5b86edc5ac3"
CODES="AFOUX"
CLASSES=("Both","One","Conflict","Mixed","Occluded","Outside")
def config():
    return dict(script=rec.sha(Path(__file__)),basis=PIN,seed=23,radius=.2,tolerance=5.,span=10.,opacity=.9,order=CODES)
def path(n=None,stage="pred"):
    assert stage in ("pred","score","lock") and ((n is None)==(stage=="lock"))
    return rec.checked(ROOT/stage if n is None else ROOT/stage/f"scan{n}")
def pairgrid(vertices,faces,camera):
    tri=vertices[faces];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0]
    ar=np.linalg.norm(np.cross(a,b),axis=1);use=ar>0
    if not use.any():raise ValueError("No positive-area triangle")
    origin=tri[use,0];a=a[use];b=b[use]
    la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
    spacing=.2*np.sqrt(la*lb/ar[use])
    bins=np.column_stack((np.floor(la/spacing),np.floor(lb/spacing))).astype(np.int64)
    pairs,inverse=np.unique(bins,axis=0,return_inverse=True);inverse=inverse.reshape(-1)
    lengths=np.array([sum(len(x) for x,_ in pattern(int(nx),int(ny))) for nx,ny in pairs],dtype=np.int64)
    offsets=len(vertices)+np.r_[0,np.cumsum(lengths[inverse])]
    output=np.empty((int(offsets[-1]),3),np.float64);output[:len(vertices)]=vertices
    order=np.argsort(inverse,kind="stable");stops=np.r_[0,np.cumsum(np.bincount(inverse))]
    for k,(nx,ny) in enumerate(pairs):
        if not lengths[k]:continue
        ids=order[stops[k]:stops[k+1]];written=0
        for x,y in pattern(int(nx),int(ny)):
            width=len(x);batch=max(1,100000//width);local=np.arange(width)
            for j in range(0,len(ids),batch):
                m=ids[j:j+batch]
                data=a[m,None,:]*x[None,:,None]+b[m,None,:]*y[None,:,None]+origin[m,None,:]
                output[offsets[m,None]+written+local]=data
            written+=width
        if written!=lengths[k]:raise ValueError("Changed sampling grid")
    owner=camera[faces[use,0]]
    assert np.array_equal(owner,camera[faces[use,1]]) and np.array_equal(owner,camera[faces[use,2]])
    return output,np.concatenate([camera,np.repeat(owner,lengths[inverse])])



def inputdata(n):
    book=rec.read(R.folder(None,"lock")/"verified.json",PIN)["request"]
    assert book==dict(pins=book["pins"],**R.config())
    d=R.folder(n);rec.match(d/"verified.json",book["pins"][str(n)])
    r=rec.verify(d)["request"];assert r["scan"]==n
    req,z,k,e,_,_=A.source(n)
    # Mesh coordinates and topology use the stored precision of K5.
    p=E.OUT/f"fixed-{n}-c1/cold/products/surface.ply"
    rec.match(p,r["mesh"])
    root=E.GEO/f"scan{n}/K5";pack=rec.read(root/"visual-pack.json")
    assert pack["input"]==r["mesh"] and pack["proof"]==rec.sha(root/"proof.json")
    bits=rec.match(root/"visual-pack.npz",pack["payload"])
    with np.load(d/"read.npz",allow_pickle=False) as h:own=h["Own"];op=h["Opacity"]
    assert own.shape==op.shape==z.shape and np.isfinite(op).all() and np.isfinite(own).all()
    return dict(scan=n,geometry=r["mesh"],pack=pack["payload"],parent=book["pins"][str(n)],depth=req["z"],**config()),p,bits,z,k,e,own,op
def sampling(p,bits,z,k,e):
    geom=o.io.read_triangle_mesh(str(p));geom.scale(1000.,center=(0.,0.,0.))
    x=np.array(geom.vertices);f=np.array(geom.triangles);del geom
    blocks,ids,cams=S.build_indices(z,k,e)
    base,tri=S.M.merge(blocks)
    assert np.array_equal(tri,f) and np.max(abs(x-1000.*base))<.001
    camera=np.repeat(np.arange(3,dtype="u1"),[len(j) for j in ids])
    raw,owner=pairgrid(x,f,camera)
    with np.load(bits,allow_pickle=False) as r:
        packed=r["bits"]
        assert (len(raw)+7)//8==len(packed)
        pooled=np.unpackbits(packed,count=len(raw)).view(bool)
    order=np.arange(len(raw),dtype="i8");np.random.default_rng(23).shuffle(order)
    sel=order[pooled];down=raw[sel];who=owner[sel]
    assert len(who)==len(down) and np.isfinite(down).all()
    return down,who,len(raw)
def project(x,K,E):
    y=x@E[:3,:3].T+E[:3,3]*1000.
    p=y@K.T;uv=p[:,:2]/np.maximum(p[:,2:],1.e-12)
    return uv,y[:,2]
def survey(uv,d,z):
    h,w=z.shape
    ok=(d>10.)&(uv>=0).all(1)&(uv<np.array([w-1,h-1])).all(1)
    ix,iy=np.floor(uv[ok]).astype("i4").T
    q=np.stack([z[iy+j,ix+i] for j in (0,1) for i in (0,1)],1)*1000.
    delta=q-d[ok,None];valid=(q>10.).all(1)
    a=np.full(len(d),4,np.uint8)
    a[ok]=np.select([valid&(abs(delta)<=5.).all(1),valid&(delta>5.).all(1),valid&(delta< -5.).all(1)],[0,1,2],default=3)
    return a
def label(x,who,z,k,e,own,op):
    out=np.empty((len(x),4),"u1");out[:,0]=who
    h,w=z.shape[1:]
    for i in range(3):
        ids=np.flatnonzero(who==i)
        for start in range(0,len(ids),150000):
            j=ids[start:start+150000];p=x[j]
            ids2=[v for v in range(3) if v!=i]
            for h0,v in enumerate(ids2):out[j,1+h0]=survey(*project(p,k[v],e[v]),z[v])
            u,d=project(p,k[i],e[i]);a,b=np.rint(u).astype("i4").T
            assert ((a>=0)&(b>=0)&(a<w)&(b<h)&(d>10.)).all()
            dim=op[i,b,a]<.9
            diff=abs(own[i,b,a]*1000.-d)>5.
            c=np.clip(np.floor(u[:,0]).astype("i4"),0,w-2);r=np.clip(np.floor(u[:,1]).astype("i4"),0,h-2)
            q=np.stack([z[i,r+v,c+t] for t in (0,1) for v in (0,1)],1)
            jump=(np.ptp(q,axis=1)*1000.>10.)|(q<=.01).any(1)
            out[j,3]=dim.astype("u1")+diff*2+jump*4
    assert (out[:,1:3]<5).all() and (out[:,3]<8).all()
    return out
def predict(n):
    tic=time.monotonic();req,p,bits,z,k,e,own,op=inputdata(n);d=path(n)
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    x,who,raw=sampling(p,bits,z,k,e)
    print("T0_SAMPLE",n,raw,len(x),flush=True)
    codes=label(x,who,z.astype(float),k.astype(float),e.astype(float),own,op)
    with rec.produce(d/"conditions.npz") as f:np.savez_compressed(f,classes=codes)
    with np.load(d/"conditions.npz",allow_pickle=False) as a:assert np.array_equal(codes,a["classes"])
    rec.seal(d,req,[d/"request.json",d/"conditions.npz"],raw=raw,count=len(x),points=U.fingerprint(x),seconds=time.monotonic()-tic)
    rec.verify(d,req)
    print("T0_FROZEN",n,rec.sha(d/"verified.json"),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);rec.verify(d,inputdata(n)[0]);pins[str(n)]=rec.sha(d/"verified.json")
    dest=path(None,"lock");req=dict(pins=pins,**config())
    rec.put(dest/"request.json",req);rec.seal(dest,req,[dest/"request.json"]);rec.verify(dest,req)
    print("T0_LOCK",rec.sha(dest/"verified.json"),flush=True)
def tally(out,n,direction,a,delta):
    a=a.astype("i4")
    least=np.minimum(a[:,1],a[:,2]);high=np.maximum(a[:,1],a[:,2]);ok=delta<20.
    def has(b):return (least==b)|(high==b)
    role=np.select([high==0,least==0,has(1),has(3),has(2)],[0,1,2,3,4],default=5)
    assert np.array_equal(role==5,least==4)
    def grouped(kind,value,decode):
        count=np.bincount(value)
        arrays=[np.bincount(value,weights=w) for w in (ok,np.where(ok,delta,0.),np.minimum(delta,20.),delta,delta<=1.,delta<=5.)]
        assert count.sum()==len(delta) and int(arrays[0].sum())==int(ok.sum())
        for u in np.flatnonzero(count):
            total,score,cap,raw,hit1,hit5=[x[u] for x in arrays]
            out.append(dict(scan=n,direction=direction,kind=kind,bucket=decode(u),n=int(count[u]),
                kept=int(total),score=score,cap=cap,raw=raw,hit1=int(hit1),hit5=int(hit5)))
    grouped("Role",role,lambda i:CLASSES[i])
    grouped("Pair",least*5+high,lambda i:CODES[i//5]+CODES[i%5])
    grouped("Source",role*3+a[:,0],lambda i:CLASSES[i//3]+"_"+str(i%3))
    grouped("Flags",role*8+a[:,3],lambda i:CLASSES[i//8]+"_"+str(i%8))
def score(n,pin):
    tic=time.monotonic()
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**config())
    dest=path(n,"score");d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    req,p,bits,z,k,e,own,op=inputdata(n);note=rec.verify(d,req)
    info=dict(scan=n,pin=pin,classify=h["pins"][str(n)],script=config()["script"],truth=E.ground(n))
    if (dest/"verified.json").exists():rec.verify(dest,info);return
    rec.put(dest/"request.json",info)
    x,who,raw=sampling(p,bits,z,k,e)
    with np.load(d/"conditions.npz",allow_pickle=False) as a:codes=a["classes"]
    assert np.array_equal(codes[:,0],who) and np.array_equal(codes,label(x,who,z.astype(float),k.astype(float),e.astype(float),own,op))
    b=U.readout(n,"K5");row=b["row"]
    assert U.fingerprint(x)==note["points"]==b["trace"]["data_down"]
    assert raw==note["raw"]==b["trace"]["raw_sample_count"] and len(x)==note["count"]
    del b
    f=E.dataset(n);obs=U.loadmat(f/f"ObsMask/ObsMask{n}_10.mat")
    obsok=U.P.visible(obs,x);bb=obs["BB"].astype("f4")
    inside=((x>=bb[:1]-60.)&(x<bb[1:]+120.)).all(1);assert not (obsok&~inside).any()
    plane=U.loadmat(f/f"ObsMask/Plane{n}.mat")["P"]
    stl=np.array(o.io.read_point_cloud(str(f/f"Points/stl/stl{n:03d}_total.ply")).points)
    valid=((plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0)
    print("T0_QUERIES",n,len(x),int(obsok.sum()),int(valid.sum()),flush=True)
    rows=[];recovered={};ties={}
    for key,ref,query in (("d2s",stl,x[obsok]),("s2d",x[inside],stl[valid])):
        tree=cKDTree(ref);dist,idx=tree.query(query,k=1 if key=="d2s" else 2,eps=0.,workers=2)
        del tree
        if key=="s2d":
            ties[key]=int((dist[:,0]==dist[:,1]).sum())
            a=codes[inside][idx[:,0]];dist=np.ascontiguousarray(dist[:,0])
        else:a=codes[obsok]
        assert len(a)==len(query)==len(dist)==int(row[key+"_n"])
        q=U.hist(dist);recovered[key]=q
        diff=max(abs(float(row[key+"_"+v])-q[v]) for v in ("keep","cap20","mean","F1","F5","bad"))
        print("T0_RESTORE",n,key,round(q["keep"],7),diff,flush=True)
        assert diff<1.e-7 and q["d20"]==row[key+"_d20"]
        tally(rows,n,key,a,dist)
        del dist,idx,a
    cd=.5*sum(x["keep"] for x in recovered.values())
    checks=dict(keep=cd)
    for label in ("F1","F5"):
        r,v=[x[label] for x in recovered.values()];checks[label]=2*r*v/(r+v)
    assert max(abs(value-row[k]) for k,value in checks.items())<1.e-7
    rec.table(dest/"parts.csv",rows)
    rec.seal(dest,info,[dest/"request.json",dest/"parts.csv"],recovered=checks,hist=recovered,ties=ties,seconds=time.monotonic()-tic)
    rec.verify(dest,info);print("T0_SCORE",n,cd,ties,flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
