"""Counterfactual within-camera radius filtering at fixed meshes. Diagnostics only."""
from .r46_tiltcross import *
from . import r10_eval as ev
BASE=rec.checked(rec.base(46)/"results/46S5A-overlap/v2")
def pairgrid(vertices,faces,moved,camera):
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
    other=np.empty_like(output);other[:len(vertices)]=moved
    dest=moved[faces[use]];u0=dest[:,0];u1=dest[:,1]-u0;u2=dest[:,2]-u0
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
                other[offsets[m,None]+written+local]=u1[m,None,:]*x[None,:,None]+u2[m,None,:]*y[None,:,None]+u0[m,None,:]
            written+=width
        if written!=lengths[k]:raise ValueError("Changed sampling grid")
    owner=camera[faces[use,0]]
    assert np.array_equal(owner,camera[faces[use,1]]) and np.array_equal(owner,camera[faces[use,2]])
    return output,other,np.concatenate([camera,np.repeat(owner,lengths[inverse])])


def run(n):
    dest=BASE/f"scan{n}";dest.mkdir(parents=True,exist_ok=True);tic=time.monotonic()
    B.get(n,PIN);gt=E.ground(n)
    path=E.dataset(n);obs=loadmat(path/f"ObsMask/ObsMask{n}_10.mat")
    plane=loadmat(path/f"ObsMask/Plane{n}.mat")["P"]
    cloud=o.io.read_point_cloud(str(path/f"Points/stl/stl{n:03d}_total.ply"))
    stl=np.array(cloud.points);del cloud
    valid=((plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0)
    arms=("K5","Spread");bank={k:readout(n,k) for k in arms}
    assert np.array_equal(bank["K5"]["t"],bank["Spread"]["t"])

    z=S.A.source(n)
    blocks,_,_=B.T.S.build_indices(z[1],z[2],z[3])
    camera=np.repeat(np.arange(3,dtype="u1"),[len(v[0]) for v in blocks])
    assert np.array_equal(B.T.S.M.merge(blocks)[1],bank["K5"]["t"])
    assert len(camera)==len(bank["K5"]["x"])
    req=dict(scan=n,lock=PIN,truth=gt,seed=23,radius=.2,parts=[len(v[0]) for v in blocks],script=rec.sha(Path(__file__)))
    if (dest/"verified.json").exists():rec.verify(dest,req);return
    rec.put(dest/"request.json",req);files=[dest/"request.json"]
    rows=[];counts=[];engine=Engine("cuda",dest);mask,_=ev.kernel(dest/"native")
    for j,arm in enumerate(arms):
        v=bank[arm];raw,other,owner=pairgrid(v["x"],v["t"],bank[arms[1-j]]["x"],camera)
        assert len(raw)==len(owner)==v["trace"]["raw_sample_count"]
        diff=np.any(raw!=other,axis=1);del other
        order=np.arange(len(raw),dtype="i8");np.random.default_rng(23).shuffle(order)
        shuffled=raw[order];who=owner[order];touched=diff[order];del raw,owner,diff,order
        pooled=mask(shuffled,.2)
        with np.load(v["comp"],allow_pickle=False) as x:assert np.array_equal(np.packbits(pooled),x["bits"])
        assert fingerprint(shuffled[pooled])==v["trace"]["data_down"]
        individual=np.zeros(len(pooled),bool)
        for i in range(3):
            f=who==i;individual[f]=mask(np.ascontiguousarray(shuffled[f]),.2)
        bits=np.packbits(individual).tobytes();dst=dest/(arm+"-individual.bits")
        if not dst.exists():
            with rec.produce(dst) as b:b.write(bits)
        assert dst.read_bytes()==bits;files.append(dst)
        for i in (-1,0,1,2):
            for name,flag in (("all",who>=0),("changed",touched),("fixed",~touched)):
                sel=flag if i<0 else flag&(who==i)
                count=lambda b:int(np.count_nonzero(sel&b))
                counts.append(dict(scan=n,arm=arm,view=i,zone=name,raw=int(sel.sum()),joint=count(pooled),
                           separate=count(individual),onlyjoint=count(pooled&~individual),onlyseparate=count(individual&~pooled)))
        for method,sel in (("joint",pooled),("separate",individual)):
            val=score(engine,shuffled[sel],obs,stl,valid,touched[sel],v["trace"] if method=="joint" else None)
            for q in val:rows.append(dict(scan=n,arm=arm,method=method,**q))
            print("S5A_RADIUS",n,arm,method,int(sel.sum()),val[0]["keep"],val[1]["keep"],flush=True)
        del shuffled,who,touched,pooled,individual;gc.collect()
    for label,r in [("scores",rows),("samples",counts)]:
        f=dest/(label+".csv");rec.table(f,r);files.append(f)
    if n in (24,37):
        prev=BASE.parent/"v1"/f"scan{n}"
        for f in files[1:]:rec.match(prev/f.name,rec.sha(f))
        print("S5A_REPRODUCED",n,flush=True)
    rec.seal(dest,req,files,seconds=time.monotonic()-tic);rec.verify(dest,req)
    print("S5A_PROOF",n,rec.sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    torch.set_num_threads(2);assert __debug__ and B.GPU in S.A.GP
    for n in S.A.GP[B.GPU]:run(n)
