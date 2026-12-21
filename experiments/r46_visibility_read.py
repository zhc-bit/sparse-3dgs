"""46T0. Standalone CPU score reusing the original frozen predictions. Fix shadowing of the label routine."""
from .r46_visibility import *
from . import r46_visibility as original
assert rec.sha(Path(original.__file__))=="ddc4ecea4a34dc9dedcf4ca4a9d9bd77441a12d858c9b68df8419bc3fc886e7d"
def score(n,pin):
    tic=time.monotonic()
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**config())
    dest=rec.checked(ROOT/"scoreB"/f"scan{n}");d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    req,p,bits,z,k,e,own,op=inputdata(n);note=rec.verify(d,req)
    info=dict(scan=n,pin=pin,classify=h["pins"][str(n)],classifier=config()["script"],script=rec.sha(Path(__file__)),truth=E.ground(n))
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
    for thresh in ("F1","F5"):
        r,v=[x[thresh] for x in recovered.values()];checks[thresh]=2*r*v/(r+v)
    assert max(abs(value-row[k]) for k,value in checks.items())<1.e-7
    rec.table(dest/"parts.csv",rows)
    rec.seal(dest,info,[dest/"request.json",dest/"parts.csv"],recovered=checks,hist=recovered,ties=ties,seconds=time.monotonic()-tic)
    rec.verify(dest,info);print("T0_SCORE",n,cd,ties,flush=True)
if __name__=="__main__":
    assert __debug__ and sys.argv[1]=="score" and sys.argv[2] in A.GP
    torch.set_num_threads(1);cv2.setNumThreads(1)
    for n in A.GP[sys.argv[2]]:score(n,sys.argv[3]);gc.collect()
