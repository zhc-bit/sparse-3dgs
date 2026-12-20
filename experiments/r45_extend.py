"""45B4a. Extend two locked 16-exposure lines. The first 16 cameras and conditions must be bit-identical."""
from . import r45_vcguide as X,r45_vbook as B
from .r45_vcguide import A,P,S,LOCK,PILOT,rec,L,rk,np,Path,torch,cv2,gc,argparse,time
def extend(K,E):
    assert E.shape==(16,4,4)
    center=P.center(E[0]);vec=P.center(E[-1])-center
    # Lines from the first and last optical axes intersect at the old fixation.
    mat=np.column_stack([E[0,2,:3],-E[-1,2,:3]])
    t=np.linalg.lstsq(mat,vec,rcond=None)[0]
    err=float(np.linalg.norm(mat@t-vec))
    assert err<1.e-6 and min(t)>.01
    focus=center+t[0]*mat[:,0];up=E[0,1,:3]
    def at(u):
        pos=center+u*vec;z=P.unit(focus-pos);x=P.unit(np.cross(up,z));y=np.cross(z,x)
        e=np.eye(4);e[:3,:3]=np.stack([x,y,z]);e[:3,3]=-e[:3,:3]@pos
        P.check_cam(K,e);return e
    diff=float(max(abs(at(i/15.)-E[i]).max() for i in range(1,16)))
    assert diff<1.e-6,(err,diff)
    poses=np.concatenate([E,np.stack([at(1.+i/16.) for i in range(1,5)])])
    lengths=np.array([np.linalg.norm(P.center(e)-center) for e in poses])
    assert abs(lengths[-1]/lengths[15]-1.25)<1.e-6 and np.all(np.diff(lengths)>0)
    return poses,dict(start=lengths[0],end=lengths[15],tail=lengths[-1],refocus=err,motion=diff)
@torch.no_grad()
def run(n,t):
    assert n in PILOT and t.isalnum()
    d=B.ROOT/t/"guides"/f"scan{n}"
    q=dict(scan=n,tag=t,original=B.LOCK,route=LOCK,frames=20,keep=16,tail=4,span=1.25,**A.meta(__file__,X.__file__,B.__file__))
    if (d/"verified.json").exists():rec.verify(d,q);return
    rec.put(d/"request.json",q);files=[d/"request.json"];rows=[]
    sel,g=S.load("trial1",LOCK,n);x,other,_=X.raw(n,64)
    K,im,_=X.prep(x,g);an=X.anchors(x,g,K,im)
    for j,arm in enumerate(B.ARMS[:2]):
        rgb,cp,p=B.guide(n,arm);a=rk.arr(cp);prior=rk.arr(cp.parent/(arm+".npz"))
        assert np.array_equal(a["K"],K) and np.array_equal(a["poses"],g["poses"])
        assert all(np.array_equal(v,a[k]) for k,v in an.items())
        poses,report=extend(K,g["poses"][j])
        alt=dict(g,poses=[poses,poses])
        out=X.build(x,alt,K,im,an,j)
        k2,im2,_=X.prep(other,g)
        twin=X.build(other,alt,k2,im2,an,j)
        assert out["rgb"].shape==(20,576,1024,3)
        assert set(out)==set(prior) and np.array_equal(out["rgb"][:16],rgb)
        for k,v in out.items():
            assert np.array_equal(v[:16],prior[k]) and np.array_equal(v,twin[k]),(k,n,arm)
        out["E"]=poses
        f=d/(arm+".npz");rk.pack(f,**out);files.append(f)
        assert L.digest(out)==L.digest(rk.arr(f))
        elig=out["eligible"];fit=an["fit"]
        for i in range(20):
            known=np.unpackbits(out["visible"][i],axis=-1)[:,128:896].astype(bool)
            rows.append(dict(arm=arm,index=i,keep=int(i<16),projected=int(known.sum()),holes=float(1-known.mean()),
                    anchor=int(elig[i,fit].sum()),check=int(elig[i,~fit].sum()),**report))
        print("TWENTY",n,arm,round(report["end"],6),round(report["tail"],6),report["motion"],flush=True)
    f=d/"input.csv";rec.table(f,rows);files.append(f)
    rec.seal(d,q,files);rec.verify(d,q)
    print("EXTENDED_LOCK",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;p=argparse.ArgumentParser()
    p.add_argument("--scan",required=True,type=int,choices=PILOT);p.add_argument("--tag",default="extend1")
    a=p.parse_args();cv2.setNumThreads(1);A.R.setup();run(a.scan,a.tag)
