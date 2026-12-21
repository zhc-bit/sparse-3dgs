"""46S4D. Independent masks from the three views, post-freeze inspection against two types of geometry."""
import os,sys,torch,time,cv2,csv
from pathlib import Path
import numpy as np
from . import r46_tiltread as U,r43_record as rec
T=U.T;A=T.A;S=T.S
BASE=rec.checked(rec.base(46)/"results/46S4D-where/v1")
def make(n,g):
    _,z,k,e,arrays,region=U.get(n,g);_,_,_,_,K,X=A.source(n)
    group=np.full_like(z,4,dtype="u1");close=np.zeros_like(group);texture=close.copy()
    for i in range(3):
        with np.load(A.root(n)/f"Plane-{i}.npz",allow_pickle=False) as p:
            ids=p["ids"];v=p["values"]
        group[i][region[i]]=3
        group[i].ravel()[ids]=np.where(v[:,2:4].min(1)>0,1,2)
        group[i][arrays["Sparse"][i]!=0]=0
        pos=np.where(region[i].ravel())[0]
        uv1=np.column_stack((pos%672,pos//672,np.ones(len(pos))))@np.linalg.inv(k[i].astype(float)).T
        world=(uv1*z[i].ravel()[pos,None]-e[i,:3,3])@e[i,:3,:3]
        maxgap=np.zeros(len(pos))
        for j in range(3):
            if i==j:continue
            p=(world@e[j,:3,:3].T+e[j,:3,3])@k[j].T
            q=p[:,:2]/p[:,2:]
            x,y=np.floor(q).astype(int).T;a,b=q.T-[x,y]
            depth=(1-a)*((1-b)*z[j,y,x]+b*z[j,y+1,x])+a*((1-b)*z[j,y,x+1]+b*z[j,y+1,x+1])
            maxgap=np.maximum(maxgap,abs(p[:,2]-depth))
        close[i].ravel()[pos]=maxgap<=.001
        im=np.asarray(X[i],dtype="f")@np.array([.299,.587,.114],"f")/255.
        mu=cv2.blur(im,(9,9));std=np.maximum(cv2.blur(im**2,(9,9))-mu**2,0.)**.5
        x,y=np.rint((uv1@K[i].T)[:,:2]).astype(int).T
        texture[i].ravel()[pos]=std[y,x]>=.03
    assert np.array_equal(group!=4,region)
    return dict(location=group,near=close,texture=texture)
def prepare():
    info={}
    for g,ns in A.GP.items():
        for n in ns:
            a=make(n,g);p=BASE/f"mask{n}.npz";p.parent.mkdir(exist_ok=True,parents=True)
            if not p.exists():np.savez_compressed(p,**a)
            with np.load(p,allow_pickle=False) as b:
                for k,x in a.items():assert np.array_equal(b[k],x)
            info[str(n)]=rec.sha(p)
    rec.put(BASE/"selection.json",dict(masks=info,source=U.PIN,code=rec.sha(Path(__file__))))
    print("S4D_LOCK",rec.sha(BASE/"selection.json"),flush=True)
def score(n,g,h):
    d=BASE/f"scan{n}";d.mkdir(exist_ok=True,parents=True)
    r=rec.read(BASE/"selection.json",h);assert r["source"]==U.PIN and r["code"]==rec.sha(Path(__file__))
    _,z,k,e,arrays,region=U.get(n,g);old=T.folder(n,"score");rec.verify(old)
    p=rec.match(BASE/f"mask{n}.npz",r["masks"][str(n)])
    with np.load(p,allow_pickle=False) as f:a={k:f[k] for k in f.files}
    source,offset,truth=U.ref(n,z,k)
    path=U.E.dataset(n);gt=U.E.ground(n);obs=U.loadmat(path/f"ObsMask/ObsMask{n}_10.mat")
    stl=np.array(U.o.io.read_point_cloud(str(path/f"Points/stl/stl{n:03d}_total.ply")).points)
    engine=U.Engine("cuda",d);engine.fit(stl)
    def nn(x):return engine.kneighbors(x,n_neighbors=1,return_distance=True)[0].ravel()
    blocks,ids,cams=S.build_indices(z,k,e)
    cat=lambda y:np.concatenate([y[i].ravel()[idx] for i,idx in enumerate(ids)])
    orig=S.M.merge(blocks)[0]*1.e3;visible=U.P.visible(obs,orig)
    vi=(visible&cat(region));base=nn(orig[vi]);src=cat(source)[vi]
    masks={name:cat(v)[vi] for name,v in a.items()};err=cat(offset)[vi]
    ref=dict(obs=int(visible.sum()),all=int(vi.sum()),scan=n)
    info=dict(**ref,selection=h,gt=gt,truth=truth,parent=rec.sha(old/"verified.json"))
    with (old/"results.csv").open() as f:tab=list(csv.DictReader(f))
    rows=[]
    for key,s in arrays.items():
        dest=np.concatenate([S.M.points(cams[i],z[i].astype(float)+s[i]*.001)[idx] for i,idx in enumerate(ids)])*1000.
        now=nn(dest[vi]);delta=now-base;u=cat(s)[vi]
        wanted,=[x for x in tab if x["arm"]==key and x["kind"]=="Vertex"]
        assert int(wanted["count"])==int(visible.sum()) and abs(float(wanted["rawsum"])-delta.sum())<1.e-6
        values=np.minimum(abs(err+u),20.)-np.minimum(abs(err),20.)
        for label,arr in masks.items():
            total=0.
            for ix in range(4 if label=="location" else 2):
                m=arr==ix;q=m&src;total+=float(delta[m].sum())
                rows.append(dict(**ref,arm=key,axis=label,group=ix,n=int(m.sum()),valid=int(q.sum()),abs_move=float(abs(u[m]).sum()),
                    signed_move=float(u[m].sum()),total=float(delta[m].sum()),common=float(delta[q].sum()),source=float(values[q].sum()),
                    old=float(base[m].sum()),net1=int((now[m]<=1).sum()-(base[m]<=1).sum()),net5=int((now[m]<=5).sum()-(base[m]<=5).sum())))
            assert abs(total-delta.sum())<1.e-6
    rec.table(d/"metrics.csv",rows);rec.put(d/"request.json",info);rec.seal(d,info,[d/"metrics.csv",d/"request.json"]);rec.verify(d,info)
    print("S4D_MEASURE",n,*[round(x["total"]/x["obs"],6) for x in rows if x["arm"]=="Spread" and x["axis"]=="location"],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":prepare()
    else:
        g=os.environ["CUDA_VISIBLE_DEVICES"]
        for n in A.GP[g]:score(n,g,sys.argv[1])
