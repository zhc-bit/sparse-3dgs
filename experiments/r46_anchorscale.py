"""46T2B. Spatial support and texture diagnostic on training anchors only."""
from . import r46_planematch as Q
from .r46_planematch import rec,A,Path,np,o,torch,cv2,time,sys,gc,norm,PAIRS,PIX,SWEEP,unit,sample,reliable
import csv
PIN="d772242e37e0cff4d49d30b52129a1a52e381efdd4d58b7f93d72078e104fc09"
ROOT=rec.checked(rec.base(46)/"results/46T2B-anchor/v1")
SCALES=(1,2,4,8)
def path(n):return rec.checked(ROOT/f"scan{n}")
def support(world,k,e,z,i,p):
    h,w=z[i].shape
    xyz=world@e[i,:3,:3].T+e[i,:3,3]*1000.
    u=xyz@k[i].T
    xy=np.rint(u[...,:2]/np.maximum(u[...,2:],1.e-10)).astype("i8")
    x,y=xy[...,0],xy[...,1]
    ok=(u[...,2]>0.)&(x>=0)&(x<w)&(y>=0)&(y<h)
    d=z[i,y.clip(0,h-1),x.clip(0,w-1)]*1000.
    q=np.concatenate((xy,np.ones_like(xy[...,:1])),axis=2)@np.linalg.inv(k[i]).T
    pos=(q*d[...,None]-e[i,:3,3]*1000.)@e[i,:3,:3]
    return (ok&(d>10.)&(abs(pos@p[:3]+p[3])<=6.)).sum(1)
def windows(i,j,xy,K,e,Y,p,scale,z,k):
    pts=xy[:,None,:]+PIX*scale
    fixed,ok=sample(Y[i],pts[...,0],pts[...,1])
    src,sx=unit(fixed)
    r=np.concatenate((pts,np.ones((*pts.shape[:2],1))),axis=2)@np.linalg.inv(K[i]).T@e[i,:3,:3]
    origin=-e[i,:3,3]@e[i,:3,:3]*1000.
    den=r@p[:3];assert (abs(den)>.15).all()
    c=-(origin@p[:3]+p[3])
    loc=origin+r[:,12,:]*(c/den[:,12])[:,None]
    assert abs(loc@p[:3]+p[3]).max()<1e-6
    # Camera-j projection of the full ray basis. Depth always in millimetres.
    beam=r@e[j,:3,:3].T@K[j].T
    shift=(origin@e[j,:3,:3].T+e[j,:3,3]*1000.)@K[j].T
    def cost(t):
        zz=t*beam[:,None,:,2]+shift[2]
        depth=(t>0.)&(zz>1e-6)
        def channel(d):return (t*beam[:,None,:,d]+shift[d])/np.maximum(zz,1e-6)
        y,inside=sample(Y[j],channel(0),channel(1))
        tg,st=unit(y)
        return (1.-(src[:,None,:]*tg).mean(-1)).clip(0.,2.),st,inside&depth.all(-1)
    cc,sy,inside=cost((c+SWEEP[None,:,None])/den[:,None,:])
    canvas=ok&inside.all(1)
    tx=sx>=.012;ty=sy[:,16]>=.012
    good,y=reliable(cc)
    world=origin+r*(c/den)[...,None]
    assert abs(world@p[:3]+p[3]).max()<1.e-6
    side=np.minimum(support(world,k,e,z,i,p),support(world,k,e,z,j,p))
    return np.column_stack((canvas,tx,ty,cc.min(1)<.5,cc[:,16]<.5,good,side,y))
def run(n):
    tic=time.monotonic()
    h=rec.read(Q.path(None,"lock")/"verified.json",PIN)["request"]
    assert h==dict(pins=h["pins"],**Q.params())
    old=Q.path(n);rec.match(old/"verified.json",h["pins"][str(n)])
    cfg,p,ref,K,e,Y,pairs=Q.read(n);rec.verify(old,cfg)
    req,z,k,e0,_,_=A.source(n);assert np.array_equal(e,e0) and req["triplet"]==cfg["triplet"]
    z,k=z.astype(float),k.astype(float)
    mesh=rec.match(Q.E.OUT/f"fixed-{n}-c1/cold/products/surface.ply",cfg["mesh"])
    g=o.io.read_triangle_mesh(str(mesh));g.scale(1000.,center=(0.,0.,0.))
    x=np.array(g.vertices);del g
    with (old/"train.csv").open() as f:prior=list(csv.DictReader(f))
    with np.load(old/"anchors.npz",allow_pickle=False) as f:tags=f["chosen"]
    doc=dict(scan=n,pin=PIN,pred=h["pins"][str(n)],code=rec.sha(Path(__file__)),scales=list(SCALES),order="training only")
    d=path(n);rec.put(d/"request.json",doc)
    numbers=[];chosen=[];stats=[];blocks=[]
    for r,(i,j,num,ids,hold,uv) in enumerate(pairs):
        check=tags[tags[:,0]==r]
        assert np.array_equal(ids,check[:,1]) and np.array_equal(hold,check[:,2])
        centers=uv[~hold];src=ids[~hold];count=len(centers)
        cells=np.floor(x[src]/30.).astype("i8")
        assert ((cells@np.array([73856093,19349663,83492791],"i8"))%3!=0).all()
        pick=np.full(count,-1,dtype=int);stack=[]
        for l,scale in enumerate(SCALES):
            u=[windows(i,j,centers[b:b+192],K,e,Y,p,scale,z,k) for b in range(0,count,192)]
            q=np.concatenate(u) if u else np.empty((0,8))
            assert q.shape==(count,8) and np.isfinite(q).all()
            canvas,tx,ty,strong,base,peak=q[:,:6].T.astype(bool)
            eligible=canvas&tx&ty;valid=eligible&peak
            near=eligible&(q[:,6]>=23);all25=eligible&(q[:,6]==25)
            vals=dict(scan=n,i=i,j=j,scale=scale,train=count,off=int((~canvas).sum()),
                   weakSource=int((canvas&~tx&ty).sum()),weakTarget=int((canvas&tx&~ty).sum()),both=int((canvas&~tx&~ty).sum()),
                   valid=int(eligible.sum()),strong=int((eligible&strong).sum()),base=int((eligible&base).sum()),reliable=int(valid.sum()),
                   same=int(near.sum()),samePeak=int((near&peak).sum()),full=int(all25.sum()),fullPeak=int((all25&peak).sum()))
            assert sum(vals[f] for f in ("off","weakSource","weakTarget","both","valid"))==count
            if l==0:assert all(vals[k0]==int(prior[r][k0]) for k0 in ("i","j","train","valid","strong","base","reliable"))
            first=(pick<0)&near
            pick[first]=l
            numbers.append(vals)
            stack.append(np.column_stack((near&peak,q[:,7],first)))
        a=np.stack(stack,axis=1)
        for l,scale in enumerate(SCALES):
            sel=pick==l
            good=sel&(a[:,l,0]>0.)
            assert (a[:,l,2]==sel).all() and not (a[sel,:l,2]>0.).any()
            # First eligible scale rules out earlier reliable in-plane levels.
            nxt=min(l+1,len(SCALES)-1)
            comp=good&(l+1<len(SCALES))&(a[:,nxt,0]>0.)
            match=comp&(abs(a[:,nxt,1]-a[:,l,1])<=1.)
            row=dict(scan=n,i=i,j=j,scale=scale,choice=int(sel.sum()),quality=int(good.sum()),compared=int(comp.sum()),repeat=int(match.sum()))
            chosen.append(row)
            if good.any():
                blocks.append(np.column_stack((np.full(int(good.sum()),r),src[good],cells[good],np.full(int(good.sum()),scale),a[good,l,1],comp[good],match[good])))
    results=np.concatenate(blocks) if blocks else np.empty((0,9))
    assert len(results)==sum(v["quality"] for v in chosen)
    gsize=len(set(tuple(c) for c in results[:,2:5]))
    pairs=len(set(tuple(sorted(PAIRS[int(k0)])) for k0 in results[:,0]))
    by=sum(v["compared"] for v in chosen if v["scale"]>1);same=sum(v["repeat"] for v in chosen if v["scale"]>1)
    meta=dict(total=len(results),cells=gsize,pairs=pairs,compared=by,repeat=same)
    rec.table(d/"window.csv",numbers);rec.table(d/"choice.csv",chosen)
    with (d/"anchors.npz").open("xb") as f:np.savez_compressed(f,data=results)
    rec.seal(d,doc,[d/t for t in ("request.json","window.csv","choice.csv","anchors.npz")],meta=meta,seconds=time.monotonic()-tic)
    rec.verify(d,doc)
    print("T2B_DIAG",n,meta,flush=True)
if __name__=="__main__":
    cv2.setNumThreads(1);torch.set_num_threads(1)
    assert __debug__ and sys.argv[1] in A.GP
    for n in A.GP[sys.argv[1]]:run(n);gc.collect()
