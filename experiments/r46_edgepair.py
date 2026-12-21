"""Post-lock 46S3 diagnostic with the same original vertex/face ids, original observation mask and true scan."""
import os,sys,time
import numpy as np, torch, open3d as o
from scipy.io import loadmat
from scipy.spatial import cKDTree
from pathlib import Path
from . import r46_edgefix as S,r46_edgefixcheck as B,r46_edgeread as M,r46_fifteen_eval as E,r43_record as rec
PIN="4c32379cfce7eaac0a02107e3d9286a76aebab46288103d626bee085191f3134"
DEST=rec.checked(rec.base(46)/"results/46S3D-pairs/v1")
def visible(mat,p):
    bb=mat["BB"].astype(np.float32);res=mat["Res"]
    ok=((p>=bb[:1]-60)&(p<bb[1:]+120)).all(-1)
    ijk=np.around((p-bb[:1])/res).astype("i4");mask=mat["ObsMask"]
    keep=ok&((ijk>=0)&(ijk<np.array(mask.shape)[None])).all(-1)
    above=np.zeros(len(p),bool);above[keep]=mask[tuple(ijk[keep].T)].astype(bool)
    return above
def view(n,i,blocks,used,cams,data,z):
    ids,uv,delta,order=data[i];j=order[:len(ids)//5];ix=ids[j]
    idx=np.searchsorted(used[i],ix);assert np.array_equal(used[i][idx],ix)
    b=sum(len(x[0]) for x in blocks[:i]);p=blocks[i][0][idx]*1000.
    camera=S.A.L.VIEWS[i];t,h=M.referee(n,camera)
    smooth,truth=M.truth(t,uv[j])["Smooth"]
    z0=z[i].ravel()[ix].astype(float)*1.e3
    e=cams[i]["w2c"].astype(float);center=(-e[:3,3]@e[:3,:3])*1.e3
    u=(p-center)/z0[:,None]
    assert np.max(np.abs((p@e[:3,:3].T+e[:3,3]*1.e3)[:,2]-z0))<.001
    return h,dict(ids=b+idx,v=np.full(len(idx),camera),smooth=smooth,err=z0-truth,dir=u,d=delta[j].astype(float))
def local(tree,p,u):
    d,idx=tree.query(p,k=12,eps=0,workers=2)
    pts=tree.data[idx];c=pts.mean(1);q=pts-c[:,None]
    w,v=np.linalg.eigh(q.transpose(0,2,1)@q/12.)
    normal=v[:,:,0];ang=(normal*u).sum(1)
    delta=(normal*(c-p)).sum(1)/np.where(abs(ang)>.001,ang,1.)
    # Restrict interpretation to locally stable planes and non-grazing rays.
    ok=(d[:,-1]<=3.)&(w[:,0]<=.01)&(w[:,1]>=.005)&(w[:,0]<.15*w[:,1])&(abs(ang)>.4*np.linalg.norm(u,axis=1))&(abs(delta)<5.)
    return d[:,0],ok,delta
def reduce(base,now,sel,weight=None):
    b=base[sel];v=now[sel]
    if weight is None:weight=np.ones_like(base)
    w=weight[sel]
    return dict(count=len(w),weight=float(w.sum()),before=float(np.dot(w,b)),after=float(np.dot(w,v)),
         change=float(w@(v-b)),toward=int((v<b).sum()),away=int((v>b).sum()),
         net1=int((v<=1).sum()-(b<=1).sum()),net5=int((v<=5).sum()-(b<=5).sum()))
def run(n):
    t0=time.monotonic();v=B.get(n,PIN);req,z,k,e,data,d,p,src=S.source(n)
    blocks,used,cams=S.build_indices(z,k,e)
    x,t=S.M.merge(blocks);x*=1.e3
    gh,values=zip(*(view(n,i,blocks,used,cams,data,z) for i in range(3)))
    q={a:np.concatenate([w[a] for w in values]) for a in values[0]}
    index=q["ids"];assert len(np.unique(index))==len(index)
    mark=np.zeros(len(x),bool);mark[index]=True
    pp=x[index];tri=t[mark[t].any(1)]
    cc=x[tri].mean(1)
    truth=E.ground(n);root=E.dataset(n);obs=loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    mat=visible(obs,pp);fc=visible(obs,cc)
    cloud=o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply"))
    tree=cKDTree(np.array(cloud.points),compact_nodes=True);del cloud
    base,valid,dz=local(tree,pp,q["dir"])
    center=tree.query(cc,k=1,eps=0,workers=2)[0]
    normal0=S.normals(x,tri);w0=np.linalg.norm(normal0,axis=1)*.5
    masks=dict(Changed=mark,VertexVisible=mat,FaceVisible=fc,Local=valid,Smooth=q["smooth"])
    dest=DEST/f"scan{n}"
    info=dict(scan=n,parent=PIN,dev=v["request"]["receipt"],truth=truth,pfm=list(gh),script=rec.sha(Path(__file__)),
        ids=S.digest(index),triangles=S.digest(tri),masks={key:S.digest(x0) for key,x0 in masks.items()})
    rec.put(dest/"request.json",info)
    rows=[];angles=[];diagnostic=[]
    common=valid&mat&q["smooth"]
    both=common&(abs(q["err"])>.1)&(abs(dz)>.1)
    for viewid in [0,*S.A.L.VIEWS]:
        core=np.ones(len(pp),bool) if viewid==0 else q["v"]==viewid
        j=common&core;r=both&core
        diagnostic.append(dict(scan=n,view=viewid,moved=int(core.sum()),visible=int((mat&core).sum()),valid=int(j.sum()),
            mean=float(np.mean((dz+q["err"])[j])),mad=float(np.mean(abs(dz+q["err"])[j])),p50=float(np.median(abs(dz+q["err"])[j])),
            signed=int(r.sum()),same=int(((dz*q["err"]<0)&r).sum()),source=int(((q["d"]*q["err"]<0)&r).sum()),
            scanmatch=int(((q["d"]*dz>0)&r).sum()),distance=float(base[j].mean())))
    for arm,scale in zip(("Half","Three","Minus"),(.5,.75,-.5)):
        f=rec.match(S.folder(n)/(arm+".ply"),v["meshes"][arm]["sha"])
        g=o.io.read_triangle_mesh(str(f));y=np.asarray(g.vertices)*1000.
        assert np.array_equal(np.asarray(g.triangles),t) and np.array_equal(x[~mark],y[~mark])
        step=scale*q["d"];delta=step[:,None]*q["dir"]
        np.testing.assert_allclose(y[index]-pp,delta,atol=.0001,rtol=0)
        pred=tree.query(y[index],k=1,eps=0,workers=2)[0]
        c1=y[tri].mean(1)
        after=tree.query(c1,k=1,eps=0,workers=2)[0]
        norm1=S.normals(y,tri);w1=np.linalg.norm(norm1,axis=1)*.5
        dot=(normal0*norm1).sum(1);turn=dot<2*w0*w1;flip=dot<0
        def add(name,b0,b1,sel,w=None):rows.append(dict(scan=n,arm=arm,group=name,**reduce(b0,b1,sel,w)))
        add("Depth",abs(q["err"]),abs(q["err"]+step),q["smooth"])
        add("ZCommon",abs(q["err"]),abs(q["err"]+step),common)
        add("PlaneCommon",abs(dz),abs(dz-step),common)
        add("NearestCommon",base,pred,common)
        add("Nearest",base,pred,mat)
        add("All",base,pred,np.ones(len(mat),bool))
        add("Centroid",center,after,fc)
        add("OldArea",center,after,fc,w0)
        add("NewArea",center,after,fc,w1)
        add("Stable",center,after,fc&~turn,w0)
        add("Turn",center,after,fc&turn,w0)
        add("Flip",center,after,fc&flip,w0)
        for nm,ff in (("all",np.ones(len(tri),bool)),("visible",fc)):
            angles.append(dict(scan=n,arm=arm,where=nm,faces=int(ff.sum()),flip=int((ff&flip).sum()),turn=int((ff&turn).sum()),
                area=float(w0[ff].sum()),flip0=float(w0[ff&flip].sum()),flip1=float(w1[ff&flip].sum()),
                turn0=float(w0[ff&turn].sum()),turn1=float(w1[ff&turn].sum()),area1=float(w1[ff].sum())))
        del g,y
    files=[dest/"request.json"]
    for label,r in [("measure",rows),("diagnose",diagnostic),("normals",angles)]:
        f=dest/(label+".csv");rec.table(f,r);files.append(f)
    rec.seal(dest,info,files,seconds=time.monotonic()-t0);rec.verify(dest,info)
    print("S3D_PAIRED",n,common.sum(),*[round(r["change"]/max(r["weight"],1),6) for r in rows[:9]],flush=True)
if __name__=="__main__":
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"]
    torch.set_num_threads(2)
    for n in S.A.GP[sys.argv[1]]:run(n)
