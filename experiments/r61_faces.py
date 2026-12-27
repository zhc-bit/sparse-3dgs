"""Post-seal only. Locate transfer errors of a mesh readout before triangulating.
The original source references are evaluation labels and never flow into fitting.
"""
from pathlib import Path
import sys,gc,torch
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
P=sha(Path(__file__).resolve())
FINE='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
AA='eeebf03dacc65ebd917a39bc4cb8db2b39857d90489ea557c12ee1f5f6b7884d'
from scipy.io import loadmat
from experiments.r6_dtu_nvrtc import Engine
from experiments import r7_mesh as grid
import numpy as np
def rawfaces(w,z,d):
    # Reproduce original diagonal arbitration and triangle span exactly,
    # keep source IDs for correspondence across two exported meshes.
    h,b=z.shape[1:]
    ix=np.arange(h*b,dtype='i4').reshape(h,b)
    a,c,g,j=[x.ravel() for x in (ix[:-1,:-1],ix[:-1,1:],ix[1:,:-1],ix[1:,1:])]
    inds=[];centroids=[];area=[];ids=[];cells=[]
    mesh=X.o.io.read_triangle_mesh(str(d/'surface.ply'))
    f0=0;v0=0;tv=np.asarray(mesh.vertices);tf=np.asarray(mesh.triangles)
    for i,x in enumerate(z):
        dep=x.ravel()
        dist=lambda u,v:np.where((dep[u]>0)&(dep[v]>0),abs(dep[u]-dep[v]),np.inf)
        diag=dist(a,j)<=dist(c,g)
        pts=grid.points(dict(K=w['K'][i],w2c=w['E'][i]),x)
        faces=[];where=[];lane=[];idx=np.arange(len(a))
        for r,(m,vs) in enumerate([(diag,[a,g,j]),(diag,[a,j,c]),(~diag,[a,g,c]),(~diag,[c,g,j])]):
            f=np.stack([v[m] for v in vs],1);raw=dep[f];keep=np.isfinite(raw).all(1)&(raw.min(1)>0.)&(np.ptp(raw,1)<=.006*(512/h))
            faces.append(f[keep]);where.append(idx[m][keep]);lane.append(np.full(keep.sum(),r,dtype='i8'))
        f=np.concatenate(faces);cell=np.concatenate(where)+i*len(a)
        used=np.zeros(h*b,bool);used[f]=True
        assert np.array_equal(tv[v0:v0+int(used.sum())],pts[used])
        assert np.array_equal(tf[f0:f0+len(f)],np.cumsum(used)[f]-1+v0)
        f0+=len(f);v0+=int(used.sum())
        xyz=pts[f]*1000.
        area.append(.5*np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1))
        ids.append(4*cell+np.concatenate(lane))
        cells.append(cell);centroids.append(xyz.mean(1));inds.append(f+i*h*b)
    assert v0==len(tv) and f0==len(tf)
    return [np.concatenate(q) for q in (centroids,area,ids,cells,inds)]
def scan(n,d,req,task,engine):
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,h=B.inputs(n)
    base=J/'results/R54C';r=base/f'scan{n}'
    root=read(r/'sealed.json',read(base/'dev-sealed.json',FINE)[str(n)])
    R.match(r/'Fine/verified.json',root['cells']['Fine']);vf=R.verify(r/'Fine')
    assert root['request']['front']==h
    low=load(r/'Fine/median.npz')['z']
    fs=[X.E.dataset(n)/t for t in X.E.gtlist(n)]
    ground=X.E.ground(n);assert all(sha(f)==ground[t] for f,t in zip(fs,X.E.gtlist(n)))
    plane=loadmat(fs[1])['P'].reshape(4)
    pts=np.asarray(X.o.io.read_point_cloud(str(fs[2])).points).copy()
    block=loadmat(fs[0]);mask=block['ObsMask'].astype(bool)
    lower=np.array(block['BB'],dtype=np.float64).reshape(2,3)[0]
    step=float(np.asarray(block['Res']).reshape(-1)[0]);assert step>0
    def inside(x):
        ij=np.rint((x-lower)/step).astype('i8')
        ok=((ij>=0)&(ij<np.array(mask.shape))).all(1)&(x@plane[:3]+plane[3]>0.)
        ok[ok]=mask[tuple(ij[ok].T)]
        return ok
    tree=X.cKDTree(pts);rows=[];checks=[];parts=[]
    pack=dict(Fine=(r/'Fine',low))
    for phase,lock,names in [('R61A',AA,['Far','Switch']),(task,req['task'],req['names'])]:
        p=J/'results'/phase;cell=p/f'scan{n}'
        doc=read(cell/'sealed.json',read(p/'dev-sealed.json',lock)[str(n)])
        for name in names:
            f=cell/name;R.match(f/'verified.json',doc['cells'][name]);info=R.verify(f)
            z=load(f/'extraction.npz')['z']
            assert k.rawsha(z)==info['request']['extraction'] and np.array_equal(z>.01,low>.01)
            pack[name]=(f,z)
    N=3*503*671
    for tag,(f,z) in pack.items():
        centers,a,tid,cell,vert=rawfaces(w,z,f)
        occupancy=np.bincount(cell,minlength=N);assert int(occupancy.max())<=2
        exist=np.zeros(N*4,bool);exist[tid]=True
        if tag=='Fine':orig=occupancy;baseface=exist
        ok=inside(centers)
        v=np.ascontiguousarray(centers[ok]);area=a[ok]
        dis=engine.device.query(pts,v,cutoff=float('inf')).reshape(-1)
        idx=np.linspace(0,len(v)-1,512).astype(int)
        err=float(abs(tree.query(v[idx],workers=2)[0]-dis[idx]).max());assert err<1.e-6
        assert np.isfinite(dis).all() and area.min()>0.
        keep=dis<20;dap=np.minimum(dis,20.);mass=float(area.sum())
        loss=(abs(z.ravel().astype('f8')-low.ravel())*1000.>2.5)[vert[ok]].any(1)
        shared=baseface[tid[ok]]
        checks.append(dict(scan=n,tag=tag,audit=err,hash=k.rawsha(dis),input=sha(f/'surface.ply')))
        row=dict(scan=n,tag=tag,n=int(ok.sum()),faces=len(a),changed=int((~shared).sum()),missing=int((baseface&~exist).sum()),
           open=int(((orig!=0)&(occupancy==0)).sum()),close=int(((orig==0)&(occupancy!=0)).sum()),
           area=mass,point=float(dap.mean()),weighted=float(np.average(dap,weights=area)),
           keep=float(np.average(dis[keep],weights=area[keep])),bad=100.*float(area[~keep].sum())/mass,
           rate=100.*float(np.average(dis<=1.,weights=area)),large=100.*float(area[loss].sum())/mass)
        rows.append(row)
        for reg,m in dict(small=~loss,large=loss,common=shared,changed=~shared).items():
            parts.append(dict(scan=n,tag=tag,region=reg,n=int(m.sum()),area=float(area[m].sum()),
              weight=float((area[m]*dap[m]).sum())/mass,hit=100.*float(area[m&(dis<=1.)].sum())/mass))
        print('FACE',n,tag,row['open'],row['close'],row['point'],row['weighted'],row['keep'],flush=True)
    R.table(d/'detail.csv',rows);R.table(d/'partition.csv',parts);R.table(d/'proof.csv',checks)
    R.put(d/'reference.json',ground)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main(task):
    assert __debug__ and task.isalnum() and task.startswith('R')
    eng.setup();k.precise();torch.set_num_threads(2)
    folder=J/'results'/task;pin=sha(folder/'dev-sealed.json')
    names=read(folder/'dev.json')['tags']
    out=J/'reports/61Face'/P[:12]/task
    cache=J/'cache'/('61face-'+P[:12]);cache.mkdir(parents=True,exist_ok=True)
    engine=Engine('cuda',cache)
    rows=[];parts=[];locks={}
    for n in S.DEV:
        d=out/f'scan{n}';scan(n,d,dict(code=P,scan=n,task=pin,names=names,base=FINE,split=AA),task,engine)
        rows+=S.A.table(d/'detail.csv');parts+=S.A.table(d/'partition.csv');locks[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(rows,['tag'],[a for a in rows[0] if a not in ('tag','scan')])
    cut=S.summaries(parts,['tag','region'],['n','area','weight','hit'])
    dest=out/'summary'
    S.compact(dest/'short','face',list(avg[0]),avg,7)
    S.compact(dest/'short','part',list(cut[0]),cut,7)
    S.record(dest,dict(pin=pin,code=P,locks=locks,metric='In mask and above plane: triangle centroids, area-weighted. Open and close use whole input cells. Diagnostic only.'),dict(avg=avg,series=rows,cut=cut,parts=parts))
if __name__=='__main__':main(sys.argv[1])
