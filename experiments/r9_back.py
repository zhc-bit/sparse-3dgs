"""R9C: preserve depth chart foreground; clip alternate mesh to allowed rear surfaces.
Input-only. Geometry availability, original mesh topology and physical support are separated.
"""
from pathlib import Path
import argparse,time
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from . import real_anchor_surface as io
from .r7_mesh import write_mesh,folder,NS,IDS
from .r8_blocks import hits
from .r8_recheck import tri,cast
from .r9_direct import parent9,readmap
from .r9_connect import prior9,compact,measure_area

@torch.no_grad()
def project(vs,X):
    device='cuda'
    def tensor(a):return torch.as_tensor(a,device=device,dtype=torch.float64)
    cams=[(tensor(v['K']),tensor(v['w2c']),tensor(v['direct'])) for v in vs]
    def apply(x):
        out={}
        for start in range(0,len(x),400000):
            q=tensor(x[start:start+400000])
            count=torch.zeros(len(q),device=device,dtype=torch.int16)
            clearance=torch.full((len(q),),torch.inf,dtype=q.dtype,device=device)
            for K,E,z in cams:
                p=q@E[:3,:3].T+E[:3,3];uv=p@K.T
                ij=torch.round(uv[:,:2]/uv[:,2:].clamp_min(1.e-6)).long()
                inside=(ij>=0).all(1)&(ij<512).all(1)&(p[:,2]>.01)
                jj=ij.clamp(0,511)
                depth=z[jj[:,1],jj[:,0]]
                valid=inside&(depth>0)
                count+=valid.short()
                clearance=torch.where(valid,torch.minimum(clearance,p[:,2]-depth),clearance)
            for name,t in [('seen',count),('margin',clearance*1000.)]:out.setdefault(name,[]).append(t.cpu().numpy())
        return {k:np.concatenate(v) for k,v in out.items()}
    return apply(X)
def summaries(X,F,vs):
    v=project(vs,X)
    N=len(F)
    inframe=np.zeros(N,bool);minz=np.zeros(N);avg=np.zeros(N);edge=np.zeros(N)
    for start in range(0,N,250000):
        sl=slice(start,start+250000);f=F[sl]
        x=X[f];u=project(vs,x.mean(1))
        inframe[sl]=u['seen']>0;minz[sl]=v['margin'][f].min(1);avg[sl]=u['margin']
        edge[sl]=np.linalg.norm(x-x[:,[1,2,0]],axis=2).max(1)*1000.
    return inframe,minz,avg,edge
def geo(X,F,keep,supported):
    # An undirected edge may occur twice. Unique it before forming sparse weights.
    use=F[keep].astype('i8');n=len(X)
    seq=np.concatenate([use[:,[0,1]],use[:,[1,2]],use[:,[0,2]]])
    a,b=seq.T
    code=np.unique(np.minimum(a,b)*n+np.maximum(a,b))
    del seq,a,b
    a,b=np.divmod(code,n)
    weights=np.linalg.norm(X[a]-X[b],axis=1)*1000.
    graph=csr_matrix((weights,(a,b)),shape=(n,n))
    seeds=np.unique(F[supported&keep].ravel())
    if not len(seeds):return np.full(len(F),np.inf)
    dist=dijkstra(graph,directed=False,indices=seeds,return_predecessors=False,min_only=True)
    return dist[F].max(1)

def run(n):
    start=time.monotonic();r=folder('R9');key=f'scan{n}';d=r/'9C'/key
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    bank=parent9(n)
    bank.update(prior9(n,['direct','nearest']));bank.update(prior9(n,['close','bridge20'],'9B1'))
    V=[readmap(n,k) for k in IDS]
    p,S=tri(bank['direct']);m,M=tri(bank['ov_union'])
    X=np.asarray(m.vertices);F=np.asarray(m.triangles)
    P=np.asarray(p.vertices);Q=np.asarray(p.triangles)
    uv=np.indices((512,512))[::-1].reshape(2,-1).T
    rays=np.concatenate([io.raw_rays(v,uv) for v in V])
    T=np.concatenate([v['direct'].ravel()*1000. for v in V])
    zp,_=cast(S,rays)
    ij,f,z=hits(M,rays)
    valid=T[ij]>0
    clashed=np.zeros(len(F),bool);clashed[f[valid&(z<T[ij]-5.)]]=True
    supported=np.zeros(len(F),bool);supported[f[valid&(np.abs(z-T[ij])<=5.)]]=True
    del M,S,z,ij,f,valid
    seen,minz,avg,edge=summaries(X,F,V)
    behind=seen&(avg>5.)
    corners=seen&(minz>5.)
    safe=seen&~clashed
    short=safe&(edge<=12.)
    print('pool',n,len(F),'in',int(seen.sum()),'clash',int(clashed.sum()),'seeds',int((supported&short).sum()),flush=True)
    distance=geo(X,F,short,supported)
    alternatives=dict(union_all=np.ones(len(F),bool),center=behind,corners=corners,ray_safe=safe,
          short=short,support=short&supported,geodesic=short&(distance<=20.),component=short&np.isfinite(distance))
    io.npz_atomic(d/'audit.npz',seen=seen,center=avg.astype('f4'),margin=minz.astype('f4'),edge=edge.astype('f4'),
                  forbidden=clashed,supported=supported,distance=distance.astype('f4'))
    trace={};src={}
    for label,take in alternatives.items():
        code=__import__('hashlib').sha256(take.tobytes()).hexdigest()
        if code in src:
            a=src[code];bank[label]=bank[a];trace[label]=dict(trace[a],copy=a);continue
        src[code]=label
        block=compact(X,F[take])
        stats=measure_area([block]);stats['outside']=int((take&~seen).sum())
        stats['clash']=int((take&clashed).sum())
        stats['support']=int((take&supported).sum())
        if not take.any():
            bank[label]=bank['direct'];nex=zp
        else:
            bank[label]=write_mesh(d/(label+'.ply'),[(P,Q),block])
            mesh,scene=tri(bank[label]);nex,_=cast(scene,rays);del mesh,scene
        check=(T>0)&(np.abs(zp-T)<=5.)
        stats.update(agree_loss=int((check&(~np.isfinite(nex)|(np.abs(nex-T)>5.))).sum()),
                added=int((~np.isfinite(zp)&np.isfinite(nex)).sum()),
                conflict20=int(((T>0)&(nex<T-20.)&(~np.isfinite(zp)|(zp>=T-20.))).sum()))
        trace[label]=stats
        print(label,stats['faces'],round(stats['area_mm2']),stats['clash'],stats['support'],stats['agree_loss'],
              stats['added'],stats['conflict20'],flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=bank,stats=trace,code=io.sha(Path(__file__)),mask=io.sha(d/'audit.npz'),
       first=io.sha(r/'6F9A/frozen.json'),parent=io.sha(folder('R8')/'6F8B/frozen.json'),
       seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build']);p.add_argument('--scan',type=int,choices=NS,required=True)
    run(p.parse_args().scan)

