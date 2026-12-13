"""14B1. Inverse visibility under two depth hypotheses. Never import evaluation cameras."""
from pathlib import Path
import itertools,time,argparse
import numpy as np
import torch
from .r14_cache import io,v,folder,IDS,NS,table
from .r12_seams import inputs
def to(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def loadcache(n):
    a=folder('R14')/'14A'/f'scan{n}'
    p=io.read(a/'sealed.json');cache={}
    for c in IDS:
        loc=a/f'cam{c}';rec=io.read(io.verified(loc/'verified.json',p['files'][str(c)]))
        for name,sha in rec['files'].items():io.verified(loc/name,sha)
        meta=io.read(loc/'meta.json')
        assert len(meta['paths'])==26 and meta['real_index']==0
        with np.load(loc/'visibility.npz') as z:
            E=to(z['w2c']);K=to(z['K']);O=-(E[:,:3,:3].transpose(1,2)@E[:,:3,3:4]).squeeze(-1)
            M=to(z['mesh']);G=to(z['gaussian'])
        ptr=torch.tensor(list(meta['paths'].values()),dtype=torch.long,device='cuda')
        cache[c]=dict(E=E,K=K,O=O,M=M,G=G,Q=ptr,names=list(meta['paths']))
    return cache,io.sha(a/'sealed.json')
def projection(C,X,idx):
    # X: 2 x batch x 3. Camera axis, mode axis, sample axis.
    E=C['E'][idx];K=C['K'][idx]
    x=X.reshape(-1,3)@E[:,:3,:3].transpose(1,2)+E[:,:3,3][:,None]
    y=x@K.transpose(1,2)
    uv=(y[...,:2]/y[...,2:].clamp_min(.01)).reshape(len(idx),*X.shape[:-1],2)
    z=x[...,2].reshape(len(idx),*X.shape[:-1])
    live=(uv>=0).all(-1)&(uv<=255).all(-1)&(z>.01)
    i,j=uv.round().long().clamp(0,255).unbind(-1)
    ii=idx[:,None,None]
    return uv,z,live,C['M'][ii,j,i],C['G'][ii,j,i]
def hidden(cache,X):
    idx=torch.zeros(1,device='cuda',dtype=torch.long)
    real=[];m=[];g=[]
    for cam in cache.values():
        _,z,on,m0,g0=projection(cam,X,idx)
        real.append(on[0].all(0))
        m.append((~on[0]|(z[0]>m0[0]+.005)).all(0))
        g.append((~on[0]|(z[0]>g0[0]+.005)).all(0))
    return tuple(torch.stack(x).all(0) for x in [m,g,real])
def opportunities(cam,X,ij):
    n=X.shape[1];dev=X.device
    idx=torch.arange(len(cam['K']),device=dev)
    uv,z,on,m,g=projection(cam,X,idx)
    mvis=on&(~torch.isfinite(m)|(z+.005<m))
    gvis=on&(~torch.isfinite(g)|(z+.005<g))
    both=(mvis&gvis).all(1);mesh=mvis.all(1)
    ptr=cam['Q'];vp=mesh[ptr]
    groups,ids=torch.where(vp.sum(1)>=2)
    # 0: no two mesh frames, 1: area-free two frames, 2: mesh motion,
    # 3: two representations and motion, 4: additionally 1 px difference.
    stage=(vp.sum(1)>=2).any(0).to(torch.int32)
    best=torch.zeros(n,device=dev);selected=torch.full((n,),-1,device=dev,dtype=torch.int32)
    trajectories=torch.zeros(n,dtype=torch.int32,device=dev)
    for off in range(0,len(ids),8192):
        I=ids[off:off+8192];r=groups[off:off+8192];ii=I[:,None]
        a,b=ptr[r][:,ij[0]],ptr[r][:,ij[1]]
        yes=mesh[a,ii]&mesh[b,ii]
        u=uv[a,:,ii,:];w=uv[b,:,ii,:]
        shift=w-u
        assert shift.shape[1:]==(105,2,2),shift.shape
        alive=yes&(shift.square().sum(-1)>=16.).all(2)
        P=X[:,I].transpose(0,1)[:,None,:,:]
        A=P-cam['O'][a][:,:,None,:];B=P-cam['O'][b][:,:,None,:]
        cosine=(A*B).sum(-1)/(A.norm(dim=-1)*B.norm(dim=-1)).clamp_min(1.e-12)
        alive&=(cosine<np.cos(np.pi/180)).all(2)
        agree=alive&both[a,ii]&both[b,ii]
        mag=(shift[:,:,0]-shift[:,:,1]).norm(dim=-1)
        val,pair=(mag*agree).max(1)
        cls=1+alive.any(1).int()+agree.any(1).int()+(val>=1.).int()
        stage.scatter_reduce_(0,I,cls,reduce='amax')
        trajectories.index_add_(0,I,(val>=1.).int())
        # Keep a deterministic trajectory and pair for use as a proposal, not a label.
        prior=best[I];best.scatter_reduce_(0,I,val,reduce='amax')
        hit=(val>prior)&(val>=best[I])
        choice=torch.full_like(stage,2147483647)
        choice.scatter_reduce_(0,I[hit],(r[hit]*105+pair[hit]).int(),reduce='amin')
        update=(choice<2147483647);selected[update]=choice[update]
    return stage,best,selected,trajectories
@torch.no_grad()
def one(n,camid,cache,views,box,output):
    t=time.monotonic();cam=cache[camid];c=views[camid]
    corners=np.asarray(list(itertools.product(*box.T)))
    z=v.project(c['w2c'],c['K'],corners)[1]
    planes=np.arange(np.floor(z.min()/.002),np.ceil(z.max()/.002)+1)*.002
    ray=to(io.raw_rays(c,np.indices((256,256))[::-1].reshape(2,-1).T))
    b=to(box);ij=torch.triu_indices(15,15,1,device='cuda')
    result=[];summary=[]
    for lo in range(0,len(planes),8):
        d=to(planes[lo:lo+8])[:,None,None]
        P=ray[:,:3]+d*ray[:,3:];B=ray[:,:3]+(d+.020)*ray[:,3:]
        X=torch.stack([P.reshape(-1,3),B.reshape(-1,3)])
        inside=((X>=b[0])&(X<=b[1])).all(2).all(0)
        select=torch.where(inside)[0];X=X[:,select]
        if X.shape[1]==0:continue
        m,h,all3=hidden(cache,X)
        im=torch.where(m)[0]
        row=dict(scan=n,c=camid,plane=lo,box=int(inside.sum()),mesh=int(m.sum()),G=int(h.sum()),both=int((m&h).sum()),all3=int((m&h&all3).sum()),
           two=0,mesh_motion=0,paired=0,discriminate=0,inside3=0,maxpix=0.)
        for off in range(0,len(im),8192):
            ids=im[off:off+8192];Y=X[:,ids]
            stage,val,ptr,npaths=opportunities(cam,Y,ij)
            dual=h[ids];ok=(stage==4)&dual
            row['two']+=int((stage>=1).sum())
            row['mesh_motion']+=int((stage>=2).sum())
            row['paired']+=int(((stage>=3)&dual).sum())
            row['discriminate']+=int(ok.sum())
            row['inside3']+=int((ok&all3[ids]).sum())
            if dual.any():row['maxpix']=max(row['maxpix'],float(val[dual].max()))
            sel=(stage>=2)
            if sel.any():
                flat=select[ids][sel]+lo*65536
                result.append(torch.stack([flat.int(),dual[sel].int(),all3[ids][sel].int(),stage[sel],(val[sel]*1000).round().int(),ptr[sel],npaths[sel]],1).cpu().numpy())
        summary.append(row)
        if lo%40==0:print('SLICE',n,camid,lo,len(planes),row['both'],row['paired'],row['discriminate'],round(time.monotonic()-t,1),flush=True)
    assert summary
    rec=np.vstack(result) if result else np.empty((0,7),np.int32)
    key='index,real_gaussian,three_cameras,stage,motion_millipx,path_pair,npaths'
    io.npz_atomic(output/'field.npz',records=rec,depth=planes,paths=np.asarray(cam['names']),pairs=ij.cpu().numpy(),columns=np.array(key))
    table(output/'slabs.csv',summary)
    agg={k:sum(row[k] for row in summary) for k in list(summary[0])[3:-1]}
    assert agg['mesh_motion']==len(rec) and agg['discriminate']==int(((rec[:,1]>0)&(rec[:,3]==4)).sum())
    v.write(output/'verified.json',dict(scan=n,c=camid,counts=agg,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),
            field=io.sha(output/'field.npz'),stats=io.sha(output/'slabs.csv'),code=io.sha(Path(__file__))))
    print('FIELD',n,camid,*agg.values(),round(time.monotonic()-t,1),flush=True)
def run(n,only):
    t=time.monotonic()
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
    d=folder('R14')/'14B1'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    cache,src=loadcache(n)
    views,obs,box,V,origin=inputs(n)
    files={}
    for c in IDS:
        if only and c!=only:continue
        dest=d/f'cam{c}';dest.mkdir(exist_ok=True)
        if not (dest/'verified.json').exists():one(n,c,cache,views,box,dest)
        proof=io.read(dest/'verified.json')
        assert proof['code']==io.sha(Path(__file__))
        io.verified(dest/'field.npz',proof['field']);io.verified(dest/'slabs.csv',proof['stats'])
        files[str(c)]=io.sha(dest/'verified.json')
    if not only:v.write(d/'sealed.json',dict(scan=n,files=files,source=src,code=io.sha(Path(__file__)),box=box,origin=origin,elapsed=time.monotonic()-t))
    print('DONE',n,len(files),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);p.add_argument('--only',type=int)
    a=p.parse_args()
    for n in a.scan:run(n,a.only)
