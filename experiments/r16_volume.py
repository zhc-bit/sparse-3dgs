"""16C1. Strict input-only equal-budget physical camera opportunity cache. No scan data."""
from .r16_bank import *
from .r14_field import hidden
def opportunities(cam,X,ij,legal):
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
        agree=alive&both[a,ii]&both[b,ii]&legal[r]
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
def make(n):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    d=folder('R16')/'16C1'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    views,obs,box,V,origin=inputs(n)
    base,src=loadcache(n);files={};totals=[]
    corners=np.asarray(list(itertools.product(*box.T)));b=to(box)
    ij=torch.triu_indices(15,15,1,device='cuda')
    for c in IDS:
        dest=d/f'cam{c}';dest.mkdir(exist_ok=True)
        banks,marks,anchors,cache=cached(n,c);C=banks['space']
        visible,h=retention(C['Q'],marks)
        legal=torch.as_tensor(h.reshape(26,105)>=max(12,.5*visible),device='cuda')
        used,rev=torch.unique(C['Q'].reshape(-1),return_inverse=True)
        H={key:C[key][used] for key in ['M','G','E','K','O']};H['Q']=rev.reshape(26,15)
        z=v.project(views[c]['w2c'],views[c]['K'],corners)[1]
        planes=np.arange(np.floor(z.min()/.002),np.ceil(z.max()/.002)+1)*.002
        ray=to(io.raw_rays(views[c],np.indices((256,256))[::-1].reshape(2,-1).T))
        results=[];rows0=[]
        for lo in range(0,len(planes),8):
            dep=to(planes[lo:lo+8])[:,None,None]
            P=ray[:,:3]+dep*ray[:,3:];B=ray[:,:3]+(dep+.020)*ray[:,3:]
            X=torch.stack([P.reshape(-1,3),B.reshape(-1,3)])
            inside=((X>=b[0])&(X<=b[1])).all(2).all(0)
            sel=torch.where(inside)[0];X=X[:,sel]
            if not X.shape[1]:continue
            mask=hidden(base,X);ix=torch.where(mask[0]&mask[1]&mask[2])[0]
            cnt=[0]*5
            for j in range(0,len(ix),8192):
                ind=ix[j:j+8192];stage,val,ptr,count=opportunities(H,X[:,ind],ij,legal)
                for g in range(5):cnt[g]+=int((stage>=g).sum())
                ok=stage>=4
                if not ok.any():continue
                flat=sel[ind[ok]]+lo*65536
                assert (ptr[ok]>=0).all() and (count[ok]>0).all()
                results.append(torch.stack([flat.int(),ptr[ok],(val[ok]*1000).round().int(),count[ok]],1).cpu().numpy())
            rows0.append(dict(scan=n,c=c,slice=lo,hidden=cnt[0],visible=cnt[1],motion=cnt[2],shared=cnt[3],signal=cnt[4]))
            if lo%56==0:print('SLICE',n,c,lo,len(planes),cnt,round(time.monotonic()-t,1),flush=True)
        raw=np.concatenate(results) if results else np.empty((0,4),np.int32)
        assert len(raw)==sum(x['signal'] for x in rows0)
        table(dest/'slabs.csv',rows0)
        io.npz_atomic(dest/'pairs.npz',records=raw,depth=planes,names=np.array(C['names']),anchors=h.reshape(26,105),pairs=ij.cpu().numpy())
        files[str(c)]={k:io.sha(dest/k) for k in ['slabs.csv','pairs.npz']}
        item={k:sum(a[k] for a in rows0) for k in ['hidden','visible','motion','shared','signal']}
        totals.append(dict(scan=n,source=c,anchors=visible,eligible=int(legal.sum()),pixels=len(np.unique(raw[:,0]%65536)),**item))
        print('FIELD',n,c,*item.values(),totals[-1]['pixels'],round(time.monotonic()-t,1),flush=True)
    table(d/'summary.csv',totals)
    v.write(d/'sealed.json',dict(scan=n,files=files,cache=cache,parent=src,origin=origin,code=io.sha(Path(__file__)),summary=io.sha(d/'summary.csv'),
         seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,*[sum(x[k] for x in totals) for k in ['hidden','shared','signal','pixels']],round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:make(n)
