"""15D. Evaluation only. Aggregate physical scan-point evidence without exporting candidate locations."""
from .r15_support import *
from .r14_field import inputs,loadcache,hidden,projection,to

def query(C,X,ij):
    ids=torch.arange(len(C['K']),device='cuda')
    xy,z,ok,m,g=projection(C,X,ids)
    vis=(ok&(~torch.isfinite(m)|(z+.005<m))&(~torch.isfinite(g)|(z+.005<g))).all(1)
    path=C['Q']
    a,i=torch.where(vis[path].sum(1)>=2)
    for k in range(0,len(i),4096):
        r=a[k:k+4096];p=i[k:k+4096];ii=p[:,None]
        first=path[r][:,ij[0]];last=path[r][:,ij[1]]
        u=xy[first,:,ii,:];v0=xy[last,:,ii,:];shift=v0-u
        accept=vis[first,ii]&vis[last,ii]&(shift.square().sum(-1)>=16.).all(2)
        pos=X[:,p].transpose(0,1)[:,None]
        A=pos-C['O'][first][:,:,None,:];B=pos-C['O'][last][:,:,None,:]
        angle=(A*B).sum(-1)/(A.norm(dim=-1)*B.norm(dim=-1)).clamp_min(1.e-10)
        accept&=(angle<np.cos(np.pi/180)).all(2)
        x,y=torch.where(accept)
        if not len(x):continue
        f=shift[x,y]
        def code(uv):
            t=uv[x,y].round().int()
            return t[:,:,0]+256*t[:,:,1]
        yield torch.cat((p[x,None].int(),(r[x]*105+y).int()[:,None],((f[:,0]-f[:,1]).norm(dim=1)>=1.).int()[:,None],
               code(u),code(v0)),1).cpu().numpy()
def measure(cnt,src,X):
    values=dict(assignments=len(cnt),distinct=0,source=0,paths=0,frames=0,max_src=0,max_target=0,
                area64=0,local_src=0,local_target=0,boxes=0,half_src=0,half_target=0,half_boxes=0)
    if not len(cnt):return values
    i,frame=cnt[:,:2].T
    s=src[i];values.update(distinct=len(np.unique(i)),source=len(np.unique(s)),paths=len(np.unique(frame//105)),frames=len(np.unique(frame)))
    def analyze(q):
        ng,ix=np.unique(q,return_inverse=True);ix=ix.reshape(-1).astype(np.int64)
        def counts(p):
            z=np.unique(ix*65536+p)
            return np.bincount(z//65536,minlength=len(ng))
        ss=counts(s);area=np.min(np.stack([counts(cnt[:,j]) for j in range(3,7)]),0)
        return int(ss.max()),int(area.max()),int((area>=64).sum()),ng[area>=64]
    values['max_src'],values['max_target'],values['area64'],_=analyze(frame)
    for tag,shift in [('local_',0.),('half_',.5)]:
        c=np.floor(X/32.+shift).astype(np.int64)
        _,ids=np.unique(c,axis=0,return_inverse=True)
        key=ids.reshape(-1)[i]*2730+frame
        a,b,_,boxes=analyze(key)
        values[tag+'src']=a;values[tag+'target']=b;values['boxes' if not shift else 'half_boxes']=len(np.unique(boxes//2730))
    return values
@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    d=folder('R15')/'15D'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    views,_,box,_,origin=inputs(n);C,src=loadcache(n)
    obs,plane,cloud,refs,sig=loadref(n)
    ix=np.unique(np.floor(cloud/.5).astype(np.int64),axis=0,return_index=True)[1]
    S=cloud[ix];ok=np.logical_and(*domain(S,obs,plane));S=S[ok&((S>=box[0]*1000)&(S<=box[1]*1000)).all(1)]
    ok=np.concatenate([strata(T(S[i:i+131072]),refs)['robust'].cpu().numpy() for i in range(0,len(S),131072)])
    S=S[ok]
    print('POINTS',n,len(S),flush=True)
    rows=[];ij=torch.triu_indices(15,15,1,device='cuda')
    tree=cKDTree(cloud)
    for c in IDS:
        rel=S-C[c]['O'][0].cpu().numpy()*1000.
        depth=(rel@C[c]['E'][0,2,:3].cpu().numpy())
        for off in [-20.,20.]:
            B=S+off*rel/depth[:,None]
            data=np.stack([S,B]);inside=((B>=box[0]*1000)&(B<=box[1]*1000)).all(1)
            X=to(data*.001);m,g,three=hidden(C,X)
            use=inside&(m&g&three).cpu().numpy()
            X=X[:,T(use)]
            z=B[use];strict=np.logical_and(*domain(z,obs,plane))&strata(T(z),refs)['robust'].cpu().numpy()
            strict&=(tree.query(z,workers=2)[0]>10)
            raw=[]
            for lo in range(0,X.shape[1],4096):
                for r in query(C[c],X[:,lo:lo+4096],ij):
                    r[:,0]+=lo;raw.append(r)
            rec=np.vstack(raw) if raw else np.empty((0,7),np.int32)
            uv=projection(C[c],X,torch.zeros(1,dtype=torch.long,device='cuda'))[0][0,0].round().int().cpu().numpy()
            srcpx=uv[:,1]*256+uv[:,0]
            for task,legal in [('visible',np.ones(len(z),bool)),('dual',strict)]:
                for k in [0,1]:
                    sel=legal[rec[:,0]]&(rec[:,2]>=k)
                    vals=measure(rec[sel],srcpx,S[use])
                    rows.append(dict(scan=n,camera=c,offset=off,group=task,threshold=k,real=len(S),survive=int(legal.sum()),**vals))
            table(d/'capacity.csv',rows)
            print('STEP',n,c,off,len(z),len(rec),rows[-1]['local_target'],round(time.monotonic()-t,1),flush=True)
    for task in ['visible','dual']:
        for h in [0,1]:
            a=[x for x in rows if x['group']==task and x['threshold']==h]
            print('CAP',n,task,h,*[max(x[k] for x in a) for k in ['survive','distinct','source','max_src','max_target','local_target','half_target','boxes','half_boxes']],flush=True)
    v.write(d/'sealed.json',dict(scan=n,source=src,origin=origin,truth=sig,files={'capacity.csv':io.sha(d/'capacity.csv')},
      code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:run(n)
