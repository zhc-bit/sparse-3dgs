"""21E1. Input-only paired plane sweep on the two sides of each edge.
Archive response summaries in bounded batches. No held cameras or depth references.
"""
from .r21_colour import loadcams,tri
from .r21_ribbon import *
import torch.nn.functional as fn
SCALES=[.35,.70]
PAIRS=[(a,b) for a in range(3) for b in range(3) if a!=b]
FACES=['whole','inner','outer','near_inner']
FIELDS=['count','contrast','zero','best','move','local','far','signedfar']
def gray(v):
    assert v['I'].shape[:2]==(1,3) and v['I'].shape[2:]==v['Z'].shape
    I=v['I'][0]
    return dict(Z=v['Z'].float(),C=v['C'].double(),P=v['P'].double(),
        G=(I[0]*.299+I[1]*.587+I[2]*.114-128.).contiguous())
def sample(G,x,y):
    h,w=G.shape;shape=x.shape
    uv=torch.stack([(x+.5)*(2./w)-1.,(y+.5)*(2./h)-1.],-1)
    return fn.grid_sample(G[None,None],uv.reshape(1,-1,shape[-1],2),mode='bilinear',
          padding_mode='border',align_corners=False).reshape(shape)
def geometry_patch(v,X):
    h,w=v['G'].shape
    q=((X-v['C'])@v['P'].T).float()
    z=q[:,:,2];x=q[:,:,0]/z.clamp_min(1.);y=q[:,:,1]/z.clamp_min(1.)
    inside=(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)&(z>30.)
    prev=v['Z'][(y+.5).long().clamp(0,h-1),(x+.5).long().clamp(0,w-1)]
    gap=prev-z;near=inside&(gap.abs()<=5.)
    rgb=sample(v['G'],x,y)
    return q,inside,gap,near,rgb
def shifts():return torch.arange(-48,49,dtype=torch.float32,device='cuda')*.5
def patches(mid,e,t,scale):
    v,u=torch.meshgrid(torch.arange(-4,5,device='cuda'),torch.arange(-4,5,device='cuda'),indexing='ij')
    x=mid[:,None,:]+scale*(e[:,None,:]*u.reshape(1,-1,1)+t[:,None,:]*v.reshape(1,-1,1))
    return x,v.reshape(1,-1)
def pair(A,B,E,a,b,side):
    qa,ia,da,ma,I=E[a];qb,ib,db,mb,_=E[b]
    # Move each source pixel by the same change in its own calibrated axial depth.
    off=((A['C']-B['C'])@B['P'].T).float()
    slope=(qb-off[None,None,:])/qa[:,:,2:].clamp_min(1.)
    h,w=B['G'].shape
    keep=ia&ib
    for dz in (-24.,24.):
        v=qb+slope*dz;z=v[:,:,2];x=v[:,:,0]/z.clamp_min(1.);y=v[:,:,1]/z.clamp_min(1.)
        keep=keep&(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)&(z>1.)
    keep&=keep[:,40,None].clone()
    mask=torch.stack([keep,keep&(side<=0),keep&(side>=0),keep&(side<=0)&ma&mb],2).float()
    count=mask.sum(1);den=count.clamp_min(1.)
    mean=(I[:,:,None]*mask).sum(1)/den
    J=(I[:,:,None]-mean[:,None,:])*mask
    power=J.square().sum(1);std=(power/den).sqrt()
    valid=(count>=to(np.array([40,22,22,16]))[None,:])&(std>=3.)
    t=shifts()
    out=[]
    for step in t.split(25):
        q=step[None,:,None]
        z=(qb[:,None,:,2]+slope[:,None,:,2]*q).clamp_min(1.)
        u=(qb[:,None,:,0]+slope[:,None,:,0]*q)/z
        v=(qb[:,None,:,1]+slope[:,None,:,1]*q)/z
        Y=sample(B['G'],u,v)
        s=Y@mask;p=(Y.square()@mask-s.square()/den[:,None,:]).clamp_min(0.)
        r=(Y@J)/torch.sqrt(power[:,None,:]*p+1.e-6)
        out.append(torch.where(valid[:,None,:]&(p>=den[:,None,:]*9.),r.clamp(-1.,1.),-2.))
    curve=torch.cat(out,1)
    best,j=curve.max(1)
    far,idx=curve.masked_fill(t[None,:,None].abs()<5.,-2.).max(1)
    local=curve[:,44:53,:].amax(1)
    return torch.stack([count,std,curve[:,48],best,t[j],local,far,t[idx]],2)
def synthetic():
    dev='cuda';y,x=torch.meshgrid(torch.arange(180,device=dev),torch.arange(240,device=dev),indexing='ij')
    def camera(b,empty=False):
        u=x.float()+50.*b;v=y.float()
        q=31.*torch.sin(.43*u+.24*v)+18.*torch.sin(.51*v-.31*u)+18.*torch.cos(.19*u-.1*v)
        return dict(P=to(np.array([[500.,0.,120.],[0.,500.,90.],[0.,0.,1.]])),C=to(np.array([30.*b,0.,0.])),
             G=q*0. if empty else q,Z=torch.full_like(q,300.))
    p=[camera(0.),camera(1.),camera(1.,True)]
    m=to(np.array([[0.,0.,295.],[0.,0.,305.],[0.,0.,300.]]))
    e=to(np.array([[1.,0.,0.]]));t=to(np.array([[0.,1.,0.]]))
    X,side=patches(m,e,t,.7);E=[geometry_patch(v,X) for v in p]
    u=pair(p[0],p[1],E,0,1,side);v=pair(p[1],p[0],E,1,0,side)
    for d in (u,v):
        assert bool((d[:,0,3]>.98).all())
        assert float(abs(d[:,0,4]-to(np.array([5.,-5.,0.]))).max())<=.5,d[:,0,:]
        assert float(d[2,0,2])>.999
    q=pair(p[0],p[2],E,0,2,side);assert bool((q[:,:,3]==-2.).all())
    return [u[:,0,4].tolist(),v[:,0,4].tolist()]
def compact(V,mid,e,t):
    grids=[];support=[]
    for scale in SCALES:
        X,side=patches(mid,e,t,scale)
        E=[geometry_patch(v,X) for v in V]
        if not support:
            for q,inside,gap,near,col in E:
                support.append(torch.stack([inside[:,40].float(),near[:,40].float(),gap[:,40].clamp(-2000.,2000.),
                    col[:,40],near.sum(1).float()],1))
        cur=torch.stack([pair(V[a],V[b],E,a,b,side) for a,b in PAIRS],dim=1)
        grids.append(cur)
    return torch.stack(grids,1).half(),torch.stack(support,1).float()
@torch.no_grad()
def run(n,out,step):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    tests=synthetic();print('TEST',tests,flush=True)
    d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    (X,_),p,tag,h=load21(n)
    cams,meta=loadcams(n,tri(tag['bank'])[1]);V=[gray(v) for v in cams]
    xyz=to(X).double()*1000.;a,b=to(p['ids'][:,:2]).long().T
    m=(xyz[a]+xyz[b])*.5;e=unit(xyz[b]-xyz[a]);v=to(p['tangent']).double()
    files={};chunks=[];rows=[];N=len(a);part=32768
    spec=dict(source=h,views=meta,fractions=SCALES,pairs=PAIRS,regions=FACES,fields=FIELDS,code=io.sha(Path(__file__)),count=N)
    cursor=d/'progress.json'
    if cursor.exists():
        q=io.read(cursor);assert q['source']==h and q['code']==spec['code']
        chunks=q['chunks'];files=q['files'];rows=q['records']
        for k,y in files.items():io.verified(d/k,y)
    for i in range(0,N,part):
        z=min(i+part,N);f='block%07d.npz'%i
        if f in files:continue
        data=[];aux=[]
        for s in range(i,z,step):
            k=slice(s,min(s+step,z));feat,sup=compact(V,m[k],e[k],v[k])
            data.append(feat);aux.append(sup)
        G=torch.cat(data);S=torch.cat(aux);assert G.shape==(z-i,2,6,4,8) and S.shape==(z-i,3,5)
        assert bool(G.isfinite().all() and S.isfinite().all())
        io.npz_atomic(d/f,features=G.cpu().numpy(),support=S.cpu().numpy())
        files[f]=io.sha(d/f);chunks.append(dict(path=f,lo=i,hi=z))
        for j,sc in enumerate(SCALES):
            for l,reg in enumerate(FACES):
                b=G[:,j,:,l].float();valid=b[:,:,3]>-1.5
                ok=(b[:,:,5]>=.7)&(b[:,:,5]>=b[:,:,6]+.05)
                reject=(b[:,:,6]>=.7)&(b[:,:,6]>=b[:,:,5]+.05)
                rows.append(dict(scan=n,block=i,scale=sc,region=reg,n=z-i,visible=int((S[:,:,1].sum(1)>=2).sum()),
                     valid=int(valid.any(1).sum()),support=int(ok.any(1).sum()),dispute=int(reject.any(1).sum()),
                     conflict=int((ok.any(1)&reject.any(1)).sum())))
        table(d/'sweep.csv',rows)
        io.put(cursor,dict(source=h,code=spec['code'],files=files,chunks=chunks,records=rows))
        print('BLOCK',n,z,N,len(files),round(time.monotonic()-t,2),flush=True)
    assert [(c['lo'],c['hi']) for c in chunks]==[(i,min(i+part,N)) for i in range(0,N,part)]
    files['sweep.csv']=io.sha(d/'sweep.csv')
    io.put(d/'sealed.json',dict(scan=n,**spec,chunks=chunks,files=files,synthetic=tests,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),N,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--out',default='21E1');q.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    q.add_argument('--step',default=2048,type=int);a=q.parse_args()
    for n in a.scan:run(n,a.out,a.step)
