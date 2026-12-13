"""16C2. Predict physically plausible detached depth patches using input evidence only."""
from .r16_bank import *
from .r12_verify import load
from .r14_risk import bank
from scipy.spatial import cKDTree
W=24
COLS=['coverage','motion','single','opposite','near_mm','mesh_risk','G_risk','leak','inside','same_pair','same_path']

def features(C,V,buf,c,case,D,H,P,box):
    n=len(case)
    pos,d=case[:,:2],case[:,2]
    K=to(V['K']);E=to(V['w2c'])
    ij=torch.arange(-6,6,device='cuda')
    dy,dx=torch.meshgrid(ij,ij,indexing='ij')
    pixels=pos[:,None,:]+torch.stack([dx.flatten(),dy.flatten()],1)
    u,w=pixels.long().unbind(-1)
    ids=case[:,3].long()[:,None]*65536+w*256+u
    valid=(u>=0)&(u<256)&(w>=0)&(w<256)
    hit=H[ids.clamp(0,len(H)-1)]*valid
    vote=P[ids.clamp(0,len(P)-1)];sel=(hit>0)
    same=(sel&(vote==case[:,4:5])).sum(1)
    path=(sel&(vote//105==case[:,4:5]//105)).sum(1)
    uv=pixels+.5
    ray=torch.cat((uv,torch.ones_like(uv[...,:1])),2)@torch.linalg.inv(K).T
    X=ray[:,None,:,:]*(d[:,None]+to([0.,.02]))[:,:,None,None]
    X=(X.reshape(-1,3)-E[:3,3])@E[:3,:3]
    inside=((X>=box[0])&(X<=box[1])).all(1).reshape(n,-1).float().mean(1)
    M=torch.zeros(len(X),device='cuda');G0=M.clone();leak=M.clone()
    for side,K0,env,old,G in buf:
        pt=X@env[:3,:3].T+env[:3,3];projected=pt@K0.T
        px=(projected[:,:2]/projected[:,2:]).round().long();x,y=px.T
        active=(px>=0).all(1)&(px<side).all(1)
        x=x.clamp(0,side-1);y=y.clamp(0,side-1);z=old[y,x]
        M+=active&(~torch.isfinite(z)|(z>pt[:,2]+.0002))
        if G is not None:
            G0+=active&(G[0][y,x]>pt[:,2]-.005)
            leak+=active*(1.-G[1][y,x]).clamp(0.,.10)
    angles=torch.arange(8,device='cuda')*(np.pi/4)
    step=torch.stack((angles.cos(),angles.sin()),1)
    offsets=step[:,None,:]*torch.arange(7,33,device='cuda')[None,:,None]
    around=pos[:,None,None,:]+offsets[None]
    p=around.round().long()
    in0=(p>=0).all(-1)&(p<256).all(-1)
    xp,yp=p.clamp(0,255).unbind(-1)
    val=D[yp,xp];heights=d[:,None]+to([0.,.02])
    wt=((val[:,None]-heights[:,:,None,None])/.006).square().neg().exp()
    wt=torch.where(in0[:,None]&torch.isfinite(wt),wt,0.)
    support=(wt*torch.exp(-torch.arange(26,device='cuda')/16.)).amax(-1)
    # Paired evidence on opposite sides, taking the better-supported depth mode.
    paired=(support[:,:,:4]*support[:,:,4:]).sqrt().sum(-1).amax(-1)
    one=support.sum(-1).amax(-1)
    ray0=torch.cat([pos,torch.ones_like(pos[:,:1])],1)@torch.linalg.inv(K).T
    centers=(ray0[:,None]*heights[...,None]-E[:3,3])@E[:3,:3]
    agg=lambda x:x.view(n,-1).sum(1)
    return centers.cpu().numpy(),torch.stack([sel.sum(1),hit.sum(1),one,paired,torch.zeros_like(paired),
            agg(M),agg(G0),agg(leak),inside,same,path],1).cpu().numpy()

@torch.no_grad()
def run(n):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;t=time.monotonic()
    root=folder('R16');d=root/'16C2'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    p=root/'16C1'/f'scan{n}';tag=io.read(p/'sealed.json')
    s=load(n,d);buf=bank(s)
    xyz=np.concatenate([a['anchor_xyz_world_m'][a['status']==0] for a in s.obs.values()])
    tree=cKDTree(xyz);index=[];metrics=[];centers=[]
    for c in IDS:
        f=p/f'cam{c}'/'pairs.npz'
        with np.load(io.verified(f,tag['files'][str(c)]['pairs.npz'])) as z:
            rec=z['records'];levels=z['depth']
        if not len(rec):continue
        H=torch.zeros(len(levels)*65536,device='cuda')
        P=torch.full_like(H,-1,dtype=torch.int32)
        ptr=torch.as_tensor(rec[:,0].copy(),device='cuda',dtype=torch.long)
        H[ptr]=to(rec[:,2].copy()).clamp_max(4000)/1000.
        P[ptr]=torch.as_tensor(rec[:,1].copy(),device='cuda',dtype=torch.int32)
        A=np.column_stack([rec[:,0]%256,(rec[:,0]//256)%256,levels[rec[:,0]//65536],rec[:,0]//65536,rec[:,1],np.full(len(rec),c)])
        D=to(s.maps[c]['direct'])[1::2,1::2]
        for off in range(0,len(A),4096):
            r=A[off:off+4096]
            pos,a=features(None,s.views[c],buf,c,to(r),D,H,P,to(s.box))
            a[:,4]=tree.query(pos.reshape(-1,3),k=4,workers=2)[0][:,3].reshape(-1,2).min(1)*1000
            index.append(r);metrics.append(a);centers.append(pos)
        print('SCORED',n,c,len(A),round(time.monotonic()-t,1),flush=True)
    A=np.concatenate(index);F=np.concatenate(metrics);X=np.concatenate(centers)
    assert np.isfinite(F).all()
    coverage,motion,single,across,near,M,G,L,inside,frame,path=F.T
    free=(A[:,0]>=6)&(A[:,1]>=6)&(A[:,0]<=249)&(A[:,1]<=249)&(inside==1.)
    visibility=motion*(1.+frame/144.+path/144.)
    risk=visibility/(1.+M)/(1.+G+10*L)
    prior=1./(1.+(near/15.)**2)
    policies=dict(covered=coverage,motion=visibility,risk=risk,near=risk*prior,single=risk*prior*(.05+single),opposite=risk*prior*(.05+across))
    orders={};center=X.mean(1)
    for lab,score in policies.items():
        keep=[];pts=[]
        for j in np.argsort(-np.where(free,score,-1.),kind='stable'):
            if not free[j]:break
            if pts and ((np.square(np.asarray(pts)-center[j]).sum(1))<.03**2).any():continue
            keep.append(int(j));pts.append(center[j])
            if len(keep)==20:break
        orders[lab]=keep
    io.npz_atomic(d/'ratings.npz',A=A,F=F,X=X,columns=np.array(COLS),**policies)
    details=sorted(set(j for z in orders.values() for j in z))
    v.write(d/'planned.json',dict(orders=orders,ix=details,ratings=io.sha(d/'ratings.npz')))
    v.write(d/'sealed.json',dict(scan=n,plan=io.sha(d/'planned.json'),source=io.sha(p/'sealed.json'),code=io.sha(Path(__file__)),
             count=len(A),eligible=int(free.sum()),unique=len(details),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(A),free.sum(),len(details),[len(z) for z in orders.values()],round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:run(n)
