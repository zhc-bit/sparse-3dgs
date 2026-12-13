"""17C1. Fill disocclusion gaps with layers originating on observed parent discontinuities.
The source is the frozen reconstruction in the three real cameras, never reference depth.
"""
from .r17_proposal import *
from .r7_mesh import grid_mesh

def propagate(depth,direction,maximum,plane=False):
    # 'direction' is the direction of propagation. A new qualifying edge resets the source.
    vert=direction in ('up','down');flip=direction in ('up','left')
    def transform(x):
        if vert:x=x.T
        if flip:x=x.flip(1)
        return x
    def undo(x):
        if flip:x=x.flip(1)
        if vert:x=x.T
        return x
    z=transform(depth)
    h,w=z.shape;col=torch.arange(w,device=z.device).expand(h,-1)
    old=z.roll(1,1);front=z.roll(-1,1)
    seed=(col>0)&(col<w-1)&torch.isfinite(z)&torch.isfinite(front)&(z-front>.006)&((z-old).abs()<=.006)
    last=torch.where(seed,col,-1).cummax(1).values
    distance=col-last
    root=last.clamp_min(0)
    estimate=torch.gather(z,1,root)
    if plane:
        # Optional local one-sided axial slope. Not used by the primary flat control.
        neighbor=torch.gather(z,1,(root-2).clamp_min(0))
        slope=(estimate-neighbor)/2
        slope=torch.where((root>=2)&torch.isfinite(slope)&(slope.abs()<=.003),slope,0.)
        estimate=estimate+(slope*distance).clamp(-.020,.020)
    ok=(last>=0)&(distance<=maximum)&((distance==0)|(torch.isfinite(z)&(estimate>=z+.0005)))
    layer=torch.where(ok,estimate,0.)
    return undo(layer),undo(distance)
def chart(cam,depth,direction,plane=False):
    z,index=propagate(depth,direction,48,plane)
    assert torch.isfinite(z).all()
    x,f=grid_mesh(cam,z.cpu().numpy())
    if not len(f):return None
    E=cam['w2c'].astype(float);K=cam['K'].astype(float)
    p=(x@E[:3,:3].T+E[:3,3])@K.T
    u=(p[:,:2]/p[:,2:]).round().astype(int)
    assert ((u>=0)&(u<[W,H])).all()
    dist=index.cpu().numpy()[u[:,1],u[:,0]]
    assert dist.min()>=0 and dist.max()<=48
    depth=dist[f].max(1)
    keep=depth>0
    if not keep.any():return None
    return x,f[keep],depth[keep].astype('u1')

@torch.no_grad()
def run(n,stage='17C1',plane=False):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    d=folder('R17')/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=d.parent.parent/'17B1'/d.name;C=camera_cache(b)
    par,h=parent(n);tag=io.read(b/'sealed.json')
    assert tag['parent']==par
    with np.load(io.verified(b/'poses.npz',tag['files']['poses.npz'])) as q:
        cams=[dict(K=q['K'][j],w2c=q['E'][j]) for j in range(3)]
    features0=[];areas=[];splits=[];files={};steps=[]
    for j,c in enumerate(IDS):
        for direction in ('left','right','up','down'):
            label=f'cam{c}_{direction}'
            obj=chart(cams[j],C[2][j],direction,plane)
            if obj is None:continue
            x,f,levels=obj
            X=x[f]
            m=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1)*.5e6
            assert (m>0).all() and np.isfinite(m).all()
            f0=features(x,f,C)
            assert len(f)==len(m)==len(f0)==len(levels)
            io.npz_atomic(d/(label+'.npz'),X=x,F=f,M=f0,area=m,step=levels)
            files[label+'.npz']=io.sha(d/(label+'.npz'))
            splits.append(dict(name=label,faces=len(f),surface=float(m.sum())))
            features0.append(f0);areas.append(m);steps.append(levels)
            print('LAYER',n,label,len(f),int((f0[:,2]==0).sum()),int((f0[:,5]>0).sum()),round(time.monotonic()-t,1),flush=True)
    area=np.concatenate(areas);F=np.concatenate(features0);depth=np.concatenate(steps)
    arms,limit=choose(area,F)
    for w in (12,24):
        for k in ('real','request','cautious'):
            arms[k+str(w)]=arms[k]&(depth<=w)
    # No source agrees on a near layer. Missing and occluded are distinguished.
    arms['no_near']=arms['request']&(F[:,0]==0)
    arms['behind']=arms['no_near']&(F[:,4]==12)
    arms['resist']=arms['request']&(F[:,8]<=1)&(F[:,11]<=1)&(F[:,15]<=1)
    rows=[]
    for k,mask in arms.items():
        start=0
        for rec in splits:
            z=slice(start,start+rec['faces']);start=z.stop
            m=mask[z]
            rows.append(dict(scan=n,arm=k,source=rec['name'],total=rec['faces'],selected=int(m.sum()),
                area=float(area[z][m].sum()),available=rec['surface'],budget=limit))
        print('ARM',n,k,int(mask.sum()),round(float(area[mask].sum()),4),flush=True)
    table(d/'selection.csv',rows)
    io.npz_atomic(d/'masks.npz',**{k:np.packbits(m) for k,m in arms.items()})
    for file in ('selection.csv','masks.npz'):files[file]=io.sha(d/file)
    io.put(d/'sealed.json',dict(scan=n,parent=par,source=io.sha(b/'sealed.json'),code=io.sha(Path(__file__)),files=files,
      splits=splits,budget=limit,arms=list(arms),plane=plane,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(area),round(limit,2),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    a.add_argument('--stage',default='17C1');a.add_argument('--plane',action='store_true')
    args=a.parse_args()
    for n in args.scan:run(n,args.stage,args.plane)
