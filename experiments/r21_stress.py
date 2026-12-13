"""R21C4. Subpixel input perturbations. No held-out cameras or labels."""
from .r21_gpu import Device,projection,store_mesh,test_raster
from .r21_ribbon import *
from .r21_decisions import decisions,parts21
from .r18_exact import camera_specs

def phases(side):
    assert side>0 and side%2==0
    x=[(i+.5)/side-.5 for i in range(side)]
    return [(0.,0.),(.5,.5)]+[(u,v) for u in x for v in x]
def metrics(P,Z):
    valid=P.isfinite();hit=Z.isfinite();earlier=valid&(Z<P)
    delta=torch.where(earlier,P-Z,0.)
    return torch.stack([valid.sum(),hit.sum(),(hit&~valid).sum(),earlier.sum(),(delta>.25).sum(),
        (delta>5.).sum(),(delta>20.).sum(),delta.clamp_max(200.).sum(),delta.amax()]).double()
def sanity():
    a=to(np.array([[60.,100.,np.inf,60.,np.inf,60.]]))
    b=to(np.array([[54.,67.,34.,61.,np.inf,55.]]))
    assert metrics(a,b).tolist()==[4,5,1,3,3,2,1,44.,33.]
    for side in (4,8):
        p=phases(side);assert len(p)==len(set(p))==2+side**2
        assert np.allclose(np.asarray(p[2:]).mean(0),0)
FIELDS=['valid','hit','new','earlier','quarter','early5','early20','mass','max']
@torch.no_grad()
def run(n,src,out,static):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    gpu=Device(d);assert test_raster(gpu);sanity()
    (X,F),p,tag,h=load21(n);w,a,info=decisions(n,src);assert a['pool']==h
    todo={k:(v,w[k]) for k,v in a['arms'].items()}
    if static:
        assert not (set(todo)&set(STATIC))
        for k,(v,u) in STATIC.items():todo[k]=(v,np.full(len(p['length']),u))
    parent=store_mesh(X,F)
    groups=[('native',(1200,1600),8),('work',(512,684),4)]
    rows=[];checks={};spec=camera_specs(n)
    for g,shape,side in groups:
        shifts=phases(side);cams=[(k,c) for group,k,c,_ in spec if group==g];assert len(cams)==3
        maps={}
        for name,c in cams:
            parent_p=projection(parent,c)
            maps[name]=[gpu.run(parent_p,shape,s)[0] for s in shifts]
        print('GRID',n,g,len(shifts),round(time.monotonic()-t,2),flush=True)
        for i,(label,(k,u)) in enumerate(todo.items()):
            ids=np.flatnonzero(u!=0.)
            if len(ids):mesh=store_mesh(*strips(X,p,k,u[ids],ids))
            stats=[];tags=[]
            for name,c in cams:
                if len(ids):cam_mesh=projection(mesh,c)
                for j,s in enumerate(shifts):
                    P=maps[name][j]
                    Z=gpu.run(cam_mesh,shape,s)[0] if len(ids) else torch.full_like(P,torch.inf)
                    stats.append(metrics(P,Z));tags.append((name,j,s))
            T=torch.stack(stats).cpu().numpy()
            assert (T[:,5]>=T[:,6]).all() and (T[:,3]<=T[:,0]).all() and (T[:,2]+T[:,0]<=shape[0]*shape[1]).all()
            for (name,j,s),row in zip(tags,T):
                di=dict(scan=n,src=src if label not in STATIC else 'fixed',arm=label,group=g,cam=name,
                    phase=j,u=s[0],v=s[1],n=shape[0]*shape[1])
                di.update({key:(int(val) if l<7 else float(val)) for l,(key,val) in enumerate(zip(FIELDS,row))})
                rows.append(di)
            count=T.reshape(3,len(shifts),-1).sum(axis=0)
            print('TEST',n,g,label,int(count[0,5]),round(count[2:,5].mean(),2),round(count[2:,2].mean(),2),round(time.monotonic()-t,1),flush=True)
            if (i+1)%4==0 or i==len(todo)-1:
                f=g+'-'+str(i+1)+'.csv';table(d/f,rows[-3*len(shifts)*((i%4)+1):])
                checks[f]=io.sha(d/f);io.put(d/'progress.json',dict(source=info,files=checks))
            if len(ids):del mesh,cam_mesh
        del maps
    assert len(rows)==len(todo)*3*sum(2+q*q for g,sh,q in groups)
    table(d/'phase.csv',rows);checks['phase.csv']=io.sha(d/'phase.csv')
    io.put(d/'sealed.json',dict(scan=n,stage=src,source=info,pool=h,ptx=gpu.key,files=checks,
        peak=torch.cuda.max_memory_allocated(),code=io.sha(Path(__file__)),kernel=io.sha(Path(__file__).with_name('r21_gpu.py')),
        seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--src',default='21C3b');a.add_argument('--out',default='21C4');a.add_argument('--static',action='store_true')
    b=a.parse_args()
    for n in b.scan:run(n,b.src,b.out,b.static)
