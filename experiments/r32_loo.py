"""32B1. Simulate disocclusions before seeing the held camera image.
The only image tensors available to make a prediction are the two source photos
and re-renderings of their own surfels. Source baselines set the metric scale.
"""
from .r32_front import apply,setup
from .r32_sources import *
from .r22_surfel import T,form,render,fuse,digest,calibration,selftest
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

def precise():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
def center(e):return -e[:3,3]@e[:3,:3]
def sight(e,p,pivot):
    norm=lambda v:v/np.linalg.norm(v)
    f=norm(pivot-p);u=norm(np.cross(e[1,:3],f));v=np.cross(f,u)
    r=np.stack([u,v,f]);o=np.eye(4);o[:3,:3]=r;o[:3,3]=-r@p
    np.testing.assert_allclose(center(o),p,atol=1.e-7);assert np.linalg.det(r)>.99999
    return o
def rig(n,v,w,box):
    k,e=camera(n,[v]);e=e[0];k=k[0];h,b=w['z'].shape[-2:]
    if box:k[0,2]-=200
    k=np.diag([b/(1200 if box else 1600),h/1200,1.])@k
    c=center(e);p=[center(x) for x in w['E']]
    length=np.linalg.norm(p[0]-p[1]);focal=float(np.median(w['z'][:,h//4:3*h//4,b//4:3*b//4]))
    step=length*.35;focus=c+e[2,:3]*focal
    assert .001<step<.5 and focal>.01
    return [(k,e)]+[(k,sight(e,c+t*step*e[0,:3],focus)) for t in (-1.,1.)]
def build(w,z=None,col=None):
    z=w['z'] if z is None else z
    col=T(w['rgb'])/255 if col is None else T(col)
    layers=[]
    for a,k,e,c in zip(z,w['K'],w['E'],col):
        g,ok=form(a,k,e,c);assert ok.all();layers.append(g)
    return fuse(layers)
def byte(x):return torch.round(x.clamp(0,1)*255).byte().cpu().numpy()
def project_field(G,k,e,h,b):
    o=render(calibration(k,e,h,b),*G);z=o['depth'];a=o['alpha']
    hit=(z>.01)&(a>=.5)
    assert hit.any()
    d,indices=distance_transform_edt((~hit).cpu().numpy(),return_indices=True)
    y,x=[T(v,torch.long) for v in indices]
    alpha=(o['rgb']/a[...,None].clamp_min(.1)).clamp(0,1)
    old=byte(o['rgb']);filled=byte(torch.where((a>.97)[...,None],o['rgb'],alpha[y,x]))
    shrunk=cv2.resize(old,(512,round(512*h/b)),interpolation=cv2.INTER_AREA)
    resize=cv2.resize(shrunk,(b,h),interpolation=cv2.INTER_LINEAR)
    return dict(K=k,E=e,before=torch.where(hit,z,0).cpu().numpy(),expected=o['expected'].cpu().numpy(),
        alpha=a.cpu().numpy(),raw=old,fill=filled,resize=resize,copy=z[y,x].cpu().numpy(),dist=d.astype('f4'))
def scan_pair(n,v,tag,source,model,api,box,files,d,stats,details):
    ids=tuple(i for i in SOURCES if i!=v)
    trip=raw(n,ids,box);a=get(n,source,'p'+str(v)+'_std')
    assert list(a['ids'])==list(ids)
    np.testing.assert_allclose(a['E'],trip[1]);h,b=a['z'].shape[-2:]
    target=rig(n,v,a,box);assert b==672 and h==(672 if box else 504)
    # Recompute crossed anchor/order cells. No images from v are loaded here.
    y=get(n,source,'p'+str(v)+'_reverse')
    def save_call(name,trip0,anchor,query=None,flip=False):
        p=d/(name+'.json');fn=name+'.npz'
        if p.exists():
            z=io.read(p)
            assert z['code']==io.sha(Path(__file__)) and z['source']==receipt(n,source)[2] and z['front']==front_hash()
            files[fn]=z['sha'];io.verified(d/fn,z['sha']);row=z['row']
            with np.load(d/fn) as f:q={k:f[k] for k in f}
        else:
            r,c=apply(model,api,trip0,b,box,query,anchor=anchor)
            np.testing.assert_array_equal(a['rgb'],r['rgb'][:2][::-1] if flip else r['rgb'][:2])
            q={k:r[k] for k in ('z','conf','fit','raw_e')}
            if flip:
                for k in ('z','conf','raw_e'):q[k]=q[k][::-1]
            archive(d,files,name,**q)
            row=dict(scan=n,target=v,variant=name,anchor=ids[anchor if not flip else 1-anchor],order=int(flip),
                src_median=float(np.median(1000*abs(q['z'][:2]-a['z']))),
                src_p95=float(np.percentile(1000*abs(q['z'][:2]-a['z']),95)),**c)
            io.put(p,dict(code=io.sha(Path(__file__)),source=receipt(n,source)[2],front=front_hash(),row=row,sha=files[fn]))
        files[p.name]=io.sha(p);stats.append(row)
        return q
    L='p'+str(v)+'_'
    ab=save_call(L+'abB',trip,1);ba=save_call(L+'baA',raw(n,ids[::-1],box),1,flip=True)
    grid=np.stack([a['z'],ab['z'],ba['z'],y['z']])
    order=np.r_[abs(grid[0]-grid[2]),abs(grid[1]-grid[3])]
    frame=np.r_[abs(grid[0]-grid[1]),abs(grid[2]-grid[3])]
    print('PAIR',n,v,round(np.median(order)*1.e3,4),round(np.median(frame)*1.e3,4),flush=True)
    G=build(a);B=build(a,ab['z'])
    archive(d,files,L+'rig',K=np.stack([i for i,j in target]),E=np.stack([j for i,j in target]),
            ids=np.array(ids),order=order,frame=frame)
    for i,(k,e) in enumerate(target):
        key=L+str(i);panel=project_field(G,k,e,h,b)
        panel['alt']=render(calibration(k,e,h,b),*B)['depth'].cpu().numpy()
        archive(d,files,key,**panel)
        row=dict(scan=n,target=v,panel=i,miss=int((panel['before']<.01).sum()),
                 alt_miss=int((panel['alt']<.01).sum()),base=float(np.linalg.norm(center(e)-center(target[0][1]))),
                 order=float(np.median(order)*1.e3),frame=float(np.median(frame)*1.e3))
        for treatment in ('raw','fill','resize','reference'):
            image=panel[treatment if treatment!='reference' else 'raw']
            q=save_call(key+'_'+treatment,trip,int(treatment=='reference'),(k,e,image))
            if treatment=='raw':ref=q['z'][-1]
            dif=abs(q['z'][-1]-ref)*1.e3
            mask=panel['before']<.01
            row[treatment+'_gap']=float(np.median(dif))
            row[treatment+'_hole']=float(np.median(dif[mask])) if mask.any() else 0.
        details.append(row)
        table(d/'runs.csv',stats);table(d/'panels.csv',details)
        print('PANEL',n,v,i,len(stats),row['miss'],round(row['reference_hole'],3),flush=True)
    return dict(sources=ids,base=digest(G),alternative=digest(B))
def front_hash():return io.sha(Path(__file__).with_name('r32_front.py'))
@torch.no_grad()
def run(n,tag,source,model,api):
    t=time.monotonic();precise();proof=selftest()
    d=out(n,tag);files={};stats=[];details=[];w={}
    origin=receipt(n,source);box=origin[1]['box'];assert origin[1]['detailed']
    for v in SOURCES:
        w[str(v)]=scan_pair(n,v,tag,source,model,api,box,files,d,stats,details)
    assert len(stats)==42 and len(details)==9
    finish(n,tag,d,files,__file__,front=front_hash(),source=origin[2],inputs=source,box=box,
           selftest=proof,variants=w,seconds=time.monotonic()-t)
    print('DONE',n,len(stats),len(details),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--source',default='32A1')
    a=p.parse_args();precise();model,api,_=setup()
    for n in a.scan:run(n,a.out,a.source,model,api)
