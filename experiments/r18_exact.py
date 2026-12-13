"""18B1. Indexed, input-only candidate visibility using pixel-centre intersections.
The parent is a fixed prediction. Native calibration, no measured depth or evaluation cameras.
"""
from .r17_arc import *
from .r7_mesh import merge
from .dtu import HASHES
from e1.prepare import _calibration
import open3d as o
SOURCES=['17B2','17C1','17G1']
SETS=['work','native','path','plus','minus']
FIELDS=['hits','new','close','pre','far','late','shift','views']

def loadlib(n,source,kind='mesh'):
    d=folder('R17')/source/f'scan{n}';tag=io.read(d/'sealed.json')
    assert tag['parent']==parent(n)[0]
    chunks=[]
    for rec in tag['splits']:
        nm=rec['name']+'.npz'
        with np.load(io.verified(d/nm,tag['files'][nm])) as z:
            if kind=='mesh':chunks.append((z['X'],z['F']))
            else:chunks.append((z['M'],z['area']))
    if kind=='mesh':return merge(chunks)
    return tuple(np.concatenate(x) for x in zip(*chunks))
def geometry(x,f):
    s=o.t.geometry.RaycastingScene(nthreads=2)
    s.add_triangles(o.core.Tensor(np.ascontiguousarray(x,np.float32)),o.core.Tensor(np.ascontiguousarray(f,np.uint32)))
    return s
def camera_specs(n):
    b=folder('R17')/'17B1'/f'scan{n}'
    a=io.read(b/'sealed.json');assert a['parent']==parent(n)[0]
    with np.load(io.verified(b/'poses.npz',a['files']['poses.npz'])) as z:
        prev=[(str(g),str(k),dict(K=i,w2c=j),v) for g,k,i,j,v in zip(z['family'],z['names'],z['K'],z['E'],z['depth'])]
    cams=io.verified(folder('R1')/f'data/scan{n}/cameras.npz',HASHES[n][0])
    with np.load(cams,allow_pickle=False) as q:
        native=[]
        for c in IDS:
            K,E,_,_=_calibration(dict(camera_id=int(c),size=[1600,1200]),q)
            E[:3,3]*=.001
            native.append(('native',f'raw{c}',dict(K=K,w2c=E),None))
    both=[('work',k,c,v) for g,k,c,v in prev if g=='input']+native+[(g,k,c,v) for g,k,c,v in prev if g!='input']
    assert len(both)==36
    return both
def rayblocks(cam,z,S):
    h,w=(1200,1600) if z is None else (H,W)
    for t in range(0,h*w,120000):
        ids=np.arange(t,min(h*w,t+120000));r=io.raw_rays(cam,np.column_stack((ids%w,ids//w)))
        a=io.cast(S,r,2)[0] if z is None else z.ravel()[ids].astype(float)
        yield r,np.where(np.isfinite(a),a*1000.,np.inf)

def intersect(S,rays,a,count,path):
    u=S.list_intersections(o.core.Tensor(rays),nthreads=2)
    r=to(u['ray_ids'].numpy().astype('i8'))
    face=to(u['primitive_ids'].numpy().astype('i8'))
    z=to(u['t_hit'].numpy()).double()*1000.
    assert z.isfinite().all() and (z>0).all()
    first=torch.full((len(a),),float('inf'),dtype=torch.float64,device='cuda')
    first.scatter_reduce_(0,r,z,reduce='amin',include_self=True)
    ids=np.arange(0,len(rays),251)
    u=io.cast(S,rays[ids],2)[0]*1000.
    q=first[to(ids)].cpu().numpy()
    bad=((np.isfinite(u)!=np.isfinite(q))|((abs(u-q)>.1)&np.isfinite(u)&np.isfinite(q))).sum()
    gap=to(a)[r]-z;valid=gap.isfinite()
    for j,value in enumerate([torch.ones_like(valid),~valid,valid&(gap.abs()<=5.),valid&(gap>5.),
        valid&(gap>20.),gap< -5.,valid&(gap>.25)]):
        count[j].scatter_add_(0,face,value.int())
    path[face[~valid]]=True
    return len(r),len(ids),int(bad)
@torch.no_grad()
def run(n,sources,out):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    r=folder('R18');d=r/out/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b,h=parent(n);m,P=tri(b);cams=camera_specs(n);files={};rows=[];tags={}
    for stage in sources:
        tag=folder('R17')/stage/d.name/'sealed.json'
        tags[stage]=io.sha(tag)
        x,f=loadlib(n,stage);S=geometry(x,f);N=len(f)
        assert N==sum(q['faces'] for q in io.read(tag)['splits'])
        del x,f
        for family in SETS:
            name=stage+'-'+family+'.npz'
            count=torch.zeros((len(FIELDS),N),dtype=torch.int32,device='cuda')
            path=torch.zeros(N,dtype=torch.bool,device='cuda')
            for g,k,cam,depth in cams:
                if g!=family:continue
                hits0=checks=bad=pixels=0;path.zero_()
                for rr,z in rayblocks(cam,depth,P):
                    e,c,u=intersect(S,rr,z,count,path)
                    hits0+=e;checks+=c;bad+=u;pixels+=len(rr)
                count[7]+=path.int()
                rows.append(dict(scan=n,source=stage,group=g,cam=k,pixels=pixels,hits=hits0,checks=checks,
                   diff=bad,reveal=int(path.sum()),elapsed=time.monotonic()-t))
                table(d/'camera.csv',rows)
                print('CAM',n,stage,k,pixels,hits0,checks,bad,rows[-1]['reveal'],round(time.monotonic()-t,1),flush=True)
            assert torch.all(count[0]==count[1]+count[2]+count[3]+count[5])
            assert torch.all(count[3]>=count[4]) and torch.all(count[6]>=count[3])
            assert torch.all(count[7]<=count[1])
            dtype='uint16' if int(count.max())<65536 else 'uint32'
            io.npz_atomic(d/name,data=count.cpu().numpy().astype(dtype))
            files[name]=io.sha(d/name);io.put(d/'progress.json',files)
            print('BLOCK',n,stage,family,N,int((count[3]>0).sum()),int((count[1]>0).sum()),int(count.max()),round(time.monotonic()-t,1),flush=True)
            del path,count
        del S
    files['camera.csv']=io.sha(d/'camera.csv')
    io.put(d/'sealed.json',dict(scan=n,parent=b,source=tags,code=io.sha(Path(__file__)),sets=SETS,fields=FIELDS,files=files,
          calibration=HASHES[n][0],poses=io.sha(folder('R17')/'17B1'/d.name/'sealed.json'),
          errors=sum(a['diff'] for a in rows),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),sum(a['diff'] for a in rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,required=True,nargs='+',choices=NS)
    a.add_argument('--sources',nargs='+',choices=SOURCES,default=SOURCES);a.add_argument('--out',default='18B1')
    args=a.parse_args()
    for n in args.scan:run(n,args.sources,args.out)
