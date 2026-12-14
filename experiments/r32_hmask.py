"""32H. Quantify object-mask sensitivity on pre-existing frozen fields only.
No input or output of this diagnostic is available to fitting. Keep the unfiltered scores.
"""
import open3d as o3
from .r32_formal import *
from .r7_mesh import write_mesh
from .dtu import REVISION
def scene_items(dev):
    src='32C3Grid' if dev else '32DGrid'
    twin='32FTwin' if dev else '32FTwinT'
    external=('32C2Grid' if dev else src,'official')
    arms={'native':(twin,'grid') if dev else external,'shared':external if dev else (twin,'grid'),
          'middle':(src,'middle'),'within':(src,'within'),'mid':(src,'mid')}
    if not dev:arms.update(origN=('32DPhoto','matcha'),origS=(twin,'original'),origM=('32DSolve','middle'))
    return arms
def silhouettes(n):
    data=home()/'audit/masks';ref=data/'source.json'
    rows=io.read(ref);assert len(rows)==30
    K,E=camera(n,SOURCES)
    ts=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float64)
    result=[];meta={}
    for k,e,v in zip(K,E,SOURCES):
        r,=[b for b in rows if b['scan']==n and b['view']==v]
        assert r['path']==f'{REVISION}/scan{n}/mask/{v:03d}.png'
        im=cv2.imread(str(io.verified(scoped(data/f'scan{n}/{v:03d}.png'),r['sha256'])),cv2.IMREAD_GRAYSCALE)
        assert im.shape==(1200,1600) and im.dtype==np.uint8
        mask=im>127;assert .01<mask.mean()<.999
        distance=cv2.distanceTransform((~mask).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        assert np.array_equal(distance==0.,mask)
        result.append((ts(k@e[:3,:]),ts(distance)))
        meta[str(v)]=dict(file=r,coverage=float(mask.mean()),dilated=float(np.mean(distance<=10)))
    return result,dict(source=io.sha(ref),cameras=HASHES[n][0],masks=meta)
@torch.no_grad()
def region(X,F,views):
    x=torch.tensor(X,device='cuda',dtype=torch.float64);tri=torch.tensor(F,device='cuda',dtype=torch.long)
    seen=torch.zeros(len(x),device='cuda',dtype=torch.long);worst=torch.zeros_like(seen,dtype=torch.float64)
    for P,D in views:
        z=x@P[:,:3].T+P[:,3]
        u,v=(z[:,:2]/z[:,2:].clamp_min(1.e-10)).round().long().unbind(-1)
        valid=(z[:,2]>.0)&(u>=0)&(v>=0)&(u<1600)&(v<1200)
        seen+=valid
        worst=torch.maximum(worst,torch.where(valid,D[v.clamp(0,1199),u.clamp(0,1599)],0.))
    dest=torch.where(seen>0,worst,torch.inf)[tri].amax(1)
    a,b,c=x[tri].unbind(1);weights=.5*torch.linalg.norm(torch.cross(b-a,c-a,dim=1),dim=1)
    assert torch.isfinite(weights).all() and weights.sum()>0.
    return dest.cpu().numpy(),weights.cpu().numpy()
def run(n,stage,arms,lock):
    if (scene(n,stage)/'sealed.json').exists():
        d,q,h=receipt(n,stage);assert q['lock']==lock
        for p,h in q['files'].items():io.verified(d/p,h)
        return
    t=time.monotonic();d=out(n,stage);files={};bank={};rows=[];source={}
    cams,ref=silhouettes(n)
    for arm,(s,k) in arms.items():
        assert receipt(n,s)[2]==lock[s][str(n)]
        entry=keypath(n,s,k)
        p=io.verified(scoped(entry['path']),entry['sha'])
        mesh=o3.io.read_triangle_mesh(str(p))
        x=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
        assert np.isfinite(x).all() and f.min()>=0 and f.max()<len(x)
        source[arm]=entry
        dist,area=region(x,f,cams);prev=0
        for radius in (0,10):
            label=arm+str(radius);use=dist<=radius
            assert int(use.sum())>=max(prev,100)
            prev=int(use.sum())
            tri=f[use];valid=np.zeros(len(x),bool);valid[tri]=True
            idx=np.cumsum(valid,dtype='i4')-1
            result=write_mesh(d/(label+'.ply'),[(x[valid],idx[tri])])
            files[label+'.ply']=result['sha'];bank[label]=result
            row=dict(scan=n,arm=label,base=arm,radius=radius,points=len(x),kept=int(valid.sum()),
                     triangles=len(f),remaining=prev,area=float(area.sum()),area_kept=float(area[use].sum()),
                     fraction=float(area[use].sum()/area.sum()))
            rows.append(row);table(d/'area.csv',rows)
            print('FILTER',n,label,len(f),prev,round(row['fraction'],6),flush=True)
    finish(n,stage,d,files,__file__,inputs=source,proof=ref,lock=lock,bank=bank,arms=list(bank),
           seconds=time.monotonic()-t)
    print('DONE',n,len(bank),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    p.add_argument('--out',required=True);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    arms=scene_items(ns==DEV);lock={s:freeze(s,ns) for s in sorted({s for s,k in arms.values()})}
    for n in a.scan:run(n,a.out,arms,lock)
