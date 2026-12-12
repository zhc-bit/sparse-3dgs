"""R13C2. Attribute lost common support by holding meshes, edits and cameras fixed."""
from .r13_policy import *
from .r11_pair import compare,replay,spread
from .r12_reader import correspondence
import itertools
def frame(s,cam,xyz,objects,edits):
    geom=[v.visibility(s,o,cam,x) for x,o in zip(xyz,objects)]
    old,after=replay(s,cam,edits)
    masks=[];uv=[]
    for (p,m,n),x,g in zip(geom,xyz,after):
        uv.append(p)
        z=v.project(cam['w2c'],cam['K'],x)[1]
        loc=np.rint(p).astype(int);index=np.flatnonzero(v.inside(loc)&m)
        i,j=loc[index].T
        a=np.zeros_like(m);b=np.zeros_like(m)
        a[index]=~np.isfinite(old[j,i])|(old[j,i]-z[index]>.005)
        b[index]=abs(g[j,i]-z[index])<=.005
        h=np.zeros_like(m);h[index]=~np.isfinite(old[j,i])|(old[j,i]-g[j,i]>.005)
        masks.append([m,a,b,h&b])
    return dict(camera=cam,uv=np.stack(uv),mask=np.logical_and.reduce(masks,axis=0),old=old,depth=after)
def pair(aa,bb,k,xyz):
    return compare(dict(aa,m=aa['mask'][k]),dict(bb,m=bb['mask'][k]),xyz)
def joint_image(s,a,b,xyz,objects):
    views=[a['camera'],b['camera']]
    # Crop to the intersection of the two projected bounding rectangles plus a one pixel margin.
    lo=np.maximum(0,np.floor(a['uv'].min(1).max(0)).astype(int)-1)
    hi=np.minimum(255,np.ceil(a['uv'].max(1).min(0)).astype(int)+1)
    if np.any(hi<lo):return [0]*6
    xy=np.indices(tuple((hi-lo+1)[::-1]))[::-1].reshape(2,-1).T+lo
    R=io.raw_rays(views[0],xy);old=io.cast(s.scene,R,2)[0]
    hits=[io.cast(o,R,2)[0] for o in objects]
    use=np.logical_and.reduce([np.isfinite(z)&(~np.isfinite(old)|(old>z+.005)) for z in hits])
    if not use.any():return [0]*6
    u=xy[use];allmask=[];G=[];X=[];projections=[]
    for k,(o,z) in enumerate(zip(objects,hits)):
        x=R[use,:3]+R[use,3:]*z[use,None]
        p,zz=v.project(views[1]['w2c'],views[1]['K'],x)
        r=io.raw_rays(views[1],p)
        before=io.cast(s.scene,r,2)[0];new=io.cast(o,r,2)[0]
        keep=(p>=2).all(1)&(p<=253).all(1)&(abs(zz-new)<.0002)&(~np.isfinite(before)|(before>zz+.005))
        pos,ang,ok=v.triangulate(*views,u,p)
        allmask.append([keep,keep&ok&(ang>=1.)&(np.linalg.norm(u-p,axis=1)>=4.)&(np.linalg.norm(pos-x,axis=1)<.005)])
        seen=[]
        for frame0,coords,depth in [(a,u,z[use]),(b,p,zz)]:
            ij=np.clip(np.rint(coords),0,255).astype(int);i,j=ij.T
            gauss=frame0['depth'][k][j,i];orig=frame0['old'][j,i]
            seen.append((abs(gauss-depth)<=.005)&(~np.isfinite(orig)|(orig>gauss+.005)))
        G.append(seen[0]&seen[1])
        X.append(x);projections.append(p)
    cover,legal=np.logical_and.reduce(allmask,axis=0)
    delta=np.linalg.norm(projections[0]-projections[1],axis=1)
    both=G[0]&G[1]&legal
    def count(z):
        ind=np.flatnonzero(z)
        return len(ind) if spread(ind,np.stack([u,u]),np.stack(projections),X) else 0
    return [int(use.sum()),int(cover.sum()),count(legal),count(legal&(delta>=1.)),count(both),count(both&(delta>=1.))]
def trace(n,rank):
    t=time.monotonic();root=folder('R13');b=root/'13B'/f'scan{n}'/f'rank{rank}'
    d=root/'13C2'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    stamp=io.read(b/'sealed.json')
    tasks,source0=source(n);assert stamp['source']==source0
    files={};s=None;total=0;paths=0
    for task,checks,pp in tasks[rank::2]:
        i=task['ix'];ref=b/f'task{i}'
        rec=io.read(io.verified(ref/'verified.json',stamp['files'][str(i)]))
        assert rec['task']==task
        z=io.read(io.verified(ref/'traces.json',rec['files']['traces.json']))
        active={k:x for k,x in z.items() if x['pairs']}
        if not active:continue
        if s is None:s=load(n,d)
        xyz,objects,edits=pack_modes(task,checks,pp)
        assignment={name:path for name,group,path in plan.paths(s.views,task['camera'],np.array(task['center']))}
        rows=[];paths+=len(active)
        for name,val in active.items():
            cams=assignment[name]
            ids=set(i0 for item in val['pairs'] for i0 in item['frames'])
            store={j:frame(s,cams[j-1],xyz,objects,edits) for j in sorted(ids)}
            for item in val['pairs']:
                i0,j=item['frames'];a=store[i0];b0=store[j]
                measures=[pair(a,b0,k,xyz)['counts'] for k in range(4)]
                assert measures[-1]==item['counts'],(i,name,i0,j,measures[-1],item['counts'])
                counts=joint_image(s,a,b0,xyz,objects)
                rows.append(dict(scan=n,ix=i,root=task['root_id'],name=name,first=i0,last=j,
                  **{key+str(u):m[u] for key,m in zip(['mesh','old','added','full'],measures) for u in (0,2)},
                  **dict(zip(['reference','overlap','geometric','diff','actual','actual1'],counts))))
        p=d/f'task{i}.csv';table(p,rows);files[p.name]=io.sha(p);total+=len(rows)
        print('ATTR',n,i,len(active),len(rows),*[sum(r[k]>0 for r in rows) for k in ['mesh0','old0','added0','full0','full2','diff','actual1']],round(time.monotonic()-t,1),flush=True)
    v.write(d/'sealed.json',dict(files=files,pairs=total,paths=paths,code=io.sha(Path(__file__)),source=io.sha(b/'sealed.json'),
               seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,rank,total,paths,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',choices=[0,1],required=True,type=int)
    p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    torch.set_num_threads(2);a=p.parse_args()
    for n in a.scan:trace(n,a.rank)
