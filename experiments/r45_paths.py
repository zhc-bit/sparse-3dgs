"""R45A geometry-only camera preflight using three source images and the sealed task volume.
All apparent exposure and separability results are upper bounds; no generated input or score.
"""
import argparse,gc,time,os
from pathlib import Path
import numpy as np,torch,cv2
from scipy.spatial import cKDTree
from . import r44_marginrun as M,r44_probe as P,r44_real as R,r44_taskrun as task
from .r44_marginrun import ind,L,rec,sh,rk
CANDIDATES=(-145.,180.,145.,-35.,0.,35.)
RATES=(.35,.80)
SOURCES=(22,25,28)
SLOTS=16
def meta(*extra):
    here=Path(__file__).resolve();assert here.parents[2].parent==rec.base(45)
    h=rec.checked(here.parents[1]/'source-commit.txt').read_text().strip()
    assert len(h)==40 and here.parents[1].name==h[:9] and __debug__
    return dict(commit=h,code={Path(f).name:rec.sha(Path(f).resolve()) for f in [__file__,P.__file__,R.__file__,M.__file__,task.__file__,ind.__file__,*extra]})
def path(n,tag,group='45A-route'):
    assert n in rec.DEV and tag.isalnum() and group.replace('-','').isalnum()
    return rec.checked(rec.base(45)/'results'/group/f'scan{n}'/tag)
def source(n):
    d=task.path('tasks1');rec.match(d/'verified.json',M.PIN)
    a=rec.verify(d)['request'];assert a['anchor']==ind.ORIGIN
    reg=a['book'][str(n)];rec.match(task.folder(n,'tasks1')/'verified.json',reg['reference'])
    q,h,_=task.loadset(n,'tasks1')
    X,part,pin=ind.parent(n)
    assert q['hash']==reg['digest'] and pin==q['request']['parent'] and X.req==q['request']['source']
    assert tuple(v.source for v in X.work)==SOURCES and h['centres'].shape==(24,)
    return X,part,h,q['hash']
def layout(X):
    v,=[v for v in X.actual if v.key=='matched-25']
    assert (v.width,v.height)==(1552,1164)
    pad=np.array([[1.,0.,128.],[0.,1.,0.],[0.,0.,1.]])
    r=768./1552
    assert abs(r*1164-576.)<1.e-8
    tr=pad@P.resize(np.eye(3),r);K=tr@v.k.astype('f8')
    C=np.stack([P.center(e) for e in X.E]);span=np.linalg.norm(C[None]-C[:,None],axis=2).max()
    ref=C[1];rot=X.E[1,:3,:3].astype('f8')
    depth=float(np.median(X.Z[1]));assert depth>.01 and .001<span<10
    focus=ref+depth*rot[2]
    arr=[];details=[]
    for i,a in enumerate(CANDIDATES):
        for j,rate in enumerate(RATES):
            angle=np.deg2rad(a);tangent=rot[0]*np.cos(angle)+rot[1]*np.sin(angle)
            E=[]
            for l in range(SLOTS):
                pos=ref+rate*span*l/(SLOTS-1)*tangent
                z=P.unit(focus-pos);x=P.unit(np.cross(rot[1],z));y=np.cross(z,x)
                e=np.eye(4);e[:3,:3]=np.stack([x,y,z]);e[:3,3]=-e[:3,:3]@pos
                if l==0:e=X.E[1].astype('f8').copy()
                P.check_cam(K,e);E.append(e)
            arr.append(np.stack(E))
            details.append(dict(route=2*i+j,direction=i,sign=-1 if i<3 else 1,angle=a,rate=rate,length=rate*span*1000.))
    marks=np.stack(np.meshgrid(np.linspace(0,1551,19),np.linspace(0,1163,13)),axis=-1).reshape(-1,2)
    pts=P.unproject(marks,np.full(len(marks),depth),v.k,v.e)
    u,z=P.project(pts,K,arr[0][0]);back=(np.c_[u,np.ones(len(u))]@np.linalg.inv(tr).T)[:,:2]
    # The old camera is float32 and slightly nonorthogonal.
    pixel=float(abs(back-marks).max());assert pixel<.004,pixel
    check=(np.c_[marks,np.ones(len(marks))]@tr.T)@np.linalg.inv(tr).T
    assert abs(check[:,:2]-marks).max()<1.e-8
    return K,np.stack(arr),details,tr,pixel
def probes(X,h,part):
    centre=h['x'][h['centres']].astype('f8');ref=P.center(X.E[1])
    r=centre-ref;r/=np.linalg.norm(r,axis=1)[:,None]
    points=np.stack([centre,centre-r*.006,centre+r*.006,centre-r*.012,centre+r*.012],1)
    far=[];near=[]
    # Exact 3-view K visibility check independently for every diagnostic offset.
    for v in [v for v in X.actual if v.key.startswith('sensor-')]:
        obs=R.render(X.obj,v)
        uv,z=P.project(points.reshape(-1,3),v.k,v.e)
        hit,zz=sample(uv,z,obs,0,1600,1200,delta=.005)
        ix=np.rint(uv).astype('i8');x=ix[:,0].clip(0,1599);y=ix[:,1].clip(0,1199)
        gid=sh.numpy(obs['id'])[y,x]
        far.append(hit&(gid>=0)&part['stable2'][np.maximum(gid,0)]&(z>zz+.005))
        near.append(zz)
    ok=np.stack(far).all(0).reshape(24,5)
    ids=np.where(part['stable2']&part['stable'][1])[0]
    ids=ids[::max(1,len(ids)//16000)]
    anchor=sh.numpy(X.obj['xyz'])[ids].astype('f8')
    # K-only co-visibility is deliberately separated from an independently triangulated C.
    proxy=np.where(part['stable'][0]&part['stable'][2]&part['occluded'][1])[0]
    proxy=proxy[::max(1,len(proxy)//8000)]
    test=sh.numpy(X.obj['xyz'])[proxy].astype('f8')
    return points,ok,ids,anchor,proxy,test
def sample(uv,z,obs,left,width,height,delta=.005):
    x,y=np.rint(uv).astype('i8').T
    hit=(z>.01)&(x>=left)&(x<left+width)&(y>=0)&(y<height)
    ix=(y.clip(0,height-1),x.clip(left,left+width-1))
    a=obs['z'];zz=(sh.numpy(a) if torch.is_tensor(a) else a)[ix].astype('f8')
    return hit,zz
def retain(rows):
    def score(q):return (-q['bins_min'],-q['anchors_min'],q['route'])
    ranked=sorted([q for q in rows if q['legal']],key=score)
    keep=[]
    for side in (-1,1):
        for size in RATES:
            a=[q for q in ranked if q['sign']==side and q['rate']==size]
            if a:keep.append(a[0])
    for distinct in (True,False):
        for q in ranked:
            if len(keep)==6:break
            if q in keep or (distinct and any(v['direction']==q['direction'] for v in keep)):continue
            keep.append(q)
    return [q['route'] for q in keep]
@torch.no_grad()
def run(n,tag):
    R.setup();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    X,part,h,pin=source(n)
    d=path(n,tag);req=dict(scan=n,tag=tag,source=X.req,task=pin,collection=M.PIN,angles=list(CANDIDATES),
       rates=list(RATES),reference=25,shape=[576,1024],frames=16,generated=0,**meta())
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    K,E,route,tr,err=layout(X);points,ok,ids,anchors,pid,proxies=probes(X,h,part)
    print('PROBES45',n,err,int(ok[:,0].sum()),len(ids),len(pid),flush=True)
    samples=np.concatenate([points.reshape(-1,3),anchors,proxies])
    poses=np.stack([P.center(e) for e in E.reshape(-1,4,4)])
    tree=cKDTree(sh.numpy(X.obj['xyz']).astype('f8'))
    clearance=tree.query(poses,k=1,workers=2)[0].reshape(12,16)
    files=[];frames=[];tasks=[]
    clear=np.zeros((12,16,24,5),bool);uvs=np.zeros((12,16,24,5,2),'f8')
    az=np.zeros((12,16,len(anchors)),bool);cz=np.zeros((12,16,len(proxies)),bool)
    for r,item in enumerate(route):
        cells=[];counts=[]
        for l,e in enumerate(E[r]):
            uv,z=P.project(samples,K,e)
            view=P.View(f'P{r:02d}-{l:02d}',K,e,576,1024,'explore',25)
            image=R.render(X.obj,view)
            live,ref=sample(uv,z,dict(z=sh.numpy(image['z'])),128,768,576)
            visible=live&((ref<=.01)|(z-ref<=.005))
            clear[r,l]=visible[:120].reshape(24,5)
            uvs[r,l]=uv[:120].reshape(24,5,2)
            matched=live&(ref>.01)&(abs(ref-z)<=.005)
            az[r,l]=matched[120:120+len(ids)];cz[r,l]=matched[120+len(ids):]
            xy=uv[120:120+len(ids)][az[r,l]]
            bins=np.floor((xy+.5-[128.,0.])/192.).astype(int)
            assert not len(xy) or ((bins>=0).all() and (bins<[4,3]).all())
            cells.append(len(np.unique(bins[:,0]+4*bins[:,1])))
            counts.append(len(xy))
            frames.append(dict(scan=n,route=r,frame=l+1,clear_mm=float(clearance[r,l]*1000),
              anchors=len(xy),bins=cells[-1],proxy=int(cz[r,l].sum()),exposed=int(clear[r,l,:,0].sum())))
        sep=np.linalg.norm(uvs[r,:,:,1:]-uvs[r,:,:,0:1],axis=3)
        c=clear[r,:,:,0]
        seen=c[1:10].sum(0)>=2;late=c[10:].any(0)
        joint=c[:,:,None]&clear[r,:,:,1:]&ok[:,1:][None]&ok[:,0][None,:,None]
        ready=(joint[1:10].sum(0)>=2)&joint[10:].any(0)
        split=ready&((joint&(sep>=4.)).sum(0)>=2)
        visible=seen&late&ok[:,0]
        assert (split.any(1)<=visible).all()
        proxy_ok=(cz[r,1:10].sum(0)>=2)&cz[r,10:].any(0)&~cz[r,0]
        count=cz[r][:,proxy_ok].sum(1)
        if not proxy_ok.any():count=np.zeros(16,'i4')
        common=visible&(c[1:10]&(count[1:10,None]>0)).any(0)&(c[10:]&(count[10:,None]>0)).any(0)
        item.update(scan=n,anchors_min=min(counts),bins_min=min(cells),clearance_mm=float(clearance[r].min()*1000.),
            legal=int(min(counts)>=64 and min(cells)>=6 and clearance[r].min()>.03),
            supported=int(ok[:,0].sum()),proxies=int(proxy_ok.sum()),seen=int(visible.sum()),
            late_only=int((~seen&late&ok[:,0]).sum()),pair=int(ready.any(1).sum()),split=int(split.any(1).sum()),
            co=int(common.sum()),co_split=int((common&split.any(1)).sum()))
        for u in range(24):
            tasks.append(dict(scan=n,route=r,task=u,stable=int(ok[u,0]),fit=int(c[1:10,u].sum()),
                valid=int(c[10:,u].sum()),seen=int(visible[u]),pair=int(ready[u].any()),split=int(split[u].any()),
                co=int(common[u]),peak=float((sep[:,u]*joint[:,u]).max())))
        print('ROUTE45',n,r,*[item[k] for k in ('anchors_min','bins_min','legal','seen','pair','split','co','proxies')],flush=True)
    chosen=retain(route)
    for row in route:row['selected']=int(row['route'] in chosen)
    data=dict(K=K,E=E,transform=tr,probes=points,occluded=ok,clear=clear,projections=uvs,clearance=clearance,
        anchors=ids,possible=pid,anchor_masks=az,possible_masks=cz,selected=np.asarray(chosen,dtype='i4'))
    with rec.produce(d/'poses.npz') as f:np.savez_compressed(f,**data)
    with np.load(d/'poses.npz',allow_pickle=False) as f:assert all(np.array_equal(f[q],z) for q,z in data.items())
    for k,rows in [('paths',route),('frames',frames),('tasks',tasks)]:
        rec.table(d/(k+'.csv'),rows)
    rec.seal(d,req,[d/name for name in ['request.json','poses.npz','paths.csv','frames.csv','tasks.csv']],
        markerr=err,selection=chosen,nanchor=len(ids),nproxy=len(pid),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('SEAL45',n,chosen,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--tag',required=True);a=p.parse_args();cv2.setNumThreads(1)
    for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
