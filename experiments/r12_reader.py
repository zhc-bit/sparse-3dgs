"""R12D. Motion score and true image-only readout for two protected hypothetical extensions.
Template correspondences are generated from the two competing geometries. Observed image
samples at exactly the same reference pixels are used to choose one or abstain.
"""
from pathlib import Path
import csv,argparse,time
import numpy as np
import torch,cv2
from scipy.ndimage import gaussian_filter
from . import r6_candidate_volume as v,real_anchor_surface as io
from . import r12_plan as long,r12_short as short
from . import r11_seams as trunk,r12_seams as stub
from .r12_exact import pack_modes,table
from .r11_probe import load,whole
from .r12_verify import load as load_short
from .r7_mesh import folder,NS,IDS
from .r9_front import legacy

def eligible(n,stage):
    st=long if stage=='long' else short
    pool,h=st.task_list(n)
    rows={};paths={}
    stage0='12B' if stage=='long' else '12C3R'
    root=folder('R12')/stage0/f'scan{n}'
    for i,t in enumerate(pool):
        ix=t[0]['ix'];base=root/f'rank{i%2}';sig=io.read(base/'sealed.json')
        p=base/f'task{ix}';rec=io.read(io.verified(p/'verified.json',sig['files'][str(ix)]))
        a=list(csv.DictReader(io.verified(p/'tested.csv',rec['scores']).open()))
        equal=[r for r in a if r['source']==r['start'] and not r['family'].startswith('long')]
        assert len(equal)==50
        selection={k:max(equal,key=lambda q:float(q[k])) for k in ['area','cover','common','baseline','usable_baseline','score']}
        selection['left']=next(q for q in equal if q['name']=='left')
        selection['oldscore']=max([q for q in equal if q['family']=='legacy'],key=lambda q:float(q['score']))
        paths[ix]=(selection,any(int(q['n0'])>0 for q in equal))
        rows[ix]=rec['scores']
    return pool,paths,rows
def render(s,edit,cams):
    s.G.swap(edit)
    try:
        raw=[s.G.one(cam)['rgb'] for cam in cams]
        return np.clip(np.rint(255*np.stack(raw).mean(1)),0,255).astype('u1')
    finally:s.G.reset()
def pattern(n,task,z):
    w,L=task['w'],task['L'];c=task['camera']
    a,b=np.indices((w,L))
    rng=np.random.default_rng(170310+task.get('root_id',task['ix']))
    g=gaussian_filter(rng.standard_normal((w,L)),.9)
    texture=np.clip(.5+.21*(g-g.mean())/max(g.std(),.001),.05,.95)
    stripes=.5+.37*np.cos(2*np.pi*(b+.5)/6.)
    raw=legacy(n)[0]['images'][IDS.index(c)]
    m=cv2.resize(cv2.imread(str(raw),cv2.IMREAD_GRAYSCALE),(512,512),interpolation=cv2.INTER_AREA)
    ij=z['line'][:-1,None]-stub.DIRECTIONS[z['i']] * b[:,:,None]
    x,y=ij.transpose(2,0,1)
    copy=m[np.clip(y,0,511),np.clip(x,0,511)].astype(float)/255.
    return dict(gray=np.full_like(g,.5),noise=texture,periodic=stripes,neighbor=copy)
def correspondence(s,objects,views):
    # Neither of the observed gray images is read here.
    xy=np.indices((256,256))[::-1].reshape(2,-1).T
    R=io.raw_rays(views[0],xy)
    orig=io.cast(s.scene,R,2)[0];p0,p1=views
    hits=[io.cast(o,R,2)[0] for o in objects]
    ok=np.logical_and.reduce([np.isfinite(z)&(~np.isfinite(orig)|(orig>z+.005)) for z in hits])
    if not ok.any():return np.empty((0,2),int),np.empty((2,0,2),float)
    uv=[];mask=[]
    for o,z in zip(objects,hits):
        xyz=R[ok,:3]+R[ok,3:]*z[ok,None]
        proj,zz=v.project(p1['w2c'],p1['K'],xyz)
        r=io.raw_rays(p1,proj)
        old=io.cast(s.scene,r,2)[0];new=io.cast(o,r,2)[0]
        good=(proj>=2).all(1)&(proj<=253).all(1)&(abs(zz-new)<.0002)&(~np.isfinite(old)|(old>zz+.005))
        mask.append(good);uv.append(proj)
    mutual=mask[0]&mask[1]
    return xy[ok][mutual],np.stack(uv)[:,mutual]
def correlate(images,xy,flow,dx,dy):
    if len(xy)<16:return -1,[-2.,-2.],0.
    a,b=images
    first=a[xy[:,1],xy[:,0]].astype(float);first-=first.mean();s=first.std()
    qs=[];sp=[]
    for uv in flow:
        x,y=(uv+np.array([dx,dy])).astype('f4').T
        r=cv2.remap(b.astype('f4'),x[:,None],y[:,None],cv2.INTER_LINEAR).reshape(-1).astype(float)
        r-=r.mean();sd=r.std()
        sp.append(sd);qs.append(float((r*first).mean()/max(s*sd,1.e-6)))
    k=int(np.argmax(qs))
    weak=min(s,sp[k])<2. or qs[k]<=.5 or abs(qs[1]-qs[0])<.05
    return (-1 if weak else k),qs,min(s,sp[k])
def build_record(n,s,task,checks,pp,z,d,selection,possible):
    ix=task['ix'];xyz,objects,edits=pack_modes(task,checks,pp)
    for a,t in zip(xyz,['E','B']):np.testing.assert_allclose(a,z[t].reshape(-1,3),atol=1.e-9)
    exported={}
    if possible:
        for mode in ('E','B'):
            prev=io.read(pp/mode/'audit.json')
            if 'full' in prev:certificate=prev['full']
            else:certificate=whole(s,z[mode],z['faces'],z['ids'],mode,d/mode)
            io.verified(Path(certificate['mesh']['path']),certificate['mesh']['sha'])
            exported[mode]=certificate
    passes=bool(exported) and all(a['passes'] for a in exported.values())
    route=selection['score']
    c=int(route['start'])
    path=next(r for name,group,r in long.paths(s.views,c,np.array(task['center'])) if name==route['name'])
    i,j=int(float(route['first'])),int(float(route['last']))
    views=[path[i-1],path[j-1]]
    cams=[v.camera.calibrated_camera(view,s.G.torch,256,256) for view in views]
    xy,flow=correspondence(s,objects,views)
    diff=np.linalg.norm(flow[0]-flow[1],axis=1)
    base=dict(scan=n,ix=ix,c=c,name=route['name'],frames=[i,j],pred=float(route['score']),eligible=int(route['chosen0']),
        verified=passes,overlap=len(xy),motion=np.median(diff) if len(xy) else 0.)
    # Use identical projected intensity fields for the two possible objects. No mode colors.
    capture={'source':xy,'query':flow};checks0={};rows=[]
    for key,pixels in pattern(n,task,z).items():
        for k,edit in enumerate(edits):
            action={name:a.copy() for name,a in edit.items()}
            action['_features_dc'][:]=(pixels.reshape(-1,1,1)-.5)/.28209479177387814
            fn=key+str(k)
            g,_=s.G.replay(action,d/(fn+'.npz'))
            assert g['rollback_rows_shared']
            images=render(s,action,cams)
            capture[fn]=images
            checks0[fn]=g
    io.npz_atomic(d/'images.npz',**capture)
    # The reader has no label, texture field or true world coordinates as inputs.
    # Each perturbation is applied equally to the second-image samples of both models.
    offsets=[(0.,0.)]+[(dx*h,dy*h) for h in (.5,1.) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]]
    for fn,g in checks0.items():
        safe=bool(g['pass_work_prefix'] and g['native']['passes'] and not g['rgb_changed'] and not g['depth_changed'])
        for dx,dy in offsets:
            vote,conf,std=correlate(capture[fn],xy,flow,dx,dy)
            truth=int(fn[-1])
            usable=bool(safe and passes and base['eligible'] and base['pred']>0)
            rows.append(dict(**base,texture=fn[:-1],true=truth,x=dx,y=dy,pixels=max(abs(dx),abs(dy)),safe=safe,usable=usable,
                   low_std=std,E=conf[0],B=conf[1],vote=vote,accept=vote>=0 and usable,
                   correct=usable and vote==truth,wrong=usable and vote>=0 and vote!=truth))
    table(d/'results.csv',rows)
    v.write(d/'verified.json',dict(**base,exports=exported,guards=checks0,images=io.sha(d/'images.npz'),scores=io.sha(d/'results.csv'),
          policies=selection,code=io.sha(Path(__file__))))
    print('READ',n,ix,route['name'],i,j,base['eligible'],int(passes),len(xy),round(base['motion'],3),
       sum(int(r['correct']) for r in rows if not r['pixels']),sum(int(r['wrong']) for r in rows if not r['pixels']),flush=True)
def run(n,stage):
    start=time.monotonic()
    d=folder('R12')/'12D'/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    pool,paths,h=eligible(n,stage)
    files={}
    if pool:
        u=trunk if stage=='long' else stub
        s=(load if stage=='long' else load_short)(n,d)
        name='flat' if stage=='long' else 'flat_short'
        ref=u.prior10(n,'10B',['direct',name]);ref['flat']=ref[name]
        lab=u.end_table(n,ref,s.mesh,s.maps)
        keys={(w,int(k[0])):k for w,L in u.SIZES for k in u.chunks(lab,w)}
    for task,checks,pp in pool:
        ix=task['ix'];where=d/f'task{ix}';where.mkdir(exist_ok=True)
        k=keys[task['w'],task['first']];z=u.item(lab,k,task['L'],s.verts,s.maps)
        z['faces']=u.topology(task['w'],task['L'],task['direction'])
        build_record(n,s,task,checks,pp,z,where,*paths[ix])
        files[str(ix)]=io.sha(where/'verified.json')
    v.write(d/'sealed.json',dict(scan=n,stage=stage,files=files,source=h,code=io.sha(Path(__file__)),
        peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
    print('DONE',n,stage,len(pool),time.monotonic()-start,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    a.add_argument('--parent',choices=['short','long'],required=True)
    cv2.setNumThreads(1);torch.set_num_threads(2)
    p=a.parse_args()
    for n in p.scan:run(n,p.parent)

