"""Read-only CPU owner audit for scan24 p1 turne86p0, frame 120.
Export V, J, HOUSE and CLEAN. Output goes only to a fresh J/out/edgefaces-*.
No scoring data, model writes, image export or rendering changes.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from types import ModuleType,SimpleNamespace as NS

for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import cv2 as cv
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE=Path(__file__).absolute()
HOUSE='2ec4deb0494b3de721632e66fa2ec6dceba9540f76d4bc51c4d87e6972f471f5'
CLEAN='8f6101fce0699a31df2e2b7359d270cf498f73eb8cf8834139658401d027ee54'
TURN='dd6a276ab2e96d39c45d5d0e7b5c4c456b13e37842716cc0fb7c5ec64ecbeba6'
BALANCE='fbd9abc21777e05aa04ea12366eeee3b88764b9440121f7f0b5ec6ee9bd41386'
VIDEO='a0deab003c162aaba07dcd2f18e077c0071d4dee75bf46e82a0290f113d2e7de'
VIEWS=(22,25,28)
RGBA=('cdef4dfb0c18627e6358d972ecfe06b4d11fcc63753cc7632b8c4961aa19250d',
      'e309a91685bc4781fad3a9597b31db6ecb59c07391566cf7cc6231bde0f4fb6c',
      '74ab3a24479b124addb2157d33099d0d46b8e576d8c07bb12201fc1240f075e9')
BOX=(1266,249,1330,403)  # integer pixel centres, exclusive upper bounds
STAGES=('native','silhouette','clean')
REASONS=('grid_border','invalid_depth','depth_jump','silhouette','cleanup','present')
CLIP='scan24-p1-v100wideturne86p0'


def need(q,msg):
    if not q:
        raise ValueError(msg)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def sig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and '..' not in p.parts,p)
    return p


def module(j,key,pin):
    p=safe(j,Path(os.environ.get(key,HERE.with_name('r173_'+key.lower()+'.py'))))
    raw=p.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==pin,key+' identity')
    mod=ModuleType(key.lower())
    mod.__file__=str(p)
    exec(compile(raw,str(p),'exec'),vars(mod))
    return mod


def inputs(j):
    """Bind the original field, selected faces, calibration and published camera."""
    root=j/'out/video-v100'/CLIP
    d=j/'out/pile24/p1/Pile'
    pins={}
    def get(file):
        p=safe(j,file)
        k=p.relative_to(j).as_posix()
        h=sha(p)
        need(pins.setdefault(k,h)==h,('input changed',k))
        return p
    def digest(p):
        return pins[get(p).relative_to(j).as_posix()]
    def read(p):
        return json.loads(get(p).read_bytes())
    def clip(name):
        return read(root/name)
    def check(name):
        return digest(root/name)
    manifest=clip('deliver/manifest.json')
    validation=clip('deliver/turn_validation.json')
    decoded=clip('deliver/verified.json')
    v100=clip('manifest/v100.json')
    inv=clip('manifest/inventory.json')
    build=clip('manifest/build.json')
    curve=clip('cameras/local.json')
    preview=clip('review/preview.json')
    need(clip('deliver/v100.json')==dict(runtime=check('manifest/v100.json'),
         manifest=check('deliver/manifest.json'),build=check('manifest/build.json')) and
         manifest['decoder_check']==validation['decoded']==check('deliver/verified.json') and
         manifest['outputs']==decoded['videos'] and manifest['scan']==inv['scan']==v100['scan']==24 and
         manifest['sources']==list(VIEWS) and v100['trial']=='p1' and v100['clip']=='v100wideturne86p0'
         and inv['render']==VIDEO and build['capability']==[7,0],'delivery')
    frames=curve['frames']
    old=root.parent/'scan24-p1-v100wideturnc/cameras/local.json'
    poses=sig(frames)
    need(curve['script']==validation['turn']==TURN and curve['parent']==HOUSE and
         validation['script']==curve['bound_script']==BALANCE and
         validation['parent_curve']==curve['parent_curve']==digest(old) and
         curve['stop_frame']==validation['stop_frame']==86 and curve['end_pitch']==0 and
         manifest['curve_sha256']==check('cameras/local.json') and len(frames)==240 and
         poses==manifest['pose_list']==decoded['cameras'] and sig(curve)==validation['curve']==preview['curve']
         and check('review/preview.json')==manifest['preview_sha256'] and
         preview['token']==sig(dict(info=inv,build=build)) and
         decoded['token']==sig(dict(inputs=preview['token'],selected=manifest['decision'],cameras=poses)),
         'turn e86 p0')
    frame=frames[120]
    choices=clip('review/choices.json')
    opt,=[a for a in choices['poses'] if a['i']==86 and a['pitch']==0]
    parent=read(old)['frames'][86]
    need(frame['frame']==120 and frame['size']==[1600,1200] and choices['program']==BALANCE and
         opt['pair']==check('review/pose86_0.png') and opt['frame']==parent and
         all(np.allclose(frame[k],parent[k],atol=1e-10,rtol=0) for k in ('K','E','C')),'endpoint')
    ref=cv.imdecode(np.frombuffer((root/'review/pose86_0.png').read_bytes(),np.uint8),-1)
    need(ref.shape==(1200,3200,3) and ref.dtype==np.uint8,'pose image')
    ref=ref[:,1600:].copy()
    if (root/'review/mesh_120.png').exists():
        png=get(root/'review/mesh_120.png')
        need(np.array_equal(ref,cv.imdecode(np.frombuffer(png.read_bytes(),np.uint8),-1)),'final vs pose86')
    need(np.all(ref==ref[:,:,:1]),'gray mesh')
    proof=read(d/'verified.json')
    files=proof['files']
    req=proof['request']
    done=read(d.parent/'complete.json')
    need(req['scan']==24 and req['tag']=='Pile' and req['shape']==[3,504,672] and
         inv['field']==manifest['field']==done['field']==str(d) and inv['files']==files and
         digest(d/'verified.json')==inv['verified']==done['proof']==manifest['verified_sha256'] and
         files['field.json']==manifest['field_sha256']==digest(d/'field.json') and
         files['surface.ply']==manifest['mesh_sha256']==done['mesh']==digest(d/'surface.ply') and
         files['median.npz']==manifest['median_sha256']==digest(d/'median.npz'),'model')
    with np.load(d/'median.npz',allow_pickle=False) as data:
        z,K,E=(data[k] for k in ('z','K','E'))
    need(z.shape==(3,504,672) and np.isfinite(z).all(),'median')
    src=j/'pile/inputs'
    seal=read(src/'scan24.sealed.json')
    obs=read(src/'scan24.json')
    need(req['source']==digest(src/'scan24.sealed.json') and seal['manifest']==digest(src/'scan24.json')
         and seal['checks']==inv['checks']==digest(src/'scan24.checks.json') and
         req['aperture']['manifest']==seal['manifest'] and len(obs['photos'])==3,'input identity')
    projection=clip('review/projection.json')
    need(sig(projection)==preview['calibration'],'projection')
    rt=v100['runtime']
    fg=build['foreground']
    cfg=fg['vertices']['config']
    base=root.parent/'scan24-p1-v100widecleana'
    receipt=read(base/'deliver/v100.json')
    prior=read(base/'manifest/build.json')['foreground']
    need(digest(base/'deliver/v100.json')==rt['calibrated_turn']['parent_receipt'] and
         receipt['build']==digest(base/'manifest/build.json') and
         all(prior[k]==fg[k] for k in ('vertices','triangles','gaussians','sources')) and
         cfg==rt['display_cleanup'] and cfg['script']==CLEAN and cfg['house']==HOUSE and
         fg['recipe']['program']==HOUSE and fg['recipe']['alpha_threshold']==128 and
         fg['recipe']['tolerance_px']==prior['recipe']['tolerance_px'],'clean provenance')
    H,C=module(j,'HOUSE',HOUSE),module(j,'CLEAN',CLEAN)
    tol=fg['recipe']['tolerance_px']
    need(0<=tol<=12,'silhouette tolerance')
    bank,labels,images={},{},{}
    for i,v in enumerate(VIEWS):
        row=obs['photos'][i]
        k,e=np.array(row['K']),np.array(row['w2c'])
        need(row['K']==projection[str(v)]['K'] and row['w2c']==projection[str(v)]['E'] and
             np.allclose(K[i],np.array([[.42,0,-.29],[0,.42,-.29],[0,0,1.]])@k,atol=.0006,rtol=0) and
             np.allclose(E[i],e,atol=1e-6,rtol=0),'camera alignment')
        bank[v]=(k,e)
        p=j/f'data/small_overlap/scan24/images/{v:04d}.png'
        need(digest(p)==RGBA[i],'source RGBA')
        raw=cv.imdecode(np.frombuffer(p.read_bytes(),np.uint8),-1)
        need(raw.shape==(1162,1554,4),'source size')
        strict=cv.resize(raw[:,:,3],(1600,1200),interpolation=cv.INTER_LINEAR)>=128
        pad=cv.dilate(strict.astype('u1'),np.ones((2*tol+1,2*tol+1),'u1')).astype(bool)
        need(fg['sources'][str(v)]==dict(sha256=RGBA[i],support=H.digest(strict),count=int(strict.sum())),
             'alpha identity')
        images[v]=cv.resize(raw[:,:,:3],(1600,1200))[:,:,::-1]
        labels[v]=(strict,pad)
    return NS(z=z,K=K,E=E,bank=bank,labels=labels,images=images,H=H,C=C,cfg=cfg,fg=fg,
              frame=frame,ref=ref[:,:,0],ply=d/'surface.ply',pins=pins)


def native(z,K,E):
    """r7_mesh grid_mesh order, including compacted vertex-to-raster map."""
    h,w=z.shape
    idx=np.arange(z.size,dtype='i4').reshape(h,w)
    a,b,c,d=[q.ravel() for q in (idx[:-1,:-1],idx[:-1,1:],idx[1:,:-1],idx[1:,1:])]
    Z=z.ravel()
    def diff(i,j):
        return np.where((Z[i]>0)&(Z[j]>0),abs(Z[i]-Z[j]),np.inf)
    ad=diff(a,d)<=diff(b,c)
    tri=np.concatenate([np.stack(t,1) for t in ((a[ad],c[ad],d[ad]),(a[ad],d[ad],b[ad]),
                         (a[~ad],c[~ad],b[~ad]),(b[~ad],c[~ad],d[~ad]))])
    q=Z[tri]
    ok=np.isfinite(q).all(1)&(q.min(1)>0)
    valid=ok&(np.ptp(q,1)<=.006*(512/h))
    used=np.zeros(z.size,bool)
    used[tri[valid]]=True
    ids=np.flatnonzero(used).astype('i4')
    faces=(np.cumsum(used,dtype='i4')-1)[tri[valid]]
    uv=np.column_stack((idx.ravel()%w,idx.ravel()//w,np.ones(z.size)))
    xyz=((uv@np.linalg.inv(K.astype(float)).T*Z[:,None]-E[:3,3].astype(float))@E[:3,:3].astype(float))[used]
    return NS(x=xyz,f=faces,ids=ids,tri=tri,valid=valid,ok=ok)


def ply_check(path,x,f):
    """Open3D binary PLY written by r7_mesh. No point reordering or dependencies."""
    with path.open('rb') as fp:
        header=[]
        for _ in range(32):
            row=fp.readline(512).strip().decode('ascii')
            if row=='end_header':
                break
            if not row.startswith('comment '):
                header.append(row)
        need(row=='end_header' and header[:-1]==['ply','format binary_little_endian 1.0',
             f'element vertex {len(x)}','property double x','property double y','property double z',
             f'element face {len(f)}'] and re.fullmatch('property list uchar (u?int) vertex_indices',header[-1]),
             ('unexpected PLY',header))
        v=np.fromfile(fp,dtype='<f8',count=x.size)
        q=np.fromfile(fp,dtype=[('n','u1'),('i','<i4',(3,))],count=len(f))
        need(np.allclose(v,x.ravel(),rtol=0,atol=1.e-12) and (q['n']==3).all() and np.array_equal(q['i'],f)
             and not fp.read(1),'native mesh differs from sealed PLY')
        x[:]=v.reshape(x.shape)


def reproduce(data):
    blocks=[native(*row) for row in zip(data.z,data.K,data.E)]
    V,F=0,0
    for b in blocks:
        need(len(b.f)>0,'empty source')
        b.vo,b.fo=V,F
        V+=len(b.x)
        F+=len(b.f)
    x=np.vstack([b.x for b in blocks])
    f=np.vstack([b.f+b.vo for b in blocks])
    ply_check(data.ply,x,f)
    keep,pre=data.H.select(x,data.bank,data.labels)
    fg=data.fg
    need(pre==fg['vertices']['before'],'silhouette drift')
    mask=keep[f].all(1)
    ids=np.unique(f[mask])
    ok,stats=data.C.support(x[ids],data.cfg['cell_mm'],data.cfg['minimum'])
    keep[:]=False
    keep[ids[ok]]=True
    clean=keep[f].all(1)
    keep[:]=False
    keep[np.unique(f[clean])]=True
    need(not np.any(clean&~mask) and data.H.digest(clean)==fg['triangles']['id_sha256'] and
         data.H.digest(keep)==fg['vertices']['id_sha256'] and int(clean.sum())==fg['triangles']['kept'] and
         len(f)==fg['triangles']['total'],'clean selection drift')
    return blocks,x,f,np.stack([np.ones(len(f),bool),mask,clean]),stats


def raster(x,f,stages,K,E,box=BOX):
    """All intersecting triangles, not only those with an in-box vertex.
    Positive float32 Z occupies the high bits. The low bits break ties by
    original face index, equivalent to compacting in original order.
    """
    x0,y0,x1,y1=box
    h,w=(y1-y0)*3,(x1-x0)*3
    a=np.asarray(E,'f4')
    local=np.asarray(x,'f4')@a[:3,:3].T+a[:3,3]
    p=local@np.asarray(K,'f4').T
    p[:,:2]=3*(p[:,:2]/np.maximum(p[:,2:],.001)+.5)-.5
    buf=np.full((len(stages),h*w),np.uint64(0xffffffffffffffff),'u8')
    for start in range(0,len(f),65536):
        q=p[f[start:start+65536]]
        low,high=q.min(1),q.max(1)
        lo=np.maximum(np.ceil(low[:,:2]),[x0*3,y0*3])
        hi=np.minimum(np.floor(high[:,:2]),[x1*3-1,y1*3-1])
        selected=np.flatnonzero((low[:,2]>.01)&(lo<=hi).all(1))
        if not len(selected):
            continue
        lo,hi=lo.astype('i8'),hi.astype('i8')
        area=np.prod(hi[selected]-lo[selected]+1,axis=1)
        cuts=np.r_[0,np.flatnonzero(np.diff(np.cumsum(area)//500000))+1,len(area)]
        for left,right in zip(cuts,cuts[1:]):
            n=area[left:right]
            idx=selected[left:right]
            g=np.repeat(idx,n)
            sub=np.arange(len(g))-np.repeat(np.cumsum(n)-n,n)
            width=hi[g,0]-lo[g,0]+1
            i=lo[g,0]+sub%width
            j=lo[g,1]+sub//width
            r,s,t=q[g].transpose(1,2,0)
            u,v=s[0]-r[0],s[1]-r[1]
            aa,bb=t[0]-r[0],t[1]-r[1]
            xx,yy=i.astype('f4')-r[0],j.astype('f4')-r[1]
            det=u*bb-aa*v
            valid=abs(det)>=1.e-10
            det[~valid]=1
            l=(xx*bb-yy*aa)/det
            m=(u*yy-v*xx)/det
            d=1-l-m
            take=valid&(l>=-1.e-6)&(m>=-1.e-6)&(d>=-1.e-6)
            z=1/(d[take]/r[2,take]+l[take]/s[2,take]+m[take]/t[2,take])
            face=g[take]+start
            pixel=(j[take]-3*y0)*w+(i[take]-3*x0)
            code=(z.astype('f4').view('u4').astype('u8')<<32)|face.astype('u8')
            for b,active in zip(buf,stages):
                ok=active[face]
                np.minimum.at(b,pixel[ok],code[ok])
    buf=buf.reshape(len(stages),h,w)
    owner=buf.astype('u4').view('i4')
    depth=(buf>>32).astype('u4').view('f4')
    depth[owner<0]=np.inf
    need(np.array_equal(owner>=0,np.isfinite(depth)) and (depth>0).all(),'owner/Z')
    return owner,depth,local


def gray(local,f,owner):
    """Review comparison only. No image is written."""
    def unit(q):
        return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1.e-12)
    good=owner>=0
    g=np.full(owner.shape,250.,dtype='f4')
    a,b,c=local[f[owner[good]]].transpose(1,0,2)
    n=unit(np.cross(b-a,c-a))
    n[np.sum(n*a,axis=1)>0]*=-1
    key=unit(np.float32([-.46,-.61,-.79]))
    fill=unit(np.float32([.85,.35,-.45]))
    light=.18+.63*np.maximum(n@key,0)+.12*np.maximum(n@fill,0)+.07*(1+n[:,2])**2
    g[good]=235*np.clip(light,0,1)
    g=np.rint(g.reshape(len(g)//3,3,g.shape[1]//3,3).mean((1,3))).astype('u1')
    g[g==250]=255
    return g


def support(data,xyz):
    """Nearest compact predicted Z and independent full-aperture silhouettes.
    Out-of-frame and missing samples never qualify as depth contradictions.
    """
    rows={}
    for i,v in enumerate(VIEWS):
        def project(k,e):
            q=xyz@e[:3,:3].T+e[:3,3]
            pp=q@k.T
            return np.rint(pp[:,:2]/np.maximum(pp[:,2:],.001)).astype('i4'),q[:,2]
        uv,zz=project(*data.bank[v])
        img=data.images[v]
        valid=(uv>=0).all(1)&(uv<np.array(img.shape[1::-1])).all(1)&(zz>.01)
        u,y=uv[valid].T
        strict,wide=data.labels[v]
        mask=np.full(len(xyz),'outside',dtype='<U10')
        mask[valid]=np.where(strict[y,u],'strict',np.where(wide[y,u],'tolerance','background'))
        rgb=np.full((len(xyz),3),-1,'i2')
        rgb[valid]=img[y,u]
        raw,z=project(data.K[i],data.E[i])
        grid=data.z[i]
        inside=(raw>=0).all(1)&(raw<np.array(grid.shape[::-1])).all(1)&(z>.01)
        z0=np.zeros_like(z)
        z0[inside]=grid[raw[inside,1],raw[inside,0]]
        ok=inside&(z0>0)&np.isfinite(z0)
        delta=np.where(ok,(z-z0)*1000,np.nan)
        state=np.full(len(xyz),'outside',dtype='<U10')
        state[inside]='missing'
        state[ok]='agree5'
        state[ok&(abs(delta)<=1)]='agree1'
        state[ok&(delta>5)]='behind'
        state[ok&(delta< -5)]='ahead'
        rows[v]=NS(mask=mask,rgb=rgb,uv=uv,state=state,delta=delta,grid=raw)
    return rows


def counts(v):
    keys,q=np.unique(v,return_counts=True)
    return {str(k):int(n) for k,n in zip(keys,q)}


def quant(a):
    a=np.asarray(a)
    a=a[np.isfinite(a)]
    return np.round(np.quantile(a,[.01,.5,.99]),5).tolist() if a.size else []


def summarize_support(data,owner,depth,K,E,box=BOX):
    y,x=np.nonzero(owner>=0)
    u,v=x+box[0],y+box[1]
    zz=depth[y,x]
    rays=np.column_stack([u,v,np.ones(len(x))])@np.linalg.inv(K).T
    xyz=(rays*zz[:,None]-E[:3,3])@E[:3,:3]
    groups=support(data,xyz)
    return {str(n):dict(mask=counts(m.mask),depth=counts(m.state),
            delta_mm_q01_50_99=quant(m.delta),within_5mm=int((abs(m.delta)<=5).sum()))
            for n,m in groups.items()}


def adjacent(tri,area):
    """Neighbors by shared *edge* in the complete compact raster triangulation."""
    a=np.concatenate([tri[:,0],tri[:,1],tri[:,2]])
    b=np.concatenate([tri[:,1],tri[:,2],tri[:,0]])
    code=np.minimum(a,b).astype('i8')*area+np.maximum(a,b)
    order=np.argsort(code)
    paired=code[order[:-1]]==code[order[1:]]
    need(not np.any(paired[:-1]&paired[1:]),'nonmanifold grid edge')
    u=(order[:-1][paired]%len(tri)).astype('i4')
    v=(order[1:][paired]%len(tri)).astype('i4')
    return u,v


def topology(block,selected,nvisible,ngrid):
    """Track each surviving component through nested masks on one source.
    No synthetic edges are inserted between coincident views."""
    n=len(block.tri)
    u,v=adjacent(block.tri,ngrid)
    status=np.where(block.ok,2,1).astype('u1')
    status[block.valid]=3+selected[1].astype('u1')+selected[2].astype('u1')
    labels=[];sizes=[];reports=[]
    touched=np.zeros(n,bool)
    for i,name in enumerate(STAGES):
        active=status>i+2
        touched[block.valid]=nvisible[i]>0
        need(not np.any(touched&~active),'inactive visible face')
        paired=active[u]&active[v]
        edge=csr_matrix((np.ones(int(paired.sum()),'u1'),(u[paired],v[paired])),shape=(n,n))
        _,lb=connected_components(edge,directed=False)
        size=np.bincount(lb[active],minlength=n)
        border=int(3*touched.sum()-touched[u].sum()-touched[v].sum())
        other=np.r_[v[touched[u]],u[touched[v]]]
        boundary=np.bincount(status[other[~active[other]]],minlength=len(REASONS))
        boundary[0]=border
        comp=lb[block.valid]
        labels.append(comp)
        sizes.append(size)
        used=np.flatnonzero(nvisible[i])
        summary=[]
        for tag in np.unique(comp[used]):
            ids=used[comp[used]==tag]
            k=ids[0]
            summary.append(dict(component=int(tag),visible_faces=len(ids),visible_samples=int(nvisible[i,ids].sum()),
                 ancestor_sizes=[int(sizes[j][labels[j][k]]) for j in range(i+1)],
                 dominant=[bool(sizes[j][labels[j][k]]==sizes[j].max()) for j in range(i+1)]))
        summary.sort(key=lambda item:-item['visible_samples'])
        reports.append(dict(stage=name,triangles=int(active.sum()),components=int(np.count_nonzero(size)),
              largest=int(size.max()),visible_components=len(summary),visible_faces=len(used),
              boundary_edges={k:int(q) for k,q in zip(REASONS,boundary) if k!='present'},
              details=summary[:16]))
    return reports,np.stack(labels),np.stack([a[b] for a,b in zip(sizes,labels)])


def compare(owner,depth):
    out=[]
    for i in range(2):
        first,second=owner[i:i+2]
        need(not np.any((first<0)&(second>=0)) and (depth[i]<=depth[i+1]).all(),'non-nested surfaces')
        changed=(first!=second)&(second>=0)
        out.append(dict(before=STAGES[i],after=STAGES[i+1],lost_to_background=int(((first>=0)&(second<0)).sum()),
                   uncovered_other_face=int(changed.sum()),
                   uncovered_delta_mm_q01_50_99=quant((depth[i+1][changed]-depth[i][changed])*1000)))
    return out


def screen_patches(own,z,source,box):
    count,labels,stats,_=cv.connectedComponentsWithStats((own>=0).astype('u1'),connectivity=8)
    parts=[]
    for i in range(1,count):
        u,v,w,h,num=map(int,stats[i])
        hit=labels==i
        parts.append(dict(id=i,pixels=num,xywh=[u+box[0],v+box[1],w,h],
                      touches_roi=bool(u==0 or v==0 or u+w==own.shape[1] or v+h==own.shape[0]),
                      depth_mm_q01_50_99=quant(z[hit]*1000),by_camera=counts(source[own[hit]])))
    return dict(total=len(parts),components=sorted(parts,key=lambda r:-r['pixels'])[:20]),labels


def audit(data,out,box=BOX):
    blocks,x,f,active,vox=reproduce(data)
    K,E=np.array(data.frame['K']),np.array(data.frame['E'])
    owner,z,local=raster(x,f,active,K,E,box)
    center,center_z=owner[:,1::3,1::3],z[:,1::3,1::3]
    left,top,right,bottom=box
    ref=data.ref[top:bottom,left:right]
    prediction=gray(local,f,owner[-1])
    err=abs(prediction.astype('i2')-ref)
    mismatches=(ref==255)!=(prediction==255)
    check=dict(mae=float(err.mean()),different=int((err>0).sum()),over2=int((err>2).sum()),
               max=int(err.max()),coverage_disagreement=int(mismatches.sum()),pixels=ref.size)
    check['consistent']=bool(err.mean()<1 and mismatches.mean()<.01)
    print('ENDPOINT_CPU_CHECK',check,flush=True)
    source=np.concatenate([np.full(len(b.f),v,'u1') for b,v in zip(blocks,VIEWS)])
    visible=np.array([np.bincount(a[a>=0],minlength=len(f)) for a in owner],dtype='i4')
    center_counts=np.array([np.bincount(a[a>=0],minlength=len(f)) for a in center],dtype='i4')
    ids=np.flatnonzero(visible.any(0))
    report=dict(roi_xyxy_exclusive=list(box),stages={},topology={},voxel_check=vox,comparison=check,
            transitions_center=compare(center,center_z),transitions_subsamples=compare(owner,z))
    components=[]
    for i,stage in enumerate(STAGES):
        a=center[i]
        good=a>=0
        parts,labels=screen_patches(a,center_z[i],source,box)
        components.append(labels)
        result=dict(center_pixels=int(good.sum()),subsamples=int(visible[i].sum()),
            visible_faces=int((visible[i]>0).sum()),center_by_source=counts(source[a[good]]),
            visible_faces_by_source=counts(source[visible[i]>0]),screen=parts,
            z_mm_q01_50_99=quant(center_z[i][good]*1000),
            support_at_centers=summarize_support(data,a,center_z[i],K,E,box))
        report['stages'][stage]=result
        print('STAGE',stage,result['center_pixels'],result['visible_faces'],result['center_by_source'],
              'Z_mm',result['z_mm_q01_50_99'],flush=True)
    grid=np.zeros((len(ids),3,2),dtype='i4')
    comp=np.zeros((3,len(ids)),'i4')
    size=np.zeros_like(comp)
    for b,v,z0 in zip(blocks,VIEWS,data.z):
        rows=np.flatnonzero(source[ids]==v)
        if not len(rows):
            continue
        sel=slice(b.fo,b.fo+len(b.f))
        detail,groups,sizes=topology(b,active[:,sel],visible[:,sel],z0.size)
        report['topology'][str(v)]=detail
        original=ids[rows]-b.fo
        comp[:,rows],size[:,rows]=groups[:,original],sizes[:,original]
        ci=b.ids[b.f[original]]
        grid[rows]=np.stack((ci%z0.shape[1],ci//z0.shape[1]),axis=2)
        print('TOPOLOGY',v,[(q['stage'],q['visible_components'],q['boundary_edges']) for q in detail],flush=True)
        if detail[-1]['details']:
            print('CLEAN_COMPONENTS',v,detail[-1]['details'][:4],flush=True)
    supp=support(data,x[f[ids]].mean(1))
    with (out/'faces.csv').open('x',encoding='utf8',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['face_id','source','x0','y0','x1','y1','x2','y2']+
           [stage+'_'+name for stage in STAGES for name in ('retained','samples','centers','component','faces')]+
           [f'cam{v}_'+key for v in VIEWS for key in ('u','v','r','g','b','mask','state','dz_mm')])
        for k,g in enumerate(ids):
            row=[g,source[g],*grid[k].ravel()]
            for i in range(3):
                row.extend((int(active[i,g]),visible[i,g],center_counts[i,g],comp[i,k] if active[i,g] else '',size[i,k]))
            for v in VIEWS:
                q=supp[v]
                row.extend((*q.uv[k],*q.rgb[k],q.mask[k],q.state[k],
                            round(q.delta[k],4) if np.isfinite(q.delta[k]) else ''))
            writer.writerow(row)
    np.savez_compressed(out/'samples.npz',face_id=owner,depth_m=z,screen_components=np.stack(components),
                       roi_xyxy_exclusive=np.array(box),stages=np.array(STAGES))
    print('TRANSITIONS',report['transitions_center'],flush=True)
    print('CENTER_SUPPORT',report['stages']['clean']['support_at_centers'],flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    v,j=Path(os.environ['V']),Path(os.environ['J'])
    need(__debug__ and v.name=='VRLab' and v.resolve(strict=True)==v and j.parent==v and
         safe(v,j).is_dir() and safe(j,HERE).is_file(),'workspace')
    need((os.name=='nt' and v.drive.upper()=='D:') or
         (os.name!='nt' and Path('/XYAIFS00/HOME') in v.parents),'allocation')
    root=safe(j,j/'out')
    out=safe(root,args.out or root/'edgefaces-r1')
    need(out.parent==root and re.fullmatch('edgefaces-[A-Za-z0-9_-]+',out.name) and not out.exists(),
         'fresh J/out/edgefaces-* required')
    cv.setNumThreads(1)
    data=inputs(j)
    print('INPUT_OK',data.pins['out/pile24/p1/Pile/verified.json'],flush=True)
    with tempfile.TemporaryDirectory(dir=root,prefix='.edgefaces-') as tmp:
        stage=Path(tmp)/'result'
        stage.mkdir()
        report=audit(data,stage)
        need(all(sha(safe(j,j/name))==pin for name,pin in data.pins.items()),'input changed during analysis')
        report.update(schema='R173-edgefaces-v1',clip=CLIP,frame=120,script=sha(HERE),house=HOUSE,clean=CLEAN,
            inputs=data.pins,config=data.cfg,recipe=data.fg['recipe'],numpy=np.__version__,opencv=cv.__version__,
            outputs={p.name:sha(p) for p in stage.iterdir()},notes=[
            'Read-only CPU reconstruction of the sealed camera. Inspect comparison.consistent before interpreting.',
            'face_id is the zero-based original PLY face. -1 is background. Z in metres, infinity for background.',
            'Per output pixel there are 3x3 subsamples. Sample 1::3 on both dimensions for pixel centres.',
            'Components share edges within a source. Separate camera grids have no common native indices.',
            'CSV support is evaluated at face centroids. JSON support is evaluated at visible pixel centres.',
            'dz = projected Z minus nearest grid predicted Z. Positive does not prove occlusion. No GT.',
            'agree5 excludes agree1. behind and ahead use a 5 mm margin. Masks only establish silhouette support.',
            'A screen component touching the ROI boundary can continue outside the inspected area.'])
        with (stage/'summary.json').open('x',encoding='utf8') as fp:
            json.dump(report,fp,ensure_ascii=False,allow_nan=False,indent=2)
        need(not out.exists(),'output conflict')
        stage.rename(out)
    print('AUDIT',sha(out/'summary.json'),out,flush=True)
    need(report['comparison']['consistent'],'CPU/GPU image mismatch. Diagnostic data only, do not infer causes.')


if __name__=='__main__':
    main()
