"""Pair-only readout adapters. Uses six *source* images from the two already trained scans.
No renderer changes in author training, no learning, no held truth or test input.
"""
from r52_products import *
import numpy as np,cv2
BASE=K.AUTH.parent/'release/small_overlap'
def setup():
    import torch
    from experiments import r46_dpviews as A
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and 'gaussian_renderer' not in sys.modules
    torch.set_num_threads(2);cv2.setNumThreads(1)
    cal=A.HOME/'calcheck/b/DPP'
    R.match(cal/'verified.json',A.T.CAL['DPP'])
    v=R.verify(cal)['request'];assert v['code']==sha(Path(A.C.__file__)) and v['dll']==A.C.LIB['DPP']
    A.C.launch('DPP',False)
    return A
def rig(n):
    assert n in L.COMPARE
    ck=Z.SRC/'handoff/inputs'/f'scan{n}.checks.json'
    q=read(ck,read(Z.SRC/'sealed.json')['checks'][str(n)])
    note=dict(unit=q['unit'],origin=q['origin'])
    return q,note
def scaled(n):
    import open3d as o,trimesh
    q,e=rig(n)
    m,p,y,s,d=dp(n);out=SOURCE/f'scan{n}/DPnative'
    req=dict(scan=n,source=s['post']['sha'],scope=L.verify(),scale=e,program=sha(HERE),adapter=sha(Path(__file__)),trimesh=trimesh.__version__)
    if (out/'verified.json').exists():R.verify(out,req);return
    R.put(out/'request.json',req)
    data=BASE/f'scan{n}'
    f=data/'cameras.npz'
    old=read(K.AUTH.parent/'release-seal.json','f9da241012556a0ab0706c1cd1110bb2339ed1d32a81b79d2fedba70f11c628a')
    match(f,old['files'][f'small_overlap/scan{n}/cameras.npz'][1])
    with np.load(f,allow_pickle=False) as a:
        mat=a['scale_mat_0'].astype('f4')
        assert all(np.array_equal(a[f'scale_mat_{i}'].astype('f4'),mat) for i in VIEWS)
    assert abs(mat[0,0]/1000.-e['unit'])<1.e-6 and abs(mat[:3,3]/1000.-e['origin']).max()<1.e-6
    # Same vertex round trip as the author routine with mask_cull=False.
    mesh=trimesh.load(str(y));mesh.vertices=mesh.vertices*mat[0,0]+mat[:3,3][None]
    mm=out/'author-mm.ply';world=out/'world.ply'
    with R.produce(mm) as h:h.write(mesh.export(file_type='ply'))
    a=o.io.read_triangle_mesh(str(mm));x=np.asarray(a.vertices).copy()
    assert np.isfinite(x).all() and len(a.triangles)>0 and len(x)==len(mesh.vertices)
    assert abs(x-np.asarray(mesh.vertices)).max()<.0002
    a.scale(.001,center=(0.,0.,0.))
    assert o.io.write_triangle_mesh(str(world),a)
    b=o.io.read_triangle_mesh(str(world))
    assert np.array_equal(np.asarray(b.triangles),np.asarray(a.triangles))
    diff=float(abs(np.asarray(b.vertices)*1000.-x).max());assert diff<1.e-8
    R.seal(out,req,[mm,world,out/'request.json'],max_error_mm=diff,n=len(x),faces=len(a.triangles),input_vertices=s['post']['vertices'],input_faces=s['post']['faces'])
    R.verify(out,req);print('DP_WORLD',n,diff,len(x),len(a.triangles),sha(world),flush=True)
def grid(n,A):
    import torch
    from experiments import r7_mesh as M
    q,m=rig(n)
    base=B/'K5Center/r1'
    a,d=kpath('K5Center',n)
    _,pc,_,s,_=dp(n)
    dest=SOURCE/f'scan{n}/aperture'
    request=dict(n=n,policy=L.verify(),center=a['model'],median=sha(d/'median.npz'),dp=s['model'],unit=m,script=sha(Path(__file__)),
        engine=sha(Path(A.__file__)),library=A.C.LIB['DPP'],mesh=sha(Path(M.__file__)),criterion='positive finite z. Mask is area-resampled original source alpha at >=.5, applied identically to both at extraction only.')
    if (dest/'verified.json').is_file():R.verify(dest,request);return
    assert s['nonfinite']==0
    R.put(dest/'request.json',request)
    with np.load(d/'median.npz',allow_pickle=False) as ar:
        ks,es,zz=[ar[k] for k in ('K','E','z')]
    assert zz.shape==(3,504,672) and np.isfinite(zz).all()
    g=A.load_model(pc,s['count']);z=[];masks=[];rows=[]
    for idx,kv,ex,v in zip(VIEWS,ks,es,q['views']):
        assert idx==v['camera']
        f=match(BASE/f'scan{n}/images/{idx:04d}.png',v['hash'])
        img=cv2.imread(str(f),cv2.IMREAD_UNCHANGED);assert img.shape==(1162,1554,4)
        mask=cv2.resize(img[:,:,3].astype('f4')/255.,(672,504),interpolation=cv2.INTER_AREA)>=.5
        p,meta=A.render(g,idx,kv,ex,m,672,504)
        depth=A.C.cpu(p['z'])
        assert tuple(depth.shape)==(504,672) and np.isfinite(depth).all()
        z.append(depth);masks.append(mask)
        rows.append(dict(scan=n,alpha_fraction=float(mask.mean()),source=v['hash'],**meta))
    z=np.stack(z);mask=np.stack(masks)
    with R.produce(dest/'plane.npz') as h:np.savez(h,K=ks,E=es,z=z,mask=mask)
    R.table(dest/'centers.csv',rows)
    paths=[dest/a for a in ('centers.csv','plane.npz','request.json')]
    metrics={}
    for tag,arr in [('K5Center',zz),('DPgrid',z),('K5sil',np.where(mask,zz,0)),('DPsil',np.where(mask,z,0))]:
        f=dest/(tag+'.ply')
        v=M.write_mesh(f,[M.grid_mesh(dict(K=ki,w2c=ei),zi) for ki,ei,zi in zip(ks,es,arr)])
        assert v['vertices']>0 and v['faces']>0
        if tag=='K5Center':assert v['sha']==a['mesh'],(v['sha'],a['mesh'])
        metrics[tag]=v;paths.append(f)
        print('APERTURE_GRID',n,tag,v['vertices'],v['faces'],v['sha'],flush=True)
    R.seal(dest,request,paths,summary=metrics)
    R.verify(dest,request)
if __name__=='__main__':
    assert sys.argv[1] in ('world','grid')
    if sys.argv[1]=='world':
        for n in L.COMPARE:scaled(n)
    else:
        lib=setup()
        for n in L.COMPARE:grid(n,lib)
