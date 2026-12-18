"""Paired, exact reprojection of both single-view priors onto the same MASt3R support.
These are source diagnostics, not independent validation. Export exact saved vertices for independent scoring.
"""
import os,sys,torch,cv2,numpy as np,yaml
from pathlib import Path
from .r32_sources import folder,io,table,scoped,DEV,SOURCES
from .r42_prior import seed,digest
from . import r7_mesh

def stats(x):
    e=x.abs().double()*1000.
    return dict(mae=float(e.mean()),med=float(e.median()),p90=float(torch.quantile(e,.9)),
        p99=float(torch.quantile(e,.99)),in5=float((e<=5).double().mean()),
        in20=float((e<=20).double().mean()),cap=float(e.clamp_max(200).mean()))

def block(depth,world):
    # Reuse the R7 depth-based triangulation and validity tests, keeping MAtCha's own XYZ.
    xyz,tri=r7_mesh.grid_mesh(dict(K=np.eye(3),w2c=np.eye(4)),depth)
    ij=np.rint(xyz[:,:2]/xyz[:,2:]).astype(int)
    assert len(np.unique(ij[:,0]+ij[:,1]*depth.shape[1]))==len(ij)
    return world[ij[:,1],ij[:,0]],tri

@torch.no_grad()
def compare(n):
    assert n in DEV
    p=folder('C')/f'scan{n}';outdir=p/'audit';outdir.mkdir(exist_ok=True)
    repo=folder('R2')/'src/MAtCha-official'
    os.chdir(scoped(p/'M0/work'))
    if str(repo) not in sys.path:sys.path[:0]=[str(repo),str(repo/'2d-gaussian-splatting')]
    from matcha.pointmap.depthanythingv2 import get_points_depth_in_depthmap as lookup
    from matcha.pointmap.mast3r import compute_mast3r_scene
    seed()
    cfg=yaml.safe_load((repo/'configs/charts_alignment/default.yaml').read_text())['pointmap']
    data=compute_mast3r_scene(mast3r_scene_source_path=str(p/'M0'),n_images_in_pointmap=None,**cfg)
    cams=data['pointmap_cameras']
    assert len(cams)==3
    tags=('M0','M1');meta={};banks={};meshes={};record=[];diagnostic=[]
    for arm in tags:
        root=p/arm;meta[arm]=io.read(root/'alignment.json')
        for f,h in meta[arm]['files'].items():io.verified(root/f,h)
        with np.load(root/'initial.npz') as q,np.load(root/'charts_data.npz') as a:
            sf=float(a['scale_factor'])
            banks[arm]=dict(disp=q['disp'],z=q['z'],xyz=q['xyz'],depth=a['depths']/sf,pts=a['pts']/sf,
                 prior=a['prior_depths']/sf,scale=sf)
            b=banks[arm]
            print('SCALE42',n,arm,sf,float(abs(b['prior']-b['z']).mean()),flush=True)
            assert 0<sf<1000.
    assert banks['M0']['scale']==banks['M1']['scale']
    extent=float(cams.get_spatial_extent())
    assert abs(5./extent-sf)<.001,(5./extent,sf)
    for b in banks.values():
        b['actual_xyz']=np.empty_like(b['z'])
        b['actual_pts']=np.empty_like(b['depth'])
    for i,view in enumerate(SOURCES):
        name=cams.gs_cameras[i].image_name.split('.')[0];assert int(name)==view
        pts=data['sfm_xyz'][data['image_sfm_points'][name]]
        cam=cams.p3d_cameras[i]
        ref=cam.get_world_to_view_transform().transform_points(pts)[...,2]
        use=torch.isfinite(ref)&(ref>0)
        bank={}
        for arm in tags:
            r=meta[arm]['prior'][i];b=banks[arm]
            assert r['view']==view and r['anchor_hash']==digest(pts)
            to=lambda a:torch.from_numpy(np.ascontiguousarray(a)).to(ref)
            d,ok=lookup(pts,to(b['disp'][i]),cam)
            pred=1./(r['offset']+r['slope']*d)
            valid=ok&(ref>0)&torch.isfinite(pred)&(pred>0)
            assert int(valid.sum())==r['used']
            error=abs(float((abs(pred[valid]-ref[valid])*1000.).mean())-r['post_mm'])
            assert error<.02,error
            after,aok=lookup(pts,to(b['depth'][i]),cam)
            use&=valid&aok&after.isfinite()
            for coord,depth in [('xyz','z'),('pts','depth')]:
                x=to(b[coord][i]).reshape(-1,3)
                z=cam.get_world_to_view_transform().transform_points(x)[...,2]
                delta=abs(z-to(b[depth][i]).reshape(-1))
                print('UNIT',n,i,arm,coord,float(delta.mean()),float(delta.max()),flush=True)
                b['actual_'+coord][i]=z.view_as(to(b[depth][i])).cpu().numpy()
                diagnostic.append(dict(scan=n,view=view,arm=arm,stage=coord,scale=sf,scale_check=5./extent,
                   mean_mm=float(delta.mean())*1000,max_mm=float(delta.max())*1000,
                   pass_original=int(delta.mean()<.0001)))
            # Measure residuals from actual XYZ in the original source camera separately.
            actual,ok0=lookup(pts,to(b['actual_xyz'][i]),cam)
            late,ok1=lookup(pts,to(b['actual_pts'][i]),cam)
            use&=ok0&ok1&actual.isfinite()&late.isfinite()
            bank[arm]=(d,pred,after,actual,late)
        assert float(use.float().mean())>.80
        for arm in tags:
            d,z,after,actual,late=bank[arm]
            scale=(ref[use]*d[use]).median()
            for stage,v in [('pre_scaled',scale/d),('prior',z),('chart',after),('init_xyz',actual),('chart_xyz',late)]:
                record.append(dict(scan=n,view=view,arm=arm,stage=stage,common=int(use.sum()),
                    total=len(use),source_mask=digest(use),**stats(v[use]-ref[use])))
    table(outdir/'common.csv',record);table(outdir/'depth-closure.csv',diagnostic)
    for arm in tags:
        for stage,z,xyz in [('prior','actual_xyz','xyz'),('chart','actual_pts','pts')]:
            b=banks[arm];out=outdir/(arm+'-'+stage+'.ply')
            dest=r7_mesh.write_mesh(out,[block(a,v) for a,v in zip(b[z],b[xyz])])
            meshes[arm+'-'+stage]=dest
            rows=[r for r in record if r['stage']==stage and r['arm']==arm]
            print('PAIR42',n,arm,stage,*(round(float(np.mean([r[f] for r in rows])),6)
              for f in ('mae','med','in5','in20','cap')),dest['vertices'],flush=True)
    io.put(outdir/'source-mesh.json',dict(meshes=meshes,source={k:io.sha(p/k/'alignment.json') for k in tags},
        common=io.sha(outdir/'common.csv'),closure=io.sha(outdir/'depth-closure.csv'),script=io.sha(Path(__file__))))
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for n in DEV:compare(n)
