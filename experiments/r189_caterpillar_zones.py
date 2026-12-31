"""R189, Caterpillar: explain changes in precision at a fixed alignment.
Read-only diagnostic on two already-scored mesh outputs. No scores are replaced.
"""
import gc
import os
import sys
import time
import json
from pathlib import Path
import numpy as np

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330')
X=ROOT/'protocol183'
NAME='Caterpillar'
BASE=ROOT/'eval/R182'/NAME
TAU=.005
def check(b):
    if not b: raise ValueError('asset identity, layout or environment changed')

def apply(a,T):
    return a@T[:3,:3].T+T[:3,3]

def group(x,back,meta,edges=None):
    y=apply(x,back)-meta['display_center']
    h=y@np.asarray(meta['world_up'])
    d2=np.einsum('ij,ij->i',y,y)-h*h
    lo,hi=meta['vertical_interval']
    inside=(h>=lo)&(h<=hi)&(d2<=meta['display_radius']**2)
    check(np.count_nonzero(inside)>1000)
    if edges is None:
        edges=np.percentile(h[inside],[100/3,200/3])
    g=np.where(inside,np.searchsorted(edges,h),3)
    return g,edges

def stats(g,d):
    check(np.isfinite(d).all() and len(g)==len(d))
    r={}
    for i,label in enumerate(['low','mid','high','outside','all']):
        v=d if i==4 else d[g==i]
        n=len(v)
        good=int((v<TAU).sum())
        far=int((v>=5*TAU).sum())
        r[label]=dict(n=n,good=good,bad=n-good,far=far,pct=100*good/n if n else None)
    check(sum(r[k]['n'] for k in list(r)[:4])==len(g))
    return r

def main():
    check(Path(__file__).resolve().parent==ROOT==ROOT.resolve()==Path(os.environ['R']))
    check(X==X.resolve() and Path.cwd()==X)
    sys.path.insert(0,str(ROOT))
    import r189_score as S
    driver=S.code_hashes(X)
    truth=S.truth(BASE,NAME)
    sys.path.insert(0,str(X/'tnt_eval'))
    import run as A
    o=A.o3d
    check(A.scenes_tau_dict[NAME]==TAU)
    dest=ROOT/'r186'/('zones-'+str(time.time_ns()))
    dest.mkdir()
    out=dict(note='Post hoc, one native ICP on full input, held fixed for both. GT height tertiles in the v3 cylinder, outside kept. Not official scores.',
             script=S.sha(Path(__file__)),upstream=driver,scene=NAME,threshold_m=TAU)
    meta_path=ROOT/'video189/v3'/NAME/'preview.json'
    meta=S.load(meta_path)
    out['metadata_sha']=S.sha(meta_path)
    def cloud(which):
        files=list((X/'out'/which/NAME).glob('eval-*/receipt.json'))
        check(len(files)==1)
        r=S.load(files[0])
        check(r['upstream']==driver and r['truth_sha256']==truth and r['tau_m']==TAU)
        mesh=Path(r['mesh'])
        check(ROOT in mesh.resolve().parents)
        pin=r['seal']['mesh_sha256'] if which=='R189-Pile' else r['world']['sha']
        S.sha(mesh,pin)
        m=o.io.read_triangle_mesh(str(mesh))
        m.remove_unreferenced_vertices()
        T=np.array(r['original_to_official_colmap'])
        p=o.geometry.PointCloud()
        p.points=o.utility.Vector3dVector(apply(np.asarray(m.vertices),T))
        out[which]=dict(sha=S.sha(files[0]),n=len(p.points),official_p=r['precision'],official_r=r['recall'])
        return p,T
    p,t=cloud('R189-Pile')
    vol=o.visualization.read_selection_polygon_volume(str(BASE/(NAME+'.json')))
    truthcloud=o.io.read_point_cloud(str(BASE/(NAME+'.ply')))
    traj=BASE/(NAME+'_COLMAP_SfM.log')
    T0=A.trajectory_alignment(str(BASE/(NAME+'_mapping_reference.txt')),A.read_trajectory(str(traj)),A.read_trajectory(str(traj)),np.loadtxt(str(BASE/(NAME+'_trans.txt'))),NAME)
    print('NATIVE_REGISTRATION',flush=True)
    a=A.registration_vol_ds(p,truthcloud,T0,vol,TAU,TAU*80,20)
    b=A.registration_vol_ds(p,truthcloud,a.transformation,vol,TAU/2,TAU*20,20)
    c=A.registration_unif(p,truthcloud,b.transformation,vol,TAU*2,20)
    C=np.asarray(c.transformation).copy()
    del a,b,c
    out['icp']=C.tolist()
    back=np.linalg.inv(C@t)
    out['back']=back.tolist()
    gt=vol.crop_point_cloud(truthcloud).voxel_down_sample(TAU/2)
    del truthcloud
    labels,edges=group(np.asarray(gt.points),back,meta)
    out['height_edges_world']=edges.tolist()
    S.save(dest/'alignment.json',out)
    for which in ('R189-Pile','R189-Pile-TSDF-post'):
        if which!='R189-Pile':
            p,t2=cloud(which)
            check(np.array_equal(t2,t))
        p.transform(C)
        pred=vol.crop_point_cloud(p).voxel_down_sample(TAU/2)
        grp,_=group(np.asarray(pred.points),back,meta,edges)
        del p
        prec=stats(grp,np.asarray(pred.compute_point_cloud_distance(gt)))
        rec=stats(labels,np.asarray(gt.compute_point_cloud_distance(pred)))
        out[which].update(precision=prec,recall=rec)
        for k,r in prec.items():
            print('ZONE',which,k,r['n'],r['good'],r['bad'],r['far'],round(r['pct'] or 0,4),round(rec[k]['pct'] or 0,4),flush=True)
        S.save(dest/(which+'.json'),out[which])
        del pred,grp
        gc.collect()
    S.save(dest/'zones.json',out)
    print('ZONES_OK',dest,S.sha(dest/'zones.json'),flush=True)

if __name__=='__main__':
    main()
