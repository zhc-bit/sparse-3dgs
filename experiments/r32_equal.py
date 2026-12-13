"""32C. Export all Gaussian methods on identical calibrated native chart grids.
No image labels, scanner geometry or target cameras. Preserve the original exports separately.
"""
from .r32_fit import *
from .r32_formal import historical
from .r4_heldout_rgb import PIN,model_config,raster_self_check
from .r22_surfel import render as draw
import sys,subprocess
def official(n):
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    rec=historical(n);p=Path(rec['path']).parents[2]/'models'/rec['name']
    cfg=model_config(io.verified(p/'cfg_args',rec['config']));assert cfg.sh_degree==3 and not cfg.white_background
    raster_self_check(torch)
    model=GaussianModel(cfg.sh_degree)
    model.load_ply(str(io.verified(p/'point_cloud/iteration_7000/point_cloud.ply',rec['ckpt'])))
    x=model.get_xyz
    # Geometry channels are independent of appearance. Use a constant color for all methods.
    G=(x,model.get_rotation,model.get_scaling,x*0.+.5,model.get_opacity)
    assert G[2].shape==(len(x),2) and G[1].shape==(len(x),4)
    return G,rec
def resample(n,k,G,cameras,kind='depth'):
    zs=[];counts=[]
    for j,camera in enumerate(cameras):
        o=draw(camera,*G);z=o[kind];a=o['alpha']
        good=(a>=.5)&(z>.01)&z.isfinite()
        zs.append(torch.where(good,z,torch.zeros_like(z)))
        counts.append(dict(scan=n,arm=k,view=int(SOURCES[j]),gaussians=len(G[0]),mean=float(a.mean()),
            valid=int(good.sum()),pixels=z.numel(),median=float(z[good].median())))
    assert all(r['valid']>1000 for r in counts)
    return arr(torch.stack(zs)),counts
@torch.no_grad()
def equal(n,stage,source,items,lock,kind):
    precise();t=time.monotonic();d=out(n,stage)
    w=get(n,source,'full_std');sizes=w['z'].shape[-2:]
    cams=[calibration(k,e,*sizes) for k,e in zip(w['K'],w['E'])]
    rows=[];bank={};files={};native={}
    for key,s,arm in items:
        if s=='native':G,native=official(n)
        else:
            assert receipt(n,s)[2]==lock[s][str(n)]
            a,b,G=payload(n,s,arm)
            for f in ('K','E','ids','rgb'):np.testing.assert_array_equal(a[f],w[f])
            G=(*G[:3],G[0]*0.+.5,G[-1])
        z,counts=resample(n,key,G,cams,kind);rows.extend(counts)
        archive(d,files,key,z=z)
        bank[key]=r7_mesh.write_mesh(d/(key+'.ply'),grid(w,z))
        files[key+'.ply']=bank[key]['sha']
        table(d/'scope.csv',rows)
        print('REPLAY',n,key,len(G[0]),sum(c['valid'] for c in counts),bank[key]['faces'],round(time.monotonic()-t,1),flush=True)
        del G
    finish(n,stage,d,files,__file__,inputs=source,arms=items,bank=bank,kind=kind,lock=lock,
           historical=native,seconds=time.monotonic()-t)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--kind',default='depth',choices=['depth','expected']);p.add_argument('--items',required=True,nargs='+')
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    items=[v.split('/') for v in a.items];assert len(set(v[0] for v in items))==len(items)
    assert all(len(v)==3 and v[0].isalnum() and v[0]!='matcha' for v in items)
    lock={k:freeze(k,ns) for k in sorted({a.source}|{v[1] for v in items if v[1]!='native'})}
    for n in a.scan:equal(n,a.out,a.source,items,lock,a.kind)
