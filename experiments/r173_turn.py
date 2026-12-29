"""Calibrated front-corner return over the exact r173_clean selections.
Reference directions are taken from the three input calibrations only.
Use after a verified v100widecleana, export CLEAN, HOUSE and FILM.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).absolute()
HOUSE='2ec4deb0494b3de721632e66fa2ec6dceba9540f76d4bc51c4d87e6972f471f5'


def need(cond,message):
    if not cond:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sig(mask):
    return hashlib.sha256(np.ascontiguousarray(mask,dtype='u1')).hexdigest()


CLEAN='8f6101fce0699a31df2e2b7359d270cf498f73eb8cf8834139658401d027ee54'

def turn(bank,view,target,angle,zoom,cloud,options):
    """Smooth camera orbit through calibrated directions. Preserve the
    changing elevation and roll of the actual capture, relative to camera 25.
    The transverse image offsets are effected by physically aiming the camera.
    Use the same fixed radius, focal length and pivot throughout."""
    from scipy.spatial.transform import Rotation
    W,H=1600,1200
    k=bank[25][0].copy()
    k[0,2],k[1,2]=799.5,599.5
    ref=bank[25][1][:3,:3]
    need(12<=angle<=35 and view==25 and zoom==1 and .03<=options.margin<=.12
         and 0<=options.sweep<=.11 and .0<=options.lift<=.09,'turn limits')
    def offset(n):
        other=bank[n][1][:3,:3]
        rot=Rotation.from_matrix(other@ref.T).as_rotvec()
        # Solve the rotation fraction using the optical axis, not the full roll.
        axis=rot/np.linalg.norm(rot)
        q=1-(1-np.cos(np.radians(angle)))/(1-axis[2]**2)
        need(-1<q<1,'endpoint')
        return axis*np.arccos(q)
    a,b=offset(28),offset(22)
    def basis(t):
        tangent=(t*t-t)*.5*a+(t*t+t)*.5*b
        pose=Rotation.from_rotvec(tangent).as_matrix()@ref
        aim=np.array([t*options.sweep*W/k[0,0],options.lift*(2*t*t-1)*H/k[1,1],1.])
        aim/=np.linalg.norm(aim)
        fix=np.cross([0.,0.,1.],aim)
        rot=Rotation.from_rotvec(fix*np.arcsin(np.linalg.norm(fix))/max(np.linalg.norm(fix),1.e-12)).as_matrix()
        return pose[2],rot@pose,aim
    # Reproducible framing from a frozen set of retained vertices.
    xyz=np.asarray(cloud[::max(1,len(cloud)//67000)],dtype='f8')
    need(len(xyz)>300 and np.isfinite(xyz).all(),'cloud')
    p=np.quantile((xyz-target)@ref.T,[.001,.999],axis=0).mean(0)@ref+target
    xx=(.5-options.margin)*W/k[0,0]
    yy=(.5-options.margin)*H/k[1,1]
    planes=np.array([[1,0,-xx],[-1,0,-xx],[0,1,-yy],[0,-1,-yy]])
    stations=[basis(t) for t in np.linspace(-1,1,17)]
    def fit():
        dist=.05
        for direction,r,aim in stations:
            den=-planes@aim
            need(den.min()>0,'frustum')
            pts=(xyz-p)@r.T
            d=(pts@planes.T)/den
            dist=max(dist,float(np.quantile(d,.9999,axis=0).max()))
        return dist
    for _ in range(2):
        distance=fit()
        bounds=[]
        for direction,r,aim in stations[::4]:
            v=(xyz-p)@r.T+distance*aim
            bounds.append(np.quantile(v[:,:2]/v[:,2:], [.0001,.9999],axis=0))
        mid=(np.min(np.array(bounds)[:,0],axis=0)+np.max(np.array(bounds)[:,1],axis=0))*.5
        p=p+distance*mid@ref[:2]
    distance=fit()
    frames=[]
    for i in range(241):
        t=-np.cos(2*np.pi*i/240.)
        v,r,aim=basis(t)
        center=p-distance*v
        e=np.eye(4)
        e[:3,:3]=r
        e[:3,3]=-r@center
        need(abs(np.linalg.det(r)-1)<1e-9 and abs(np.linalg.norm(center-p)-distance)<1e-9,'rigid camera')
        deg=np.degrees(np.arccos(np.clip(v@ref[2],-1,1)))*np.sign(t)
        frames.append(dict(frame=i,time=[i,30],degrees=float(deg),K=k.tolist(),E=e.tolist(),
                           C=center.tolist(),size=[W,H]))
    np.testing.assert_allclose(frames[0]['E'],frames[-1]['E'],atol=1e-12,rtol=0)
    return dict(pivot_m=p.tolist(),radius_m=distance,reference_m=float(np.linalg.norm(target+
                bank[25][1][:3,:3].T@bank[25][1][:3,3])),camera=view,zoom=zoom,angle=angle,
                frames=frames[:-1],closure_test=frames[-1],framing='calibrated return via camera 25',
                source_order=[28,25,22,25,28],sweep=options.sweep,lift=options.lift,
                margin=options.margin,anchor=target.tolist(),script=sha(HERE),parent=HOUSE)


def take(args,saved):
    need(args.view==25 and args.pixel is not None and 0<=args.pixel[0]<1600 and 0<=args.pixel[1]<1200
         and args.zoom==1 and 12<=args.angle<=35,'calibrated shot')
    selected=dict(camera=args.view,pixel=list(args.pixel),angle=args.angle,zoom=args.zoom)
    if saved is not None:
        need(all(saved[k]==v for k,v in selected.items()),'changed shot')
    return selected

def display(h,c,base,b,a,out,opt):
    V=b.video
    old=out.parent/f'scan{a.scan}-{a.trial}-v100widecleana'
    need(old.resolve()==old and b.j in old.parents and old.is_dir(),'clean parent')
    src=V.read(V.checked(b.j,old/'deliver/manifest.json'))
    verified=V.checked(b.j,old/'deliver/verified.json')
    build=V.checked(b.j,old/'manifest/build.json')
    extra=V.checked(b.j,old/'deliver/v100.json')
    binding=V.read(extra)
    need(sha(verified)==src['decoder_check'] and binding['build']==sha(build) and
         binding['manifest']==sha(old/'deliver/manifest.json') and src['scan']==a.scan,'clean receipts')
    fg=V.read(build)['foreground']
    config=fg['vertices']['config']
    need(config['script']==CLEAN and config==fg['gaussians']['config'] and
         fg['recipe']['tolerance_px']==opt.tolerance,'selection')
    inv=V.inventory
    first=h.select
    memo={}
    def capture(j,args):
        info,bank,photos,m=inv(j,args)
        need(info['verified']==src['verified_sha256'] and info['field']==src['field'] and
             info['files']['surface.ply']==src['mesh_sha256'],'model identity')
        memo['m']=m
        return info,bank,photos,m
    def select(xyz,bank,labels):
        keep,before=first(xyz,bank,labels)
        if 'surface' not in memo:
            from experiments import r7_mesh,r32_fit
            m=memo['m']
            x,f=r7_mesh.merge(r32_fit.grid(m,m['z']))
            need(np.array_equal(x,xyz),'triangulation')
            index=np.unique(f[keep[f].all(1)])
            ok,_=c.support(x[index],config['cell_mm'],config['minimum'])
            keep[:]=False
            keep[index[ok]]=True
            valid=keep[f].all(1)
            need(sig(valid)==fg['triangles']['id_sha256'],'different faces')
            ids=np.unique(f[valid])
            keep[:]=False
            keep[ids]=True
            memo['surface']=x[ids]
            tag='vertices'
        else:
            ids=np.flatnonzero(keep)
            ok,_=c.distances(xyz[ids],memo['surface'],config['near_mm'])
            keep[ids[~ok]]=False
            tag='gaussians'
        need(sig(keep)==fg[tag]['id_sha256'] and before==fg[tag]['before'],'different '+tag)
        print('SAME_IDS',tag,int(keep.sum()),flush=True)
        return keep,fg[tag]
    meta=dict(program=sha(HERE),parent_receipt=sha(extra),order=[28,25,22,25,28],
              angle=a.angle,lift=opt.lift,margin=opt.margin,sweep=opt.sweep)
    b.runtime=dict(b.runtime,display_cleanup=config,calibrated_turn=meta)
    with patch.object(V,'inventory',capture),patch.object(h,'select',select),patch.object(h,'path_for',turn):
        h.display(base,b,a,out,opt)


def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--margin',type=float,default=.055)
    p.add_argument('--sweep',type=float,default=.066)
    p.add_argument('--lift',type=float,default=.032)
    p.add_argument('--tolerance',type=int,default=4)
    opt,tail=p.parse_known_args()
    j=Path(os.environ['J'])
    def load(key,pin):
        path=Path(os.environ[key])
        need(j in path.parents and path.resolve()==path and sha(path)==pin,key)
        m=ModuleType(key.lower())
        m.__file__=str(path)
        exec(compile(path.read_bytes(),str(path),'exec'),vars(m))
        return m
    need(j.parent.name=='VRLab' and Path('/XYAIFS00/HOME') in j.parents and j.resolve()==j
         and j in HERE.parents and HERE.resolve()==HERE,'path')
    h=load('HOUSE',HOUSE)
    c=load('CLEAN',CLEAN)
    mod=load('FILM',h.FILM)
    a=mod.options(tail)
    need(a.phase in ('preview','render','verify') and a.clip.startswith('v100wideturn'),'new turn clip')
    take(a,None)
    base=mod.display
    with patch.object(mod,'shot',take),patch.object(mod,'display',lambda b,a,out:display(h,c,base,b,a,out,opt)),patch.object(sys,'argv',[str(HERE),*tail]):
        mod.main()


if __name__=='__main__':
    main()
