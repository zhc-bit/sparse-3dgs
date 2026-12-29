"""Display-only rejection of isolated fragments on a frozen r173_house turn.
Geometry, medians, RGB, opacity and SH coefficients are never refitted.
Uses no held-out images, per-frame threshold, inpainting, or retouching.
HOUSE points to the checked wide renderer. --base-clip identifies its
sibling clip (same Pile trial). Use a fresh --clip v100wideclean*.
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


def support(points,cell_mm,minimum):
    """Voxel components across source views; adjacent cells are 26-connected.
    Density is computed on original samples, not per-camera meshes."""
    from scipy import ndimage as nd
    q=np.floor(np.asarray(points,dtype='f8')*(1000./cell_mm)).astype('i8')
    shape=q.max(0)-q.min(0)+1
    need(min(shape)>0 and int(np.prod(shape.astype(object)))<80000000,'grid capacity')
    q-=q.min(0)
    keys=np.ravel_multi_index(q.T,shape)
    hist=np.bincount(keys,minlength=int(np.prod(shape))).reshape(shape)
    local=hist.clip(0,100).astype('i4')
    del hist
    for axis in range(3):
        nd.convolve1d(local,[1,1,1],axis=axis,mode='constant',output=local)
    occ=np.zeros(tuple(shape),bool)
    occ.flat[keys]=True
    occ &= local>=minimum
    del local
    labels,num=nd.label(occ,np.ones((3,3,3),'u1'))
    groups=labels.ravel()[keys]
    count=np.bincount(groups,minlength=num+1)
    order=np.argsort(-count[1:],kind='stable')+1
    need(num>0 and count[order[0]]>.75*len(points),'dominant component not established')
    kept=(groups==order[0])
    return kept,dict(shape=shape.tolist(),components=int(num),sparse=int(count[0]),
                     largest=count[order[:10]].tolist(),other=int((~kept).sum()-count[0]))


def distances(xyz,target,threshold):
    from scipy.spatial import cKDTree
    d=cKDTree(target).query(xyz,k=1,workers=1)[0]*1000.
    return d<=threshold,dict(quantiles_mm=np.round(np.quantile(d,[.5,.9,.95,.99,.999,1]),6).tolist(),
                              more_than_2mm=int((d>2).sum()),more_than_5mm=int((d>5).sum()))


def filtered(h,base,b,a,out,opt,flags):
    V=b.video
    need(a.clip.startswith('v100wideclean') and a.clip!=flags.base_clip,'use fresh clean clip')
    root=out.parent/f'scan{a.scan}-{a.trial}-{flags.base_clip}'
    need(root.resolve()==root and root.is_dir() and b.j in root.parents,'base folder')
    def get(p):
        path=V.checked(b.j,root/p)
        need(path.resolve()==path and root in path.parents,'bound source')
        return path
    original=V.read(get('deliver/manifest.json'))
    proof=V.read(get('deliver/verified.json'))
    path=get('cameras/local.json')
    curve=V.read(path)
    need(sha(path)==original['curve_sha256'] and sha(get('deliver/verified.json'))==original['decoder_check']
         and original['scan']==a.scan and curve['script']==HOUSE and
         V.sig(curve['frames'])==original['pose_list']==proof['cameras'] and
         curve['angle']==a.angle and curve['camera']==a.view and curve['zoom']==a.zoom and
         opt.sweep==curve['sweep'] and opt.margin==curve['margin'],'original turn')
    inventory=V.inventory
    select=h.select
    def same_model(j,args):
        info,bank,photos,median=inventory(j,args)
        need(info['verified']==original['verified_sha256'] and info['field']==original['field'] and
             info['files']['surface.ply']==original['mesh_sha256'] and
             info['files']['field.json']==original['field_sha256'],'changed model')
        state['median']=median
        return info,bank,photos,median
    state={}
    config=dict(script=sha(HERE),house=HOUSE,reference=flags.base_clip,poses=original['pose_list'],
                base_manifest=sha(get('deliver/manifest.json')),cell_mm=flags.cell_mm,
                near_mm=flags.near_mm,minimum=flags.minimum,criteria='26-connected dense voxels and nearest retained mesh vertex',
                scope='fixed 3D selection for presentation only, no geometric corrections')
    b.runtime=dict(b.runtime,display_cleanup=config)
    def clean(xyz,bank,labels):
        keep,meta=select(xyz,bank,labels)
        before=int(keep.sum())
        if 'surface' not in state:
            from experiments import r7_mesh,r32_fit
            m=state['median']
            x,f=r7_mesh.merge(r32_fit.grid(m,m['z']))
            need(np.array_equal(x,xyz),'median topology')
            src=np.unique(f[keep[f].all(1)])
            good,stats=support(x[src],flags.cell_mm,flags.minimum)
            selected=np.zeros_like(keep)
            selected[src[good]]=True
            valid=np.unique(f[selected[f].all(1)])
            keep[:]=False
            keep[valid]=True
            state['surface']=x[valid]
            stats.update(candidate_vertices=len(src),retained_vertices=len(valid))
            if len(src)>len(valid):
                stats.update(distances(x[src[~keep[src]]],x[valid],flags.near_mm)[1])
            label='VERTICES'
        else:
            ids=np.flatnonzero(keep)
            ok,stats=distances(xyz[ids],state['surface'],flags.near_mm)
            keep[ids[~ok]]=False
            label='SURFELS'
        after=int(keep.sum())
        need(.82*before<after<=before,'selection size')
        stats.update(before=before,after=after,removed=before-after)
        print('CLEAN',label,json.dumps(stats,sort_keys=True),flush=True)
        return keep,dict(total=len(keep),kept=after,id_sha256=sig(keep),before=meta,config=config,cleanup=stats)
    def original_camera(bank,view,target,angle,zoom,cloud,options):
        need(view==curve['camera'] and angle==curve['angle'] and zoom==curve['zoom'],'camera identity')
        return curve
    with patch.object(V,'inventory',same_model),patch.object(h,'select',clean),patch.object(h,'path_for',original_camera):
        h.display_original(base,b,a,out,opt)


def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--base-clip',default='v100widea',choices=['v100widea'])
    p.add_argument('--cell-mm',type=float,default=1.6)
    p.add_argument('--near-mm',type=float,default=1.25)
    p.add_argument('--minimum',type=int,default=12)
    flags,tail=p.parse_known_args()
    need(.9<=flags.cell_mm<=3 and .5<=flags.near_mm<=4 and 1<=flags.minimum<=60,'limits')
    j=Path(os.environ['J'])
    house=Path(os.environ['HOUSE'])
    need(j.parent.name=='VRLab' and j.resolve()==j and Path('/XYAIFS00/HOME') in j.parents and
         all(j in p.parents and p.resolve()==p for p in (house,HERE)) and sha(house)==HOUSE,'pins')
    h=ModuleType('wide')
    h.__file__=str(house)
    exec(compile(house.read_bytes(),str(house),'exec'),vars(h))
    h.display_original=h.display
    h.display=lambda *args:filtered(h,*args,flags)
    with patch.object(sys,'argv',[str(HERE),*tail]):
        h.main()


if __name__=='__main__':
    main()
