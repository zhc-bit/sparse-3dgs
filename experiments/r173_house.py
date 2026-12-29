"""Wide, white-background presentation of a frozen Pile scene.
Uses the unmodified median mesh and SH3 field. Source alpha is used only
for a single, fixed 3D visibility selection for display after verification.
Never writes a replacement field or a mesh. Never loads test masks.
Export FILM as for r173_vfilm. Use a new v100wide* clip and --zoom 1.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import hashlib
import math
import os
import sys
import numpy as np

HERE = Path(__file__).absolute()
FILM = '5fee2ce7875ce5d9e6773a3ab7d80944f1117db690e64fa165bb6262760be153'
W,H = 1600,1200


def need(q,why):
    if not q:
        raise ValueError(str(why))


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def digest(mask):
    return hashlib.sha256(np.ascontiguousarray(mask,dtype='u1')).hexdigest()


def select(xyz,bank,labels):
    """One fixed set in world space. Require a positive source vote and
    no in-frame rejection beyond the declared silhouette tolerance."""
    need(np.isfinite(xyz).all() and xyz.shape[1]==3,'nonfinite xyz')
    keep = np.zeros(len(xyz),bool)
    votes = np.zeros(len(xyz),np.uint8)
    rejects = np.zeros(len(xyz),np.uint8)
    for start in range(0,len(xyz),131072):
        ids = slice(start,start+131072)
        block = xyz[ids]
        for n,(strict,wide) in labels.items():
            k,e = bank[n]
            local = block@e[:3,:3].T+e[:3,3]
            p = local@k.T
            ij = np.rint(p[:,:2]/np.maximum(p[:,2:],.001)).astype('int32')
            x,y = ij.T
            ok = (x>=0)&(y>=0)&(x<W)&(y<H)&(local[:,2]>.01)
            votes[ids][ok] += strict[y[ok],x[ok]]
            rejects[ids][ok] += ~wide[y[ok],x[ok]]
    keep[:] = (votes>0)&(rejects==0)
    return keep,dict(total=len(keep),kept=int(keep.sum()),id_sha256=digest(keep),
                     support=np.bincount(votes[keep],minlength=4).tolist())


def unit(x):
    n = np.linalg.norm(x)
    need(n>1.e-8,'degenerate frame')
    return x/n


def path_for(bank,view,target,angle,zoom,cloud,opt):
    """Fit a single radius for the entire sweep. Principal point, focal
    length and image size are constant. No 2D image-space animation."""
    need(zoom==1 and 4<=angle<=8 and 0<=opt.sweep<=.09 and .025<=opt.margin<=.17,'camera')
    K,E = bank[view]
    k=K.copy()
    k[0,2],k[1,2]=(W-1)/2,(H-1)/2
    c0=-E[:3,:3].T@E[:3,3]
    forward=unit(target-c0)
    right=unit(np.cross(forward,unit(-sum(bank[i][1][1,:3] for i in (22,25,28)))))
    down=unit(np.cross(forward,right))
    R=np.stack([right,down,forward])
    xyz=np.asarray(cloud,dtype='f8')
    need(len(xyz)>100 and np.isfinite(xyz).all(),'framing points')
    box=(xyz-target)@R.T
    mid=np.quantile(box,[.003,.997],axis=0).mean(axis=0)
    p=target+mid@R
    # The extrema here affect framing only. No triangles are removed for framing.
    sample=xyz[::max(1,len(xyz)//65000)]
    def axes(s):
        theta=math.radians(angle*s)
        x=math.cos(theta)*right+math.sin(theta)*forward
        z=math.cos(theta)*forward-math.sin(theta)*right
        pan=math.atan(opt.sweep*W/k[0,0])*s
        cp,sp=math.cos(pan),math.sin(pan)
        rot=np.stack([cp*x-sp*z,down,sp*x+cp*z])
        return z,rot,np.array([-sp,0.,cp])
    bx=(.5-opt.margin)*W/k[0,0]
    by=(.5-opt.margin)*H/k[1,1]
    planes=np.array([[1,0,-bx],[-1,0,-bx],[0,1,-by],[0,-1,-by]])
    def radius(p):
        lo=.03
        for s in np.linspace(-1,1,13):
            _,rot,r=axes(s)
            denom=-planes@r
            need(denom.min()>0,'pan exceeds framing budget')
            bound=((sample-p)@rot.T@planes.T)/denom
            lo=max(lo,float(np.quantile(bound,.9995,axis=0).max()))
        return lo
    # Centre the two endpoint silhouettes as a pair, without per-frame tracking.
    for _ in range(3):
        depth=radius(p)
        boxes=[]
        for s in (-1.,0.,1.):
            z,rot,_=axes(s)
            v=(sample-p+z*depth)@rot.T
            xy=v[:,:2]/v[:,2:].clip(.01)
            boxes.append(np.quantile(xy,[.0005,.9995],axis=0))
        adj=(np.min(np.array(boxes)[:,0],axis=0)+np.max(np.array(boxes)[:,1],axis=0))*.5
        p+=depth*adj@R[:2,:]
    d=radius(p)
    frames=[]
    for i in range(241):
        s=math.sin(2*math.pi*i/240)
        z,rot,_=axes(s)
        c=p-d*z
        e=np.eye(4)
        e[:3,:3]=rot
        e[:3,3]=-rot@c
        need(abs(np.linalg.det(rot)-1)<1.e-9 and abs(np.linalg.norm(c-p)-d)<1.e-9,'pose')
        frames.append(dict(frame=i,time=[i,30],degrees=angle*s,K=k.tolist(),E=e.tolist(),
                           C=c.tolist(),size=[W,H]))
    np.testing.assert_allclose(frames[0]['E'],frames[-1]['E'],atol=1.e-12,rtol=0)
    return dict(axis=(-down).tolist(),pivot_m=p.tolist(),radius_m=d,reference_m=float(np.linalg.norm(target-c0)),
                camera=view,zoom=zoom,angle=angle,frames=frames[:-1],closure_test=frames[-1],
                framing='global fixed radius around visible object',sweep=opt.sweep,margin=opt.margin,
                anchor=target.tolist(),script=sha(HERE))


def display(base,b,a,out,opt):
    V=b.video
    recipe=dict(program=sha(HERE),source=FILM,margin=opt.margin,sweep=opt.sweep,
                alpha_threshold=128,tolerance_px=opt.tolerance,background='white',
                note='Post-seal display-only source silhouette selection. No score or model changes.')
    b.runtime=dict(b.runtime,wide_display=recipe)
    assets={}
    inventory=V.inventory
    def register(j,args):
        info,bank,photos,median=inventory(j,args)
        info=dict(info,wide_display=recipe)
        assets.update(bank=bank,median=median)
        return info,bank,photos,median
    def framing_data():
        if 'cloud' in assets:
            return
        from experiments import r7_mesh,r32_fit
        m=assets['median']
        x,f=r7_mesh.merge(r32_fit.grid(m,m['z']))
        labels={}
        imgs={}
        cv=V.cv2
        for n in (22,25,28):
            fn=V.checked(b.j,b.j/f'data/small_overlap/scan{a.scan}/images/{n:04d}.png')
            raw=V.pixels(fn,cv.IMREAD_UNCHANGED)
            need(raw.shape==(1162,1554,4) and raw.dtype==np.uint8,'missing source alpha')
            q=cv.resize(raw[:,:,3],(W,H),interpolation=cv.INTER_LINEAR)>=128
            width=2*opt.tolerance+1
            pad=cv.dilate(q.astype('u1'),np.ones((width,width),'u1')).astype(bool)
            labels[n]=(q,pad)
            imgs[str(n)]=dict(sha256=sha(fn),count=int(q.sum()),support=digest(q))
        selected,vm=select(x,assets['bank'],labels)
        visible=selected[f].all(1)
        need(0<visible.sum()<len(f),'triangle selection')
        show=f[visible]
        assets.update(labels=labels,faces=show,cloud=x[np.unique(show)],nv=len(x),nf=len(f),
                      description=dict(recipe=recipe,sources=imgs,vertices=vm,
                        triangles=dict(total=len(f),kept=len(show),id_sha256=digest(visible))))
    def camera(bank,view,target,angle,zoom):
        framing_data()
        return path_for(bank,view,target,angle,zoom,assets['cloud'],opt)

    class WhiteRenderer(V.Renderer):
        def __init__(self,*args):
            super().__init__(*args)
            # Base validation already checked every vertex and face against surface.ply.
            framing_data()
            need((len(self.X),len(self.F))==(assets['nv'],assets['nf']),'mesh source changed')
            self.F=self.T(assets['faces'],self.torch.int32)
            geo=self.obj.geo
            keep,gm=select(geo['xyz'].cpu().numpy(),assets['bank'],assets['labels'])
            need(0<gm['kept']<gm['total'],'surfel selection')
            ids=self.T(np.flatnonzero(keep),self.torch.long)
            # Compute direction-dependent colours with the original compressed rows.
            # Reuse all surviving attributes in original order and precision.
            obj=self.obj
            shown=NS(geo={key:t.index_select(0,ids) for key,t in geo.items()},
                     run=lambda c:obj.run(c).index_select(0,ids))
            raw=self.row.rays
            def white(item,k,e,h,w):
                if item is obj:
                    return raw(item,k,e,h,w)
                need(item is shown,'unrecognised field')
                ray=raw(shown,k,e,h,w)
                return dict(ray,rgb=ray['rgb']+(1-ray['alpha']).unsqueeze(-1))
            self.shown=shown
            self.row=NS(rays=white)
            self.build=dict(self.build,foreground=dict(assets['description'],gaussians=gm))
            print('DISPLAY_IDS',gm['kept'],len(self.F),flush=True)

        def frame(self,k,e):
            # replay() still reads the original unfiltered model on all three sources.
            with patch.object(self,'obj',self.shown):
                rgb,clay,stat,alpha,depth=super().frame(k,e)
            # Foreground intensities are strictly <=235, untouched by this background switch.
            clay[clay==250]=255
            return rgb,clay,stat,alpha,depth

    with patch.object(V,'inventory',register),patch.object(V,'trajectory',camera),patch.object(V,'Renderer',WhiteRenderer):
        base(b,a,out)
    if a.phase=='preview':
        curve=V.read(out/'cameras/local.json')
        print('RADIUS',curve['radius_m'],curve['reference_m'],flush=True)


def main():
    parser=ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--margin',type=float,default=.055)
    parser.add_argument('--sweep',type=float,default=.038)
    parser.add_argument('--tolerance',type=int,choices=range(0,13),default=4)
    opt,tail=parser.parse_known_args()
    v=Path(os.environ['V'])
    j=Path(os.environ['J'])
    f=Path(os.environ['FILM'])
    need(__debug__ and v.is_absolute() and v.resolve()==v and v.name=='VRLab' and j.parent==v and
         j.resolve()==j and all(j in p.parents and p.resolve()==p for p in [HERE,f]) and sha(f)==FILM,'path or version')
    mod=ModuleType('vfilm')
    mod.__file__=str(f)
    exec(compile(f.read_bytes(),str(f),'exec'),vars(mod))
    a=mod.options(tail)
    need(a.phase in ('preview','render','verify') and a.clip.startswith('v100wide') and
         a.zoom==1 and a.pixel is not None and a.view is not None,'specify wide clip, pixel, zoom 1 and view')
    base=mod.display
    with patch.object(mod,'display',lambda b,a,out:display(base,b,a,out,opt)),patch.object(sys,'argv',[str(HERE),*tail]):
        mod.main()


if __name__=='__main__':
    main()
