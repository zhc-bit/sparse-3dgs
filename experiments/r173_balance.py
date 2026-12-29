"""Inspect several calibrated right-wall views and export one continuous, asymmetric orbit.
Always render both the SH3 field and the original display mesh at each shared pose.
The previous camera pivot, field of view and radius stay fixed throughout.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).absolute()
TURN='dd6a276ab2e96d39c45d5d0e7b5c4c456b13e37842716cc0fb7c5ec64ecbeba6'
PHASE='8a8438619e43a341cf3c9a9e9809464216fc26052298699f6ea785b5cdf1d4b2'
REEL='e6b106fbac415d5a9ea15dc4f3deb9cc97a16f40105df5032826d3cf3a7d5b99'
import re
TAG=sys.argv[sys.argv.index('--clip')+1] if '--clip' in sys.argv else 'v100wideturne86p0'
def parse(tag):
    m=re.fullmatch(r'v100wideturne(78|82|86|90|94)(p0|m6|p6|m12|p12)',tag)
    need(m is not None,'unregistered camera')
    return int(m[1]),int(m[2][1:])*(1 if m[2][0]=='p' else -1)
ID='scan24-p1-'+TAG

def need(q,why):
    if not q:
        raise ValueError(why)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(j,key,pin):
    p=Path(os.environ[key])
    need(j in p.parents and p.resolve()==p and sha(p)==pin,key)
    m=ModuleType(key.lower())
    m.__file__=str(p)
    exec(compile(p.read_bytes(),str(p),'exec'),vars(m))
    return m

END,PITCH=parse(TAG)

def check_old(j):
    p=j/'out'/'video-v100'/'scan24-p1-v100wideturnc'
    need(p.resolve()==p,'parent path')
    def fetch(name):
        r=p/name
        need(r.resolve()==r and r.is_file(),'parent file')
        return json.loads(r.read_bytes())
    old=fetch('cameras/local.json')
    record=fetch('deliver/manifest.json')
    need(record['curve_sha256']==sha(p/'cameras/local.json') and
         record['decoder_check']==sha(p/'deliver/verified.json') and
         fetch('deliver/v100.json')['manifest']==sha(p/'deliver/manifest.json') and
         fetch('deliver/turn_validation.json')['turn']==old['script']==TURN,'original turn')
    return old,record['curve_sha256']

def validate(q,old,pin):
    need(q['script']==TURN and q['bound_script']==sha(HERE) and q['parent_curve']==pin
         and q['stop_frame']==END and q['source_order']==[28,25,22,25,28],'bound signature')
    for k in ['camera','angle','margin','sweep','lift','zoom','anchor','radius_m','pivot_m']:
        np.testing.assert_allclose(q[k],old[k],atol=1e-10,rtol=0)
    frames=q['frames']
    need(len(frames)==240 and q['angle']==35,'frame count')
    d=np.asarray([f['degrees'] for f in frames])
    need(np.all(np.diff(d[:121])>0) and np.all(np.diff(d[120:])<0)
         and 12<d[120]<34 and abs(d[0]+35)<1e-6 and q['end_pitch']==PITCH,'angle')
    np.testing.assert_allclose(frames[0]['E'],old['frames'][0]['E'],atol=1.e-10,rtol=0)
    ref=old['frames'][END]
    np.testing.assert_allclose(frames[120]['E'],tilt(ref,old,PITCH)['E'],atol=1.e-10,rtol=0)
    np.testing.assert_allclose([f['E'] for f in frames[1:120]],
                               [f['E'] for f in frames[:120:-1]],atol=1e-12,rtol=0)
    print('ANGLE_BOUNDS',d.min(),d.max(),q['radius_m'],flush=True)

def tilt(frame,old,degrees):
    # Rigidly rotate the original camera about an axis through the model centre
    # parallel to this camera's horizontal sensor axis. Preserve pivot projection.
    if not degrees:
        return dict(frame)
    from scipy.spatial.transform import Rotation
    e=np.asarray(frame['E'])
    p=np.asarray(old['pivot_m'])
    c=np.asarray(frame['C'])
    r=Rotation.from_euler('x',degrees,degrees=True).as_matrix()@e[:3,:3]
    v=r.T@(e[:3,:3]@(p-c))
    m=np.eye(4)
    m[:3,:3]=r
    m[:3,3]=-r@(p-v)
    need(abs(np.linalg.norm(v)-old['radius_m'])<1e-10,'orbit')
    central=p-np.asarray(old['frames'][60]['C'])
    angle=np.rad2deg(np.arccos(np.clip(v@central/old['radius_m']**2,-1,1)))
    return dict(frame,C=(p-v).tolist(),E=m.tolist(),degrees=float(angle))

def look(V,renderer,out,old):
    cv=V.cv2
    records=[]
    path=out/'review'
    for direction in [0,-6,6,-12,12]:
        strips=[]
        for idx in [78,82,86,90,94]:
            frame=tilt(old['frames'][idx],old,direction)
            rgb,mesh,stat,alpha,z=renderer.frame(np.asarray(frame['K']),np.asarray(frame['E']))
            x=np.where((mesh<235).all(2))
            box=[int(x[1].min()),int(x[0].min()),int(x[1].max()),int(x[0].max())]
            margin=min(*box[:2],1599-box[2],1199-box[3])
            row=np.hstack([rgb,mesh])
            sig=V.image(path/f'pose{idx}_{direction}.png',row)
            # Inspection thumbnails only. Originals above include the full frame.
            crop=np.hstack([rgb[0:1200,760:1560],mesh[0:1200,760:1560]])
            thumb=cv.resize(crop,(528,396),interpolation=cv.INTER_AREA)
            label=np.full((32,528,3),32,dtype='u1')
            cv.putText(label,f'{idx}  pitch {direction:+}   d {frame["degrees"]:.1f}  pad {margin}',
                       (9,22),0,.58,(255,255,255),1,cv.LINE_AA)
            strips.append(np.vstack([label,thumb]))
            records.append(dict(i=idx,pitch=direction,frame=frame,pair=sig,bounds=box,margin=margin))
        V.image(path/f'options{direction}.png',np.vstack(strips))
    V.save(path/'choices.json',dict(program=sha(HERE),poses=records))
    print('POSE_INSPECTION',len(records),flush=True)

def bounded_turn(t,old,pin):
    # Keep the parent's original frustum fit and projection functions. Only change
    # the sampling parameter within its frame loop, never its fitting stations.
    import inspect
    code=inspect.getsource(t.turn)
    oldline='t=-np.cos(2*np.pi*i/240.)'
    newline='t=-1.+(1.-np.cos(2*np.pi*i/240.))*(1.-np.cos(2*np.pi*END/240.))*.5'
    need(code.count(oldline)==1,'turn sampling')
    scope=dict(vars(t),END=END)
    exec(compile(code.replace(oldline,newline),t.__file__,'exec'),scope)
    def generate(*args):
        q=scope['turn'](*args)
        limit=-np.cos(2*np.pi*END/240.)
        def orient(f):
            x=np.clip((-1.+(1.-np.cos(2*np.pi*f['frame']/240.))*(1.+limit)*.5)/limit,0.,1.)
            return tilt(f,old,PITCH*x*x*(3-2*x))
        q['frames']=[orient(f) for f in q['frames']]
        q.update(end_pitch=PITCH,bound_script=sha(HERE),parent_curve=pin,stop_frame=END,
                 framing='asymmetric calibrated orbit with pitch; source_order names calibration controls')
        validate(q,old,pin)
        return q
    return generate

def main():
    j=Path(os.environ['J'])
    need(j.parent.name=='VRLab' and Path('/XYAIFS00/HOME') in j.parents and j.resolve()==j and
         j in HERE.parents and HERE.resolve()==HERE and __debug__,'scope')
    old,pin=check_old(j)
    out=j/'out'/'video-v100'/ID
    need(out.resolve()==out,'clip path')
    t=load(j,'TURN',TURN)
    ph=load(j,'PHASE',PHASE)
    if sys.argv[1] in ('pack','check'):
        reel=load(j,'TURNREEL',REEL)
        curve=json.loads((out/'cameras/local.json').read_bytes())
        validate(curve,old,pin)
        need(json.loads((out/'deliver/turn_validation.json').read_bytes())['script']==sha(HERE),'validation')
        reel.main(['make' if sys.argv[1]=='pack' else 'verify','--clip',str(out),'--out',str(j/'out/reels'/TAG.removeprefix('v100wide'))])
        return
    need(sys.argv[1] in ('preview','render','verify') and sys.argv[sys.argv.index('--clip')+1]==TAG
         and sys.argv[sys.argv.index('--scan')+1]=='24' and sys.argv[sys.argv.index('--trial')+1]=='p1','clip')
    show=t.display
    def display(h,c,base,b,a,d,opt):
        need(d==out,'output')
        b.runtime=dict(b.runtime,angular_limit=dict(script=sha(HERE),stop_frame=END,parent_curve=pin))
        if a.phase=='preview' and TAG=='v100wideturne86p0':
            orig=b.video.preview
            def preview(renderer,*rest):
                orig(renderer,*rest)
                look(b.video,renderer,out,old)
            with patch.object(b.video,'preview',preview):
                return show(h,c,base,b,a,d,opt)
        if a.phase=='preview':
            return show(h,c,base,b,a,d,opt)
        curve=b.video.read(d/'cameras/local.json')
        validate(curve,old,pin)
        verify,source=ph.validator(b.video.codec)
        with patch.object(b.video.codec,'verify',verify):
            show(h,c,base,b,a,d,opt)
        b.video.save(d/'deliver/turn_validation.json',dict(script=sha(HERE),validator=source,
            codec=ph.CODEC,phase=PHASE,turn=TURN,curve=b.video.sig(curve),matched=[60,180],
            extremes=[0,120],decoded=sha(d/'deliver/verified.json'),stop_frame=END,parent_curve=pin))
    with patch.object(t,'turn',bounded_turn(t,old,pin)),patch.object(t,'display',display):
        t.main()

if __name__=='__main__':
    main()
