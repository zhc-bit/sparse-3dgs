"""Replay archived clips on a separate three-camera diagnostic. No two-view use.

Disjoint peripheral pose-fit, pose-check and central target landmarks. Test
measured support, target triangulation, order reversal and stationary controls.
Never use camera commands to recover generated motion.
"""
import argparse
import hashlib
from pathlib import Path
import time
import cv2
import numpy as np

from e1 import readout
from e1.io import load_npz, read_json, sha, write_json
from .r6_two_view import checked, load_camera, save, SCANS

SEEDS=(101,137)
MOTIONS=('positive','negative','stationary')
ORDERS=('ordered','synchronous_reverse','image_mismatch','repeat_generated_first')


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load(r3,n):
    site=r3/f'e2/scan{n}/input'
    camera=load_camera(site,n,25)
    full=cv2.imdecode(np.fromfile(checked(site/'images/000025.png'),dtype=np.uint8),cv2.IMREAD_COLOR)
    img=cv2.cvtColor(cv2.resize(full,(256,256),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    directory=r3/f'inputs/scan{n}'
    rec=read_json(checked(directory/'inputs.json'))['views']['25']
    path=checked(directory/rec['file'])
    if sha(path)!=rec['sha256']:
        raise ValueError('Input archive digest mismatch')
    f=load_npz(path)
    for k in ['K','E']:
        np.testing.assert_allclose(f['w2c' if k=='E' else 'K'],camera[k],atol=1e-4)
    uv=f['anchor_uv'];xyz=f['anchor_xyz_world_m']@camera['E'][:3,:3].T+camera['E'][:3,3]
    support=f['anchor_sides'].any(1)&np.isfinite(xyz).all(1)&(xyz[:,2]>0)&readout._inside(uv,(256,256))
    radius=abs(uv-127.5).max(1)
    rng=np.random.default_rng(601)
    outer=rng.permutation(np.flatnonzero(support&(radius>74)))[:384]
    central=rng.permutation(np.flatnonzero(support&(radius<=60)))[:192]
    if not len(outer) or not len(central):
        raise ValueError('No measured independent anchor set')
    idx=np.r_[outer,central]
    return dict(K=camera['K'],ref=camera['im'],uv=uv[idx],xyz=xyz[idx],row=idx,
                hold=np.arange(len(outer))%3==0,n=len(outer),source=sha(path),rgb=digest(img))


def clip(base,n,seed,motion,cam):
    d=checked(base/f'scan{n}/official/seed{seed}/{motion}')
    rec=read_json(checked(d/'complete.json'));cfg=rec['identity']
    if (cfg['reference'],cfg['entry'],cfg['seed'],cfg['motion'],cfg['reference_sha256'])!=(f'scan{n}','official',seed,motion,cam['rgb']):
        raise ValueError('Clip identity differs')
    if sha(checked(d/'generated.json'))!=rec['generated'] or sha(checked(d/'metrics.json'))!=rec['metrics']:
        raise ValueError('Clip metadata changed')
    g=read_json(d/'generated.json')
    if Path(g['folder']).name!=g['folder']:
        raise ValueError('Unexpected clip folder')
    c=checked(d/g['folder'])
    for key,name in [('generation_sha256','generation.json'),('conditioned_sha256','conditioned.npz'),('caption_sha256','conditioning.json')]:
        if sha(checked(c/name))!=g[key]:
            raise ValueError('Source mismatch '+name)
    note=read_json(c/'generation.json')
    rgb=[]
    for i in range(16):
        bgr=cv2.imdecode(np.fromfile(checked(c/f'frames/{i:03}.png'),dtype=np.uint8),cv2.IMREAD_COLOR)
        rgb.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    if (note['status']!='complete' or digest(np.stack(rgb))!=note['frames_sha256'] or
            note['frames_sha256']!=read_json(d/'metrics.json')['frame_digest']):
        raise ValueError('Frame integrity mismatch')
    return [cv2.cvtColor(i,cv2.COLOR_RGB2GRAY) for i in rgb],dict(receipt=sha(d/'complete.json'),frames=note['frames_sha256'])


def fit(cam,traces):
    n=cam['n'];K=cam['K'];xyz=cam['xyz'][:n]
    poses=np.full((len(traces),4,4),np.nan)
    noise=np.full(len(traces),np.inf)
    checks=[]
    for t,obs in enumerate(traces):
        cv2.setRNGSeed(601)
        pose,detail=readout._camera(K,xyz,obs[:n],cam['hold'],(256,256))
        checks.append(detail)
        if pose is not None:
            poses[t]=pose
            noise[t]=detail['held_p90_px']
    poses[0]=np.eye(4);noise[0]=0.
    return poses,noise,checks


def evaluate(cam,traces,poses,noise,order):
    # Preserve an exact reference observation at t=0. Simultaneous
    # reversal permutes all other paired observations, not the reference.
    p=np.arange(1,len(poses));q=p.copy()
    if order=='synchronous_reverse':
        p=p[::-1];q=q[::-1]
    elif order=='image_mismatch':
        q=q[::-1]
    elif order=='repeat_generated_first':
        q=np.ones_like(p)
    X=cam['xyz'][cam['n']:]
    target=traces[np.r_[0,q],cam['n']:]
    e=poses[np.r_[0,p]];s=noise[np.r_[0,p]]
    valid=np.isfinite(e).all((1,2))
    tracked=np.isfinite(target).all(2)
    joint=tracked&valid[:,None]
    result=np.full_like(X,np.nan)
    failures={}
    for i in range(len(X)):
        detail={}
        point=readout._triangulate(cam['K'],e,target[:,i],0,s,detail)
        if point is not None:
            result[i]=point[0]
        reason=detail['reason']
        failures[reason]=failures.get(reason,0)+1
    good=np.isfinite(result).all(1)
    err=np.linalg.norm(result-X,axis=1)*1000
    shift=-(e[valid,:3,:3].transpose(0,2,1)@e[valid,:3,3,None])[...,0]
    return dict(frames=len(p),pose=int(valid[1:].sum()),anchor_targets=len(X),
                max_estimated_translation_mm=float(1000*np.linalg.norm(shift,axis=1).max()),
                tracked3=int((tracked[1:].sum(0)>=3).sum()),joint3=int((joint[1:].sum(0)>=3).sum()),
                solved=int(good.sum()),agrees5=int((err<=5).sum()),error20=int((err>20).sum()),
                median_error_mm=float(np.median(err[good])) if good.any() else None,reason=failures),result


def unit(cam,d,ident,frames=None,ideal=None):
    d.mkdir(exist_ok=True,parents=True)
    if (d/'result.json').exists():
        rec=read_json(d/'result.json')
        if rec['identity']!=ident or rec['npz']!=sha(d/'traces.npz'):
            raise ValueError('Existing replay changed')
        return rec['reports']
    start=time.monotonic()
    if ideal is None:
        traces=readout._tracks([cam['ref']]+frames,0,cam['uv'])
    else:
        traces=[cam['uv']]
        for pose in ideal:
            uv,z=readout._project(cam['xyz'],pose,cam['K'])
            uv[(z<=0)|~readout._inside(uv,(256,256))]=np.nan
            traces.append(uv)
        traces=np.stack(traces)
    poses,noise,checks=fit(cam,traces)
    arrays=dict(traces=traces,poses=poses,noise=noise,row=cam['row'],hold=cam['hold'],xyz=cam['xyz'])
    reports={}
    for tag in ORDERS:
        reports[tag],arrays[tag]=evaluate(cam,traces,poses,noise,tag)
    np.testing.assert_allclose(arrays['ordered'],arrays['synchronous_reverse'],equal_nan=True,rtol=1.e-7,atol=1.e-8)
    save(d/'traces.npz',**arrays)
    write_json(d/'result.json',dict(identity=ident,npz=sha(d/'traces.npz'),reports=reports,
               seconds=time.monotonic()-start,pose_checks=checks,equivalent_reversal=True))
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['r3','out','interface']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    for x in [a.r3,a.interface,a.out]:checked(x)
    if any(x.resolve() in a.out.resolve().parents or x.resolve()==a.out.resolve() for x in [a.r3,a.interface]):
        p.error('Use an independent directory')
    a.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    proto=dict(seeds=list(SEEDS),scenes=list(SCANS),motions=list(MOTIONS),orders=list(ORDERS),script=sha(__file__),
               readout=sha(readout.__file__),source='previous three-input CamI2V, separate from R0/R1',
               outer_radius_gt=74,central_radius_le=60,seed=601,limit_per_scene_s=240)
    if (a.out/'protocol.json').exists() and read_json(a.out/'protocol.json')!=proto:
        raise ValueError('Protocol changed')
    write_json(a.out/'protocol.json',proto)
    rows={};hashes={}
    for n in SCANS:
        t0=time.monotonic()
        cam=load(a.r3,n)
        info=dict(protocol=sha(a.out/'protocol.json'),scene=n,source=cam['source'],reference=cam['rgb'])
        for kind in ['ideal_translation','ideal_rotation','repeat_real','warped_rotation']:
            flag=kind=='ideal_translation'
            e=np.tile(np.eye(4),(16,1,1))
            frames=[]
            for t,u in enumerate(np.linspace(0,1,16)):
                if flag:e[t,0,3]=-.10*u
                elif kind!='repeat_real':e[t,:3,:3]=cv2.Rodrigues(np.array([0.,.07*u,0.]))[0]
                h=cam['K']@e[t,:3,:3]@np.linalg.inv(cam['K'])
                frames.append(cv2.warpPerspective(cam['ref'],h,(256,256)))
            tag=f'scan{n}/{kind}'
            rows[tag]=unit(cam,a.out/tag,dict(info,kind=kind),frames,e if kind.startswith('ideal') else None)
            hashes[tag]=sha(a.out/tag/'result.json')
        for seed in SEEDS:
            for motion in MOTIONS:
                frames,meta=clip(a.interface,n,seed,motion,cam)
                tag=f'scan{n}/seed{seed}/{motion}'
                rows[tag]=unit(cam,a.out/tag,dict(info,seed=seed,motion=motion,clip=meta),frames)
                hashes[tag]=sha(a.out/tag/'result.json')
                r=rows[tag]['ordered']
                print(tag,[r[k] for k in ['pose','tracked3','joint3','solved','agrees5','error20']],flush=True)
        if time.monotonic()-t0>proto['limit_per_scene_s']:
            raise TimeoutError('Scene wall limit exceeded')
    totals={}
    for kind in [*MOTIONS,'ideal_translation','ideal_rotation','repeat_real','warped_rotation']:
        totals[kind]={}
        for order in ORDERS:
            subset=[r[order] for k,r in rows.items() if k.split('/')[-1]==kind]
            totals[kind][order]={k:sum(s[k] for s in subset) for k in
                ['frames','pose','anchor_targets','tracked3','joint3','solved','agrees5','error20']}
        print('TOTAL',kind,totals[kind]['ordered'],flush=True)
    write_json(a.out/'summary.json',dict(rows=rows,totals=totals,unit_hashes=hashes,
        scope='Disjoint central measured targets and peripheral pose anchors. Agreement with input triangulation is not independent truth. No geometry write or new sampling.',
        negative='Archived stationary clips are not assumed stationary in recovered pose. Warped rotation is RGB control only.',
        reversal='Order of paired evidence reversed jointly, reference fixed, exact triangulation equality checked. Tracking itself is run once.'))


if __name__=='__main__':
    main()

