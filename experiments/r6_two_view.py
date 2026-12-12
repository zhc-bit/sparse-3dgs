"""R6G: 12 two-camera rebuilds. R1 uses a sparse triangulation warp, never a three-view asset.

Run freeze before score. The score process only reads frozen decisions and independent
input-camera depths. Counts are within-fold retrieval outcomes, not surface gains.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from e1.io import backproject, load_npz, project, read_json, sha, write_json
from .audit import read_depth
from .dtu import HASHES, SCANS, VIEWS

ROOT = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
POLICY = dict(cameras=list(VIEWS), scans=list(SCANS), seed=601, n_slots=4, n_grid=900,
              pitch_px=8, win_radius_px=4., cycle_px=1.5, min_angle_deg=1.,
              min_ncc=.75, min_margin=.055, min_contrast=3., peak_distance_px=4.,
              perturb_px=.25, stable_mm=5., correct_mm=5., catastrophic_mm=20.,
              max_wall_s_per_fold=180., interpolation_steps=5,
              labels=['R0','R0_direct_LK','R1','R0_plus_R1','R0_plus_direct'],refine_step=.05)


def checked(p):
    if ROOT not in p.resolve().parents:
        raise ValueError('Out-of-scope file '+str(p))
    return p


def save(p, **values):
    dst = p.with_suffix('.partial.npz')
    np.savez_compressed(dst, **values)
    dst.replace(p)


def load_camera(site, n, v):
    note = read_json(checked(site/'input.json'))
    rec, = [r for r in note['views'] if r['view']==v]
    name = f'images/{v:06d}.png'
    image = checked(site/name)
    if (note['inputs'][f'image/{v:06d}.png'] != HASHES[n][VIEWS.index(v)+1] or
            note['inputs']['cameras.npz'] != HASHES[n][0] or sha(image) != note['outputs'][name]
            or rec['crop'] != [200,0,1200]):
        raise ValueError('Incorrect input calibration or RGB')
    raw = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw.shape != (1200,1200,3):
        raise ValueError('Unexpected image size')
    gray = cv2.cvtColor(cv2.resize(raw,(256,256),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    K = np.array(rec['K_depth'],float)
    E = np.array(rec['world_to_camera_m'],float)
    A = np.eye(3)
    A[0,0]=A[1,1]=256/1200
    A[:2,2]=.5*(256/1200-1)
    np.testing.assert_allclose(K,A@np.array(rec['K_input']),rtol=1e-6,atol=1e-5)
    return dict(im=gray,K=K,E=E,view=v,image_sha=sha(image),
                calibration_sha=hashlib.sha256(np.r_[K.ravel(),E.ravel()].tobytes()).hexdigest())


def provenance(c):
    return {k:c[k] for k in ('view','image_sha','calibration_sha')}


def direction(c, p):
    return backproject(p, np.ones(len(p)), c['K'])@c['E'][:3,:3]


def center(c):
    return -c['E'][:3,3]@c['E'][:3,:3]


def proj(c, xyz):
    return project(xyz,c['K'],c['E'])


def fundamental(a,b):
    r = b['E']@np.linalg.inv(a['E'])
    x,y,z = r[:3,3]
    return np.linalg.inv(b['K']).T@np.array([[0,-z,y],[z,0,-x],[-y,x,0]])@r[:3,:3]@np.linalg.inv(a['K'])


def coords(p,a,b):
    lines=np.c_[p,np.ones(len(p))]@fundamental(a,b).T
    x,y,z=lines.T
    vertical=np.abs(x)>np.abs(y)
    t=np.broadcast_to(np.arange(6,250,.5),(len(p),488))
    w=-(z[:,None]+np.where(vertical,y,x)[:,None]*t)/np.where(vertical,x,y)[:,None]
    return np.where(vertical[:,None,None], np.stack([w,t],-1), np.stack([t,w],-1)).astype('f')


def descriptors(im):
    # Equal support for both arms. Local ZNCC at two resolutions.
    vectors=[]
    for step,img in [(1,im),(2,cv2.GaussianBlur(im,(5,5),1.))]:
        stack=np.stack([np.roll(img,(i*step,j*step),(0,1))
                        for i in range(-3,4) for j in range(-3,4)],axis=-1).astype('f')
        stack-=stack.mean(-1,keepdims=True)
        norm=np.linalg.norm(stack,axis=-1,keepdims=True)
        vectors.append(stack/np.maximum(norm,1e-6))
        if step==1:
            contrast=norm[...,0]/7.
    return np.concatenate(vectors,-1),contrast


def values(a,p):
    p=np.nan_to_num(p,nan=0,posinf=0,neginf=0).astype('f')
    return cv2.remap(a,p.reshape(len(p),-1,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)


def scores(a,b,p,q):
    left,lc=a['desc']
    right,rc=b['desc']
    blocks=[]
    for s in range(0,len(p),64):
        uv,xy=p[s:s+64],q[s:s+64]
        l=values(left,uv).reshape(len(uv),1,2,49)
        r=values(right,xy).reshape(*xy.shape[:2],2,49)
        raw=np.einsum('ijkl,ijkl->ijk',l,r)
        ncc=raw/np.maximum(np.linalg.norm(l,axis=-1)*np.linalg.norm(r,axis=-1),1e-6)
        valid=((xy>=6)&(xy<249)).all(-1)&(values(lc,uv)>=POLICY['min_contrast'])&(values(rc,xy)>=POLICY['min_contrast'])
        blocks.append(np.where(valid,ncc.mean(-1),-2))
    return np.concatenate(blocks)


def peaks(a,b,p,hint=None):
    q=coords(p,a,b)
    raw=scores(a,b,p,q)
    if hint is not None:
        raw[np.linalg.norm(q-hint[:,None,:],axis=-1)>POLICY['win_radius_px']]=-2
    loc=[];quality=[]
    rows=np.arange(len(p))
    for k in range(POLICY['n_slots']):
        j=raw.argmax(1)
        loc.append(q[rows,j])
        quality.append(raw[rows,j])
        raw[np.linalg.norm(q-loc[-1][:,None],axis=-1)<=POLICY['peak_distance_px']]=-2
    xy,sc=np.stack(loc,1),np.stack(quality,1)
    if hint is not None:
        # Spend equal extra dense subpixel samples in R0 direct and R1 chained.
        # Retain the original image score, even if tracking suggests a stronger match.
        d=q[:,1]-q[:,0]
        d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1.e-9)
        steps=np.arange(-10,11)*POLICY['refine_step']
        dense=xy[:,0,None,:]+steps[None,:,None]*d[:,None,:]
        fine=scores(a,b,p,dense)
        fine[np.linalg.norm(dense-hint[:,None,:],axis=2)>POLICY['win_radius_px']]=-2
        ids=fine.argmax(1)
        better=(fine[rows,ids]>sc[:,0])&(sc[:,0]>-2)
        xy[better,0]=dense[rows,ids][better]
        sc[better,0]=fine[rows,ids][better]
    return xy,sc


def tri(a,b,p,q):
    xyz=cv2.triangulatePoints(a['K']@a['E'][:3],b['K']@b['E'][:3],p.astype(float).T,q.astype(float).T).T
    good=abs(xyz[:,3])>1.e-9
    return xyz[:,:3]/np.where(good,xyz[:,3],1.)[:,None],good


def check(a,b,p,q):
    xyz,ok=tri(a,b,p,q)
    ua,za=proj(a,xyz)
    ub,zb=proj(b,xyz)
    reproj=np.maximum(np.linalg.norm(ua-p,axis=1),np.linalg.norm(ub-q,axis=1))
    da=direction(a,p);db=direction(b,q)
    angle=np.degrees(np.arccos(np.clip((da*db).sum(-1)/np.maximum(np.linalg.norm(da,axis=1)*np.linalg.norm(db,axis=1),1.e-9),-1.,1.)))
    line=np.c_[p,np.ones(len(p))]@fundamental(a,b).T
    shift=line[:,[1,0]]*[1.,-1.]
    shift*=POLICY['perturb_px']/np.maximum(np.linalg.norm(shift,axis=1,keepdims=True),1.e-9)
    jitter=np.zeros(len(p))
    for d in [-1,1]:
        new,finite=tri(a,b,p,q+d*shift)
        jitter=np.maximum(jitter,1000*np.linalg.norm(new-xyz,axis=1))
        ok &= finite
    valid=(ok&(za>0)&(zb>0)&(reproj<=POLICY['cycle_px'])&(angle>=POLICY['min_angle_deg'])&(jitter<=POLICY['stable_mm']))
    return xyz,valid,angle,reproj,jitter


def verify(a,b,p,q,quality):
    peak=q[:,0]
    plausible=quality[:,0]>=POLICY['min_ncc']
    unique=quality[:,0]-quality[:,1]>=POLICY['min_margin']
    reverse,rev=peaks(b,a,peak)
    cycle=np.linalg.norm(reverse[:,0]-p,axis=1)
    reciprocal=(rev[:,0]>=POLICY['min_ncc'])&(rev[:,0]-rev[:,1]>=POLICY['min_margin'])&(cycle<=POLICY['cycle_px'])
    xyz,geometry,angle,err,jit=check(a,b,p,peak)
    accepted=plausible&unique&reciprocal&geometry
    return dict(q=q,ncc=quality,xyz=xyz,cycle=cycle,back=reverse,reverse_ncc=rev,
                reproj=err,jitter_mm=jit,angle_deg=angle,eligible=plausible,
                unique=unique,reciprocal=reciprocal,valid_geometry=geometry,accepted=accepted)


def parent_depth(a,p,source):
    ok=source['accepted']
    if ok.sum()<6 or np.linalg.matrix_rank(p[ok]-p[ok].mean(0))<2:
        return None
    z=proj(a,source['xyz'][ok])[1]
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    inv=LinearNDInterpolator(p[ok],1./z)(uv)
    holes=~np.isfinite(inv)
    inv[holes]=NearestNDInterpolator(p[ok],1./z)(uv[holes])
    return (1./inv).reshape(256,256)


def intermediate(a,b,t):
    ra,rb=a['E'][:3,:3],b['E'][:3,:3]
    rotvec=cv2.Rodrigues(rb@ra.T)[0]
    r=cv2.Rodrigues(t*rotvec)[0]@ra
    c=center(a)*(1-t)+center(b)*t
    e=np.eye(4);e[:3,:3]=r;e[:3,3]=-r@c
    return dict(K=a['K']*(1-t)+b['K']*t,E=e)


def warp(a,b,depth):
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    xyz=center(a)+direction(a,uv)*depth.ravel()[:,None]
    images=[a['im']]
    for t in np.linspace(0,1,POLICY['interpolation_steps']+1)[1:-1]:
        xy,z=proj(intermediate(a,b,t),xyz)
        xy=np.rint(np.clip(xy,-1,256)).astype(int)
        inside=(z>0)&((xy>=0)&(xy<256)).all(1)
        chosen=np.flatnonzero(inside)
        flat=xy[inside]@np.array([1,256])
        order=np.lexsort((z[inside],flat))
        first=np.r_[True,np.diff(flat[order])!=0] if len(order) else np.empty(0,bool)
        keep=order[first]
        out=np.zeros(256**2,np.uint8)
        out[flat[keep]]=a['im'].ravel()[chosen[keep]]
        holes=np.ones(256**2,np.uint8);holes[flat[keep]]=0
        images.append(cv2.inpaint(out.reshape(256,256),holes.reshape(256,256),2,cv2.INPAINT_NS))
    images.append(b['im'])
    return images


def follow(images,p):
    out=p.astype('f').reshape(-1,1,2)
    valid=np.ones(len(p),bool)
    tracks=[out[:,0].copy()]
    for prev,cur in zip(images[:-1],images[1:]):
        q,s,_=cv2.calcOpticalFlowPyrLK(prev,cur,out,None,winSize=(17,17),maxLevel=3)
        back,t,_=cv2.calcOpticalFlowPyrLK(cur,prev,q,None,winSize=(17,17),maxLevel=3)
        valid &= (s.ravel()==1)&(t.ravel()==1)&(np.linalg.norm(back[:,0]-out[:,0],axis=1)<=1.5)&((q[:,0]>=6)&(q[:,0]<249)).all(1)
        out=q
        tracks.append(q[:,0].copy())
    goal=out[:,0].copy()
    goal[~valid]=np.nan
    return goal,np.stack(tracks)


def solve(a,b):
    t0=time.monotonic()
    for cam in [a,b]:
        cam['desc']=descriptors(cam['im'])
    p=(8+8*np.indices((30,30))[::-1].reshape(2,-1).T).astype(float)
    base=verify(a,b,p,*peaks(a,b,p))
    times={'R0':time.monotonic()-t0}
    depth=parent_depth(a,p,base)
    outs=dict(uv=p,parent_depth=np.empty(0) if depth is None else depth)
    for key,val in base.items():
        outs['R0_'+key]=val
    for label in ['R0_direct_LK','R1']:
        start=time.monotonic()
        frames=([a['im'],b['im']] if label=='R0_direct_LK' or depth is None else warp(a,b,depth))
        hint,tracks=follow(frames,p)
        if label=='R1' and depth is None:
            hint[:]=np.nan
        q,quality=peaks(a,b,p,hint)
        quality[~np.isfinite(hint).all(1)]=-2
        result=verify(a,b,p,q,quality)
        # An ambiguous repeated texture anywhere along the original epipolar
        # line stays ambiguous even if a narrow hint hides the other peak.
        far=np.linalg.norm(base['q']-q[:,0,None],axis=-1)>POLICY['peak_distance_px']
        competitor=np.max(np.where(far,base['ncc'],-2),axis=1)
        result['competing_global']=competitor
        result['accepted'] &= (quality[:,0]-competitor>=POLICY['min_margin'])
        outs[label+'_hint']=hint
        outs[label+'_tracks']=tracks
        for key,val in result.items():
            outs[label+'_'+key]=val
        times[label]=time.monotonic()-start
    add=outs['R1_accepted']&~outs['R0_accepted']
    outs['R0_plus_R1_accepted']=outs['R0_accepted']|add
    outs['R0_plus_R1_xyz']=np.where(add[:,None],outs['R1_xyz'],outs['R0_xyz'])
    outs['R0_plus_R1_q']=np.where(add[:,None,None],outs['R1_q'],outs['R0_q'])
    plus=outs['R0_direct_LK_accepted']&~outs['R0_accepted']
    outs['R0_plus_direct_accepted']=outs['R0_accepted']|plus
    outs['R0_plus_direct_xyz']=np.where(plus[:,None],outs['R0_direct_LK_xyz'],outs['R0_xyz'])
    outs['R0_plus_direct_q']=np.where(plus[:,None,None],outs['R0_direct_LK_q'],outs['R0_q'])
    return outs,times


def stage(a):
    a.out.mkdir(parents=True,exist_ok=True)
    ident=dict(policy=POLICY,code=sha(__file__),cv2=cv2.__version__,numpy=np.__version__,device='CPU')
    if (a.out/'protocol.json').exists() and read_json(a.out/'protocol.json')!=ident:
        raise ValueError('Protocol changed')
    write_json(a.out/'protocol.json',ident)
    cohort={}
    for n in SCANS:
        for hidden in VIEWS:
            x,y=[v for v in VIEWS if v!=hidden]
            d=a.out/f'scan{n}/hold{hidden}';d.mkdir(exist_ok=True,parents=True)
            site=a.r3/f'e2/scan{n}/input'
            c1,c2=load_camera(site,n,x),load_camera(site,n,y)
            fingerprint=dict(protocol=sha(a.out/'protocol.json'),scan=n,hold=hidden,
                             inputs=[provenance(c1),provenance(c2)])
            if not (d/'frozen.json').exists():
                arrays,times=solve(c1,c2)
                if sum(times.values())>POLICY['max_wall_s_per_fold']:
                    raise TimeoutError('Per-fold wall budget exceeded')
                save(d/'tracks.npz',**arrays)
                count={k:int(arrays[k+'_accepted'].sum()) for k in POLICY['labels']}
                write_json(d/'frozen.json',dict(identity=fingerprint,accepted=count,seconds=times,
                           parent_points=count['R0'],npz=sha(d/'tracks.npz')))
            rec=read_json(d/'frozen.json')
            if rec['identity']!=fingerprint or rec['npz']!=sha(d/'tracks.npz'):
                raise ValueError('Different result in existing fold')
            cohort[f'scan{n}/hold{hidden}']=sha(d/'frozen.json')
            print('FROZEN',n,hidden,rec['accepted'],rec['seconds'],flush=True)
    write_json(a.out/'cohort.json',cohort)


def depth(truth,n,v):
    note=read_json(checked(truth/f'scan{n}/truth.json'))
    row,=[r for r in note['views'] if r['camera']==v]
    f=checked(truth/f'scan{n}'/row['pfm'])
    if note['scan']!=n or note['cameras_sha256']!=HASHES[n][0] or row['sha256']!=sha(f):
        raise ValueError('Depth provenance changed')
    return read_depth(f)[0].astype(float)*.001,sha(f)


def judge(c,xyz):
    uv,z=proj(c,xyz)
    inside=(z>0)&((uv>1)&(uv<254)).all(1)
    x,y=np.rint(np.clip(uv,1,254)).astype(int).T
    obs=c['depth'][y,x]
    neighborhood=np.stack([c['depth'][y+i,x+j] for i in [-1,0,1] for j in [-1,0,1]],1)
    good=inside&np.isfinite(neighborhood).all(1)&(neighborhood.min(1)>0)&(np.ptp(neighborhood,axis=1)<=.010)
    return good,1000*(z-obs)


def pose(c,xyz,p,valid):
    fit=valid&(np.arange(len(p))%3!=0)
    test=valid&~fit
    if fit.sum()<8 or test.sum()<4:
        return dict(status='too_few',fit=int(fit.sum()),check=int(test.sum()))
    cv2.setRNGSeed(POLICY['seed'])
    ok,r,t,ids=cv2.solvePnPRansac(xyz[fit].astype(float),p[fit].astype(float),c['K'],None,
                iterationsCount=250,reprojectionError=1.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return dict(status='failed',fit=int(fit.sum()),check=int(test.sum()))
    e=np.eye(4);e[:3,:3]=cv2.Rodrigues(r)[0];e[:3,3]=t[:,0]
    cam=dict(E=e,K=c['K'])
    projected,z=proj(cam,xyz[test])
    err=np.linalg.norm(projected-p[test],axis=1)
    p90=float(np.percentile(err,90))
    return dict(status='ok' if p90<=1.5 and (z>0).all() else 'held_failed',fit=int(fit.sum()),check=int(test.sum()),
                inliers=len(ids),held_p90_px=p90,center_mm=float(1000*np.linalg.norm(center(c)-center(cam))),
                angle_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(e[:3,:3]@c['E'][:3,:3].T)[0]))))


def fold(c1,c2,c3,out):
    p=out['uv']
    x,y=p.astype(int).T
    z=c1['depth'][y,x]
    nz=np.isfinite(z)&(z>0)
    xyz=center(c1)+direction(c1,p)*np.where(nz,z,1.)[:,None]
    u,_=proj(c2,xyz)
    d1,_=judge(c1,xyz);d2,r2=judge(c2,xyz);d3,r3=judge(c3,xyz)
    visible=nz&d1&d2&(abs(r2)<=5)
    q=np.where(visible[:,None],u,0.)
    oracle,valid,_,_,_=check(c1,c2,p,q)
    ideal=visible&valid
    known=ideal&d3&(abs(r3)<=5)
    report=dict(grid=len(p),ideal_visible=int(visible.sum()),ideal_stable=int(ideal.sum()),
                ideal_three=int(known.sum()),ideal_pose=pose(c2,xyz,q,ideal),
                ideal_three_way_max_mm=float(1000*np.linalg.norm(oracle[known]-xyz[known],axis=1).max()) if known.any() else None)
    detailed=dict(ideal_mask=ideal,ideal_three=known,ideal_xyz=xyz,ideal_q=q)
    for key in POLICY['labels']:
        m=out[key+'_accepted']
        pt=out[key+'_xyz']
        est=out[key+'_q'][:,0]
        ok1,err1=judge(c1,pt)
        ok2,err2=judge(c2,pt)
        ok3,err3=judge(c3,pt)
        pair=m&ok1&ok2
        correct=pair&(abs(err1)<=5)&(abs(err2)<=5)
        wrong=pair&((abs(err1)>20)|(abs(err2)>20))
        checked3=m&ok3
        third=checked3&(abs(err3)<=5)
        free=checked3&(err3 < -5)
        back=checked3&(err3 > 5)
        # Camera estimated from independent PFMs is a scoring-only diagnostic.
        # A second diagnostic uses only R0 parent triangulation on disjoint track IDs.
        c3xy,_=proj(c3,pt)
        predicted=follow([c1['im'],c3['im']],p)[0]
        lk=np.isfinite(predicted).all(1)&m
        lk_agree=lk&(np.linalg.norm(predicted-c3xy,axis=1)<=1.5)
        good=known&m
        mt=(np.linalg.norm(est-u,axis=1)<=1.5)&good
        report[key]=dict(total=int(m.sum()),two_auditable=int(pair.sum()),two_correct5=int(correct.sum()),
                         two_wrong20=int(wrong.sum()),third_auditable=int(checked3.sum()),third_correct5=int(third.sum()),
                         third_free_conflict=int(free.sum()),third_behind_unresolved=int(back.sum()),
                         three_correct5=int((third&correct).sum()),matched_on_ideal_three=int(mt.sum()),
                         false_on_ideal_three=int((good&~mt).sum()),third_lk=int(lk.sum()),third_lk_agree=int(lk_agree.sum()),
                         pose_vs_reference_depth=pose(c2,xyz,est,m&nz&d1),
                         pose_third_lk=pose(c3,pt,predicted,lk))
        for k,v in dict(pair_correct=correct,pair_wrong=wrong,third_correct=third,third_free=free,
                        third_behind=back,third_valid=checked3,lk_agree=lk_agree).items():
            detailed[key+'_'+k]=v
    orig=out['R0_accepted'];new=out['R1_accepted']
    report['paired']={}
    for label,mask in [('added',~orig&new),('lost',orig&~new),('shared',orig&new)]:
        src='R1' if label!='lost' else 'R0'
        report['paired'][label]=dict(n=int(mask.sum()),
            **{k:int((mask&detailed[src+'_'+k]).sum()) for k in ('pair_correct','pair_wrong','third_correct','third_free','third_behind')})
    return report,detailed


def score(a):
    cohort=read_json(a.out/'cohort.json')
    if set(cohort)!={f'scan{n}/hold{v}' for n in SCANS for v in VIEWS}:
        raise ValueError('Freeze the full cohort first')
    for name,h in cohort.items():
        d=a.out/name
        rec=read_json(d/'frozen.json')
        if (sha(d/'frozen.json')!=h or sha(d/'tracks.npz')!=rec['npz'] or
                rec['identity']['protocol']!=sha(a.out/'protocol.json') or
                read_json(a.out/'protocol.json')['code']!=sha(__file__)):
            raise ValueError('Changed cohort')
    rows={}
    for name,h in cohort.items():
        d=a.out/name
        rec=read_json(d/'frozen.json')['identity']
        n,hidden=rec['scan'],rec['hold']
        cams=[]
        for v in [r['view'] for r in rec['inputs']]+[hidden]:
            c=load_camera(a.r3/f'e2/scan{n}/input',n,v)
            c['depth'],c['depth_sha']=depth(a.truth,n,v)
            cams.append(c)
        if [provenance(c) for c in cams[:2]]!=rec['inputs']:
            raise ValueError('Pair identity changed')
        report,details=fold(*cams,load_npz(d/'tracks.npz'))
        save(d/'score.npz',**details)
        rows[name]=dict(**report,depths={str(c['view']):c['depth_sha'] for c in cams},
                        third=provenance(cams[2]),npz=sha(d/'score.npz'))
        write_json(d/'score.json',rows[name])
        print('SCORED',name,'ideal, R0, R1, R0+R1',report['ideal_three'],
              *[report[k]['three_correct5'] for k in ['R0','R1','R0_plus_R1']],flush=True)
    by_scene={}
    for n in SCANS:
        r=[rows[f'scan{n}/hold{v}'] for v in VIEWS]
        by_scene[str(n)]=dict(ideal_three=sum(s['ideal_three'] for s in r))
        for key in POLICY['labels']:
            by_scene[str(n)][key]={k:sum(s[key][k] for s in r) for k,v in r[0][key].items() if isinstance(v,int)}
            by_scene[str(n)][key]['pose_third_pass']=sum(s[key]['pose_third_lk']['status']=='ok' for s in r)
    result=dict(cohort=sha(a.out/'cohort.json'),folds=rows,by_scene=by_scene,
                scope='Two-photo sparse piecewise inverse-depth warp. No 3-camera model or features. No R2/R3. CPU wall times separately logged, not equal GPU-time.',
                scoring='Independent PFM only after all folds sealed. Third behind may indicate occlusion and is not a declared mismatch. Fold counts are not independent scene replicates.')
    write_json(a.out/'summary.json',result)
    for n,s in by_scene.items():
        print('SCENE',n,s['ideal_three'],{k:[s[k][j] for j in ['total','two_wrong20','third_free_conflict','three_correct5','pose_third_pass']] for k in POLICY['labels']},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['freeze','score'])
    for name in ['r3','out','truth']:
        p.add_argument('--'+name,type=Path,required=name!='truth')
    a=p.parse_args()
    if (a.stage=='freeze')!=(a.truth is None):
        p.error('Pass --truth only at score time')
    for v in [a.r3,a.out,a.truth]:
        if v is not None: checked(v)
    if any(v is not None and (a.out.resolve()==v.resolve() or v.resolve() in a.out.resolve().parents)
           for v in [a.r3,a.truth]):
        p.error('Output must be independent of inputs')
    cv2.setNumThreads(1);cv2.setRNGSeed(POLICY['seed'])
    (stage if a.stage=='freeze' else score)(a)


if __name__=='__main__':
    main()
