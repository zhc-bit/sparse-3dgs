"""Separate R6 controlled diagnostic on information *after* disocclusion.

Fixed path endpoints, 16 distinct camera positions and fixed selected patch IDs.
Vary only time parametrization. Fit translation-only inverse depth with unknown
reference bearing. Include same-camera correlated error and a perturbed mode
not present in the candidate set. This never accesses real held-out data.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

from e1.io import read_json, sha, write_json
from .r6_two_view import checked
from . import r6_controlled_routes as c

CONFIG=dict(seed=607,mc=128,sigma_px=.55,drift=.7,off_library_m=.02,
            max_increment=.19,min_increment=.014,frames=16,
            tolerance_mm=5.,ci_z=1.96,scheme='visible inverse-depth information, unknown intercept',
            scope='Simulation with known poses and oracle correspondences. Monte Carlo trials are not independent scenes.')


def route(route_name,b,t):
    if route_name in ('left','right','up','down'):
        return c.trajectory(route_name,b)[-1]*t[:,None]
    sign=1 if route_name=='arc_right' else -1
    a=np.pi*t/2
    return 2*b/np.pi*np.c_[sign*np.sin(a),1-np.cos(a)]


def information(origins):
    return float(np.sum((origins-origins.mean(0))**2)) if len(origins)>1 else 0.


def schedules(base,tasks,b,f):
    # A shared monotone support of 121 distinct centres. The uniform schedule
    # is one of the choices. No target observation enters this calculation.
    all_t=np.linspace(0.,1.,121)
    full=route(base,b,all_t)
    support=[]
    for task in tasks:
        row=c.characterize(task,full,f)
        supported=np.zeros(121,dtype=bool)
        supported[row['frames']]=True
        support.append(supported)
    uniform=np.arange(0,121,8)
    def metric(ids):
        vals=[information(full[ids[s[ids]]]) for s in support]
        return min(vals,default=0.),sum(vals)
    proposal=uniform.copy()
    for _ in range(3):
        for j in range(1,15):
            best=metric(proposal)
            for t in range(max(proposal[j-1]+2,proposal[j+1]-22),min(proposal[j+1]-1,proposal[j-1]+23)):
                trial=proposal.copy();trial[j]=t
                score=metric(trial)
                if score>best:
                    best=score
                    proposal=trial
    profiles={}
    for name,ids in [('uniform',uniform),('retimed',proposal)]:
        t=all_t[ids]
        if not np.all((np.diff(t)>CONFIG['min_increment'])&(np.diff(t)<CONFIG['max_increment'])):
            raise ValueError('Camera spacing violation')
        profiles[name]=(t,full[ids],[np.flatnonzero(m[ids]) for m in support])
    return profiles


def trials(task,origins,frames,f,truth,seed):
    marker=task['modes'][truth][2]
    if marker is None:
        return dict(n=0,reason='empty truth, no marker')
    if len(frames)<2:
        return dict(n=0,reason='insufficient common support')
    o=origins[frames]
    oo=o-o.mean(0)
    info=information(o)
    z=marker[2]
    std=CONFIG['sigma_px']/(f*np.sqrt(info))
    pred_bound=1000*z*z*std
    n=CONFIG['mc']
    noise=np.random.default_rng(seed).normal(size=(n,16,2))
    ar=noise.copy()
    for t in range(1,16):
        ar[:,t]=CONFIG['drift']*ar[:,t-1]+np.sqrt(1-CONFIG['drift']**2)*ar[:,t]
    report=dict(n=n,visible_frames=len(frames),span_m=float(np.linalg.norm(o[-1]-o[0])),
                information_m2=info,predicted_sd_mm=pred_bound)
    for tag,errors,shift in [('iid',noise,0.),('correlated',ar,0.),('off_library',noise,CONFIG['off_library_m'])]:
        # Keep the same reference ray but offset the target depth. The off-library
        # stress conditions on the same track support; it is not a new render.
        target=marker*(1+shift/z)
        obs=c.project(target,o,f)[None]+CONFIG['sigma_px']*errors[:,frames]
        rho=-np.einsum('tq,ntq->n',oo,obs)/(f*info)
        valid=rho>0
        depths=np.where(valid,1./np.maximum(rho,1.e-9),np.nan)
        err=1000*np.abs(depths-target[2])
        radius=CONFIG['ci_z']*std
        safe=(rho>radius)&(1000*(1./np.maximum(rho-radius,1.e-9)-depths)<=CONFIG['tolerance_mm'])
        cov=np.abs(rho-1./target[2])<=radius
        selected=None
        if task['modes'][0][2] is not None:
            pred=np.stack([c.project(a[2],o,f) for a in task['modes']])
            rms=np.sqrt(np.mean(np.sum((obs[:,None]-pred[None])**2,axis=-1),axis=2))
            pick=(rms<=1.5).sum(1)==1
            idx=np.argmin(rms,axis=1)
            mode_depth=np.array([a[2][2] for a in task['modes']])[idx]
            selected=dict(n=n,chosen=int(pick.sum()),label_ok=int((pick&(idx==truth)).sum()),
                          depth_ok=int((pick&(abs(mode_depth-target[2])<=.005)).sum()))
        report[tag]=dict(n=n,invalid=int((~valid).sum()),correct=int((err<=5.).sum()),
                         ci_covers=int(cov.sum()),ci_within5=int(safe.sum()),
                         ci_false=int((safe&(err>5.)).sum()),
                         median_abs_z_mm=float(np.nanmedian(err)) if valid.any() else None,
                         mode=selected)
    return report


def run(row):
    b,f=c.RIGS[row['rig']]
    scene=c.endpoints(row['kind'],row['rig'],row['texture'],row['mirrored'])
    if c.signature(scene,f)!=row['source_sha']:
        raise ValueError('Different input')
    plan=row['plans']['compatible_area']
    tasks=[scene[j] for j in plan['ids']]
    designs=schedules(plan['route'],tasks,b,f)
    outputs={}
    for name,(t,origins,support) in designs.items():
        answers=[]
        for task,mask in zip(tasks,support):
            seed=607+row['template']*1000+row['rig']*100+c.TEXTURES.index(row['texture'])*10+task['id']
            answers.append(trials(task,origins,mask,f,row['truth'],seed))
        outputs[name]=dict(times=t.tolist(),ids=plan['ids'],records=answers,route=plan['route'])
    return outputs


def summarize(rows):
    result={}
    for name in ('uniform','retimed'):
        units=[x for row in rows for x in row[name]['records'] if x['n']]
        s=dict(tasks=len(units),median_frames=float(np.median([r['visible_frames'] for r in units])),
               median_sd_mm=float(np.median([r['predicted_sd_mm'] for r in units])))
        for tag in ['iid','correlated','off_library']:
            stats=[r[tag] for r in units]
            modes=[x['mode'] for x in stats if x['mode'] is not None]
            s[tag]={k:sum(r[k] for r in stats) for k in ['n','invalid','correct','ci_covers','ci_within5','ci_false']}
            s[tag]['median_of_task_medians_mm']=float(np.median([r['median_abs_z_mm'] for r in stats if r['median_abs_z_mm'] is not None]))
            s[tag]['mode']={k:sum(r[k] for r in modes) for k in ['n','chosen','label_ok','depth_ok']}
        result[name]=s
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controlled',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('stage',choices=['register','dev','sealed'])
    a=p.parse_args()
    checked(a.out);checked(a.controlled)
    if a.controlled.resolve()==a.out.resolve() or a.controlled.resolve() in a.out.resolve().parents:
        raise ValueError('Choose independent experiment directory')
    a.out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    config=dict(params=CONFIG,source=sha(__file__),corpus=sha(c.__file__),
                protocol=sha(a.controlled/'protocol.json'))
    if read_json(a.controlled/'protocol.json')['code']!=config['corpus']:
        raise ValueError('Different generator installed')
    pf=a.out/'protocol.json'
    if a.stage=='register' and not pf.exists():
        write_json(pf,config)
    if config!=read_json(pf):
        raise ValueError('Changed reader')
    if a.stage=='register':
        print('FROZEN',sha(pf),flush=True)
        return
    if a.stage=='sealed' and read_json(a.out/'dev.json')['protocol']!=sha(pf):
        raise ValueError('Missing paired development run')
    reg=read_json(a.controlled/(a.stage+'.json'))
    if reg['protocol']!=config['protocol']:raise ValueError('Changed protocol')
    records={}
    for rel,h in reg['receipts'].items():
        source=checked(a.controlled/rel)
        if sha(source)!=h:
            raise ValueError('Changed control corpus')
        dest=checked(a.out/rel);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            write_json(dest,dict(protocol=sha(pf),input=h,designs=run(read_json(source))))
        row=read_json(dest)
        if row['input']!=h or row['protocol']!=sha(pf):raise ValueError('Mismatched profile')
        records[rel]=row['designs']
    summary=summarize(list(records.values()))
    write_json(a.out/(a.stage+'.json'),dict(protocol=sha(pf),receipts={k:sha(a.out/k) for k in records},summary=summary))
    for key,item in summary.items():
        print(a.stage,key,item['tasks'],item['median_sd_mm'],item['iid'],item['off_library']['mode'],flush=True)


if __name__=='__main__':
    main()
