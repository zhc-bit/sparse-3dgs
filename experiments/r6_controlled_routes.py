"""Controlled R6 route diagnostic. File format: each task has two 3D surfel
grids behind a common foreground rectangle. Each synthetic camera translates
without rotation. A surfel is rasterized into its nearest pixel at 2x2 sampling
and z-sorted. Shared actuator IDs are a known experimental intervention, not
claims about a trained Gaussian model or real hidden geometry.
"""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path
import time

import cv2
import numpy as np

from e1.io import sha, read_json, write_json, load_npz
from .r6_two_view import checked, save

TEMPLATES=[
    ('dev','bump',1),('dev','thin_vertical',0),('dev','split_x',1),
    ('dev','layer_slant',1),('dev','bad_pose',0),('dev','hidden',1),
    ('sealed','saddle',0),('sealed','thin_diagonal',1),('sealed','split_y',0),
    ('sealed','layer_step',0),('sealed','bad_scale',1),('sealed','hidden',0)]
RIGS=[(.315,214.),(.360,232.),(.405,248.)]
TEXTURES=['random','periodic']
ROUTES=['right','left','up','down','arc_right','arc_left']
STRATEGIES=['fixed','fixed_left','reveal','visibility','inverse_depth','readable_area','compatible_area','wrong_conflicts']
POLICY=dict(mirror='flip x if template plus rig is odd',templates=TEMPLATES,rigs=RIGS,textures=TEXTURES,routes=ROUTES,
            inputs=[-.04,0.,.04],front_z_m=.84,half_extent_m=[.17,.32],
            random_seed=601,pose_scale_stress=1.15,noise_px=.55,
            frames=16,min_gap_px=4.,min_distinct=2,min_area_px=64,
            route_budget=1,truth_never_used_for_routing=True,
            shared_actuator='same source patch row group; first three IDs share, remaining disjoint',
            per_instance_max_seconds=120.,camera_center_in_reference_px=127.5,
            note='Full-sequence ordinal visibility oracle for existence. Partial tracking uses a first visible marker oracle and known cameras.')
FRONT=POLICY['front_z_m']
CENTER=np.array([127.5,127.5])


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def trajectory(route,b):
    t=np.linspace(0,1,16)
    if route in ('left','right'):
        sign=1 if route=='right' else -1
        return b*np.c_[sign*t,np.zeros_like(t)]
    if route in ('up','down'):
        sign=1 if route=='down' else -1
        return b*np.c_[np.zeros_like(t),sign*t]
    sign=1 if route=='arc_right' else -1
    theta=np.pi*t/2
    return 2*b/np.pi*np.c_[sign*np.sin(theta),1-np.cos(theta)]


def endpoints(kind,rig,texture,mirror=False):
    b,f=RIGS[rig]
    # Known identities in the occluded volume on the left and right.
    xy=[(.110,-.143),(.110,0.),(.110,.143),(-.110,-.084),(-.110,.084)]
    if mirror:xy=[(-x,y) for x,y in xy]
    groups=[0,0,0,1,2]
    out=[]
    for j,(x,y) in enumerate(xy):
        rng=np.random.default_rng(601+rig*20+j)
        h,w=np.meshgrid(np.linspace(-1,1,41),np.linspace(-1,1,41))
        px=(h*.043+x)*f;py=(w*.043+y)*f
        radius=(h**2+w**2)
        if texture=='random':
            intensity=cv2.GaussianBlur(rng.uniform(35,250,h.shape).astype('f'),(5,5),1.)
            intensity=130+(intensity-140)*2.7
        else:
            intensity=138+62*np.cos(3*np.pi*h)*np.cos(2*np.pi*w)
        intens=np.uint8(np.clip(intensity,25,250))
        modes=[]
        for k in [0,1]:
            z=np.full_like(h,1.30+.32*k)
            present=np.ones_like(h,dtype=bool)
            if kind=='bump':
                z-=.075*np.exp(-3*radius)*k
            elif kind=='saddle':
                z+=.09*(h*h-w*w)*(1-k)
            elif kind=='thin_vertical':
                present=abs(h)<.43
            elif kind=='thin_diagonal':
                present=abs(h-.3*w)<.40
            elif kind=='split_x':
                present=abs(h+.44)>.17
            elif kind=='split_y':
                present=abs(w-.5)>.13
            elif kind=='layer_slant':
                z[h+.30*w>.08]=1.20+.33*k
            elif kind=='layer_step':
                z[w<-.35]=1.20+.33*k
            elif kind=='hidden' and k==0:
                present[:]=False
            select=np.flatnonzero(present)
            marker=np.array([x*z[20,20],y*z[20,20],z[20,20]]) if present[20,20] else None
            xyz=np.stack([px*z/f,py*z/f,z],axis=-1).reshape(-1,3)[select]
            modes.append((xyz,intens.ravel()[select],marker))
        out.append(dict(id=j,group=groups[j],modes=modes))
    return out


def project(p,o,f):
    return CENTER+(p[...,:2]-o)*f/p[...,2:3]


def visible(u,o,f):
    front=o+(u-CENTER)*FRONT/f
    blocked=(np.abs(front)<=POLICY['half_extent_m']).all(-1)
    return ((u>=1)&(u<254)).all(-1)&~blocked


def raster(mode,o,f):
    xyz,c,marker=mode
    if marker is None:
        return np.empty(0,int),np.empty(0,np.uint8),None
    uv=project(xyz,o,f)
    q=np.rint(uv).astype(int)
    mask=visible(q,o,f)
    ids=q[mask]@np.array([1,256])
    # Select nearest z before writing programmable surfel texture.
    if not len(ids):
        return ids,c[:0],None
    order=np.lexsort((xyz[mask,2],ids))
    first=order[np.r_[True,np.diff(ids[order])!=0]]
    point=project(marker,o,f)
    ok=bool(visible(point,o,f))
    if ok:
        target=np.rint(point).astype(int)@np.array([1,256])
        ok=bool(((ids[first]==target)&(np.abs(xyz[mask,2][first]-marker[2])<=.006)).any())
    return ids[first],c[mask][first],point if ok else None


def render(scene,o,f,label):
    # Independent rear supports have disjoint original angular patches.
    # Input-only renderer. Rear support must be fully blocked in all three inputs.
    im=np.full(256*256,12,np.uint8)
    p=np.indices((256,256))[::-1].reshape(2,-1).T
    occluded=(np.abs(o+(p-CENTER)*FRONT/f)<=POLICY['half_extent_m']).all(-1)
    im[occluded]=70
    for task in scene:
        ix,c,_=raster(task['modes'][label],o,f)
        if len(ix):raise ValueError('An input exposes the hidden task')
        im[ix]=c
    return im.reshape(256,256)


def signature(scene,f):
    frames=[]
    for x in POLICY['inputs']:
        a,b=[render(scene,np.array([x,0]),f,k) for k in [0,1]]
        if not np.array_equal(a,b):
            raise ValueError('Pair no longer has identical measured inputs')
        frames.append(a)
    return digest(np.stack(frames))


def characterize(task,origins,f):
    a,b=task['modes']
    missing=a[2] is None
    # Visibility is computed on actual z-rasterized surfels from each hypothesis.
    rows=[]
    for o in origins:
        p,c,u=raster(a,o,f);q,d,v=raster(b,o,f)
        footprint=len(q) if missing else min(len(p),len(q))
        pair=v is not None and (missing or u is not None)
        if pair:
            if missing:
                # For existence, exposed silhouette extent (not displacement
                # of an arbitrary filled point relative to null).
                gap=float(max(np.ptp(q%256),np.ptp(q//256)))
            else:gap=float(np.linalg.norm(u-v))
        else:gap=0.
        rows.append((len(p),len(q),footprint,gap,pair))
    values=np.asarray(rows,float)
    usable=(values[:,2]>=POLICY['min_area_px'])&(values[:,3]>=POLICY['min_gap_px'])&(values[:,4]>0)
    readable=bool(usable.sum()>=POLICY['min_distinct'])
    area=int(values[usable,2].max()) if readable else 0
    return dict(task=task['id'],group=task['group'],readable=readable,area=area,frames=np.flatnonzero(usable).tolist(),
             reveal=int(values[:,1].max()),seen=int(values[:,4].sum()),inverse_gap=float(values[:,3].max()),
             series=values.tolist(),criterion='existence' if missing else 'motion')


def pack(rows):
    candidates=sorted([r for r in rows if r['readable']],key=lambda r:(-r['area'],r['task']))
    selected=[]
    for r in candidates:
        if all(r['group']!=s['group'] for s in selected):selected.append(r)
    # The declared conflicts are disjoint cliques. Verify the greedy result
    # against all feasible subsets rather than assuming its optimality.
    best=max(sum(r['area'] for r in subset)
        for k in range(len(candidates)+1) for subset in combinations(candidates,k)
        if len({r['group'] for r in subset})==len(subset))
    if best!=sum(s['area'] for s in selected):
        raise ValueError('Inconsistent packing')
    return [r['task'] for r in selected],best


def choose(scene,b,f):
    table={}
    for route in ROUTES:
        origins=trajectory(route,b)
        rows=[characterize(task,origins,f) for task in scene]
        selected,compatible=pack(rows)
        # Mismatched actuator IDs reverse which side shares control.
        _,wrong=pack([dict(r,group=[0,1,2,3,3][r['task']]) for r in rows])
        table[route]=dict(wrong_conflicts=wrong,rows=rows,selected=selected,compatible_area=compatible,
            readable_area=sum(r['area'] for r in rows),visibility=sum(r['seen'] for r in rows),
            inverse_depth=sum(r['inverse_gap'] for r in rows),reveal=sum(r['reveal'] for r in rows),
            path_length_m=float(np.linalg.norm(np.diff(origins,axis=0),axis=1).sum()))
    choices={'fixed':'right','fixed_left':'left'}
    for metric in STRATEGIES[2:]:
        choices[metric]=max(ROUTES,key=lambda r:table[r][metric])
    return table,choices


def localize(origins,uv,f):
    # One common inverse depth and two image coordinates. Origin known.
    oo=origins-origins.mean(0)
    centered=uv-uv.mean(0)
    denom=f*np.sum(oo*oo)
    if denom<1.e-8:return None
    rho=-np.sum(oo*centered)/denom
    if rho<=0:return None
    xy=(uv.mean(0)-CENTER)/(rho*f)+origins.mean(0)
    return np.r_[xy,1/rho]


def classify(task,origins,f,frames,uv,tol=1.5):
    if len(frames)<2:return None
    errors=[]
    for mode in task['modes']:
        if mode[2] is None:return None
        pred=project(mode[2],origins[frames],f)
        errors.append(float(np.sqrt(np.mean(np.sum((uv-pred)**2,axis=1)))))
    hits=np.flatnonzero(np.array(errors)<=tol)
    return int(hits[0]) if len(hits)==1 else None


def tracked(task,origins,f,frames,label):
    mode=task['modes'][label]
    if mode[2] is None or len(frames)<2:return [],np.empty((0,2))
    traces=[];valid=[]
    # Oracle only at the initial newly visible marker. LK thereafter.
    last=None;prev=None
    for t in frames:
        ix,c,mark=raster(mode,origins[t],f)
        if mark is None:continue
        gray=np.full(65536,12,np.uint8);gray[ix]=c;gray=gray.reshape(256,256)
        if last is None:q=mark.astype('f').reshape(1,1,2)
        else:
            q,s,_=cv2.calcOpticalFlowPyrLK(prev,gray,last,None,winSize=(13,13),maxLevel=2)
            back,z,_=cv2.calcOpticalFlowPyrLK(gray,prev,q,None,winSize=(13,13),maxLevel=2)
            if not bool(s[0,0] and z[0,0] and np.linalg.norm(back-last)<=1.5):break
        traces.append(q.ravel().copy());valid.append(t)
        last=q;prev=gray
    return valid,np.array(traces)


def decision(task,row,origins,f,truth,rng,kind):
    mask=row['frames']
    mode=task['modes'][truth]
    marker=mode[2]
    empty=task['modes'][0][2] is None
    # An ideal detector distinguishes empty and occupied projected silhouettes.
    occupancy=np.array([len(raster(mode,origins[t],f)[0]) for t in mask])
    if empty:
        ideal=1 if (occupancy>=64).sum()>=2 else (0 if not occupancy.any() else None)
    else:
        obs=project(marker,origins[mask],f)
        ideal=classify(task,origins,f,mask,obs)
    report=dict(task=task['id'],truth=truth,ideal=ideal,area=row['area'],criterion=row['criterion'],
        noisy=None,lk=None,reversed=None,wrong_camera=None,observed_frames=len(mask),
        noisy_localization_mm=None,ideal_localization_mm=None,scale15_mm=None,
        lk_localization_mm=None,lk_frames=0)
    if marker is None:
        report['note']='empty has no marker for tracking or positive triangulation'
        return report
    uv=project(marker,origins[mask],f)
    noisy=uv+rng.normal(0,POLICY['noise_px'],uv.shape)
    recovered=localize(origins[mask],uv,f)
    altered=origins[mask]*POLICY['pose_scale_stress']
    scaled=localize(altered,uv,f)
    if recovered is None or np.linalg.norm(recovered-marker)>1.e-7:
        raise ValueError('Known camera triangulation failed')
    report['ideal_localization_mm']=float(1000*np.linalg.norm(recovered-marker))
    report['scale15_mm']=float(1000*np.linalg.norm(scaled-marker))
    for tag,us,os in [('noisy',noisy,origins[mask])]:
        point=localize(os,us,f)
        if point is not None:
            report[tag+'_localization_mm']=float(1000*np.linalg.norm(point-marker))
    ids,flow=tracked(task,origins,f,mask,truth)
    report['lk_frames']=len(ids)
    if len(ids)>=2:
        point=localize(origins[ids],flow,f)
        if point is not None:
            report['lk_localization_mm']=float(1000*np.linalg.norm(point-marker))
    if not empty:
        report['noisy']=classify(task,origins,f,mask,noisy)
        report['lk']=classify(task,origins,f,ids,flow)
        report['reversed']=classify(task,origins,f,mask[::-1],uv[::-1])
        report['wrong_camera']=classify(task,origins,f,mask,uv[::-1])
        report['wrong_scale']=classify(task,origins*1.15,f,mask,uv)
        if ideal!=report['reversed']:raise ValueError('Joint order reversal is inconsistent')
        report['conditioned']=report['wrong_camera'] if kind=='bad_pose' else report['wrong_scale'] if kind=='bad_scale' else report['noisy']
    return report


def counts(rows,key):
    return dict(n=len(rows),correct=sum(r[key]==r['truth'] for r in rows),
        wrong=sum(r[key] is not None and r[key]!=r['truth'] for r in rows),
        abstained=sum(r[key] is None for r in rows))


def run(index,rig,texture):
    split,kind,truth=TEMPLATES[index]
    b,f=RIGS[rig]
    scene=endpoints(kind,rig,texture,mirror=(index+rig)%2==1)
    inputs=signature(scene,f)
    table,choices=choose(scene,b,f)
    # No truth access by the route chooser. Record one selection for repeated
    # hidden-world pairs before comparing either world's synthetic query.
    plans={k:dict(route=r,ids=table[r]['selected'],score=table[r]['compatible_area']) for k,r in choices.items()}
    outcomes={}
    for route in dict.fromkeys(choices.values()):
        origins=trajectory(route,b)
        rng=np.random.default_rng(601+rig*100+ROUTES.index(route)*10+TEXTURES.index(texture))
        outcomes[route]=[decision(scene[j],table[route]['rows'][j],origins,f,truth,rng,kind)
                         for j in table[route]['selected']]
    return dict(split=split,kind=kind,truth=truth,template=index,rig=rig,texture=texture,source_sha=inputs,mirrored=(index+rig)%2==1,
        routes=table,plans=plans,outcomes=outcomes)


def summarize(rows):
    summary={}
    for k in STRATEGIES:
        tasks=[t for row in rows for t in row['outcomes'][row['plans'][k]['route']]]
        motion=[r for r in tasks if r['criterion']=='motion']
        hidden=[r for r in tasks if r['criterion']=='existence']
        result=dict(routes=dict(Counter(row['plans'][k]['route'] for row in rows)),
                    differing_from_area=sum(row['plans'][k]['route']!=row['plans']['readable_area']['route'] for row in rows),
                    sum_area=sum(row['plans'][k]['score'] for row in rows),
                    ideal=counts(tasks,'ideal'),existence=counts(hidden,'ideal'),
                    **{a:counts(motion,a) for a in ['noisy','lk','reversed','wrong_camera','wrong_scale','conditioned']})
        for label in ['ideal_localization_mm','noisy_localization_mm','scale15_mm','lk_localization_mm']:
            distances=[r[label] for r in tasks if r[label] is not None]
            result[label]=dict(n=len(distances),median=float(np.median(distances)) if distances else None,
                               within5=sum(e<=5 for e in distances),max=max(distances,default=None))
        summary[k]=result
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['register','dev','sealed'])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    checked(a.out);a.out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    protocol=a.out/'protocol.json'
    expected=dict(code=sha(__file__),policy=POLICY,cv2=cv2.__version__)
    import json
    expected=json.loads(json.dumps(expected))
    if a.stage=='register' and not protocol.exists():
        write_json(protocol,expected)
    if read_json(protocol)!=expected:raise ValueError('Frozen design changed')
    if a.stage=='register':
        print('REGISTERED',sha(protocol),flush=True)
        return
    if a.stage=='sealed':
        reg=read_json(a.out/'dev.json')
        if reg['protocol']!=sha(protocol):raise ValueError('Seal developer group first')
        for rel,h in reg['receipts'].items():
            if sha(a.out/rel)!=h:raise ValueError('Changed development result')
    units=[];artifacts={}
    for i,(split,kind,truth) in enumerate(TEMPLATES):
        if split!=a.stage:continue
        for rig in range(len(RIGS)):
            for tx in TEXTURES:
                label=f'{split}/template{i}-rig{rig}-{tx}.json'
                out=a.out/label
                out.parent.mkdir(parents=True,exist_ok=True)
                if not out.exists():
                    start=time.monotonic()
                    row=run(i,rig,tx)
                    if time.monotonic()-start>POLICY['per_instance_max_seconds']:
                        raise TimeoutError('Controlled task over budget')
                    if split=='sealed' and kind=='hidden':
                        prior=read_json(a.out/f'dev/template5-rig{rig}-{tx}.json')
                        if row['source_sha']!=prior['source_sha'] or row['plans']!=prior['plans']:
                            raise ValueError('Identical input pairs must share plans')
                    write_json(out,dict(row,protocol=sha(protocol),seconds=time.monotonic()-start))
                row=read_json(out)
                if row['protocol']!=sha(protocol):
                    raise ValueError('Stale controlled run')
                units.append(row);artifacts[label]=sha(out)
    results=summarize(units)
    write_json(a.out/f'{a.stage}.json',dict(protocol=sha(protocol),receipts=artifacts,summary=results,
        scope='Designed actuator-sharing positive control. Ideal labels and known cameras. No P1 or P1b qualification by these proxies.',
        assumptions='Perfect silhouettes only for existence. LK starts at an ideal newly exposed marker. Packed footprint is a sum for separated tasks, no GPU timing.'))
    for k in STRATEGIES:
        print(a.stage,k,results[k]['sum_area'],results[k]['ideal'],results[k]['lk'],flush=True)


if __name__=='__main__':
    main()
