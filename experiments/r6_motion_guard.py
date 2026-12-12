"""R6: account for motion error and weak depth sensitivity in cached video.

Prediction reads only original frame tracks, a reference pixel, verified camera
poses and peripheral controls. All central depth comparisons run after freeze.
Controlled stages are historical development seed 101 and seen repeat 137.
"""
import argparse
from pathlib import Path
import time
import cv2
import numpy as np

from e1 import readout
from e1.io import sha, load_npz, read_json, write_json
from . import r6_cached_readout as replay
from .r6_two_view import checked, save, depth

ARMS=['raw','direct','affine','fused','raw_quart_rms','raw_quart_risk','raw_bound20','fused_bound20','fused_bound5']
SPEC=dict(seeds=[101,137],arms=ARMS,source='historical',held_motion_model='robust affine residual on outer subset, validated on other outer rows',
          min_controls=8,min_eval=4,noise_floor_px=.25,frame_agreement_px=1.,limit_per_clip_s=120,
          bound='max(1.96*linearized sigma, leave-one-frame shift, alternative motion shift) in mm; heuristic',
          warning='Seed 137 was generated previously; the repeat is not blind. No P1 decision.')

def direct(ref,frames,p):
    rows=[p.copy()]
    for im in frames:
        q,ok=readout._pair(ref,im,p)
        idx=np.flatnonzero(ok)
        out=np.full_like(p,np.nan)
        if len(idx):
            keep=readout._similarity(ref,im,p[idx],q[idx])>.55
            out[idx[keep]]=q[idx[keep]]
        rows.append(out)
    return np.stack(rows)


def residuals(K,E,obs,xyz,held):
    # Unused landmarks in the pose check are split again for modelling and
    # comparison. They were never used in the original PnP solve.
    n=len(xyz)
    fit=held&((np.arange(n)//3)%2==0)
    corrected=obs.copy()
    stats=[]
    design=np.column_stack([(obs[0]-127.5)/128,np.ones(obs.shape[1])])
    for t in range(1,len(obs)):
        if not np.isfinite(E[t]).all():continue
        expected,z=readout._project(xyz,E[t],K)
        err=obs[t,:n]-expected
        good=np.isfinite(err).all(1)&(z>0)
        used=fit&good
        other=held&~fit&good
        if used.sum()<SPEC['min_controls'] or other.sum()<SPEC['min_eval']:continue
        x=design[:n][used];y=err[used]
        w=np.ones(len(x))
        for _ in range(4):
            coeff=np.linalg.solve(x.T@(x*w[:,None])+np.eye(3)*.05,x.T@(y*w[:,None]))
            w=1./np.maximum(1.,np.linalg.norm(y-x@coeff,axis=1))
        field=design@coeff
        before=np.linalg.norm(err[other],axis=1)
        after=np.linalg.norm(err[other]-field[:n][other],axis=1)
        activate=bool(np.median(after)<np.median(before) and np.percentile(after,90)<=np.percentile(before,90))
        if activate:corrected[t]-=field
        stats.append(dict(frame=t,train=int(used.sum()),evaluation=int(other.sum()),active=activate,
            before=float(np.median(before)),after=float(np.median(after))))
    return corrected[:,n:],stats


def infer(K,E,noise,p):
    trace={}
    solved=readout._triangulate(K,E,p,0,noise,trace)
    if solved is None:return None
    X,rms=solved
    valid=np.isfinite(E).all((1,2))&np.isfinite(p).all(1)
    ts=np.flatnonzero(valid)[1:]
    ray=X/X[2]
    a=(K@E[ts,:3,:3])@ray
    b=(K@E[ts,:3,3,None])[...,0]
    ph=a*X[2]+b
    jac=(a[:,:2]*ph[:,2:]-ph[:,:2]*a[:,2:])/(ph[:,2:]**2)
    # Repeated frame errors may correlate, so accompany the optimistic
    # uncertainty by a delete-one-frame change and an alternate pose change.
    sigma=np.maximum(np.maximum(noise[ts]/2.146,rms/np.sqrt(2)),SPEC['noise_floor_px'])
    information=np.sum((jac/sigma[:,None])**2)
    sd=1000*np.linalg.norm(ray)/np.sqrt(max(information,1.e-12))
    A=a[:,:2]-p[ts]*a[:,2:]
    B=p[ts]*b[:,2:]-b[:,:2]
    aa=np.sum(A*A,axis=1);ab=np.sum(A*B,axis=1)
    z=(ab.sum()-ab)/np.maximum(aa.sum()-aa,1.e-10)
    jack=float(1000*np.max(np.abs(z-X[2]))*np.linalg.norm(ray))
    return X,[rms,sd,jack,trace['max_parallax_px'],len(ts)]


def estimate(K,E,noise,traces,outer,hold,ref,frames):
    n=len(outer)
    raw=traces[:,n:]
    adj,diag=residuals(K,E,traces,outer,hold)
    one=direct(ref,frames,raw[0])
    # Require an independent direct match when available. Lost direct
    # matches are not extrapolated through a new chain.
    diff=np.linalg.norm(one-raw,axis=2)
    joint=adj+.5*(one-raw)
    joint[diff>SPEC['frame_agreement_px']]=np.nan
    result=dict(flow_gap=diff,affine_delta=adj-raw)
    for k,data in [('raw',raw),('direct',one),('affine',adj),('fused',joint)]:
        points=np.full((raw.shape[1],3),np.nan)
        metrics=np.full((len(points),5),np.nan)
        for j in range(len(points)):
            fit=infer(K,E,noise,data[:,j])
            if fit is not None:points[j],metrics[j]=fit
        result[k]=points;result[k+'_metrics']=metrics
    for k,alt in [('raw','affine'),('fused','raw')]:
        m=result[k+'_metrics']
        shift=1000*np.linalg.norm(result[k]-result[alt],axis=1)
        bound=np.maximum(np.maximum(1.96*m[:,1],m[:,2]),np.nan_to_num(shift,nan=np.inf))
        result[k+'_risk']=bound
        for eps in ([20] if k=='raw' else [5,20]):
            result[k+'_bound'+str(eps)]=np.where((bound<=eps)[:,None],result[k],np.nan)
    ids=np.flatnonzero(np.isfinite(result['raw']).all(1))
    for key,metric in [('rms',result['raw_metrics'][:,0]),('risk',result['raw_risk'])]:
        chosen=ids[np.argsort(metric[ids],kind='stable')[:(len(ids)+3)//4]]
        sample=np.full_like(result['raw'],np.nan)
        sample[chosen]=result['raw'][chosen]
        result['raw_quart_'+key]=sample
    return result,diag


def keys(seed):
    return [(n,m,f'scan{n}/seed{seed}/{m}') for n in replay.SCANS for m in replay.MOTIONS]


def freeze(a,seed):
    frozen={}
    root=a.out/f'seed{seed}';root.mkdir(exist_ok=True,parents=True)
    for n,m,key in keys(seed):
        start=time.monotonic()
        cam=replay.load(a.r3,n)
        frames,meta=replay.clip(a.interface,n,seed,m,cam)
        cache=checked(a.cache/key)
        audit=read_json(checked(cache/'result.json'))
        if (audit['identity']['clip']!=meta or audit['identity']['source']!=cam['source'] or
                audit['npz']!=sha(checked(cache/'traces.npz')) or
                sha(cache/'result.json')!=read_json(a.cache/'summary.json')['unit_hashes'][key]):
            raise ValueError('Archived replay mismatch')
        source=load_npz(cache/'traces.npz')
        np.testing.assert_array_equal(cam['row'],source['row'])
        d=checked(a.out/key);d.mkdir(parents=True,exist_ok=True)
        identity=dict(protocol=sha(a.out/'protocol.json'),clip=meta,original=sha(cache/'result.json'))
        if not (d/'freeze.json').exists():
            n_outer=len(source['hold'])
            # Central xyz are deliberately excluded from all estimation calls.
            res,stats=estimate(cam['K'],source['poses'],source['noise'],source['traces'],
                               source['xyz'][:n_outer],source['hold'],cam['ref'],frames)
            np.testing.assert_allclose(source['ordered'],res['raw'],equal_nan=True,atol=1.e-8)
            save(d/'prediction.npz',**res)
            elapsed=time.monotonic()-start
            if elapsed>SPEC['limit_per_clip_s']:raise TimeoutError('Clip time')
            write_json(d/'freeze.json',dict(identity=identity,report=stats,npz=sha(d/'prediction.npz'),time_s=elapsed))
        rec=read_json(d/'freeze.json')
        if rec['identity']!=identity or rec['npz']!=sha(d/'prediction.npz'):raise ValueError('Prediction changed')
        frozen[key]=sha(d/'freeze.json')
    write_json(root/'cohort.json',frozen)
    print('FROZEN',seed,len(frozen),flush=True)


def median(x):
    x=np.asarray(x)
    valid=np.isfinite(x)
    return float(np.median(x[valid])) if valid.any() else None


def describe(data):
    result={}
    raw=data['raw']
    present=np.isfinite(raw)
    for name in ARMS:
        y=data[name];sel=np.isfinite(y)
        good=sel&(y<=5)
        peer=present&sel
        valid=sel&np.isfinite(data[name+'_pfm'])
        err=data[name+'_pfm']
        result[name]=dict(n=int(sel.sum()),good5=int(good.sum()),wrong20=int((sel&(y>20)).sum()),
            median_mm=median(y),same_as_raw_n=int(peer.sum()),same_raw_median=median(raw[peer]),
            same_new_median=median(y[peer]),rescued=int((good&~(raw<=5)).sum()),
            lost_good=int(((raw<=5)&~good).sum()),pfm_n=int(valid.sum()),
            pfm5=int((valid&(err<=5)).sum()),pfm20=int((valid&(err>20)).sum()))
    diagnostics={}
    for label,mask in [('ok',raw<=5),('bad',raw>20),('all',present)]:
        diagnostics[label]=dict(n=int(mask.sum()),**{k:median(data[k][mask]) for k in [
            'rms','sd_mm','jack_mm','parallax','frame_count','raw_risk','flow_gap','trace_resid_px','aligned_fraction',
            'linearized_mm','abs_linearization_resid_mm','affine_delta_px']})
    return dict(methods=result,diagnostics=diagnostics)


def diagnostics(cam,source,pred,pfm):
    n=len(source['hold'])
    obs=source['traces'][:,n:]
    E=source['poses']
    xyz=source['xyz'][n:]
    p=obs[0]
    x,y=np.rint(np.clip(p,1,254)).astype(int).T
    neigh=np.stack([pfm[y+i,x+j] for i in [-1,0,1] for j in [-1,0,1]],1)
    support=np.isfinite(neigh).all(1)&(neigh.min(1)>0)&(np.ptp(neigh,axis=1)<=.010)
    result={}
    for k in ARMS:
        result[k]=1000*np.linalg.norm(pred[k]-xyz,axis=1)
        result[k+'_pfm']=np.where(support,1000*abs(pred[k][:,2]-pfm[y,x]),np.nan)
    for j,name in enumerate(['rms','sd_mm','jack_mm','parallax','frame_count']):
        result[name]=pred['raw_metrics'][:,j]
    result['raw_risk']=pred['raw_risk']
    for key in ['trace_resid_px','aligned_fraction','linearized_mm','abs_linearization_resid_mm','flow_gap','affine_delta_px']:
        result[key]=np.full(len(p),np.nan)
    for j in np.flatnonzero(np.isfinite(result['raw'])):
        ts=np.flatnonzero(np.isfinite(obs[:,j]).all(1)&np.isfinite(E).all((1,2)))[1:]
        ray=xyz[j]/xyz[j,2]
        a=(cam['K']@E[ts,:3,:3])@ray
        z=xyz[j,2];b=(cam['K']@E[ts,:3,3,None])[...,0]
        ph=a*z+b
        jac=(a[:,:2]*ph[:,2:]-ph[:,:2]*a[:,2:])/(ph[:,2:]**2)
        residual=obs[ts,j]-ph[:,:2]/ph[:,2:]
        inner=float((jac*residual).sum())
        slope=float((jac*jac).sum())
        delta=inner/max(slope,1.e-10)
        result['trace_resid_px'][j]=np.sqrt((residual**2).sum(1).mean())
        result['aligned_fraction'][j]=inner**2/max(slope*(residual**2).sum(),1.e-10)
        result['linearized_mm'][j]=1000*abs(delta)*np.linalg.norm(ray)
        result['abs_linearization_resid_mm'][j]=1000*abs(pred['raw'][j,2]-z-delta)*np.linalg.norm(ray)
        result['flow_gap'][j]=median(pred['flow_gap'][ts,j])
        result['affine_delta_px'][j]=median(np.linalg.norm(pred['affine_delta'][ts,j],axis=1))
    return result


def score(a,seed):
    cohort=read_json(a.out/f'seed{seed}/cohort.json')
    if set(cohort)!={key for _,_,key in keys(seed)}:raise ValueError('Missing predictions')
    for key,h in cohort.items():
        d=a.out/key
        note=read_json(d/'freeze.json')
        if (h!=sha(d/'freeze.json') or note['npz']!=sha(d/'prediction.npz')
            or note['identity']['protocol']!=sha(a.out/'protocol.json')
            or note['identity']['original']!=sha(a.cache/key/'result.json')):
            raise ValueError('Changed prediction')
    groups={};truth={};summary={}
    for n,m,key in keys(seed):
        camera=replay.load(a.r3,n)
        pfm,truth[str(n)]=depth(a.truth,n,25)
        d=a.out/key
        predicted=load_npz(d/'prediction.npz')
        old=a.cache/key
        if sha(old/'traces.npz')!=read_json(old/'result.json')['npz']:raise ValueError('Changed traces')
        arr=diagnostics(camera,load_npz(old/'traces.npz'),predicted,pfm)
        save(d/'score.npz',**arr)
        write_json(d/'score.json',dict(summary=describe(arr),npz=sha(d/'score.npz')))
        for label in ([f'scan{n}','motion'] if m!='stationary' else ['stationary']):
            groups.setdefault(label,[]).append(arr)
    for key,values in groups.items():
        merged={k:np.concatenate([d[k] for d in values]) for k in values[0]}
        summary[key]=describe(merged)
    write_json(a.out/f'seed{seed}/summary.json',dict(cohort=sha(a.out/f'seed{seed}/cohort.json'),truth=truth,groups=summary,
         note='Three-dimensional disagreement with central measured landmarks. PFM is post-freeze optical-z at supported raster pixels. Linearization is an attribution, not independent evidence.'))
    for k,row in summary['motion']['methods'].items():
        print(seed,k,*[row[t] for t in ['n','good5','wrong20','median_mm','pfm_n','pfm5','pfm20']],flush=True)
    print(seed,'DIAG',summary['motion']['diagnostics'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['freeze','score'])
    for key in ['cache','r3','interface','out','truth']:
        p.add_argument('--'+key,type=Path,required=key!='truth')
    a=p.parse_args()
    if (a.stage=='score')!=(a.truth is not None):p.error('Use --truth only for score')
    for x in [a.r3,a.interface,a.cache,a.out,a.truth]:
        if x is None:continue
        checked(x)
        if x!=a.out and x.resolve() in a.out.resolve().parents:
            p.error('Independent output required')
    cv2.setNumThreads(1)
    a.out.mkdir(exist_ok=True,parents=True)
    spec=dict(params=SPEC,reader=sha(readout.__file__),driver=sha(__file__),base=sha(replay.__file__),cache=sha(a.cache/'summary.json'))
    if a.stage=='freeze' and not (a.out/'protocol.json').exists():
        write_json(a.out/'protocol.json',spec)
    if read_json(a.out/'protocol.json')!=spec:raise ValueError('Protocol changed')
    for seed in SPEC['seeds']:
        (freeze if a.stage=='freeze' else score)(a,seed)


if __name__=='__main__':
    main()
