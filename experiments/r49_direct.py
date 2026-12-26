"""49C diagnostic only. No information from this script is used to generate a field.
Evaluate source axial depth on integer-nearest reference and point-to-scan distance
at fixed source IDs. No pooling across scenes for coverage or ranking.
"""
import os,sys,time,gc,csv,math
from pathlib import Path
from statistics import mean
from collections import defaultdict
import numpy as np,torch,cv2
from scipy.spatial import cKDTree
import open3d as o
from experiments import r42_geo as geo,r46_score as zone,r46_fifteen_eval as E,r43_record as R
import r49_init as I
from r48_front import J,DEV,SIX,sets,load,save,k,sha,read,init
from r48_factor import allfiles
HERE=Path(__file__).resolve();VERSION=sha(HERE)
ROOT=J/'reports/49-direct'
NOMINAL=[.50,.80,.90];GAUSS=[.6744897502,1.2815515655,1.644853627]
def profiles(n,w):
    ref=geo.Zones(n) if n in DEV else zone.Zones(n)
    rows=[];rays=[];origins=[];z=w['z']
    u,v=np.meshgrid(np.arange(672),np.arange(504));p=np.stack((u,v,np.ones_like(u)),2)
    for i,(K,e) in enumerate(zip(w['K'],w['E'])):
        m=ref.K[i].cpu().numpy()
        np.testing.assert_allclose(e,ref.E[i].cpu().numpy(),atol=1e-6)
        uv=p@np.linalg.inv(K.astype('f8')).T
        idx=np.rint((uv@m.T)[...,:2]).astype('i4')
        assert idx.min()>=0 and idx[...,0].max()<1600 and idx[...,1].max()<1200
        rows.append(ref.refs[i].cpu().numpy()[idx[...,1],idx[...,0]])
        rays.append(uv@e[:3,:3]);origins.append(-1000.*e[:3,3]@e[:3,:3])
    return np.stack(rows),np.stack(rays),np.stack(origins)[:,None,None,:],ref.hashes
def repetitive(w):
    x=k.T(w['rgb']).mean(-1)/255.
    pool=lambda a:torch.nn.functional.avg_pool2d(a[:,None],7,1,3)[:,0]
    contrast=(pool(x*x)-pool(x).square()).clamp_min(0.).sqrt()
    near=[]
    for ax in (1,2):
        for off in (-8,-4,4,8):
            a=pool((x-x.roll(off,ax)).abs())
            near.append(a)
    repeat=(torch.stack(near).amin(0)<.04)&(contrast>8/255)
    repeat[:,:12]=False;repeat[:,-12:]=False;repeat[:,:,:12]=False;repeat[:,:,-12:]=False
    return k.arr(repeat)
def nearest(kd,y,dirs,c,z):
    valid=y>0
    points=(np.asarray(z,dtype=np.float64)[...,None]*1000*dirs+c)[valid]
    d,idx=kd.query(points,k=1,eps=0.,workers=5)
    assert np.isfinite(d).all()
    out=np.zeros(y.shape,np.float64);out[valid]=d
    return out
def stats(x,t=5.):
    return dict(avg=float(np.minimum(x,20.).mean()),hit5=100.*float(np.mean(x<=t)),
                hit1=100.*float(np.mean(x<=1)),bad20=100.*float(np.mean(x>20.)),med=float(np.median(x)))
def evalmask(n,tag,stage,z,ref,masks,pts=None):
    # Arrays with no exported surface have infinite error and pay the full cap.
    y=np.where(z>.01,z.astype(float)*1000.,np.inf);e=np.abs(y-ref)
    out=[]
    for i in range(3):
        for key,m in masks.items():
            sel=(ref[i]>0)&m[i]
            if not sel.any():continue
            row=dict(scan=n,view=i,tag=tag,stage=stage,part=key,n=int(sel.sum()),**stats(e[i][sel]))
            if pts is not None:row.update({'point_'+t:b for t,b in stats(pts[i][sel]).items()})
            out.append(row)
    return out
def summarize(rows,fields,metrics):
    g=defaultdict(list)
    for r in rows:g[tuple(r[k0] for k0 in fields)].append(r)
    out=[]
    for group,a in g.items():
        s=dict(zip(fields,group))
        for t in metrics:
            v=[float(r[t]) for r in a if t in r and r[t] not in (None,'')]
            if v:s[t]=mean(v)
        out.append(s)
    return out
def loadsealed(task,group,n):
    d=J/'results'/task
    lock=read(d/(group+'-sealed.json'))
    p=d/I.rel(n);marker=p/'sealed.json';v=R.read(marker,lock[str(n)])
    for tag,h in v['cells'].items():R.match(p/tag/'verified.json',h)
    return p,v
def gather(n,group,paired):
    tic=time.monotonic();d=ROOT/group/I.rel(n)
    src=I.input_path(n);parent,sp=loadsealed('49A',group,n)
    base,bt=loadsealed('49C',group,n)
    candidates=[(parent,sp,base,bt)]
    if paired:
        box,b0=loadsealed('49Bfix',group,n);run,c0=loadsealed('49H',group,n)
        candidates.append((box,b0,run,c0))
    request=dict(group=group,scan=n,program=VERSION,inputs=sha(src/'verified.json'),
              stages=[[sha(a/'sealed.json'),sha(b/'sealed.json')] for a,u,b,v in candidates])
    if (d/'verified.json').exists():R.verify(d,request);return
    R.put(d/'request.json',request)
    w=load(src/'evidence.npz')
    ref,rays,c,hashes=profiles(n,w)
    scanner=E.dataset(n)/E.gtlist(n)[2]
    ground=E.ground(n);assert sha(scanner)==ground[E.gtlist(n)[2]]
    cloud=o.io.read_point_cloud(str(scanner));kd=cKDTree(np.asarray(cloud.points),leafsize=24,balanced_tree=True,compact_nodes=True)
    anchors=load(parent/'anchors.npz');m=w['keep'].astype(bool)
    assert np.array_equal(np.flatnonzero(m),anchors['point_id'])
    z=w['z'].astype('f8');y=z*np.exp(.001*w['delta'])*1000.;obs=np.abs(y-ref)
    valid=ref>0;repeat=repetitive(w)
    masks=dict(all=np.ones_like(m),direct=m,propagated=~m,paired=m&(anchors['support']==2),single=m&(anchors['support']==1),
               conflict=anchors['conflict'].astype(bool),repeated=m&repeat,unique=m&~repeat)
    if 'D4' in sp['cells']:
        win=load(parent/'D4/result.npz')['window']
        # Explicit centre coordinates as in prediction. Every incident fallback contributes.
        v,u=torch.meshgrid(torch.arange(504,device='cuda'),torch.arange(672,device='cuda'),indexing='ij')
        pts=torch.stack([(u-31.5)/(32*19)*2-1,(v-31.5)/(32*14)*2-1],-1)
        b=torch.nn.functional.grid_sample(1.-k.T(win)[:,None].float(),pts[None].expand(3,-1,-1,-1),align_corners=True,padding_mode='border')[:,0]
        masks.update(any_fallback=k.arr(b>1e-6),no_fallback=k.arr(b<=1e-6),full_fallback=k.arr(b>.99999))
    if paired:
        aux=load(box/'ranges/ranges.npz')
        ok=aux['valid']&np.isfinite(aux['s'])&m;possible=valid&ok
        masks.update(edge=aux['edge'],flat=~aux['edge'],weak=m&(aux['jac']<.1),strong=m&(aux['jac']>=.2),admissible=aux['allowed'])
        # IDs and source error are post-hoc labels. They never go into a constructor.
        r=[];coverage=[];subset=[]
        for i in range(3):
            sel=possible[i];direct=m[i];b=valid[i]&direct
            assert sel.sum()>100
            coverage.append(dict(scan=n,view=i,total=sel.size,observed=int(direct.sum()),truth=int(valid[i].sum()),eval_anchor=int(b.sum()),
                invalid=int((~direct).sum()),no_interval=int((direct&~ok[i]).sum()),degenerate=int((direct&(aux['lower'][i]>=aux['upper'][i])).sum()),
                useful=int(sel.sum()),sigma_mm=float(np.median(aux['s'][i][sel])),band_mm=float(np.median((aux['upper'][i]-aux['lower'][i])[sel]*1000.)),
                exact_hit=100*float(np.mean((ref[i][sel]>=aux['lower'][i][sel]*1000)&(ref[i][sel]<=aux['upper'][i][sel]*1000)))))
            error=obs[i][sel];s=aux['s'][i][sel]
            subset.append(dict(id=(i*504*672+np.flatnonzero(sel)).astype('i4'),sigma=s,error=error.astype('f4')))
            ranks=dict(combined=s,linear=aux['s0'][i][sel],support=-anchors['support'][i][sel].astype(float),cycle=-anchors['weight'][i][sel],
                baseline=-aux['jac'][i][sel],random=np.random.default_rng(520023+i).random(len(s)))
            tie=np.random.default_rng(492023+i).random(len(s))
            for method,rank in ranks.items():
                order=np.lexsort((tie,rank))
                for keep in [.5,.75,1.]:
                    a=order[:int(keep*len(rank))]
                    r.append(dict(scan=n,view=i,method=method,keep=keep,n=len(a),**stats(error[a])))
        save(d/'reliability.npz',**{key:np.concatenate([q[key] for q in subset]) for key in subset[0]})
        R.table(d/'risk.csv',r);R.table(d/'intervals.csv',coverage)
    rows=evalmask(n,'anchor','direct',y*.001,ref,{t:a&m for t,a in masks.items()})
    print('DIRECT',n,kd.n,int(valid.sum()),round(time.monotonic()-tic,2),flush=True)
    for a,sa,b,sb in candidates:
        assert set(sa['cells'])==set(sb['cells'])
        for tag in read(a.parent/(group+'.json'))['run_arms']:
            ca=a/tag;cb=b/tag
            av=R.verify(ca);bv=R.verify(cb)
            assert av['hashes']==bv['request']['w']
            ini=load(ca/'result.npz')['center'];final=load(cb/'median.npz')['z']
            t=sb['traces'][tag]
            move=b/('move-'+tag);snap=b/('snapshot-'+tag)
            R.match(move/'verified.json',t['movement']);R.match(snap/'verified.json',t['measurement'])
            R.verify(move);R.verify(snap)
            motion=load(move/'state.npz')['z'];step=load(snap/'update.npz')['z']
            point=nearest(kd,ref,rays,c,ini)
            for stage,v in [('center',ini),('motion',motion),('solve',step),('fitted',final)]:
                rows+=evalmask(n,tag,stage,v,ref,masks,point if stage=='center' else None)
            print('SCORED',n,tag,round(time.monotonic()-tic,2),flush=True)
    R.table(d/'depth.csv',rows)
    R.seal(d,request,allfiles(d),truth=hashes,ground=ground,eval_s=time.monotonic()-tic);R.verify(d)
def table(x):
    with x.open() as f:return list(csv.DictReader(f))
def cross(d):
    scans=sets['dev']
    arrays={n:load(d/I.rel(n)/'reliability.npz') for n in scans}
    factors={n:v['error'].astype(float)/v['sigma'] for n,v in arrays.items()}
    out=[];risks=[];cover=[]
    for n,v in arrays.items():
        held=factors[n]
        trained=[factors[t] for t in scans if t!=n]
        # Equal total weight per training scene, not per sampled anchor.
        u=np.concatenate(trained);wt=np.concatenate([np.full(len(q),1/(3.*len(q))) for q in trained])
        idx=np.argsort(u);p=np.cumsum(wt[idx])
        quant=u[idx[np.searchsorted(p,NOMINAL)]]
        for i in range(3):
            ids=(v['id']//(504*672))==i
            for method,value in [('none',GAUSS),('loo',quant)]:
                for nom,c in zip(NOMINAL,value):
                    width=2*c*v['sigma'][ids]
                    out.append(dict(scan=n,view=i,train='|'.join(str(t) for t in scans if t!=n) if method=='loo' else 'none',
                         method=method,nominal=nom,factor=c,n=int(ids.sum()),coverage=100*float(np.mean(held[ids]<=c)),
                         mean_width=float(width.mean()),median_width=float(np.median(width)),p90=float(np.quantile(width,.9))))
        risks+=table(d/I.rel(n)/'risk.csv');cover+=table(d/I.rel(n)/'intervals.csv')
    R.table(d/'calibration.csv',out);R.table(d/'risk.csv',risks);R.table(d/'intervals.csv',cover)
    for raw,name,cols,metrics in [(out,'calibration',['method','nominal'],['coverage','mean_width','median_width','p90']),
                (risks,'risk',['method','keep'],['avg','hit5','hit1','bad20','med'])]:
        scene=summarize(raw,['scan']+cols,metrics);summary=summarize(scene,cols,metrics)
        R.table(d/(name+'-scene.csv'),scene);R.table(d/(name+'-summary.csv'),summary)
        for r in summary:
            if name=='calibration' or r['method'] in ('combined','cycle','support','random'):
                print(name,*[r[k] for k in cols],*[round(r[k],4) for k in metrics],flush=True)
@torch.no_grad()
def main(group):
    init();k.reset39();k.precise();paired=(group=='dev' or read(I.ROOT/'decision.json')['D8'])
    assert group in ('dev','six')
    d=ROOT/group;rows=[];manifest={}
    for n in sets[group]:
        gather(n,group,paired);gc.collect()
        path=d/I.rel(n);manifest[str(n)]=sha(path/'verified.json')
        rows+=table(path/'depth.csv')
    fields=['tag','stage','part'];metrics=['avg','hit5','hit1','bad20','med','point_avg','point_hit5','point_hit1','point_med']
    scene=summarize(rows,['scan']+fields,metrics)
    avg=summarize(scene,fields,metrics)
    R.table(d/'scene.csv',scene);R.table(d/'depth-mean.csv',avg)
    for r in avg:
        if r['part']!='all':continue
        if r['stage']=='center':
            print('CENTER',r['tag'],*[round(r[t],5) for t in ['avg','hit5','point_avg','point_hit1']],flush=True)
        if r['stage']=='fitted':print('FINAL',r['tag'],round(r['avg'],5),round(r['hit5'],5),flush=True)
    if group=='dev':cross(d)
    R.seal(d,dict(group=group,program=VERSION,scenes=manifest),sorted(d.glob('*.csv')))
    print('LOCK',group,R.sha(d/'verified.json'),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
