"""Separate post-freeze evaluation for R7. Never import from fitting code."""
import argparse,os,csv,time,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from . import real_anchor_surface as s
from .heldout_mesh_first_hit import camera, pfm_source, HELD, SIZE
from .r7_mesh import view,folder,parent,NS,IDS,scoped
from .r6_library import measures,compare
from .r6_weak_fast import table

def summarise(fn,keys,rows,fields):
    result=[]
    groups=sorted(set(tuple(x[k] for k in keys) for x in rows))
    for group in groups:
        subset=[x for x in rows if tuple(x[k] for k in keys)==group]
        out=dict(zip(keys,group))
        for k in fields:
            vals=[x[k] for x in subset if x[k] is not None]
            out[k]=float(np.mean(vals)) if vals else None
        result.append(out)
    table(fn,result)
    return result
def seeds():
    d=folder('R7')/'7A'
    old=folder('R6')/'tables/audited/DTU-sources.csv'
    prior=list(csv.DictReader(old.open(encoding='utf-8-sig')))
    keys=['accuracy_mm','completeness_mm','chamfer_mm']
    rows=[]; pairs=[]
    for n in NS:
        versions=parent(n)
        for seed in (23,41,73):
            data={}
            for arm in ('A0','gaussian'):
                src,=[v for v in prior if int(v['scan'])==n and v['arm']==arm]
                assert src['mesh']==versions['A0' if arm=='A0' else 'clean']['sha']
                if seed==23:
                    path=scoped(src['file'])
                    s.verified(path,src['sha'])
                else:
                    base=d/f'seed{seed}'/arm/f'scan{n}'
                    assert int((base/'score.rc').read_text())==0
                    path=base/'output/metrics.json'
                rec=s.read(path)
                assert rec['inputs']['mesh']==src['mesh']
                row=dict(scan=n,seed=seed,arm=arm,mesh=src['mesh'],source=str(path),sha=s.sha(path))
                row.update({k:rec[k] for k in keys})
                rows.append(row);data[arm]=row
            out=dict(scan=n,seed=seed)
            out.update({k:data['gaussian'][k]-data['A0'][k] for k in keys})
            pairs.append(out)
            print('pair',n,seed,*['%.7f'%out[k] for k in keys])
    table(d/'all.csv',rows);table(d/'paired.csv',pairs)
    for v in summarise(d/'means.csv',['seed'],pairs,keys):print(v)
    report=[]
    for n in NS:
        g=[x['chamfer_mm'] for x in pairs if x['scan']==n]
        report.append(dict(scan=n,mean=float(np.mean(g)),std=float(np.std(g,ddof=1)),
                    min=min(g),max=max(g),flips=(min(g)<0<max(g))))
    table(d/'spread.csv',report)
    s.put(d/'complete.json',dict(code=s.sha(Path(__file__)),source=s.sha(old),rows=len(rows),
          metrics=s.sha(d/'all.csv'),paired=s.sha(d/'paired.csv')))
def aged(mask,a,b):
    x=a[mask];y=b[mask]
    m=len(x)
    return dict(n=m,prior5=int((x<=5).sum()),trial5=int((y<=5).sum()),prior20bad=int((x>20).sum()),
                trial20bad=int((y>20).sum()),rescued=int(((x>20)&(y<=20)).sum()),
                damaged=int(((x<=20)&(y>20)).sum()),gain_sum=float((np.minimum(x,200)-np.minimum(y,200)).sum()))
def inputs(stage):
    r=folder('R7');d=r/stage/'input-score';d.mkdir(exist_ok=True,parents=True)
    assert not (d/'complete.json').exists()
    bank=r/('6F'+stage)/'frozen.json'
    assert bank.is_file()
    out=[];totals=[];proven={}
    for n in NS:
        k=f'scan{n}';proof=s.read(r/stage/k/'sealed.json')
        for cid in IDS:
            y,check=pfm_source(folder('R1'),folder('R2')/'data/frozen-surface-truth',n,cid)
            proven[f'{k}/{cid}']=check
            valid=(y>0)&np.isfinite(y)
            box=np.lib.stride_tricks.sliding_window_view(np.pad(y,1,constant_values=0),(3,3))
            interior=(np.min(box,axis=(2,3))>0)&(np.ptp(box,axis=(2,3))<=10.)
            for size in [256,512,1024]:
                assert s.sha(r/f'7B/{size}/{k}/sealed.json')==proof['source'][str(size)]
                w=view(n,size,cid); f=size//256
                def up(x):return np.repeat(np.repeat(x,f,axis=0),f,axis=1)
                Y=up(y);good=up(valid)
                P=w['pure'];G=w['g']
                e=measures(Y,G*1000);q=measures(Y,P*1000)
                masks=dict(pure=P>0,agree=w['agree'],strong=w['strong'],conflict=w['conflict'],
                    strong_conflict=w['conflict']&w['strong'],new=(P>0)&(G<=0),near=(P>0)&(G>0)&(P<G-.020),
                    far=(P>0)&(G>0)&(P>G+.020),weak_match=(P>0)&~w['strong'],
                    low=(P>0)&(w['contrast']<10),high=(P>0)&(w['contrast']>=10))
                for area,m in [('full',good),('smooth',up(interior))]:
                    for name,mask in masks.items():
                        out.append(dict(scan=n,cid=cid,size=size,area=area,group=name,den=int(m.sum()),**aged(mask&m,e,q)))
                for name in ['g','pure','guarded','unguarded']:
                    x=measures(Y,w[name]*1000)
                    totals.append(dict(scan=n,cid=cid,size=size,arm=name,n=int(good.sum()),
                                      loss=float(np.minimum(x[good],200).mean()),**compare(e[good],x[good])))
        table(d/'counts.csv',out);table(d/'cost.csv',totals)
    means=[]
    for size in [256,512,1024]:
        for area in ['full','smooth']:
            for name in masks:
                f=[v for v in out if v['size']==size and v['area']==area and v['group']==name]
                w={k:sum(v[k] for v in f) for k in ['n','den','prior5','trial5','prior20bad','trial20bad','rescued','damaged','gain_sum']}
                m=max(1,w['n'])
                means.append(dict(size=size,area=area,group=name,prior5pct=100*w['prior5']/m,
                    trial5pct=100*w['trial5']/m,trialBadpct=100*w['trial20bad']/m,**w))
    table(d/'pooled.csv',means)
    summarise(d/'cost_means.csv',['size','arm'],totals,['loss','H','Hgood','rescued'])
    for v in means:
        if v['area']=='full' and v['group'] in ('pure','strong','conflict','strong_conflict','new'):
            print(v['size'],v['group'],v['n'],*(round(v[k],3) for k in ('prior5pct','trial5pct','trialBadpct','rescued','damaged','gain_sum')))
    s.put(d/'complete.json',dict(code=s.sha(Path(__file__)),truth=proven,rows=len(out),
        frozen=s.sha(bank),count_sha=s.sha(d/'counts.csv'),loss_sha=s.sha(d/'cost.csv')))
def rays(n):
    key=f'scan{n}'
    uv=np.indices((SIZE,SIZE))[::-1].reshape(2,-1).T
    gt=[];ray=[];src=[]
    for cid in HELD:
        truth,h=pfm_source(folder('R1'),folder('R2')/'data/frozen-surface-truth',n,cid)
        gt.append(truth.ravel());src.append(h)
        ray.append(s.raw_rays(camera(folder('R1')/'data'/key/'cameras.npz',n,cid),uv))
    gt=np.concatenate(gt);use=(gt>0)&np.isfinite(gt)
    assert int(use.sum())==dict(zip(NS,[235653,208446,227972,176424]))[n]
    r=np.vstack(ray)[use]
    y=gt[use]
    reg=s.read(folder('R6')/'controls'/key/'registered.json')
    xyz=r[:,:3]+r[:,3:]*y[:,None]*.001
    weak=cKDTree(reg['weak']).query(xyz)[0]<=reg['radius_m']
    return r,y,weak,use,src
def evaluate(stage,n):
    root=folder('R7');k=f'scan{n}';f=root/('6F'+stage)/'frozen.json'
    bank=s.read(f)[k];d=root/stage/k/'eval'
    assert not (d/'complete.json').exists()
    d.mkdir(parents=True,exist_ok=True)
    for rec in bank.values():s.verified(scoped(rec['path']),rec['sha'])
    r,y,weak,valid,checks=rays(n)
    z={};rows=[]
    for arm in dict.fromkeys(['A0','clean',*bank]):
        src=bank[arm];time0=time.monotonic()
        mesh,scene=s.mesh_scene(Path(src['path']),2)
        depth,tri,_=s.cast(scene,r,2);del mesh,scene
        z[arm]=depth*1000.
        e=measures(y,z[arm]);ref=measures(y,z['clean'] if 'clean' in z else z['A0'])
        if arm=='A0':continue
        for a in (['A0',arm] if arm=='clean' else [arm]):
            e=measures(y,z[a])
            vals={f'L{cap}':float(np.minimum(e,cap).mean()) for cap in (5,20,50,100,200)}
            row=dict(scan=n,arm=a,sha=bank[a]['sha'],n=len(y),**vals,**compare(ref,e),miss=int((~np.isfinite(e)).sum()),
                hit2miss=int((np.isfinite(ref)&~np.isfinite(e)).sum()),miss2hit=int((~np.isfinite(ref)&np.isfinite(e)).sum()),
                before=int(((z[a]<y-20)&np.isfinite(e)).sum()),after=int(((z[a]>y+20)&np.isfinite(e)).sum()),
                within5=int((e<=5).sum()),weak_n=int(weak.sum()),weakL=float(np.minimum(e[weak],200).mean()) if weak.any() else None,
                H_raw=compare(measures(y,z['A0']),e)['H'],elapsed_s=time.monotonic()-time0)
            rows.append(row)
            print(n,a,round(row['L200'],5),round(100*row['H'],4),row['miss'],row['rescued'],flush=True)
            table(d/'metrics.csv',rows)
    s.npz_atomic(d/'all.npz',gt=y,weak=weak,valid=valid,**z)
    s.put(d/'complete.json',dict(code=s.sha(Path(__file__)),truth=checks,bank=s.sha(f),records=len(rows),
          scores=s.sha(d/'metrics.csv'),arrays=s.sha(d/'all.npz')))
def report(stage):
    r=folder('R7');rows=[];bank=r/('6F'+stage)/'frozen.json'
    for n in NS:
        d=r/stage/f'scan{n}/eval';p=s.read(d/'complete.json')
        assert s.sha(bank)==p['bank']
        with s.verified(d/'metrics.csv',p['scores']).open() as handle:
            for q in csv.DictReader(handle):
                rows.append({k:(v if k in ['arm','sha'] else float(v) if v else None) for k,v in q.items()})
    assert sum(v['n'] for v in rows if v['arm']=='clean')==848495
    table(r/stage/'scenes.csv',rows)
    info=summarise(r/stage/'avg.csv',['arm'],rows,['L200','L20','H','Hgood','weakL','miss','hit2miss','miss2hit','rescued','new','lost','before','after','within5','H_raw'])
    ref={q['scan']:q['L200'] for q in rows if q['arm']=='clean'}
    for v in info:
        group=[q for q in rows if q['arm']==v['arm']]
        assert len(group)==len(NS)
        v.update(maxH=max(q['H'] for q in group),wins=sum(q['L200']<ref[q['scan']] for q in group))
        print(v['arm'],*(round(v[k],6) if v[k]!=None else None for k in ['L200','maxH','wins','miss','weakL','rescued','new','lost']))
    table(r/stage/'summary.csv',info)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['seeds','inputs','held','summary'])
    p.add_argument('--scan',type=int,choices=NS);p.add_argument('--stage',default='7C')
    a=p.parse_args()
    if not a.stage.isalnum():raise ValueError(a.stage)
    if a.mode=='seeds':seeds()
    if a.mode=='inputs':inputs(a.stage)
    if a.mode=='held':evaluate(a.stage,a.scan)
    if a.mode=='summary':report(a.stage)

