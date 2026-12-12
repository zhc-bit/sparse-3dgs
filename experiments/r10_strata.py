"""Post-freeze only. Assign held-out points to original 1600x1200 input-depth strata.
No GT-derived masks are exposed to the builders, or exported at pixel resolution.
"""
import argparse,time
from pathlib import Path
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder
from .r7_score import rays,pfm_source,measures,summarise,table
from .dtu import HASHES
from e1.prepare import _calibration

def reference(n,c):
    a=folder('R1');b=folder('R2')/'data/frozen-surface-truth'
    small,h=pfm_source(a,b,n,c)
    pfm=b/f'scan{n}'/f'depth_map_{c:04d}.pfm'
    if c==25 and not pfm.exists():pfm=a/'data/audit'/f'scan{n}_25.pfm'
    with io.verified(pfm,h).open('rb') as f:
        assert f.readline().strip()==b'Pf' and f.readline().split()==[b'1600',b'1200'] and float(f.readline())==-1
        g=np.fromfile(f,'<f4').reshape(1200,1600)[::-1]
    y=np.floor((np.arange(256)+.5)*(1200/256)).astype(int)
    np.testing.assert_array_equal(g[np.ix_(y,y+200)],small)
    return g,h

def classify(n,xyz):
    checks={}
    count={key:np.zeros(len(xyz),np.int8) for key in
             'inside inhidden invisible valid full hidden visible outside rescued front clean robust'.split()}
    with np.load(io.verified(folder('R1')/f'data/scan{n}/cameras.npz',HASHES[n][0])) as cam:
        for c in IDS:
            z,h=reference(n,c);checks[c]=h
            K,E,_,_=_calibration(dict(camera_id=int(c),size=[1600,1200]),cam)
            P=(xyz*1000.)@E[:3,:3].T+E[:3,3];q=P@K.T
            u=q[:,:2]/np.maximum(q[:,2:],1.e-7);x,y=np.rint(u).astype('i8').T
            full=(P[:,2]>0)&(x>=0)&(x<1600)&(y>=0)&(y<1200)
            inside=full&(x>=200)&(x<1400)
            x=x.clip(0,1599);y=y.clip(0,1199)
            t=z[y,x];ok=full&np.isfinite(t)&(t>0)
            vis=ok&(np.abs(t-P[:,2])<=5)
            occ=ok&(P[:,2]>t+5)
            i,j=np.floor(u).astype('i8').T
            good=full&(i>=0)&(j>=0)&(i<1599)&(j<1199)
            i=i.clip(0,1598);j=j.clip(0,1198)
            four=np.stack([z[j+u0,i+v0] for u0 in [0,1] for v0 in [0,1]])
            strong=good&np.all((four>0)&np.isfinite(four),axis=0)
            for k,b in dict(inside=inside,invisible=inside&vis,inhidden=inside&occ,valid=ok,full=full,hidden=occ,visible=vis,
                  outside=full&~inside,rescued=vis&~inside,front=ok&(P[:,2]<t-5),
                  clean=strong&np.all(np.abs(four-P[:,2])<=5,axis=0),
                  robust=strong&np.all(P[:,2]>four+5,axis=0)).items():count[k]+=b
    a=count;inside=a['inside'];full=a['full'];vis=a['invisible']>0;new=a['rescued']>0
    old=(inside>0)&(a['inhidden']==inside)
    hide=(full>0)&(a['hidden']==full)
    # A partition by native input-depth visibility + explicitly overlapping diagnostic subsets.
    u={'crop_visible':vis,'new_visible':~vis&new,'full_out':full==0,
       'full_occ':hide,'uncertain':(full>0)&~vis&~new&~hide}
    assert np.all(np.stack(list(u.values())).sum(0)==1)
    u.update(all=np.ones(len(xyz),bool),old_occ=old,old_occ_seen=old&new,old_occ_occ=old&hide,
       occ_all3=(a['hidden']==3),robust_all3=(a['robust']==3),true_rim=(~vis&new&(a['clean']>0)),
       crop_out=inside==0,before=(a['front']>0),full_missing=(a['valid']<full))
    return u,checks
def audit(stage,parents,env='R10'):
    root=folder(env);d=root/stage;out=d/'strata';out.mkdir(exist_ok=True)
    if (out/'verified.json').is_file():raise FileExistsError(out)
    lock=root/('6F'+stage)/'frozen.json';book=io.read(lock)
    rows=[];summary=[];sources={};t=time.monotonic()
    for n in NS:
        k=f'scan{n}';v=d/k/'eval';src=io.read(v/'complete.json');assert src['bank']==io.sha(lock)
        ray,y,_,_,cf=rays(n)
        xi=ray[:,:3]+ray[:,3:]*y[:,None]*.001
        masks,checks=classify(n,xi)
        sources[n]=dict(held=cf,inputs=checks,arrays=src['arrays'])
        with np.load(io.verified(v/'all.npz',src['arrays'])) as f:
            np.testing.assert_array_equal(y,f['gt'])
            errors={k0:measures(y,f[k0]) for k0 in book[k]}
        for p in parents:
            e=errors[p];hit=np.isfinite(e);old=e<=20
            for la,m in masks.items():
                summary.append(dict(scan=n,parent=p,group=la,n=int(m.sum()),absent=int((m&~hit).sum()),
                      bad=int((m&~old).sum()),base=float(np.minimum(e[m],200).sum()/len(y)),
                      gap=float(200.*(m&~hit).sum()/len(y))))
            for arm,a in errors.items():
                now=np.isfinite(a);add=~hit&now;loss=np.minimum(e,200)-np.minimum(a,200)
                for la,m in masks.items():
                    take=m&add
                    rows.append(dict(scan=n,parent=p,arm=arm,group=la,n=int(m.sum()),added=int(take.sum()),new5=int((take&(a<=5)).sum()),
                      new20=int((take&(a<=20)).sum()),bad50=int((take&(a>50)).sum()),new200=int((take&(a>=200)).sum()),
                      hurt=int((m&old&(a>20)).sum()),rescued=int((m&~old&(a<=20)).sum()),lost=int((m&hit&~now).sum()),
                      gain5=int((m&(a<=5)).sum()-(m&(e<=5)).sum()),gain20=int((m&(a<=20)).sum()-(m&old).sum()),
                      available=int((m&~hit).sum()),mass=float(loss[m].sum()/len(y)),add_gain=float(loss[take].sum()/len(y)),
                      old_gain=float(loss[m&hit].sum()/len(y)),L5=float(np.minimum(a[m],5).sum()/len(y)),
                      L20=float(np.minimum(a[m],20).sum()/len(y)),L200=float(np.minimum(a[m],200).sum()/len(y))))
        print('READY',n,len(rows),flush=True)
    table(out/'per_scene.csv',rows);table(out/'base.csv',summary)
    part=summarise(out/'reference.csv',['parent','group'],summary,list(summary[0])[3:])
    for x in part:
        if x['parent']==parents[0]:
            print('ref',x['group'],*[round(x[k]*4 if k in ['n','absent','bad'] else x[k],5) for k in ['n','absent','bad','base','gap']])
    agg=summarise(out/'group.csv',['parent','arm','group'],rows,list(rows[0])[4:])
    short=[]
    for x in agg:
        if x['group']!='all':continue
        fields=['added','new5','new20','bad50','new200','hurt','rescued','lost','gain5','gain20']
        r={k:int(round(x[k]*4)) for k in fields}
        r.update(parent=x['parent'],arm=x['arm'],P20=r['new20']/max(r['added'],1),P5=r['new5']/max(r['added'],1))
        r.update({k:x[k] for k in ['mass','add_gain','old_gain','L5','L20','L200']})
        short.append(r)
        if x['parent']==parents[0] and x['arm'] not in ['A0','clean','connected','ov_union','ov_union_safe','fullfuse512']:
            print('arm',x['arm'],*[r[k] for k in fields],*[round(r[k],5) for k in ['mass','L20','L200']])
    table(out/'totals.csv',short)
    files={p.name:io.sha(p) for p in out.glob('*.csv')}
    io.put(out/'verified.json',dict(code=io.sha(Path(__file__)),parents=parents,bank=io.sha(lock),inputs=sources,files=files,seconds=time.monotonic()-t))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stage',required=True);a.add_argument('--parents',nargs='+',required=True)
    a.add_argument('--root',default='R10');s=a.parse_args();assert s.stage.isalnum() and s.root.isalnum()
    audit(s.stage,s.parents,s.root)

