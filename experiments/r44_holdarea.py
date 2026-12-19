"""Audit strict hidden-area gains and all-zone costs of frozen additions.
Every claim binds the scanner sample, camera, changed pixel and physical donor.
"""
import argparse,time,gc
import numpy as np, torch
from scipy.spatial import cKDTree
from . import r44_holdread as U,r44_pairmatch as C
from .r44_pairmatch import J,H,R,P,A,N,F,L,rk,rec,sh
PINS={"24":"6896f1992a58672aa49f24af33bc7e4b46d9738e4d41e08fcfb431276ef4e531","37":"f03125bf64a1d237d612cae3a846e310c175e5085f6e9e9c03fd9af49de7d067","40":"a57278fb308337148f1975820d7394c32a52d0f730e8e031997770da4ed4701c","106":"4becc2be078423e52fe270c19b2469be01e10cfc6a6780d8d3cfd5c63ec15640"}
def join(frame,q,ref,pix,wire,offset):
    px=q['pixel'];assert (q['previous']<0).all() and (q['now']>=0).all()
    assert np.array_equal(q['task']>=0,q['now']>=offset)
    wire.fill_(-1)
    wire[torch.as_tensor(px,dtype=torch.long,device='cuda')]=torch.arange(len(px),device='cuda',dtype=torch.int32)
    mapped=wire[pix];sel=torch.where(mapped>=0)[0]
    j=sh.numpy(mapped[sel]);i=sh.numpy(ref[sel]);p=px[j];assert (q['zone'][j]>=0).all()
    z=q['z_trial'].astype('f8')*1000.;error=abs(z-q['measured'])
    hit=R.P.unproject(np.column_stack((p%1600,p//1600)),z[j]*.001,q['K'],q['E'])*1000.
    x=dict(i=i.astype('i4'),v=np.full(len(i),frame,'i2'),px=p,act=q['action'][j],task=q['task'][j],
        zone=q['zone'][j],good=error[j]<=5.,error=error[j],hit=hit)
    use=q['zone']>=0;new=q['task']>=0;good=error<=5.
    return x,dict(changes=int(use.sum()),new=int((new&use).sum()),correct=int((new&good&use).sum()),
        oldRight=int((~new&good&use).sum()),wrong=int((use&~good).sum()),beyond20=int((use&(error>20.)).sum()),
        save=float((200.-np.minimum(error[use],200.)).sum()))
def grade(r,cloud,gt,k,base,inside,c,elig):
    i=r['i'];hit=np.linalg.norm(gt[i]-r.pop('hit'),axis=1)<=5.;r['euclid']=hit
    focus=(r['zone']==2)&(k['zone'][i]==2);new=r['task']>=0
    good=r['good'];positive=good&focus&new&hit
    idx=np.flatnonzero(positive)
    for col,mask in zip(('sameTask','sameAction','twoVirtual'),A.against(cloud,gt[i[idx]],r['task'][idx],r['act'][idx])):
        r[col]=np.zeros(len(i),bool);r[col][idx]=mask
    valid=positive&r['sameTask']&elig[i]
    fix=valid&~base[i];exact=fix&r['sameAction'];two=exact&r['twoVirtual']
    code=(i[two].astype('i8')<<32)+r['act'][two]
    pair=np.stack([code,r['v'][two]],axis=1)
    assert len(np.unique(pair,axis=0))==len(code)
    unique,inv,count=np.unique(code,return_inverse=True,return_counts=True)
    strong=np.zeros(len(i),bool);strong[two]=count[inv.ravel()]>=2
    local=(c[i]==r['task'])&inside[i]
    labels=dict(fix=fix,exact=exact,strong=strong,inB=valid&base[i],inK=positive&r['sameTask']&~elig[i],
        revealed=focus&good&~new,unproved=focus&good&new&~(hit&r['sameTask']),native=good,
        risk=~good,wrongBlocked=~good&focus,wrongOld=~good&~new,over20=r['error']>20.,
        fixTask=fix&local,exactTask=exact&local,strongTask=strong&local,riskInside=~good&inside[i],riskEligible=~good&inside[i]&elig[i])
    q={k:np.unique(i[v]) for k,v in labels.items()}
    q['eligible']=np.where(elig&~base)[0];q['eligibleTask']=np.where(elig&~base&inside)[0]
    assert np.isin(q['fix'],q['eligible']).all()
    return q
@torch.no_grad()
def run(n,tag):
    t=R.now();torch.cuda.reset_peak_memory_stats()
    src=U.path(n,'held1');pin=PINS[str(n)];rec.match(src/'verified.json',pin)
    d=R.location(n,tag,'44D-append-physical')
    assert rec.verify(src)['request']['seal']==U.PIN
    gt,k,w=A.inputs(n);m=F.area_dir(n,'pairB1');vpin=C.VIRTUAL[str(n)]
    rec.match(m/'verified.json',vpin);rec.verify(m);bm=rk.arr(m/'membership.npz')
    for x in ('source_K','virtual_K','Null_5','zone','stlIndex'):assert np.array_equal(bm[x],k[x])
    origin,h,_=P.W.source(n,'tasks1',P.controls());centres=h['x'][h['centres']].astype('f8')*1000.
    req=dict(scan=n,tag=tag,native=pin,virtual=vpin,scanner=A.LOCKS[str(n)],task=origin['hash'],cameras=list(N.COMMON),
        **R.meta(__file__,U.__file__,H.__file__,A.__file__,C.__file__,N.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);files=[d/'request.json']
    eligible=(k['zone']==2)&(w['strict']!=0)&(k['source_K']>5)&~k['Null_5']
    dist,c=cKDTree(centres).query(gt,workers=2,distance_upper_bound=15.00000001)
    inside=np.isfinite(dist);T=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float64)
    wire=torch.empty(1600*1200,device='cuda',dtype=torch.int32)
    access=torch.as_tensor(w['strict'],device='cuda');G=T(gt);logs=[]
    data={a:[] for a in U.M.CHOICES};stats={(x['arm'],int(x['camera'])):x for x in C.read(src/'summary.csv')}
    metrics={(x['arm'],int(x['camera'])):x for x in C.read(src/'metrics.csv') if x['part']=='fg'}
    for j,v in enumerate(N.COMMON):
        frames={a:rk.arr(src/a/f'v{v:02d}'/'events.npz') for a in data}
        ref=frames['Low'];K,E=T(ref['K']),T(ref['E']);idx=torch.where((access&(1<<j))!=0)[0]
        xyz=G[idx]@E[:3,:3].T+E[:3,3]*1000
        uv=((xyz@K.T)[:,:2]/xyz[:,2:3]).round().long()
        pix=uv[:,1]*1600+uv[:,0]
        for a,q in frames.items():
            assert int(q['camera'][0])==v and np.array_equal(q['K'],ref['K']) and np.array_equal(q['E'],ref['E'])
            r,z=join(v,q,idx,pix,wire,int(stats[a,v]['offset']));data[a].append(r)
            row=metrics[a,v];count=int(row['base_n']);s=float(row['base_L200'])-float(row['trial_L200'])
            assert abs(s-z['save']/count)<1.e-5 and int(row['base_miss'])-int(row['trial_miss'])==z['changes']
            logs.append(dict(scan=n,arm=a,view=v,n=count,improved=s,**z))
    maps=H.weights(gt,w);tasks=[];summary=[]
    for a,x in data.items():
        r={key:np.concatenate([z[key] for z in x]) for key in x[0]}
        cloud=rk.arr(src/a/'virtual.npz');q=grade(r,cloud,gt,k,bm[a+'_5'],inside,c,eligible)
        for suffix,arr in [('points',q),('observations',r)]:
            f=d/(a+'-'+suffix+'.npz');rk.pack(f,**arr);assert L.digest(rk.arr(f))==L.digest(arr);files.append(f)
        labels=('fixTask','exactTask','strongTask','riskInside','riskEligible','eligibleTask')
        for rule,wt in maps.items():
            z=H.tally(wt,q);split=[]
            for j in range(24):
                y=H.tally(wt,{k0:q[k0][c[q[k0]]==j] for k0 in labels})
                split.append(dict(scan=n,arm=a,rule=rule,task=j,**y,net=y['fixTask']-y['riskInside']))
            tasks.extend(split)
            for k0 in labels:assert abs(sum(t[k0] for t in split)-z[k0])<1.e-6
            row=dict(scan=n,arm=a,rule=rule,**z,net=z['fix']-z['risk'],netHidden=z['fix']-z['wrongBlocked'],
                netTasks=z['fixTask']-z['riskInside'],positive=sum(t['net']>0 for t in split),
                robust=sum(t['net']>0 and t['strongTask']>0 for t in split))
            summary.append(row)
            if rule=='disc':print('AREA44_PLUS',n,a,*(round(row[x],5) for x in ('fix','exact','strong','risk','net','netTasks','positive','robust')),flush=True)
    assert (len(logs),len(tasks),len(summary))==(42,288,12)
    for name,rows in [('native',logs),('tasks',tasks),('summary',summary)]:
        f=d/(name+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(d,req,files,seconds=R.now()-t,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print('SEAL44_PLUS',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    a=p.parse_args();R.setup()
    for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
