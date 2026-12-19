"""Physical area and deletion evidence at fixed scanner samples, with label-blind sensitivity tests."""
import argparse,time,gc
import numpy as np,torch
from . import r44_associate as A,r44_virtualgrid as V
from .r44_associate import Q,F,R,rec,rk,L
PINS={"24":"f90f2540a80971d813e6b05804e420a7b701c7898aecb425563564ef0fc75b2b","37":"730c431eb5ebb096816f74db0706aa4d089109e66a49351f20641f177c666f1e","40":"94bea7187e65a32cd6611dc74882ae49579b1bf8978ed4f2f8ad5ffedb5cc30c","106":"4f78cbd50a94746fb31ad1f2840f777925823829f52f6d83fbfd12919d5d75b3"}
def dest(n,tag='physical1'):return R.location(n,tag,'44C-physical')
def gather(n):
    d=A.place(n);rec.match(d/'verified.json',PINS[str(n)]);reg=rec.verify(d)
    assert reg['request']['scanner']==A.LOCKS[str(n)]
    gt,m,w=A.inputs(n)
    return d,gt,m,w
def weights(gt,w):
    # Area estimates use the independent scanner rule. The grid alternatives are
    # area proxies, since neither cube sampling nor mean tangent density is exact.
    x=V.ad(gt)
    out=dict(disc=w['area'],count=np.ones(len(gt),'f8'))
    for step in (1,2):
        for h in (0,.5):
            q=torch.floor(x/step-h).long()+1048576
            k=(q[:,0]<<42)+(q[:,1]<<21)+q[:,2]
            v,inv,cnt=torch.unique(k,sorted=True,return_inverse=True,return_counts=True)
            mass=V.cpu((step**2)/cnt[inv].double())
            assert abs(mass.sum()-len(v)*(step**2))<1.e-5
            out[str(step)+('c' if not h else 'h')]=mass
    return out
def tally(grid,labels):
    return {k:float(grid[ix].sum()) for k,ix in labels.items()}
def ec(n,d,arm,m,w):
    raw=rk.arr(d/(arm+'.npz'))
    z=m['zone'];i=raw['i'];before=m['Null_5'];after=m[arm+'_5']
    strict=w['strict']>0
    no=(m['source_K']>5)&~before
    changed=after&~before;lost=before&~after
    whole=np.flatnonzero
    rules={};claim={};values={}
    if len(i):
        valid=raw['strict']
        block=valid&(raw['z']==2)&(z[i]==2)
        checked=block&raw['repair5_added']&raw['euclid']&raw['sameTask']&no[i]
        assert after[i[checked]].all()
        action=checked&raw['sameAction']
        same=action&raw['twoVirtual']
        assert np.all(raw['task'][checked]>=0)
        # Same scanner sample and same added disk must have >=2 real cameras.
        ids=np.flatnonzero(same);strong=np.zeros(len(i),bool)
        if len(ids):
            token=(i[ids].astype('i8')<<32)+raw['act'][ids]
            uniq,idx,cnt=np.unique(token,return_inverse=True,return_counts=True)
            strong[ids]=cnt[idx.ravel()]>=2
        # Never debit missing truth as a verified error. Directional mistakes are
        # debited once per scanner point; gains and costs may co-exist by direction.
        take=lambda flag:np.unique(i[flag])
        for k,a in [('fix',checked),('exact',action),('strong',strong),('nativeFix',valid&raw['repair5']),
                    ('strictFix',block&raw['repair5_added']),('oldFix',block&raw['repair5_old']),
                    ('inK',block&raw['repair5_added']&~no[i]),('noSupport',block&raw['repair5_added']&no[i]&~(raw['euclid']&raw['sameTask'])),
                    ('anyError',valid&raw['H5']),('anyBad',valid&raw['gain_bad']),
                    ('seenError',valid&raw['H5']&(z[i]>=4)),('hiddenError',block&raw['H5']),('hiddenBad',block&raw['gain_bad'])]:
            rules[k]=take(a)
        # Attribute only the geometrically identified added disk. Keep all old-layer effects separately.
        labels=dict(fix=checked,exact=action,strong=strong,damage=valid&raw['H5']&raw['new_layer'],
                    wrong=valid&raw['gain_bad']&raw['new_layer'],hiddenDamage=block&raw['H5']&raw['new_layer'],
                    hiddenWrong=block&raw['gain_bad']&raw['new_layer'])
        for k,flag in labels.items():
            ix=np.flatnonzero(flag)
            if len(ix):
                # Geometric task volume can overlap by ray. Exclude mixed identities from positive credit.
                lo,hi=np.full(len(z),99,'i2'),np.full(len(z),-1,'i2')
                np.minimum.at(lo,i[ix],raw['task'][ix]);np.maximum.at(hi,i[ix],raw['task'][ix])
                unambiguous=(lo[i[ix]]==hi[i[ix]])
                if k in ('fix','exact','strong'):ix=ix[unambiguous]
            claim[k]=[take_mask(i,raw['task'],ix,t) for t in range(24)]
        for t in range(24):
            f=checked&(raw['task']==t)
            values[t]=dict(rays=int(f.sum()),cameras=len(np.unique(raw['v'][f])),actions=len(np.unique(raw['act'][f])))
    else:
        for k in ('fix','exact','strong','nativeFix','strictFix','oldFix','inK','noSupport','anyError','anyBad','seenError','hiddenError','hiddenBad'):rules[k]=np.empty(0,'i4')
        for k in ('fix','exact','strong','damage','wrong','hiddenDamage','hiddenWrong'):claim[k]=[np.empty(0,'i4') for t in range(24)]
        for t in range(24):values[t]=dict(rays=0,cameras=0,actions=0)
    zone=z==2
    rules.update(eligible=whole(strict&zone&no),block=whole(zone),gap=whole(zone&no),virtualFix=whole(zone&changed),
        virtualNew=whole(zone&changed&no),virtualLoss=whole(zone&lost),anyLoss=whole(lost),
        oldLoss=whole((z>=4)&lost),becameGood=whole(changed),nativeSeen=whole(strict&zone))
    rules['conflict']=np.union1d(rules['anyError'],rules['anyBad'])
    rules['blockedRisk']=np.union1d(rules['hiddenError'],rules['hiddenBad'])
    rules['clean']=np.setdiff1d(rules['fix'],rules['conflict'])
    for t in range(24):
        v=claim['damage'][t];b=claim['wrong'][t];claim.setdefault('risk',[]).append(np.union1d(v,b))
        claim.setdefault('hiddenRisk',[]).append(np.union1d(claim['hiddenDamage'][t],claim['hiddenWrong'][t]))
    return rules,claim,values
def take_mask(i,tasks,ix,t):
    return np.unique(i[ix[tasks[ix]==t]])
def physical(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    d,gt,m,w=gather(n);work=dest(n,tag)
    keys=rec.read(F.area_dir(n)/'verified.json')['request']['arms']
    request=dict(scan=n,tag=tag,source=PINS[str(n)],arms=keys,
        weights='16th nearest disc, all points, pitch^2/cell_population x 4',**R.meta(__file__,Q.__file__,A.__file__,F.__file__))
    if (work/'verified.json').exists():rec.verify(work,request);return
    rec.put(work/'request.json',request)
    maps=weights(gt,w);global_rows=[];tasks=[]
    for arm in keys:
        v,b,counts=ec(n,d,arm,m,w)
        for law,weight in maps.items():
            trows=[]
            for t in range(24):
                q=tally(weight,{k:x[t] for k,x in b.items()})
                tt=dict(scan=n,arm=arm,rule=law,task=t,**counts[t],**q,
                    net=q['fix']-q['damage'],netRisk=q['fix']-q['risk'],netHidden=q['fix']-q['hiddenRisk'])
                trows.append(tt)
            tasks.extend(trows)
            r=tally(weight,v)
            assert sum(t['fix'] for t in trows)<=r['fix']+1.e-6
            assert r['strong']<=r['exact']+1.e-6<=r['fix']+2.e-6 and r['fix']<=r['eligible']+1.e-6
            if arm=='Null':assert r['fix']==r['conflict']==r['anyLoss']==r['virtualNew']==0
            reg=dict(scan=n,arm=arm,rule=law,**r,
                net=r['fix']-r['anyError'],netRisk=r['fix']-r['conflict'],netHidden=r['fix']-r['blockedRisk'],
                netVirtual=r['virtualNew']-r['virtualLoss'],netAll=r['becameGood']-r['anyLoss'],
                tasks=sum(x['fix']>0 for x in trows),positive=sum(x['netRisk']>0 for x in trows),
                positiveHidden=sum(x['netHidden']>0 for x in trows),robust=sum(x['strong']>0 and x['netRisk']>0 for x in trows))
            global_rows.append(reg)
            if law=='disc':print('PHYS44C',n,arm,*(round(reg[k],4) for k in ('fix','exact','strong','anyError','anyBad','netHidden','netRisk','tasks','positive')),flush=True)
    rec.table(work/'summary.csv',global_rows);rec.table(work/'tasks.csv',tasks)
    rec.seal(work,request,[work/k for k in ('request.json','summary.csv','tasks.csv')],seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(work,request);print('SEALPHYS44C',n,rec.sha(work/'verified.json'),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    p.add_argument('--tag',default='physical1')
    a=p.parse_args();R.setup()
    for n in a.scan:physical(n,a.tag);gc.collect();torch.cuda.empty_cache()
