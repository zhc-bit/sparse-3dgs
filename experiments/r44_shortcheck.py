"""D2b held-out same-side validation. No fitting, additions or movement on validation views."""
import argparse,time,gc
import torch
import numpy as np
from . import r44_shortfit as F
from .r44_shortfit import P,W,side,R,sh,rk,rec,B,L,f,poses,ARMS
PIN='302857857e6b7d44db6bf53905cb7eed524ee2270b619e642c02e468538666c9'
CONFIG={'left':(0,2),'right':(1,3),'crossL':(0,3),'crossR':(1,2),'wideF':(0,1),'wideV':(2,3)}
def inspect(n,z,idx,k,e,img):
    fields=('inside','inspect','signal','match','yes','a','b','ncc','texture','mean_color','distance')
    out={}
    for arm,pair in CONFIG.items():
        i=list(pair);K=k[i];E=e[i];I=img[i]
        pieces=[]
        for a in range(0,len(idx),1024):
            ix=B.move(idx[a:a+1024])
            res=side.photo(z[0][ix],z[1][ix],K,E,I)
            pieces.append({key:sh.numpy(res[key]) for key in fields})
        for key in fields:
            x=np.concatenate([q[key] for q in pieces])
            assert np.isfinite(x).all()
            out[arm+'_'+key]=x
    return out
def apply(arm,a,idx,raw,task):
    ids=a[arm+'_kept'];allows=a[arm+'_side']
    j=np.searchsorted(idx,ids);assert np.array_equal(idx[j],ids)
    cat=lambda x,k:raw[x+'_'+k][j]
    def pair(x,y,k):
        return np.column_stack((cat(x,k),cat(y,k)))&allows
    gates={k:pair('left','right',k) for k in ('inside','inspect','signal','match','yes')}
    yes=gates['yes'];accept=yes.any(1)
    assert not (yes&~allows).any() and not (yes&~gates['match']).any()
    diag=pair('crossL','crossR','yes')
    wide=cat('wideF','yes')&cat('wideV','yes')
    more=dict(arm=arm,proposed=len(ids),**{k:int(v.any(1).sum()) for k,v in gates.items()},
       left=int(yes[:,0].sum()),right=int(yes[:,1].sum()),dual=int(yes.all(1).sum()),
       crossed=int(diag.any(1).sum()),wide=int(wide.sum()),sideWide=int((wide&accept).sum()),
       selected=int(accept.sum()),tasks=len(np.unique(task[ids[accept]])))
    return ids[accept],accept,yes,more
def score(n,tag,book):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    o,h,z=W.source(n,'tasks1',book);a=F.receipt(n,tag,'fit')
    idx=np.unique(np.concatenate([a[x+'_kept'] for x in ARMS]))
    assert (np.diff(idx)>0).all() and len(idx)>0
    k0,e0,i0,proof0,_=P.actual(n,'fit','D2a')
    assert rec.verify(F.where(n,tag,'fit'))['request']['observations']==proof0
    k1,e1,i1,proof1,_=P.actual(n,'check','D2a')
    d=F.where(n,tag,'check')
    req=dict(scan=n,tag=tag,stage='check',previous=PIN,source=o['hash'],cameras=list(P.PAIRS['check']),
        poses=P.CAMPIN,observations=proof1,fit_hash=proof0,**W.protocol(__file__,F.__file__,P.__file__,side.__file__,poses.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    v=inspect(n,z,idx,torch.cat([k0,k1]),torch.cat([e0,e1]),torch.cat([i0,i1]))
    v.update(idx=idx,task=h['task'][idx]);rows=[];tasks=[]
    for arm in ARMS:
        ids,accept,flags,row=apply(arm,a,idx,v,h['task'])
        v[arm+'_kept']=ids;v[arm+'_yes']=accept;v[arm+'_sides']=flags
        rows.append(dict(scan=n,**row))
        assert len(ids)==len(np.unique(h['id'][ids]))
        for t in range(len(h['centres'])):
            mask=h['task'][a[arm+'_kept']]==t
            tasks.append(dict(scan=n,arm=arm,task=t,proposals=int(mask.sum()),accepted=int((mask&accept).sum()),
                 left=int(flags[mask,0].sum()),right=int(flags[mask,1].sum()),dual=int(flags[mask].all(1).sum())))
    rk.pack(d/'state.npz',**v)
    rec.table(d/'counts.csv',rows);rec.table(d/'tasks.csv',tasks)
    rec.seal(d,req,[d/'counts.csv',d/'tasks.csv',d/'state.npz'],digest=L.digest(v),rows=rows,
        seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    F.receipt(n,tag,'check')
    for x in rows:print('SHORTCHECK44D',n,x,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    p.add_argument('--seal',action='store_true');p.add_argument('--tag',default='side1')
    a=p.parse_args();book=P.controls();F.lock(a.tag,'fit',PIN)
    if a.seal:assert not a.scan;F.close(a.tag,'check',PIN,book,(__file__,))
    else:
        assert a.scan;R.setup();side.smoke('cuda')
        with torch.no_grad():
            for n in a.scan:score(n,a.tag,book);gc.collect();torch.cuda.empty_cache()
