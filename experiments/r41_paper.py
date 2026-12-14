"""R41. Rebuild the paired paper panel from immutable R34/R39/R40/R41 observations.
This is an evaluator. It never participates in prediction, ranking or stopping.
Run --check base for earlier runs, --check full for all cohorts; the R41
archiver exports the tables including source checksums.
"""
import argparse,csv,hashlib,json,os
from pathlib import Path
from collections import defaultdict
import numpy as np
from .r34_wrap import compare
from .r41_state import scoped,folder,DEV,TRANSFER,io

SURFACE='keep mean cap20 d2s_keep s2d_keep F1 F5'.split()
NOVEL='L5 L200 psnr ssim miss_rate good_rate'.split()
METRICS=SURFACE+NOVEL

def routes(b,level):
    for k in ['native','shared']:
        yield 'MAtCha_'+k,'34'+b+'ResolvedDTU','34X'+b,k
    for k in ['K','L','N']:
        yield k,'39'+k+'F'+b,'39'+k+'E'+b,'Cross' if k=='N' else 'Atlas'
    for k in ['Atlas','Roll','Free','Cross']:
        yield 'Default_'+k,'39F'+b,'39Er'+b,k
    if level in ('optical','full'):
        for k in 'Base Up Self Conditional Random Block Expected'.split():
            yield 'Opt_'+k,'40E'+b,'40D'+b,k
    if level=='full':
        for k in 'Magnitude ShiftSign Single'.split():
            yield k,'41C'+b,'41B'+b,k

def paper(D,level='full'):
    cache={}
    def rows(tag,n,key):
        ref=(tag,n,key)
        if ref not in cache:
            d=scoped(folder('R'+tag[:2])/tag/('scan'+str(n)))
            stamp=d/'sealed.json';q=io.read(stamp)
            assert q['stage']==tag and int(q['scan'])==n
            name=key+'.csv';p=io.verified(d/name,q['files'][name])
            with p.open() as f:items=list(csv.DictReader(f))
            assert all(int(x['scan'])==n for x in items)
            D['paper_sources'].append(dict(stage=tag,scan=n,filename=name,
                  receipt=io.sha(stamp),sha=q['files'][name],count=len(items)))
            cache[ref]=(items,q)
        return cache[ref]
    for split,ns,b in [('dev',DEV,''),('seen',TRANSFER,'T')]:
        samples=list(routes(b,level));by={}
        for n in ns:
            expected=None
            for name,ft,vt,arm in samples:
                m,r=rows(ft,n,'formal');v,q=rows(vt,n,'views')
                mesh,=[x for x in m if x['arm']==arm]
                assert int(mesh['seed'])==r['seed']==23
                a=[x for x in v if x['arm']==arm and x['part']=='fg']
                views=sorted((int(x['camera']),int(x['n']),x['subset']) for x in a)
                assert len(views)==len(set(u[0] for u in views))==25
                proof=(q['proof'],q['data'],views)
                if expected is None:expected=proof
                assert proof==expected,(name,n)
                fields={k:float(mesh[k]) for k in SURFACE}
                for k in NOVEL:
                    fields[k]=float(np.mean([float(x[k]) for x in a]))
                assert all(np.isfinite(x) for x in fields.values())
                assert abs((fields['d2s_keep']+fields['s2d_keep'])/2-fields['keep'])<1.e-6
                D['paper_panel'].append(dict(split=split,scan=n,name=name,mesh_stage=ft,view_stage=vt,
                     arm=arm,views=len(a),seed=23,mesh_sha=mesh['mesh'],**fields))
                by[n,name]=fields
        val=lambda name,k:np.array([by[n,name][k] for n in ns])
        for name,*_ in samples:
            fields={k:float(val(name,k).mean()) for k in METRICS}
            D['paper_average'].append(dict(split=split,name=name,n=len(ns),**fields))
            print('PANEL',split,name,*['%.6f'%fields[k] for k in METRICS],flush=True)
        pairs=[('K',name) for name,*_ in samples if name!='K']
        pairs+=[('N','MAtCha_native'),('N','MAtCha_shared')]
        pairs+=[('Default_Atlas','Default_'+z) for z in ['Cross','Roll','Free']]
        if level in ('optical','full'):
            pairs+=[('Opt_Base','Opt_'+z) for z in ['Up','Self','Conditional','Random','Block','Expected']]
            pairs+=[('Opt_Self','Opt_'+z) for z in ['Up','Random','Block']]
        if level=='full':
            pairs+=[('Single','N'),('Single','Magnitude'),('Magnitude','ShiftSign')]
        for left,right in pairs:
            for k in METRICS:
                a=val(left,k);c=val(right,k)
                sign=-1 if k in ['F1','F5','psnr','ssim','good_rate'] else 1
                d=a-c;loo=(d.sum()-d)/(len(d)-1)
                out=compare(a,c)
                D['paper_contrasts'].append(dict(split=split,left=left,right=right,metric=k,
                  scene_order=' '.join(map(str,ns)),wins=int((d*sign<0).sum()),rel_pct=100.*d.mean()/max(abs(c.mean()),1e-12),
                  loo_min=min(loo),loo_max=max(loo),**out))
                if k=='keep':
                    print('CDPAIR',split,left,right,int((d<0).sum()),
                          *['%.6f'%x for x in (d.mean(),out['paired_sign_p'],out['lower'],out['upper'],min(loo),max(loo))],flush=True)
    total=10*len(list(routes('',level)))
    assert len(D['paper_panel'])==total and len(D['paper_average'])==total//5
    print('PAPER_OK',level,total,len(D['paper_sources']),len(D['paper_contrasts']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',choices=['base','optical','full'],required=True)
    paper(defaultdict(list),p.parse_args().check)
