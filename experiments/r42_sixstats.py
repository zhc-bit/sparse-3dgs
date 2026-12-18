"""Paired, scene-weighted uncertainty for the six previously seen DTU scenes.
No pixel- or camera-level inference. Percentile bands are descriptive.
"""
from itertools import product
from statistics import mean
import csv,hashlib,math,argparse,json
from pathlib import Path
import numpy as np
SCENES=(55,63,65,69,83,97)
IDX=np.indices((6,)*6,dtype=np.int8).reshape(6,-1).T
SIGNS=np.asarray(list(product((-1.,1.),repeat=6)))
# Only 462 distinct multiplicity vectors are needed. Retain exact multiplicities.
def weights():
    vec=np.stack([(IDX==i).sum(axis=1) for i in range(6)],axis=1)
    a,b=np.unique(vec,return_counts=True,axis=0)
    assert len(b)==462 and b.sum()==46656
    return a,b
W,N=weights()
def summarize(delta):
    x=np.array(delta,dtype=np.float64)
    assert x.shape==(6,) and np.isfinite(x).all()
    obs=float(x.mean());loo=(x.sum()-x)/5
    y=(W@x)/6;ix=np.argsort(y);cum=N[ix].cumsum()
    def quant(p):
        z=(6**6-1)*p;i=math.floor(z)
        point=lambda j:float(y[ix[np.searchsorted(cum,j,side='right')]])
        return point(i)+(z-i)*(point(i+1)-point(i))
    null=np.abs((SIGNS@x)/6)
    p=float((null>=abs(obs)-1.e-12).mean())
    return dict(diff=obs,median=float(np.median(x)),minimum=float(x.min()),maximum=float(x.max()),
       **{'d'+str(n):float(v) for n,v in zip(SCENES,x)},**{'omit'+str(n):float(v) for n,v in zip(SCENES,loo)},
       loo_min=float(loo.min()),loo_max=float(loo.max()),boot_low=quant(.025),boot_high=quant(.975),flip_2s=p)
def contrasts(data,domain,pairs,fields):
    lookup={(int(r['scan']),r['arm']):r for r in data}
    assert len(lookup)==len(data)
    for a,b in pairs:
        for key in fields:
            before=[lookup[n,a].get(key) for n in SCENES]
            after=[lookup[n,b].get(key) for n in SCENES]
            if any(x in (None,'') for x in before+after):
                yield dict(domain=domain,base=a,test=b,metric=key,status='missing support',n=sum(u not in (None,'') and v not in (None,'') for u,v in zip(before,after)))
                continue
            before=list(map(float,before));after=list(map(float,after))
            x=[v-u for u,v in zip(before,after)]
            up=key in ('psnr','ssim','F1','F5','P1','R1','P5','R5','hit','within5')
            better=sum(t>0 if up else t<0 for t in x)
            yield dict(domain=domain,base=a,test=b,metric=key,status='ok',n=6,
              base_avg=mean(before),test_avg=mean(after),wins=better,direction='max' if up else 'min',**summarize(x))

GPAIRS=[('M0-'+s,'M1-'+s) for s in ('prior','chart','grid','official')]+[
    ('Historical-grid','M1-grid'),('Historical-official','M1-official'),
    ('Historical-grid','M0-grid'),('Historical-official','M0-official'),
    ('K','Krebuild'),('K','Native'),('Krebuild','Native'),('M0-grid','K'),('M1-grid','K'),
    ('M0-grid','Krebuild'),('M1-grid','Krebuild'),('M0-grid','Native'),('M1-grid','Native')]
IPAIRS=[('M0','M1'),('Historical','M1'),('Historical','M0'),('K','Krebuild'),('K','Native'),
        ('Krebuild','Native'),('M0','K'),('M1','K'),('M0','Krebuild'),('M1','Krebuild'),('M0','Native'),('M1','Native')]
def compare(z):
    ans=[]
    geo=z['geometry']
    assert len(geo)==13*6 and len(z['heldout'])==6*6*3
    for t in geo:
        assert abs((float(t['d2s'])+float(t['s2d']))/2-float(t['cd']))<1.e-6
        assert abs((float(t['dAll'])+float(t['sAll']))/2-float(t['mean']))<1.e-6
    ans.extend(contrasts(geo,'surface',GPAIRS,('cd','mean','cap20','d2s','s2d','dAll','sAll',
        'd20P','s20P','F1','F5','P1','R1','P5','R5','common','fov','d_1to5P','d_gt5P','d_gt5mm')))
    for part in ('whole','fg','common'):
        data=[r for r in z['heldout'] if r['part']==part]
        keys=['L5','L200','missP','psnr','ssim','mse','earlyP','lateP']
        if part=='fg':keys+=['H5P','H20P','emptyP','insufficientP','darkP','darkhitP','early20P','late20P']
        ans.extend(contrasts(data,part,IPAIRS,keys))
    for zone in ['outside','ambiguous','blocked','cropped','single','multi']:
        data=[r for r in z['visibility'] if r['zone']==zone]
        ans.extend(contrasts(data,'rays-'+zone,IPAIRS[:6],['L200','L5','missP','L200_contrib','miss_contribP','damage_contribP']))
        s=[r for r in z['regions'] if r['zone']==zone]
        ans.extend(contrasts(s,'mesh-'+zone,[('M0-grid','M1-grid'),('K','Native'),('Krebuild','Native')],['cd','mean','F1','F5']))
    return ans
def assert_test():
    rng=np.random.default_rng(4218)
    assert summarize([0]*6)['flip_2s']==1 and summarize([1]*6)['flip_2s']==.03125
    cases=[[0.]*6,[1.]*6,[-1.,1.]*3,[0.,0.,0.,0.,0.,55.],*list(rng.standard_normal((23,6)))]
    for x in cases:
        y=np.asarray(x,dtype=np.float64)
        z=summarize(y)
        lo,hi=np.quantile(y[IDX].mean(1),[.025,.975])
        assert abs(z['boot_low']-lo)<1.e-12 and abs(z['boot_high']-hi)<1.e-12
        for j,n in enumerate(SCENES):assert abs(z['omit'+str(n)]-np.delete(y,j).mean())<1.e-12
        null=[abs(mean(float(q)*s for q,s in zip(y,b))) for b in product([-1,1],repeat=6)]
        assert abs(z['flip_2s']-sum(v>=abs(z['diff'])-1.e-12 for v in null)/64)<1.e-12
    test=[dict(scan=n,arm=k,cd=float(n)+(k=='A'),psnr=float(n)-(k=='A')) for n in SCENES for k in ('A','B')]
    rows=list(contrasts(test,'synthetic',[('A','B')],['cd','psnr','missing']))
    assert [r.get('wins') for r in rows]==[6,6,None] and rows[2]['status']=='missing support'
    try:list(contrasts(test+test[:1],'duplicate',[('A','B')],['cd']))
    except AssertionError:pass
    else:raise AssertionError('duplicate accepted')
    print('EXACT42E',len(cases),len(IDX),len(W),len(SIGNS),'missing and duplicate handling OK',flush=True)
if __name__=='__main__':assert_test()
