"""CPU smoke tests of the R43 score reductions, bin labels and RGB archive.
Work inside an automatically cleaned, new W43 directory. No scan photographed data.
"""
import tempfile,hashlib
from pathlib import Path
import numpy as np,torch,cv2
from . import r43_score as score,r43_submit as sub,r43_record as rec,r43_smooth as smooth

def fixtures(out):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.manual_seed(43601)
    h,w=30,50
    fg=torch.zeros(h,w,dtype=torch.bool);fg[4:-6,3:-7]=True
    t=torch.randint(0,256,(h,w,3)).float()/255.
    v=torch.randint(0,256,(h,w,3)).float()/255.;a=torch.randint(0,256,(h,w,3)).float()/255.
    assert not torch.equal(t,v)
    for view in (1,2):
        p=out/str(view);files,display=score.save_rgb(p,view,v,a,t)
        for f,digest in files.items():rec.match(p/f,digest)
        if view==1:b=cv2.imread(str(p/'rgb.png'))[:,:,::-1]
        else:b=(cv2.imread(str(p/'delta.png'))[:,:,::-1]+score.byte(v)).astype('u1')
        assert hashlib.sha256(b.tobytes()).hexdigest()==display
    y=torch.ones(h,w)*1000.;y[0]=0.
    z=torch.ones(h,w);z[6:10]=0.
    ref=dict(z=z,alpha=(z>0).float(),rgb=v,id=torch.where(z>0,1,-1))
    target=dict(ref,rgb=a)
    score.small_checks(target,ref,True)
    masks=dict(fg=(fg,fg),whole=(torch.ones_like(fg),torch.ones_like(fg)))
    rows=[]
    for part,(s,_) in masks.items():
        rows.append(dict(part=part,n=int((s&(y>0)).sum()),pixels=int(s.sum()),miss=int((s&(y>0)&(z<=0)).sum())))
    c,b=score.risk(masks,y,ref,target,t,fg,rows)
    for r in rows:assert r['H20']==0 and r['H5']==0 and r['recover20']==0
    groups=score.taxonomy.strata(score.arr(t),score.arr(fg))
    labels=score.taxonomy.taxonomy(score.arr(z),score.arr(ref['alpha']),score.arr(y))[score.arr(fg)]
    categories=dict(depth=(labels,score.taxonomy.LABELS),edge=(groups['contour'][score.arr(fg)].astype('u1'),('off','on')))
    bins=score.stratified(24,'fixture',1,c,b,t,masks,categories)
    assert len(bins)==10
    assert sum(x['pixels'] for x in bins if x['family']=='depth')==800
    assert next(x for x in bins if x['label']=='empty')['pixels']==160
    assert abs(sum(x['delta'] for x in bins if x['family']=='edge')-
        float(((a[fg]-t[fg]).square().mean(1)-(v[fg]-t[fg]).square().mean(1)).double().sum()))<1.e-6
    rec.table(out/'test.csv',rows);rec.seal(out,dict(test=True),[out/'test.csv'])
    rec.verify(out)
    print('SCORING_FIXTURE43',len(bins),len(files),rows[0]['miss_rate'],flush=True)
if __name__=='__main__':
    smooth.check()
    with tempfile.TemporaryDirectory(dir=rec.base()/'tmp') as t:
        fixtures(Path(t))
