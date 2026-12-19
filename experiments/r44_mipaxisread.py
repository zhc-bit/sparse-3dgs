"""Read locked 43E adaptation. Recheck the original Mip SH3 render exactly.
Do not estimate exposure, masks, pose, a crop, or any hyperparameter here.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,csv,gc,time,math,statistics
import torch,numpy as np
from . import r44_mipaxis as A,r44_mipscore as B,r44_mipfront as Q,r43_record as rec,r43_points as sh
from .r32_motion import precise,arr
N,SC,K=A.N,A.SC,A.K
def table(path):
    with rec.checked(path).open() as f:return list(csv.DictReader(f))
def acquire(tag,lock):
    parent=A.parents()
    k=A.location(tag);rec.match(k/'verified.json',lock);q=rec.verify(k)
    req=q['request'];geo=parent['geometry']
    assert req['arms']==list(A.AXES) and req['inputs']==N and req['steps']==24 and req['reg']==.035 and req['eps']==.1
    assert req['parent']==parent['parent'] and req['geometry']==geo and req['pin']==K['pin']
    assert req['fixed']==K['colors'] and req['source']==parent['source'] and req['degree']==3
    bank={}
    for name in ('SH3',*A.AXES):
        path=A.location('rgb1')/'L3' if name=='SH3' else k/name
        v=rec.verify(path)
        if name!='SH3':assert v['request']['mode']==name and v['fit']['selected']==24
        assert v['fit']['degree']==3 and v['fit']['step']==24 and v['fit']['file']=='SH3.npz'
        b=sh.read(path/'SH3.npz')
        assert sh.geo_digest(b)==geo and sh.inspect(b)==(N*448*672,3)
        obj=sh.tensors(b)
        if bank:
            for field in sh.GEOMETRY:assert torch.equal(obj[field],bank['SH3'][field]),(name,field)
        if name!='SH3' and 'Axis3' in bank:
            assert torch.equal(obj['origin'],bank['Axis3']['origin']),(name,'centering')
        if name=='Axis3':
            diff=(obj['origin']-bank['SH3']['origin']).abs()
            print('AXIS_CENTER',N,int((diff>0).sum()),float(diff.max()),float(diff.mean()),flush=True)
        bank[name]=obj
    return bank,parent['source']['unit']
def summarize(rows):
    score={(x['method'],int(x['idx'])):float(x['psnr']) for x in rows}
    assert len(score)==len(rows)==60
    result=[]
    for target in ('Fixed','Axis3','AxisEq3'):
        for role in ('all','near','wide','omit147'):
            use=[int(x['idx']) for x in rows if x['method']==target and (role=='all' or role==x['part'] or
                 (role=='omit147' and int(x['idx'])!=147))]
            assert len(use)==dict(all=10,near=5,wide=5,omit147=9)[role]
            for ref in ('Fixed','SH3','SH1','M0','Axis3'):
                if target==ref or (ref=='Axis3' and target=='Fixed'):continue
                y=[score[target,i] for i in use]
                delta=[score[target,i]-score[ref,i] for i in use]
                result.append(dict(n=N,method=target,reference=ref,group=role,count=len(use),
                     psnr=statistics.mean(y),mean=statistics.mean(delta),median=statistics.median(delta),
                     wins=sum(v>0 for v in delta),min=min(delta),max=max(delta)))
    return result
@torch.no_grad()
def read(a):
    Q.M.configure();precise();torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    bank,unit=acquire(a.tag,a.lock)
    old=B.folder(SC,'full1');rec.match(old/'verified.json',K['old']);p=rec.verify(old)['request']
    assert p['pin']==K['pin'] and p['test']==K['test'] and p['unit']==unit and p['colors']==K['colors']
    assert p['match']==K['match'] and p['scene']==SC
    prior={(int(r['idx']),r['method']):r for r in table(old/'per-view.csv')}
    assert len(prior)==50
    d,test=B.testviews(SimpleNamespace(scene=SC,pin=K['pin']))
    rec.match(d/'verified.json',K['test'])
    dst=B.folder(SC,a.name)
    req=dict(inputs=N,old=K['old'],lock=a.lock,code=rec.sha(Path(__file__).resolve()),tag=a.tag,scene=SC,
        models=list(bank),order='Fixed, Axis3, AxisEq3',metric='full RGB macro PSNR at step 24')
    if (dst/'verified.json').exists():
        rec.verify(dst,req);print('REUSE_AXIS',N,rec.sha(dst/'verified.json'));return
    rec.put(dst/'request.json',req);files=[dst/'request.json']
    rows=[];check=[]
    for j,(v,hw) in enumerate(zip(test['views'],test['sizes'])):
        gt=B.imgread(d/v['name'])
        h,w=hw;assert gt.shape==(h,w,3)==(1039,1559,3)
        k,E=B.camera(v,w,h);ee=Q.invert_unit(E,unit)
        i=v['idx'];fixed=prior[i,'SH3'];ref=B.sha(gt)
        for name in ('M0','SH1','SH3'):
            oldrow=prior[i,name]
            assert oldrow['ref_sha']==ref and oldrow['name']==v['name'] and int(oldrow['index'])==j
            x=np.load(old/'frames'/f'{j:02d}-{name}.npy',allow_pickle=False)
            assert B.sha(x)==oldrow['image_sha']
            r=x.astype('f8')*255.-gt
            value=10.*math.log10(gt.size*255.**2/math.fsum(np.einsum('ijk,ijk->i',r,r)))
            assert abs(value-float(oldrow['psnr']))<1.e-10
            if name=='SH1':assert oldrow['alpha_sha']==fixed['alpha_sha']
            rows.append(oldrow)
        for name,obj in bank.items():
            im,opacity=B.draw('SH3',obj,k,ee,w,h)
            assert torch.isfinite(im).all() and torch.isfinite(opacity).all()
            x=arr(im.clamp(0,1));alpha=B.sha(arr(opacity))
            assert alpha==fixed['alpha_sha'],(i,name,'alpha')
            if name=='SH3':
                assert B.sha(x)==fixed['image_sha'],(i,name,'rgb')
                check.append(dict(idx=i,pixels=w*h,alpha_sha=alpha,image_sha=B.sha(x),ref_sha=ref))
                continue
            f=dst/'frames'/f'{j:02d}-{name}'
            stats=B.scores(f,x,gt)
            assert stats['ref_sha']==ref
            rows.append(dict(scene=SC,method=name,index=j,idx=i,name=v['name'],part=v['part'],distance=v['distance'],
                    **stats,alpha_sha=alpha,mean_alpha=float(opacity.mean()),alpha_hit=float((opacity>=.5).float().mean())))
            files.extend([f.with_suffix('.npy'),f.with_suffix('.png')])
    tab=summarize(rows)
    for name,items in [('per-view',rows),('average',tab),('replay',check)]:
        f=dst/(name+'.csv');rec.table(f,items);files.append(f)
    rec.seal(dst,req,files,verified=len(check),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(dst,req)
    for r in tab:
        if r['reference']=='Fixed' and r['group']=='all':
            print('AXIS_GAIN',N,r['method'],r['psnr'],r['mean'],r['median'],r['wins'],flush=True)
    print('AXIS_SCORE',N,rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='axis2');p.add_argument('--name',default='axis2')
    p.add_argument('--lock',required=True)
    read(p.parse_args())
