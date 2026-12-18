"""R43A. Scoring-only additive error accounting. No output of per-pixel labels.
archive recombines the separately sealed R42 foreground cross-tables on CPU.
replay independently re-renders and assigns all foreground and full-image pixels.
"""
import argparse,math,os,sys,tarfile,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from . import r43_record as rec

BUNDLE='ea3b3e4ea4e4d404db794f3765cfc647f4a3c34aa2887996e9698057a4bb5ee3'
LABELS=('no_z','empty','weak','hit5','early_5_20','late_5_20','early_far','late_far')
def pinned():
    p=rec.match(rec.base(42)/'milestones/round42-quality-v1.tar.gz',BUNDLE)
    with tarfile.open(p,'r:gz') as z:
        return json.loads(z.extractfile('audit/contents.json').read())
def group_record(n,a,camera,part,binname,count,squared):
    npx=int(np.sum(count));sse=float(np.sum(squared));n5=int(count[3]);correct=float(squared[3])
    assert npx>=0 and 0<=sse<=npx*1.0000001 and 0<=correct<=sse
    x=dict(scan=n,arm=a,camera=camera,part=part,stratum=binname,pixels=npx,sse=sse)
    for j,k in enumerate(LABELS):
        x['n_'+k]=int(count[j]);x['s_'+k]=float(squared[j])
    x.update(hit_area=n5/npx if npx else None,hit_share=correct/sse if sse else None,
        mse=sse/npx if npx else None,psnr=10*math.log10(npx/sse) if sse else None,
        gain=10*math.log10(sse/(sse-correct)) if sse>correct else None,
        oracle_exact=bool(sse>0 and correct==sse),miss_share=float(squared[1]+squared[2])/sse if sse else None)
    return x
def direct(n,a,camera,part,flag,error,zone,valid):
    i=zone[valid]
    return group_record(n,a,camera,part,flag,np.bincount(i,minlength=8),
                        np.bincount(i,weights=error[valid],minlength=8))
def archive_row(n,a,view,item):
    m,=(x for x in item['metrics'] if x['part']=='fg')
    counts=[0]*8;squared=[0.]*8
    for x in item['zones']:
        j=x['case'];assert 1<=j<=7
        counts[j]+=x['pixels'];squared[j]+=x['SSE']
    assert sum(counts)==m['n']
    counts[0]=m['pixels']-sum(counts)
    squared[0]=m['pixels']*m['mse']-sum(squared)
    assert counts[0]>=0 and squared[0]>-2e-7
    if not counts[0]:assert abs(squared[0])<2e-7
    squared[0]=max(0.,squared[0]) if counts[0] else 0.
    q=group_record(n,a,view,'fg','all',counts,squared)
    assert abs(q['psnr']-m['psnr'])<1e-8 and q['gain'] is not None
    return q

def taxonomy(z,alpha,y):
    hit=(z>.01)&(alpha>=.5)
    t=np.zeros(y.shape,dtype='u1')
    t[(~hit)&(alpha<=0)]=1;t[(~hit)&(alpha>0)]=2
    delta=z.astype('f8')*1000-y
    t[hit&(abs(delta)<=5)]=3
    t[hit&(delta< -5)&(delta>=-20)]=4
    t[hit&(delta>5)&(delta<=20)]=5
    t[hit&(delta< -20)]=6;t[hit&(delta>20)]=7
    assert np.array_equal(t>=3,hit)
    t[y<=0]=0
    return t
def strata(rgb,fg):
    import cv2
    v=np.rint(rgb*255.).astype('i2')
    assert np.max(abs(v-rgb*255.))<1.e-3
    L=v.sum(-1);bright=(v.max(-1)>=245)&(v.max(-1)-v.min(-1)<=30)
    edge=cv2.morphologyEx(fg.astype('u1'),cv2.MORPH_GRADIENT,np.ones((7,7),'u1')).astype(bool)
    return {'all':np.ones(fg.shape,bool),'low':L<180,'mid':(L>=180)&(L<600),'high':L>=600,
            'white':bright,'nonwhite':~bright,'contour':edge,'noncontour':~edge}
def replay(n,a,cameras,request,proofs):
    import cv2,torch
    from .r42_geo import Zones
    from .r42_serve import load,image
    from .r34_fov import ready,target,bank34,msha
    from .r32_motion import arr,precise
    precise();torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.cuda.reset_peak_memory_stats()
    root=target(rec.DEV)
    assert rec.read(root/'eligibility.json')==ready(rec.DEV)
    bank,proof,_,hh=bank34(n,rec.DEV,root)
    model=load(n,a);geo=Zones(n);out=[]
    assert model[2]==request['model'] and hh==request['proof'] and geo.hashes==request['source']
    assert {x[0] for x in bank}==set(cameras)
    with torch.no_grad():
        for v,k,e,truth,yy,sets in bank:
            old=cameras[v]
            prediction=image(model,k,e)
            for field,h in old['sha'].items():assert msha(prediction[field])==h,(v,field)
            fg=sets['fg'][0];valid=fg&(yy>0)
            domain=torch.zeros_like(valid)
            domain[valid]=(geo.camera(k,e,yy.double(),valid)%8)>=4
            cls=taxonomy(arr(prediction['z']),arr(prediction['alpha']),arr(yy))
            assert np.array_equal(cls>=3,arr((prediction['id']>=0)&(yy>0)))
            # R33 scalar metrics reduce HxWx3. R42 per-zone sums gather a
            # contiguous Nx3 subset FIRST. Check both original reductions and
            # publish the independently measured discrepancy, without tuning tol.
            c=prediction['rgb'].clamp(0,1)
            full=(c-truth).square().mean(-1).double()
            packed=(c[valid]-truth[valid]).square().mean(1).double()
            error=arr(full)
            same=full[valid];dd=abs(same-packed)
            eps=torch.finfo(torch.float32).eps
            assert (dd<=8*eps*(same+packed)+1.e-35).all()
            packed_error=error.copy();packed_error[arr(valid)]=arr(packed)
            masks=strata(arr(truth),arr(fg));regions=dict(fg=arr(fg),whole=arr(sets['whole'][0]),common=arr(domain))
            for part,selected in regions.items():
                values={t:direct(n,a,v,part,t,error,cls,r&selected) for t,r in masks.items()}
                allrow=values['all']
                ref,=(m for m in old['metrics'] if m['part']==part)
                assert allrow['pixels']==ref['pixels'] and abs(allrow['mse']-ref['mse'])<1e-9
                assert allrow['pixels']-allrow['n_no_z']==ref['n']
                if part=='fg':
                    target_row=archive_row(n,a,v,old)
                    grouped=direct(n,a,v,part,'all',packed_error,cls,selected)
                    gap=[]
                    for i,label in enumerate(LABELS):
                        assert allrow['n_'+label]==target_row['n_'+label]==grouped['n_'+label]
                        if i>0:gap.append(abs(target_row['s_'+label]-grouped['s_'+label]))
                    assert max(gap)<3.e-7,(v,gap)
                    delta=float((same-packed).sum())
                    # no_z in the archive was a remainder from the mixed layout.
                    remainder=target_row['s_no_z']-allrow['s_no_z']
                    if target_row['n_no_z']:assert abs(remainder-delta)<3.e-7
                    else:assert abs(delta)<3.e-7
                    assert abs(target_row['sse']-allrow['sse'])<3.e-7
                    assert abs(allrow['psnr']-target_row['psnr'])<1.e-8
                    proofs.append(dict(scan=n,arm=a,view=v,pixels=allrow['pixels'],valid=int(valid.sum()),
                        differing=int((dd>0).sum()),max_pixel=float(dd.max()),abs_sse=float(dd.sum()),
                        layout_sse=delta,empty_remainder=remainder,archive_gap=max(gap),
                        raw_gap=max(abs(target_row['s_'+k]-allrow['s_'+k]) for k in LABELS[1:]),
                        gain_delta=allrow['gain']-target_row['gain']))
                for group in [('low','mid','high'),('white','nonwhite'),('contour','noncontour')]:
                    for col in ['pixels','sse',*['n_'+x for x in LABELS],*['s_'+x for x in LABELS]]:
                        assert math.isclose(sum(values[t][col] for t in group),allrow[col],abs_tol=1e-7,rel_tol=1e-9)
                out.extend(values.values())
            if len(out)%120==0:print('REPLAY43',n,a,v,len(out),flush=True)
    return out,torch.cuda.max_memory_allocated()

def summarize(rows):
    groups=defaultdict(list);out=[]
    for r in rows:groups[r['part'],r['stratum']].append(r)
    for (p,s),a in groups.items():
        assert len(a)==25 and len({i['camera'] for i in a})==25
        x=dict(scan=a[0]['scan'],arm=a[0]['arm'],part=p,stratum=s,
               images=len(a),pixels=sum(r['pixels'] for r in a),sse=sum(r['sse'] for r in a))
        for k in ('hit_area','hit_share','miss_share','psnr','gain'):
            keep=[r[k] for r in a if r[k] is not None]
            x[k+'_images']=len(keep);x[k]=sum(keep)/len(keep) if keep else None
        for k in LABELS:
            x['n_'+k]=sum(q['n_'+k] for q in a)
            x['s_'+k]=sum(q['s_'+k] for q in a)
            for prefix,den in [('share','sse'),('area','pixels')]:
                terms=[q[('s_' if den=='sse' else 'n_')+k]/q[den] for q in a if q[den]]
                x[prefix+'_'+k]=sum(terms)/len(terms) if terms else None
        if s=='all':
            assert x['gain_images']==25 and x['psnr_images']==25
            assert abs(sum(x['share_'+k] for k in LABELS)-1)<1e-9
            assert abs(sum(x['area_'+k] for k in LABELS)-1)<1e-9
        out.append(x)
    return out

def run(n,a,mode,pins):
    t0=time.monotonic()
    parent=rec.base(42)/f'results/views42/scan{n}'/a;index=parent/'verified.json'
    proof=pins[index.relative_to(rec.base(42)).as_posix()][0]
    v=rec.read(index,proof);q=v['request']
    assert q['scan']==n and q['arm']==a and v['views']==25
    cameras={}
    for file,h in sorted(v['files'].items()):
        if file.endswith('/verified.json'):
            item=rec.read(parent/file,h);j=item['view']
            assert item['request']==q and j not in rec.INPUTS and j not in cameras
            cameras[j]=item
    assert len(cameras)==25
    ident=dict(scan=n,arm=a,mode=mode,model=q['model'],archive=BUNDLE,pin=proof,**rec.metadata(__file__))
    d=rec.path('43A-'+mode+('B' if mode=='replay' else ''),n,a)
    if (d/'verified.json').exists():
        rec.verify(d,ident);print('REUSE43',n,a,mode);return
    rec.put(d/'request.json',ident)
    if mode=='archive':
        rows=[archive_row(n,a,j,r) for j,r in cameras.items()];peak=0
    else:
        audit=[];rows,peak=replay(n,a,cameras,q,audit)
        assert len(audit)==25
        rec.table(d/'layout.csv',audit)
        print('LAYOUT43',n,len(audit),sum(r['differing'] for r in audit),
            *(max(abs(r[k]) for r in audit) for k in ('max_pixel','raw_gap','archive_gap','gain_delta')),flush=True)
    s=summarize(rows);rec.table(d/'cameras.csv',rows);rec.table(d/'scene.csv',s)
    rec.seal(d,ident,[d/k for k in ('cameras.csv','scene.csv','request.json')]+([d/'layout.csv'] if mode=='replay' else []),seconds=time.monotonic()-t0,peak_bytes=peak)
    rec.verify(d,ident)
    for r in s:
        if r['stratum']=='all':
            print('ERROR43',n,a,r['part'],*(round(r[k],7) for k in ('psnr','hit_area','hit_share','miss_share','gain')),flush=True)

def check():
    y=np.full(11,1000,dtype='f8');y[0]=0.
    z=np.array([1.,0.,0.,1.,.990,1.010,.95,1.05,.995,1.005,1.020],dtype='f8')
    a=np.ones_like(z);a[1]=0.;a[2]=.49;a[3]=.5
    t=taxonomy(z,a,y);assert t.tolist()==list(range(8))+[3,3,5],t
    u=direct(24,'K',1,'fg','all',np.arange(11.)/11,t,np.ones_like(t,bool))
    assert u['pixels']==11 and abs(u['sse']-5.)<1e-12 and abs(u['hit_share']-20/55)<1e-12
    print('synthetic depth and RGB error partitions passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['archive','replay','check'])
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,default=list(rec.DEV))
    p.add_argument('--arms',nargs='+',choices=['K','Native','M0','M1'],default=['K'])
    opts=p.parse_args()
    if opts.mode=='check':check()
    else:
        hashes=pinned()
        for n in opts.scan:
            for a in opts.arms:run(n,a,opts.mode,hashes)
