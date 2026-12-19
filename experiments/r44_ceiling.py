"""R44C isolated reachability audit. Read no target before checking all action seals.
Bounds are restricted to the submitted shape support; clips are deliberately relaxed.
No ground-truth-guided proposal list is produced.
"""
import argparse,gc
import numpy as np
import torch,cv2
from . import r44_taskrun as job,r44_front as f
from .r44_taskrun import B,R,O,sh,ind,rec,rk,L,surf
from .r44_assess import sub,geo,score43,target,ready,bank34,msha,read_parent,renderer,predict
def validate(tag,pin):
    reg=job.path(tag)
    rec.match(reg/'verified.json',pin)
    s=rec.verify(reg)['request']
    assert s['tag']==tag and s['anchor']==ind.ORIGIN and s['scans']==list(rec.DEV)
    assert list(sorted(int(k) for k in s['book']))==list(rec.DEV)
    for n in rec.DEV:
        d=job.folder(n,tag);q=s['book'][str(n)];rec.match(d/'verified.json',q['reference'])
        a=rec.verify(d)
        assert a['hash']==q['digest'] and a['request']['receipt']==q['pool']
        assert a['levels'][-1]==q['counts'] and a['request']['commit']==s['commit']
        assert a['request']['code']==B.meta(job.__file__,f.__file__)['code']
    return s

def maps(h,w,ray,idx,depth,y,stage):
    flat=stage.new_zeros(h*w)
    flat.scatter_reduce_(0,ray,stage[idx],reduce='amax',include_self=True)
    cover=flat.reshape(h,w)
    near=stage.new_zeros(h*w)
    a=(y.flatten()[ray]-depth).abs()<=5.
    near.scatter_reduce_(0,ray[a],stage[idx[a]],reduce='amax',include_self=True)
    assert (near<=flat).all()
    halo=torch.nn.functional.max_pool2d(cover.float()[None,None],3,stride=1,padding=1)[0,0].int()
    assert (cover<=halo).all()
    return cover,halo,near.view(h,w)

def collapse(n,v,valid,truth,old,zone,cover,halo,near):
    y=truth[valid].double()
    hit=old[valid]>.01
    b=(1000.*old[valid].double()-y).abs().masked_fill(~hit,float('inf'))
    assert (y>0).all() and torch.isfinite(y).all() and y.shape==zone.shape
    cost=b.clamp_max(200.)
    out=[]
    for label,mask in [('all',torch.ones_like(hit)),('blocked',(zone%8)==2)]:
        size=int(mask.sum());budget=float(cost[mask].sum())
        row=dict(scan=n,view=v,zone=label,n=size,base=budget,wrong=int((mask&(b>5.)).sum()),
                 missing=int((mask&~hit).sum()))
        for t,name in enumerate(f.BANDS,1):
            potential=mask&(near[valid]>=t)
            full=mask&(cover[valid]>=t)
            extra=mask&(halo[valid]>=t)
            assert not (potential&~full).any()
            out.append(dict(**row,domain=name,raw=int(full.sum()),wide=int(extra.sum()),
                movable=float(cost[full].sum()),movable1=float(cost[extra].sum()),
                wrong_inside=int((full&(b>5)).sum()),exact=int((potential&(b>5)).sum()),
                recovered_empty=int((potential&~hit).sum()),empty=int((full&~hit).sum()),
                exact_ceiling=float(cost[potential&(b>5)].sum())))
    return out
def reduce(rows):
    assert len(rows)==250
    result=[]
    for zone in ('all','blocked'):
        for name in f.BANDS:
            q=[w for w in rows if w['zone']==zone and w['domain']==name and w['n']]
            if not q:continue
            mean=lambda k:float(np.mean([w[k]/w['n'] for w in q]))
            base=mean('base')
            assert base>0
            result.append(dict(scan=q[0]['scan'],zone=zone,domain=name,views=len(q),
                 **{k:mean(k) for k in ('base','movable','movable1','wrong','missing','raw','wide','wrong_inside',
                  'exact','recovered_empty','empty','exact_ceiling')},gain=mean('movable')/base,gain1=mean('movable1')/base))
    return result

@torch.no_grad()
def run(n,reg,args):
    tic=R.now();torch.cuda.reset_peak_memory_stats()
    tag=args.tag;d=R.location(n,args.out,'44C-upper')
    q,h,z=job.loadset(n,tag);identity=reg['book'][str(n)]
    assert identity['digest']==q['hash']
    req=dict(scan=n,stamp=args.pin,origin=identity,tag=tag,out=args.out,
        **B.meta(__file__,job.__file__,f.__file__,score43.__file__,geo.__file__))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE_UPPER44',n,flush=True);return
    rec.put(d/'request.json',req)
    anchor=sub.book_read('anchor');assert anchor['stamp']==reg['anchor']
    base=anchor['scenes'][str(n)]['base']
    p,index=read_parent(n,'K',base)
    _,reference,_=sub.reference(anchor,n)
    X,_,parent=ind.parent(n)
    assert q['request']['parent']==parent and q['request']['source']==X.req
    g=geo.Zones(n);assert g.hashes==index['request']['source']
    root=target(rec.DEV);assert ready(rec.DEV)==rec.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,rec.DEV,root);assert hh==index['request']['proof'] and len(bank)==25
    engine=O.Device(R.location(n,args.out,'44C-upperdriver'))
    stage=B.move(f.legal_bands(h).sum(0).astype('i4'))
    assert stage.min()>=1 and stage.max()<=len(f.BANDS)
    summary=[];audits=[]
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        fn=f'v{v:02d}/verified.json'
        old=rec.read(p/fn,index['files'][fn])
        ref=predict(reference,k,e)
        for key,sha in old['sha'].items():assert msha(ref[key])==sha
        valid=sets['fg'][0]&(y>0)
        zone=g.camera(k,e,y.double(),valid)
        a=R.P.View('measure',k,e,1200,1600,'readout',-1)
        cam,G=R.forward(X.obj,a);Q=surf.fuse([G,z]);m=len(G[0])
        pkg,met=O.incidence(engine,k,e,a.height,a.width,Q,1)
        ray,who,depth=B.hitrays(pkg,m)
        cover,halo,near=maps(a.height,a.width,ray,who,depth,y,stage)
        # A deliberately inconsistent, fully activated joint action only audits support.
        # It has no standing as a prediction or as a legal candidate.
        trace=[];singles=[]
        for band in (1,3,5):
            test=Q if band==1 else surf.fuse([G,B.pick(z,torch.where(stage>=band)[0])])
            out=B.render(a,cam,test)
            touched=out['z']!=ref['z']
            info=dict(scan=n,view=v,band=band,covered=int((cover>=band).sum()),
               touches=int(touched.sum()),outside=int((touched&(cover<band)).sum()),
               outside1=int((touched&(halo<band)).sum()),
               code=R.digest(cover),probe=R.digest(out['z']))
            trace.append(info)
            del test,out
        views=collapse(n,v,valid,y,ref['z'],zone,cover,halo,near)
        b=views[0];orig,=[x for x in old['metrics'] if x['part']=='fg']
        assert b['n']==orig['n'] and abs(b['base']/b['n']-orig['L200'])<1.e-6
        summary.extend(views);audits.extend(trace)
        rec.put(d/f'v{v:02d}.json',dict(request=req,rows=views,tests=trace,met=met))
        if j%5==4:print('UPPER44',n,j+1,round(R.now()-tic,2),torch.cuda.max_memory_allocated(),flush=True)
        del Q,G,pkg,ray,who,depth
    result=reduce(summary)
    raw_bad=sum(x['outside'] for x in audits);wide_bad=sum(x['outside1'] for x in audits)
    rec.table(d/'measures.csv',summary);rec.table(d/'support.csv',audits);rec.table(d/'summary.csv',result)
    files=[d/k for k in ('request.json','measures.csv','support.csv','summary.csv')]+[d/f'v{v[0]:02d}.json' for v in bank]
    rec.seal(d,req,files,summary=result,raw_missed=raw_bad,wide_missed=wide_bad,
        seconds=R.now()-tic,peak=torch.cuda.max_memory_allocated(),driver=engine.sha)
    rec.verify(d,req)
    print('REACH44',n,[round(x['gain1'],6) for x in result],raw_bad,wide_bad,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('tag','pin','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1);R.setup();renderer.check_id()
    registry=validate(args.tag,args.pin)
    for n in args.scan:run(n,registry,args);gc.collect();torch.cuda.empty_cache()
