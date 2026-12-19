"""No feedback. Impossibly generous ray-by-ray L200 savings on fixed domains.
Measure the complete N/T pool, not one serialized proposal or selected path.
"""
import argparse,gc,time
import torch,numpy as np
from unittest.mock import patch
from . import r44_pairbase as Q
from .r44_pairbase import J,A,P,F,B,ind,R,rec,sh,L,rk,aperture,base,reg,N,SETS,LOCKS
def path(n,tag):return R.location(n,tag,'44C-limits')
def volume(k,e,C):
    T=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float64)
    y,x=torch.meshgrid(torch.arange(1200,device='cuda'),torch.arange(1600,device='cuda'),indexing='ij')
    r=torch.stack([x,y,torch.ones_like(y)],2).double()@torch.linalg.inv(T(k)).T
    r=torch.nn.functional.normalize(r,dim=-1)
    c=T(C)@T(e)[:3,:3].T+T(e)[:3,3]
    assert (c[:,2]>.1).all()
    # Squared distance to each infinite ray, every centre is in front of the camera.
    threshold=((c*c).sum(1)-.015**2).clamp_min(0).sqrt()
    v=((r@c.T)>=threshold-1.e-10).any(2)
    extra=torch.nn.functional.max_pool2d(v[None].float(),9,1,4)[0].bool()
    return v,extra
def calc(n,v,key,pred,proof,y,mask,zone,areas,stats):
    assert all(N.msha(pred[f])==h for f,h in proof['sha'].items())
    row,=[x for x in proof['metrics'] if x['part']=='fg']
    miss=pred['id']<0
    assert torch.equal(miss,pred['z']<=.01)
    err=(pred['z'].double()*1000.-y.double()).abs().clamp_max(200.)
    err[miss]=200.;n0=int(mask.sum());s=err[mask].sum().item()
    assert int(row['miss'])==int((mask&miss).sum()) and n0==row['n']
    assert abs(s/n0-row['L200'])<1.e-5,(v,key,s/n0,row['L200'])
    vals=dict(loss=err,gap=miss.double()*200,err5=err*((err>5)&~miss),err20=err*((err>20)&~miss),pixels=torch.ones_like(err))
    common=dict(scan=n,arm=key,camera=v,held=int(v in N.COMMON),n=n0,L200=float(row['L200']),miss=int(row['miss']),**stats)
    a=torch.stack([q[mask] for q in vals.values()],1);m=torch.stack([b[mask] for b in areas],0).double()
    z=(zone%8).long().reshape(-1);assert z.numel()==n0
    code=torch.nn.functional.one_hot(z,8).T.double()
    # foreground total plus each mutually exclusive source-state code
    blocks=torch.cat([m,code],0)@a
    for label,vec in zip(['pool','ball','padded','union','global']+['zone'+str(i) for i in range(8)],sh.numpy(blocks)):
        for name,value in zip(vals,vec):common[label+'_'+name]=float(value)
    assert abs(common['global_loss']-s)<1.e-5 and common['global_gap']==row['miss']*200.
    return common
@torch.no_grad()
def run(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    X,part,pin=ind.parent(n)
    origin,h,z=P.W.source(n,'tasks1',P.controls())
    assert origin['request']['parent']==pin and origin['request']['source']==X.req
    centres=h['x'][h['centres']].astype('f8')
    assert centres.shape==(24,3)
    main=N.sub.book_read('anchor');scene=main['scenes'][str(n)]
    p,index=N.read_parent(n,'K',scene['base']);assert main['stamp']==ind.ORIGIN
    req=dict(scan=n,tag=tag,books=LOCKS,parent=pin,source=X.req,tasks=origin['hash'],field=X.s.fingerprint,
        cameras=25,held=list(N.COMMON),**R.meta(__file__,Q.__file__,F.__file__,J.__file__,P.__file__,reg.__file__,B.__file__,N.__file__,N.V.__file__))
    d=path(n,tag)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    original,reference,_=N.sub.reference(main,n)
    assert L.start(original).fingerprint==X.s.fingerprint
    dev=aperture.engine(n,tag+'Pair')
    arms={};files=[d/'request.json'];rows=[]
    for arm,sub in SETS.items():
        b=base.read(sub,LOCKS[sub]);sc=b['scenes'][str(n)]
        assert sc['base']==X.s.fingerprint and sc['parent']['parent']==pin
        s=reg.load(b,n,'CapLive')
        aperture.attach(s,X.obj,part['stable2'],dev)
        a=N.scorepath(sub,n,'CapLive');doc=rec.verify(a)
        assert doc['request']['lock']==LOCKS[sub] and doc['request']['parent']==scene['base']['field']
        xyz=sh.numpy(s['layer'][0]).astype('f8')
        assert xyz.shape==(len(s['row']),3)
        dist=((xyz[:,None]-centres)**2).sum(2)
        tasks=dist.argmin(1).astype('i4');tasks[dist.min(1)>.015**2]=-2
        arms[arm]=(a,doc,(X.obj,s,'CapLive','Local'),tasks,sh.numpy(s['row']))
    rt=N.target(rec.DEV);assert N.ready(rec.DEV)==rec.read(rt/'eligibility.json')
    bank,_,_,hh=N.bank34(n,rec.DEV,rt);assert hh==index['request']['proof'] and len(bank)==25
    g=N.geo.Zones(n);assert g.hashes==index['request']['source']
    legal=h['legal']&(h['task']>=0)&(h['kind']!=2)
    assert (legal|~h['chosen']).all() and legal.any()
    z=B.pick(z,B.move(np.flatnonzero(legal)))
    assert z[-1].max()<=.860001
    z=(*z[:-1],torch.full_like(z[-1],.86))
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        fn=f'v{v:02d}/verified.json';old=rec.read(p/fn,index['files'][fn]);ref=N.predict(reference,k,e)
        mask=sets['fg'][0]&(y>0);zone=g.camera(k,e,y.double(),mask)
        q,info=B.O.incidence(dev,k,e,1200,1600,z,1)
        pool=(q['ptr'].diff()>0).reshape(1200,1600)
        sphere,pad=volume(k,e,centres)
        areas=[pool,sphere,pad,pool|pad,torch.ones_like(mask)]
        stats=dict(actions=len(z[0]),events=len(q['ids']),outside_pad=int((pool&~pad).sum()))
        rows.append(calc(n,v,'K',ref,old,y,mask,zone,areas,stats))
        for arm,(a,doc,live,tasks,ids) in arms.items():
            view=rec.read(a/fn,doc['files'][fn]);pred=N.V.live(live,k,e)
            rows.append(calc(n,v,arm,pred,view,y,mask,zone,areas,stats))
        if (j+1)%5==0:print('CEILING',n,j+1,round(time.monotonic()-start,2),flush=True)
    assert len(rows)==100
    rec.table(d/'limits.csv',rows);files.append(d/'limits.csv')
    summary=[]
    for arm in ['K',*arms]:
        for m0 in [21,25]:
            batch=[x for x in rows if x['arm']==arm and (m0==25 or x['held'])]
            assert len(batch)==m0
            avg=lambda field:sum(x[field]/x['n'] for x in batch)/m0
            vals={a+'_'+f:avg(a+'_'+f) for a in ('pool','ball','padded','union','global') for f in ('loss','gap')}
            row=dict(scan=n,arm=arm,count=m0,**vals);summary.append(row)
            if m0==25:print('UPPER44',n,arm,round(vals['global_loss'],5),*(round(100*vals[k]/vals['global_loss'],4)
                for k in ('pool_loss','pool_gap','ball_loss','union_loss','union_gap','global_gap')),flush=True)
    rec.table(d/'summary.csv',summary);files.append(d/'summary.csv')
    rec.seal(d,req,files,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('LIMITS44',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    a=p.parse_args();R.setup();N.cv2.setNumThreads(1);N.renderer.check_id()
    with patch.object(ind,'SIZES',ind.SIZES+(15241,)):
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
