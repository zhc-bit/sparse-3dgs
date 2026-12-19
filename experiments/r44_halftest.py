"""Frozen halfway-azimuth safety stress. These views never affect withdrawals."""
import argparse,gc
import numpy as np
import torch
from . import r44_backlayer as B,r44_rearbook as registry,r44_submit as base
from .r44_backlayer import ind,rec,R,sh,aperture,rollback,guard
@torch.no_grad()
def run(n,args):
    X,part,parent=ind.parent(n)
    stable=part['stable2'];views=list(aperture.offset(X));assert len(views)==24
    train=np.array([R.P.center(v.e) for v in X.virtual if v.role=='near'])
    c=np.array([R.P.center(v.e) for v in views])
    dist=float(np.linalg.norm(train[None]-c[:,None],axis=-1).min())
    assert dist>1.e-5
    b=base.read(args.tag,args.pin)
    assert b['request']['seal']==ind.ORIGIN
    assert b['request']['cap'] in ind.SIZES
    assert b['scenes'][str(n)]['parent']['parent']==parent
    keys=args.arms or b['request']['arms']
    assert len(keys)==len(set(keys)) and set(keys).issubset(b['request']['arms'])
    assert set(keys).issubset(registry.ARMS)
    assert not set(keys).intersection(['Matched-'+k for k in B.CONTROLS])
    d=R.location(n,args.tag,'44B-offset')
    meta=dict(scan=n,tag=args.tag,arms=keys,lock=args.pin,sensor=R.digest(c),
        separation_m=dist,**B.meta(__file__,registry.__file__,base.__file__))
    if (d/'verified.json').exists():
        rec.verify(d,meta);print('HALF_REUSE44',n,flush=True);return
    rec.put(d/'request.json',meta)
    engine=aperture.engine(n,args.tag+'HalfB')
    rows=[];summary=[]
    for key in keys:
        state=registry.load(b,n,key)
        blob=b['scenes'][str(n)]['candidates'][key]
        assert blob['release']=='Local' and blob['name']==key
        if 'Pivot' in keys and key in ('Plane','CapLive'):
            assert blob['request']==b['scenes'][str(n)]['candidates']['Pivot']['request']
        aperture.attach(state,X.obj,stable,engine)
        assert state.get('law',key)==key
        new=B.table(len(X.s.ids['uid']),sh.numpy(state['row']))
        assert torch.equal(torch.stack([B.par.origin36(v.e) for v in X.virtual if v.role=='near']),
             state['centres']) if 'centres' in state else True
        times=[];checks=[]
        for v in views:
            r=R.cpu(R.render(X.obj,v))
            tic=R.now()
            cam,G=R.forward(X.obj,v)
            u=B.weights(state,v,('Local',))['Local']
            q=B.render(v,cam,B.combine(G,state,u))
            times.append(R.now()-tic)
            out=R.cpu(q)
            bad,proof=guard.mask(r,out,X.s,new,stable,False)
            info=rollback.brief(v,proof,False,bad)
            checks.append(dict(scan=n,arm=key,seconds=times[-1],sha=R.digest(q['z'].cpu().numpy()),**info))
        rows.extend(checks)
        info={f:sum(t[f] for t in checks) for f in ('stable','ids','bad','hits','z','gained','lost','all_z')}
        info.update({f:max(t[f] for t in checks) for f in ('rgb','alpha','all_rgb','all_alpha')})
        info.update(scan=n,arm=key,frames=len(checks),violating=sum(not x['passed'] for x in checks),
             ms=1000.*float(np.median(times)),num=len(state['row']))
        summary.append(info)
        print('HALF44',n,key,info['stable'],info['bad'],info['ids'],info['violating'],info['ms'],flush=True)
    assert len(rows)==24*len(keys)
    rec.table(d/'audit.csv',rows);rec.table(d/'summary.csv',summary)
    rec.seal(d,meta,[d/p for p in ('request.json','audit.csv','summary.csv')])
    rec.verify(d,meta)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+')
    for k in ('tag','pin'):p.add_argument('--'+k,required=True)
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=rec.DEV)
    args=p.parse_args();R.setup()
    for n in args.scan:run(n,args);gc.collect();torch.cuda.empty_cache()
