"""R44E1. A frozen real extension is a rendering parent, never a trainable layer.
Only the extra layer may be attenuated. Never read scanner, holdout or evaluation tensors.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,time,gc,numpy as np,torch
from scipy.spatial import cKDTree
from . import r44_rearbook as reg,r44_volumewrite as V,r44_breplay as J
from .r44_breplay import B,ind,R,rec,sh,L,rk,aperture,base
from .r44_volumewrite import W,D,C
DEPTH='28c7d92e0f3d29ac54eebf39171878995103d8d69b1b4ed474a0d36d2f433454'
CHOICES={'Low':'capSmall','Mid':'angle1'}
MAX=25401
def dest(n,tag,key):
    assert key in CHOICES
    return R.location(n,tag,'44E-contest')/key
def locked(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(44)/'results/44E-contest-lock'/tag)
def setup(n,tag):
    X,stable,pin,w,dev=W.common(n,tag)
    regpath=W.root('depth1');rec.match(regpath/'verified.json',DEPTH)
    info=rec.verify(regpath)['request']
    d=W.dest(n,'DepthCheck','depth1');sig=info['sets'][f'{n}-DepthCheck']
    rec.match(d/'verified.json',sig);record=rec.verify(d)
    assert record['request']['parent']==pin and record['request']['input']=='donor1'
    origin,h,z=V.inputs(n,'donor1',info)
    a,s=W.restore(d,'layer.npz',X,stable,dev,h,z)
    assert s==record['identity'] and record['summary']['valid'] and origin['hash']==record['request']['actions']
    tx=h['task'][sh.numpy(a['ix'])].astype('i4')
    assert ((tx>=0)&(tx<24)).all()
    return SimpleNamespace(X=X,stable=stable,dev=dev,pin=pin,donor=a,tasks=tx,stamp=sig,n=n)
def parent(ctx,key):
    n=ctx.n;book=CHOICES[key];pin=J.SEALS[book]
    b=base.read(book,pin);m=b['scenes'][str(n)]
    assert m['base']==ctx.X.s.fingerprint and m['parent']['parent']==ctx.pin
    s=reg.load(b,n,'CapLive')
    aperture.attach(s,ctx.X.obj,ctx.stable,ctx.dev)
    assert s['law']=='CapLive' and len(s['row'])<=b['request']['cap']
    return s
def choose(ctx,b,key):
    src=sh.numpy(ctx.donor['layer'][0]).astype('f8');target=sh.numpy(b['layer'][0]).astype('f8')
    distances=cKDTree(target).query(src,k=1,workers=2)[0]*1000.
    budget=15241 if key=='Low' else MAX-len(target)
    ids=sh.numpy(ctx.donor['row'])
    ix=np.lexsort((ids,-np.minimum(distances,5.)))
    pick=ix[distances[ix]>=1.][:budget].copy()
    assert len(pick)+len(target)<=MAX
    return pick,distances,budget
def decision(cam,mask,G,z,u,dev,v,allsource):
    # Compute the residual ceiling with BOTH real layers ahead of the new proposals.
    k=len(u);m=len(G[0])
    if k:
        geom=B.surf.fuse([G,z])
        events,check=B.O.incidence(dev,v.k,v.e,v.height,v.width,geom,1)
        assert check['changed']<.001*v.height*v.width and check['mean_c']<.0001
        ceiling=aperture.apply(dev,events,geom[-1],m,k,mask)
        u=torch.minimum(u,ceiling)
        del events,geom
    if allsource:assert not torch.count_nonzero(u)
    return u
def test(p,q,valid):
    a=(q['alpha']-p['alpha']).abs()[valid]
    b=(q['rgb']-p['rgb']).abs()[valid]
    err=((p['id']!=q['id'])|(p['z']!=q['z']))&valid
    mx=float(a.max()) if a.numel() else 0.
    mc=float(b.max()) if b.numel() else 0.
    return dict(locked=int(valid.sum()),id_or_z=int(err.sum()),alpha=mx,rgb=mc,
        passed=bool(not err.any() and mx<=.01 and mc<=.01))
def render(ctx,b,a,v,cost=False):
    obj=ctx.X.obj;cam,g=R.forward(obj,v)
    original=B.weights(b,v,('Local',))['Local']
    G=B.combine(g,b,original)
    before=B.render(v,cam,G)
    centre=B.par.origin36(v.e)
    u=B.par.curve36(B.chord(a,centre),1.).float().clamp(0.,1.)
    m=len(G[0]);count=len(u);source=v.role=='source'
    assert not source or not torch.count_nonzero(u)
    old=before['id']>=0
    root=len(g[0])
    if source:mask=torch.ones_like(old)
    elif v.role in ('check','near'):mask=old
    else:
        kernel=B.render(v,cam,g)
        mask=(kernel['id']>=0)|(old&(before['id']<root))
        del kernel
    loose=old&~mask
    assert not (loose&(before['id']<root)).any()
    if count and bool(u.any()):u=decision(cam,mask,G,a['layer'],u,ctx.dev,v,source)
    violation=0
    # Deterministic retraction based on the protected reference alone.
    for step in range(4):
        if step==3:u=torch.zeros_like(u)
        if not count or not bool(u.any()):
            Q=G;after=before
        else:
            Q=B.combine(G,a,u);after=B.render(v,cam,Q)
        check=test(before,after,mask)
        if check['passed']:break
        violation+=1;u=u*.5
    assert check['passed']
    visible=after['id']>=m
    change=(before['id']!=after['id'])|(before['z']!=after['z'])
    assert not (mask&change).any() and not (old&(after['id']<0)).any()
    assert not (change&old&~loose).any() and not (visible&~change).any()
    assert not (change&(after['id']<0)).any()
    contest=old&change
    if source:
        assert not bool(u.any()) and check['alpha']==check['rgb']==0.
    idx=(after['id'][visible].long()-m)
    nz=torch.bincount(idx,minlength=count)
    assert nz.shape==(count,)
    credit=u.new_zeros(count)
    if cost and count and Q is not G:
        with torch.enable_grad():credit,rel=B.contribution(cam,Q,m)
        assert credit.shape==nz.shape
    stats=dict(view=v.key,role=v.role,active=int((u>0).sum()),old=len(b['row']),new=count,
        potential=int(loose.sum()),contested=int(contest.sum()),direct=int((contest&visible).sum()),changes=int(change.sum()),
        gained=int(((before['id']<0)&(after['id']>=0)).sum()),new_median=int(nz.sum()),
        contributing=int((credit>0).sum()),retries=violation,**check)
    return before,after,stats,sh.numpy(nz),sh.numpy(credit)
def evaluate(ctx,b,a,phase):
    stats=[];meds=[];credit=[];x=ctx.X
    for j,v in enumerate(x.actual+x.virtual+list(aperture.offset(x))):
        before,result,r,nz,t=render(ctx,b,a,v,cost=12<=j<84)
        if 12<=j<84:
            meds.append(nz);credit.append(t)
        r.update(phase=phase,idx=j)
        if phase=='reload':
            # Independently remove only the extra layer and re-evaluate B.
            cam,g=R.forward(x.obj,v)
            original=B.weights(b,v,('Local',))['Local']
            restored=B.render(v,cam,B.combine(g,b,original))
            assert all(torch.equal(before[k],restored[k]) for k in ('id','rgb','z','alpha'))
            r.update(deletion=L.digest(R.cpu(restored)),out=L.digest(R.cpu(result)))
            if v.role=='source':
                k=R.render(x.obj,v)
                root=test(k,result,torch.ones_like(k['id'],dtype=torch.bool))
                assert root['passed'],root
        stats.append(r)
        if j in (11,47,83,107):print('APPEND_VIEW',ctx.n,phase,j+1,sum(x['new_median'] for x in stats),flush=True)
    assert len(stats)==108 and len(meds)==len(credit)==72
    return stats,np.stack(meds),np.stack(credit)
def mode_state(ctx,px):
    part=B.reduced(ctx.donor,B.move(px.astype('i8')))
    assert np.array_equal(sh.numpy(part['ix']),sh.numpy(ctx.donor['ix'])[px])
    return part
def reload(ctx,b,folder):
    q=rk.arr(folder/'selection.npz');px=q['index']
    model=mode_state(ctx,px)
    assert L.digest(B.payload(model))==L.digest(rk.arr(folder/'addition.npz'))
    assert np.array_equal(ctx.tasks[px],q['task']) and len(px)+len(b['row'])<=MAX
    return model,q
@torch.no_grad()
def submit(ctx,key,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats();n=ctx.n
    b=parent(ctx,key);pick,dist,cap=choose(ctx,b,key)
    req=dict(tag=tag,key=key,scan=n,parent=ctx.pin,base=J.SEALS[CHOICES[key]],donor=ctx.stamp,
        source=ctx.X.req,limit=cap,net_limit=MAX,old=L.digest(B.payload(b)),donor_lock=DEPTH,
        **R.meta(__file__,B.__file__,W.__file__,V.__file__,D.__file__,reg.__file__,aperture.__file__,J.__file__))
    d=dest(n,tag,key)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);attempt=[];ix=pick
    print('SETUP_APPEND',n,key,len(b['row']),len(dist),len(pick),cap,flush=True)
    for j in range(3):
        a=mode_state(ctx,ix)
        stats,med,credit=evaluate(ctx,b,a,'trial'+str(j));attempt+=stats
        good=credit.max(0)>0
        assert not ((med.max(0)>0)&~good).any()
        if good.all():break
        ix=ix[good] if j<1 else ix[:0]
    else:raise AssertionError('failed to remove inactive proposals')
    rk.pack(d/'selection.npz',index=ix,task=ctx.tasks[ix],eligible=pick,distance_mm=dist)
    rk.pack(d/'addition.npz',**B.payload(a))
    a,q=reload(ctx,b,d);fresh,nz,impact=evaluate(ctx,b,a,'reload')
    assert np.array_equal(nz,med) and ((impact.max(0)>0).all() if len(ix) else True)
    assert all(r['passed'] for r in fresh) and L.digest(B.payload(b))==req['old']
    rk.pack(d/'credits.npz',medians=nz,credit=impact)
    live=(nz>0).any(0);valid=int(live.sum())
    summary=dict(scan=n,key=key,old=len(b['row']),original=len(dist),duplicate=int((dist<1.).sum()),
        capacity=cap,proposed=len(pick),retained=len(ix),combined=len(b['row'])+len(ix),median=valid,
        tasks=len(np.unique(ctx.tasks[ix][live])),rays=int(nz.sum()),gained=sum(z['gained'] for z in fresh[12:84]),
        contested=sum(z['contested'] for z in fresh[12:84]),potential=sum(z['potential'] for z in fresh[12:84]),
        direct=sum(z['direct'] for z in fresh[12:84]),changes=sum(z['changes'] for z in fresh[12:84]),
        protected=sum(z['locked'] for z in fresh),id_or_z=sum(z['id_or_z'] for z in fresh),
        alpha=max(z['alpha'] for z in fresh),rgb=max(z['rgb'] for z in fresh),retries=sum(z['retries'] for z in fresh))
    for title,rows in [('summary',[summary]),('trial',attempt),('reload',fresh)]:
        rec.table(d/(title+'.csv'),rows)
    rec.seal(d,req,[d/q for q in ['request.json','selection.npz','addition.npz','credits.npz','summary.csv','trial.csv','reload.csv']],
        summary=summary,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('SUBMITTED_E1',*summary.values(),rec.sha(d/'verified.json'),flush=True)
def finish(tag):
    d=locked(tag);pins={};rows=[];commits=set()
    for n in rec.DEV:
        for key in CHOICES:
            p=dest(n,tag,key);q=rec.verify(p);s=q['summary'];r=q['request']
            assert r['base']==J.SEALS[CHOICES[key]] and r['donor_lock']==DEPTH and r['scan']==n and r['key']==key
            assert s['combined']<=MAX and s['id_or_z']==0 and max(s['alpha'],s['rgb'])<=.01
            pins[str(n)+'-'+key]=rec.sha(p/'verified.json');rows.append(s);commits.add(r['commit'])
    assert len(commits)==1 and len(rows)==8
    rec.table(d/'all.csv',rows);rec.put(d/'sealed.json',dict(tag=tag,files=pins,summary=rec.sha(d/'all.csv'),commit=commits.pop()))
    print('SEAL_CONTEST',tag,rec.sha(d/'sealed.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true');a=p.parse_args()
    if a.seal:assert not a.scan;finish(a.tag)
    else:
        R.setup();assert a.scan
        for n in a.scan:
            ctx=setup(n,a.tag)
            for key in CHOICES:submit(ctx,key,a.tag)
            del ctx;gc.collect();torch.cuda.empty_cache()
