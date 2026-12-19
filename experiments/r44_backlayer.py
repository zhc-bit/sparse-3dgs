"""R44 independent, append-only surfels. No target image, evaluation mask or scan.
A source-compatible layer is stored separately, with frozen physical IDs and
front proxies. Deletion always removes the whole layer and restores K.
"""
from types import SimpleNamespace
import numpy as np
import torch
from . import r44_independent as ind, r44_mask as masks, r44_rollback as rollback
from . import r44_aperture as aperture
from . import r44_guard as guard, r37_commit as old, r36_parallax as par
from .r44_independent import P,R,O,L,rec,sh,cap,surf,rk,query
CONTROLS=('Static','Local','Mean','Shuffle')
MODES=tuple(ind.NAMES)+('Plane','Matched')+aperture.LAWS
def modes(name):
    assert name in MODES
    return CONTROLS if name=='Matched' else ('Local',)
def outdir(n,tag,budget,name):
    assert name in MODES and budget in ind.SIZES
    return R.location(n,tag,'44A-rear')/str(budget)/name
def meta(*files):
    return ind.meta(__file__,aperture.__file__,old.__file__,rollback.__file__,guard.__file__,masks.__file__,*files)
def move(a,device='cuda'):
    return torch.as_tensor(a,device=device).contiguous()
def table(n,row):
    assert row.ndim==1 and row.dtype==np.int64 and (row>=0).all()
    assert len(np.unique(row))==len(row)
    cnt=len(row);i=np.arange(n,dtype='i8')
    return SimpleNamespace(ids=dict(uid=np.r_[i,n+row],parent=np.full(n+cnt,-1,'i8'),
       task=np.r_[np.full(n,-1,'i8'),row],layer=np.r_[np.zeros(n,'i8'),np.full(cnt,L.HIDDEN,'i8')]))
def pick(z,ix):
    return tuple(x.index_select(0,ix).contiguous() for x in z)
def reduced(a,ix):
    return dict(layer=pick(a['layer'],ix),base=a['base'][ix],proxy=a['proxy'][:,ix],
               row=a['row'][ix],ix=a['ix'][ix],f=a['f'],scan=a['scan'],**aperture.shrink(a,ix))
def payload(a):
    return dict(**{'q'+str(j):sh.numpy(v) for j,v in enumerate(a['layer'])},
        **{key:sh.numpy(a[key]) for key in ('proxy','row','base','ix')},
        focus=np.array([a['f']],dtype='f8'),scan=np.array([a['scan']],dtype='i8'),**aperture.pack(a))
def restore(raw,dev='cuda'):
    a={key:move(raw[key],dev) for key in ('proxy','row','base','ix')}
    a.update(layer=tuple(move(raw['q'+str(j)],dev) for j in range(5)),
             f=float(raw['focus'][0]),scan=int(raw['scan'][0]))
    m=len(a['row'])
    assert a['proxy'].shape==(3,m,3) and a['base'].shape==(m,) and a['ix'].shape==(m,)
    assert a['row'].dtype==a['ix'].dtype==torch.int64 and a['base'].dtype==torch.float32
    assert all(x.shape[0]==m and x.dtype==torch.float32 and torch.isfinite(x).all() for x in a['layer'])
    assert a['layer'][4].shape==(m,1) and (a['layer'][4]==.86).all()
    assert a['proxy'].dtype==torch.float64 and torch.isfinite(a['proxy']).all()
    assert ((a['base']>=0)&(a['base']<=1)).all()
    assert a['scan'] in rec.DEV and np.isfinite(a['f']) and a['f']>0
    a.update(aperture.unpack(raw,dev,m))
    return a
def chord(a,c):
    """Same ray separation as 36. A source centre gives zero even at another resolution."""
    X=a['layer'][0].double()
    ux=torch.nn.functional.normalize(X-c,dim=-1)
    uy=torch.nn.functional.normalize(a['proxy']-c,dim=-1)
    d=(uy-ux).norm(dim=-1).amin(0)
    return 2.*a['f']*torch.asin((d*.5).clamp_max(1.))
def controls(base,main,scan,mode):
    a=base.double();room=1.-a
    assert torch.isfinite(main).all() and ((main>=0)&(main<=1)).all()
    local=a+room*main
    result={'Local':local}
    if len(mode)>1:
        assert mode==CONTROLS
        target=(room*main).sum();total=room.sum()
        gen=torch.Generator(device=main.device);gen.manual_seed(360400+scan)
        t=main[torch.randperm(len(main),device=main.device,generator=gen)]
        pred=(room*t).sum()
        if pred>target:t=t*target/pred.clamp_min(1.e-10)
        else:t=t+(1.-t)*(target-pred)/(total-pred).clamp_min(1.e-10)
        result.update(Static=a,Mean=a+room*(target/total.clamp_min(1.e-10)),Shuffle=a+room*t)
        for key in ('Mean','Shuffle'):
            assert abs(float((result[key]-local).sum()))<1.e-6
    else:assert mode==('Local',)
    v={k:result[k].float().clamp(0.,1.) for k in mode}
    if len(mode)>1:
        for k in ('Mean','Shuffle'):
            assert abs(float((v[k].double()-v['Local'].double()).sum()))<.005
    return v
def weights(a,v,mode):
    q=par.curve36(chord(a,par.origin36(v.e)),1.)
    if v.role=='source':assert not torch.count_nonzero(q)
    out=controls(a['base'],q,a['scan'],mode)
    if v.role=='source':assert all(torch.equal(y,a['base']) for y in out.values())
    if 'law' in a:
        assert mode==('Local',)
        out['Local']=aperture.limit(a,v,out['Local'])
    return out
def combine(G,a,u):
    assert len(u)==len(a['row'])
    if not len(u):return G
    xyz,quat,scale,col,alpha=a['layer']
    return surf.fuse([G,(xyz,quat,scale,col,(alpha*u[:,None]).contiguous())])
def cast(cam,Q):
    v=surf.render(cam,*Q)
    return dict(rgb=v['rgb'],z=torch.where((v['depth']>.01)&(v['alpha']>=.5),v['depth'],0.),alpha=v['alpha'])
def render(v,cam,Q):
    return R.renderer.capture(lambda:cast(cam,Q),v.height,v.width,len(Q[0]))
def hitrays(pkg,offset=0):
    idx=torch.where(pkg['ids']>=offset)[0]
    i=(pkg['ids'][idx]-offset).long()
    ray=torch.searchsorted(pkg['ptr'][1:].contiguous(),idx.int(),right=True)
    assert ((pkg['ptr'][ray]<=idx)&(pkg['ptr'][ray+1]>idx)).all()
    return ray,i,pkg['z'][idx]
def touched(pkg,N,mask,count):
    pix,t,_=hitrays(pkg,N)
    bad=move(mask,pix.device).flatten()
    which=bad[pix];seen=torch.zeros_like(bad)
    seen[pix[which]]=True
    lost=int((bad&~seen).sum())
    touched=torch.zeros(count,dtype=torch.bool,device=pix.device)
    touched[t[which]]=True
    return touched,lost,int(which.sum())
def screen(pkg,oldid,z,stable,count):
    """Conservative optical ellipse at the maximum possible amplitude."""
    pix,index,depth=hitrays(pkg)
    hit=oldid.flatten()[pix].long()
    locked=(hit>=0)&stable[hit]
    margin=depth-z.flatten()[pix]*1000.
    bad=locked&(margin<5.)
    deny=torch.zeros(count,dtype=torch.bool,device=index.device)
    deny[index[bad]]=True
    return deny,dict(events=len(pix),locked=int(locked.sum()),crossings=int(bad.sum()),
                    conflict=int(deny.sum()),free=int((locked&(margin< -5.)).sum()))
def prep(dev,X,stable,w,Z,diag,key,idx):
    start=R.now()
    order=move(np.sort(idx).astype('i8'));z=pick(Z['T' if key=='Plane' else 'N'],order)
    assert query.depth_behind(z[0],w).all()
    reject=torch.zeros(len(order),dtype=torch.bool,device='cuda')
    tag=move(stable.copy());rows=[]
    for v in X.actual:
        r=R.render(X.obj,v)
        pkg,met=O.incidence(dev,v.k,v.e,v.height,v.width,z,1)
        drop,s=screen(pkg,r['id'],r['z'],tag,len(order))
        reject|=drop
        rows.append(dict(view=v.key,**s,cumulative=int(reject.sum())))
        del r,pkg
    good=torch.where(~reject)[0];z=pick(z,good);ix=order[good]
    cost=[];u=z[0].new_ones(4,len(ix))
    if len(ix):
        for v in X.actual:
            _,G=R.forward(X.obj,v)
            b=cap.bound35(dev,G,z,z,v.k,v.e,v.height,v.width,u)[0]
            cost.append(dict(view=v.key,ns=int((u[0]<1).sum()),**b))
        assert torch.equal(u[0],u[1])
    f=float(np.mean(w['K'][:,(0,1),(0,1)]))
    proxy=par.proxy36(w,z[0]) if len(ix) else z[0].new_empty((3,0,3),dtype=torch.float64)
    a=dict(layer=z,ix=ix,row=diag['id'][ix].long(),f=f,scan=X.n,base=u[0].clone(),proxy=proxy)
    assert len(torch.unique(a['row']))==len(ix)
    if len(ix):
        oldctx=dict(x=z[0].double(),proxy=proxy,f=f,bank={'x':dict(ix=torch.arange(len(ix),device='cuda'),layer=z,weight=u)})
        for v in X.actual+X.virtual[::7]:
            now=weights(a,v,('Local',))['Local'];original=old.live37(oldctx,v.e)['weight']['x']
            assert torch.equal(now,original)
    print('SAFETY44',X.n,key,len(idx),len(ix),int((u[0]<1.).sum()),round(R.now()-start,3),flush=True)
    return a,order,reject,rows,cost
@torch.no_grad()
def guardall(dev,X,stable,a,mode,limit=8):
    assert 1<=limit<=8
    changes=[];history=[];m=len(X.s.ids['uid'])
    for j in range(limit):
        cnt=len(a['row'])
        if not cnt:break
        out=table(m,sh.numpy(a['row']))
        dom=masks.Domain(X.s,out,stable,'cuda')
        flagged=torch.zeros(cnt,device='cuda',dtype=torch.bool);miss=0;fail=0
        for v in R.cameras(X):
            full=v.role=='source'
            ref=R.render(X.obj,v);cam,G=R.forward(X.obj,v)
            scales=weights(a,v,mode)
            for key in (('Local',) if full else mode):
                Q=combine(G,a,scales[key]);r=render(v,cam,Q)
                bad,report=dom.run(ref,r,full)
                row=rollback.brief(v,report,full,bad)
                row.update(iteration=j,release='All' if full else key,touched=0,lost_actions=0,evidence=0)
                if bad.any():
                    z,met=O.incidence(dev,v.k,v.e,v.height,v.width,Q,1)
                    t,unattributed,events=touched(z,m,bad,cnt)
                    flagged|=t;miss+=unattributed;fail+=int(bad.sum())
                    row.update(touched=int(t.sum()),lost_actions=unattributed,evidence=events)
                    del z
                history.append(row)
                del Q,r
            del ref,G
        rm,why=guard.decide(sh.numpy(flagged),cnt,miss,j,limit)
        remove=move(rm);dropped=sh.numpy(a['row'][remove]).tolist()
        changes.append(dict(iteration=j,size=cnt,rejected=dropped,untraceable=miss,reason=why,bad=fail))
        if why=='pass':
            assert not fail and not dropped
            break
        assert fail and dropped
        a=reduced(a,torch.where(~remove)[0])
        if why!='remove':assert not len(a['row']);break
    return a,changes,history
@torch.enable_grad()
def contribution(cam,Q,m):
    """Positive visibility via the actual rasterizer adjoint, independent of median status."""
    x,q,s,c,op=Q
    colors=c.detach().requires_grad_(True)
    rgb,_,r=cam(means3D=x,means2D=torch.zeros_like(x),colors_precomp=colors,scales=s,rotations=q,opacities=op)
    t,=torch.autograd.grad(rgb,colors,torch.ones_like(rgb).contiguous())
    assert torch.isfinite(t).all() and t.min()>=-1.e-7
    rel=abs(float(t[:,0].double().sum()-r[1].double().sum()))/max(1.,float(r[1].double().sum()))
    assert rel<1.e-4
    return t[m:,0].detach(),rel
@torch.no_grad()
def admits(X,a,mode):
    """Trace every entry over all 72 source-derived views."""
    r=len(a['row']);m=len(X.s.ids['uid'])
    credits={k:[] for k in mode};picks={k:[] for k in mode}
    records=[]
    for v in X.virtual:
        cam,G=R.forward(X.obj,v);ref=R.render(X.obj,v)
        factor=weights(a,v,mode)
        for key,u in factor.items():
            Q=combine(G,a,u);img=render(v,cam,Q)
            c,err=contribution(cam,Q,m) if r else (u,0.)
            med=img['id'].long()-m;vis=med>=0
            hit=torch.bincount(med[vis],minlength=r)
            assert c.shape==hit.shape==(r,)
            base=ref['id']>=0;cur=img['id']>=0
            records.append(dict(view=v.key,role=v.role,release=key,total=r,contributing=int((c>0).sum()),
                peak_sum=float(Q[-1][m:].double().sum()),credit=float(c.double().sum()),error=err,
                median=int((hit>0).sum()),med_rays=int(vis.sum()),new=int((~base&cur).sum()),
                lost=int((base&~cur).sum()),flips=int((ref['id']!=img['id']).sum()),
                raised_old=int((~base&cur&~vis).sum()),raised_new=int((~base&vis).sum())))
            credits[key].append(c);picks[key].append(hit)
            del img,Q
    evidence={};support=[]
    for key in mode:
        c=torch.stack(credits[key]);p=torch.stack(picks[key])
        live=c.amax(0)>0;support.append(live)
        assert not ((p.amax(0)>0)&~live).any()
        evidence['weights_'+key]=sh.numpy(c);evidence['median_'+key]=sh.numpy(p)
    assert len(records)==72*len(mode)
    return torch.stack(support).any(0),records,evidence
@torch.no_grad()
def replay(X,stable,a,mode):
    """Independent CPU check at all 36 protected cameras on reloaded deltas."""
    m=len(X.s.ids['uid']);new=table(m,sh.numpy(a['row']))
    z=[]
    for v in R.cameras(X):
        full=v.role=='source'
        before=R.cpu(R.render(X.obj,v))
        cam,G=R.forward(X.obj,v)
        if full:
            bare=R.cpu(render(v,cam,G))
            assert all(R.digest(bare[k])==R.digest(before[k]) for k in before)
        factor=weights(a,v,mode)
        src=None
        for key in mode:
            if full and src is not None:
                z.append(dict(src,release=key));continue
            out=R.cpu(render(v,cam,combine(G,a,factor[key])))
            bad,report=guard.mask(before,out,X.s,new,stable,full)
            brief=rollback.brief(v,report,full,bad)
            if not len(a['row']):
                assert all(before[k].tobytes()==out[k].tobytes() for k in before)
            if full and v.key.startswith('work-'):
                assert before['z'].tobytes()==X.Z[list(rec.INPUTS).index(v.source)].tobytes()
            row=dict(release=key,pixels=v.height*v.width,**brief,**{'sha_'+k:R.digest(b) for k,b in out.items()})
            z.append(row);src=row
    assert len(z)==36*len(mode)
    return z
def summary(n,name,mode,budget,order,a,pre,results,virtual,evidence):
    out=[]
    for key in mode:
        x=[q for q in results if q['release']==key]
        y=[q for q in virtual if q['release']==key]
        assert len(x)==36 and len(y)==72
        active=evidence['weights_'+key].max(0)>0
        med=evidence['median_'+key].max(0)>0
        assert (med<=active).all()
        row=dict(scan=n,name=name,release=key,budget=budget,proposed=len(order),conflict=int(pre.sum()),
            revoked=int(len(order)-pre.sum()-len(active)),kept=len(active),inactive=int((~active).sum()),
            live=int(active.sum()),median=int(med.sum()),med_rays=sum(q['med_rays'] for q in y),
            gained=sum(q['new'] for q in y),lost=sum(q['lost'] for q in y),
            gain_new=sum(q['raised_new'] for q in y),gain_old=sum(q['raised_old'] for q in y),
            peak_sum=sum(q['peak_sum'] for q in y),credit=sum(q['credit'] for q in y),
            base=float(a['base'].double().sum()),effective=int(active.sum()),
            guard=sum(q['stable'] for q in x),valid=all(q['passed'] for q in x))
        assert row['valid'] and row['revoked']>=0
        assert row['gained']==row['gain_new']+row['gain_old']
        for stage in ('source','near'):
            sel=[q for q in x if q['role']==stage]
            for col in ('all_z','gained','lost','swapped','z','ids','hits'):
                row[stage+'_'+col]=sum(q[col] for q in sel)
            for col in ('all_alpha','all_rgb','rgb','alpha'):
                row[stage+'_'+col]=max(q[col] for q in sel)
        assert not (row['source_all_z'] or row['source_gained'] or row['source_lost'])
        assert max(row['source_all_rgb'],row['source_all_alpha'],row['near_rgb'],row['near_alpha'])<=.01
        out.append(row)
    if len(mode)>1:
        for a0 in (q for q in virtual if q['release']=='Local'):
            assert all(abs(q['peak_sum']-a0['peak_sum'])<.005 for q in virtual if q['view']==a0['view'] and q['release']!='Static')
    return out
