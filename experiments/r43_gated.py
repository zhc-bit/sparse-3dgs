"""43F. A predeclared source-only gate for incremental directed appearance.
Never use RGB, depths or camera parameters from a held-out view.
"""
import numpy as np
import torch
from . import r43_points as sh,r43_fitter as opt,r43_observable as ob,r43_linear as la
ARMS={'D1':('D',1,'Fixed'),'D3':('D',3,'Fixed'),'DHigh3':('D',3,'High'),
      'DBand3':('D',3,'Band'),'DAxis3':('D',3,'Axis'),'DRandom3':('R',3,'Fixed'),
      'DMag3':('M',3,'Fixed'),'DGeo3':('G',3,'Fixed')}
PARAM=dict(zlimit=.003,alpha=.85,span=.006,view=.03,mass=1.e-8,
           amplitude=2./255.,ratio=2.,corr=.8,seed=601,
           view_edges=[.05,.1,.15,.2,.25,.30],angle_width=5.)
def consistent(x,k,e,z,a):
    assert x.shape[1]==3 and k.shape==(3,3) and e.shape==(4,4)
    assert z.shape==a.shape and np.isfinite(x).all() and np.isfinite(z).all() and np.isfinite(a).all()
    h,w=z.shape
    t=np.asarray(x,dtype='f8')@e[:3,:3].astype('f8').T+e[:3,3]
    p=t@k.astype('f8').T
    u,v=np.floor(p[:,:2]/np.maximum(t[:,2:3],.01)+.5).astype('i8').T
    ok=(t[:,2]>.01)&(u>=1)&(u<w-1)&(v>=1)&(v<h-1)
    u=u.clip(1,w-2);v=v.clip(1,h-2)
    hood=np.lib.stride_tricks.sliding_window_view(z,(3,3))
    lo=hood.min((-2,-1));hi=hood.max((-2,-1))
    smooth=(lo>.01)&(hi-lo<=PARAM['span'])
    return ok&smooth[v-1,u-1]&(a[v,u]>=PARAM['alpha'])&(np.abs(t[:,2]-z[v,u])<=PARAM['zlimit'])
def signals(views,field,op):
    assert len(views)==6
    rr=[];ww=[]
    for m in views:
        x=sh.raw(field,m['d']).clamp(0.,1.)
        g=-op(m,x,True)*m['weight']
        v=m['v'];assert torch.isfinite(g).all() and torch.isfinite(v).all() and v.min()>=0
        r=(g*g.new_tensor([.2126,.7152,.0722])).sum(1)
        rr.append(torch.where(v>0,r/v.clamp_min(1.e-12),0.))
        ww.append(v)
    return tuple(sh.numpy(torch.stack(a,1)).reshape(-1,2,3) for a in (rr,ww))
def classify(r,v,d,geom):
    """Take the same direction weights for both scales. Match natural bins."""
    r,v,d=[np.asarray(z,dtype='f8') for z in (r,v,d)]
    n=len(r);assert r.shape==v.shape==(n,2,3) and d.shape==(n,3,3) and geom.shape==(n,3)
    assert np.isfinite(r).all() and np.isfinite(d).all() and np.isfinite(v).all() and v.min()>=0
    a=v.min(1);total=a.sum(1)
    w=a/np.maximum(total[:,None],1.e-15)
    low=w.min(1);eligible=(total>=PARAM['mass'])&(low>=PARAM['view'])
    geom3=geom.all(1)
    g=geom3&eligible
    x=r-(r*w[:,None]).sum(2,keepdims=True)
    rms=np.sqrt((x*x*w[:,None]).sum(2))
    cov=(x[:,0]*x[:,1]*w).sum(1)
    rho=np.clip(cov/np.maximum(1.e-20,rms.prod(1)),-1,1)
    strength=rms.min(1);hi=rms.max(1)
    mag=strength>=PARAM['amplitude']
    similar=hi<=PARAM['ratio']*strength
    agree=rho>=PARAM['corr']
    gate=g&mag&similar&agree
    angles=np.min([np.einsum('ij,ij->i',d[:,i],d[:,j]) for i,j in ((0,1),(0,2),(1,2))],axis=0)
    angle=np.rad2deg(np.arccos(np.clip(angles,-1.,1.)))
    bins=np.searchsorted(PARAM['view_edges'],low,side='right')*64+np.floor(angle/PARAM['angle_width']).astype('i8')
    rng=np.random.default_rng(PARAM['seed']);random=np.zeros(n,bool);large=np.zeros(n,bool);rows=[]
    for b in np.unique(bins[g]):
        idx=np.flatnonzero(g&(bins==b));k=int(gate[idx].sum())
        random[rng.permutation(idx)[:k]]=True
        large[idx[np.argsort(-strength[idx],kind='stable')[:k]]]=True
        assert k==int(random[idx].sum())==int(large[idx].sum())
        rows.append(dict(bin=int(b),eligible=len(idx),selected=k,
                         same_random=int((gate[idx]&random[idx]).sum()),same_mag=int((gate[idx]&large[idx]).sum())))
    assert random.sum()==gate.sum()==large.sum() and not ((random|large)&~g).any()
    stats=dict(total=n,geom=int(geom3.sum()),subst=int(eligible.sum()),G=int(g.sum()),
               magnitude=int((g&mag).sum()),balanced=int((g&mag&similar).sum()),D=int(gate.sum()),
               overlap_R=int((gate&random).sum()),overlap_M=int((gate&large).sum()),n_bins=len(rows))
    masks=dict(D=gate,G=g,R=random,M=large)
    for key,t in masks.items():
        for name,z in [('low',low),('angle',angle),('rms',strength),('corr',rho)]:
            stats[key+'_'+name]=float(z[t].mean()) if t.any() else 0.
    return masks,stats,rows
def prepare(d,v,bar,L,mode):
    if mode!='High':return ob.prepare(d,v,L,mode,bar1=bar)
    # Zero columns for the first band. The minimum is necessarily zero on it.
    assert L==3
    U,o=ob.design(d,v,L,bar);U[:,:,:3]=0.
    reg=la.penalty(d[:1].double(),L,.035)
    k=U.double()/reg
    gram=torch.bmm(k,U.double().transpose(1,2))
    H,C,eff,errors=ob.project(gram,k,v.double())
    eig=ob.eig2(v.double().sqrt()[:,:,None]*gram*v.double().sqrt()[:,None,:])
    check=torch.cat((errors,(ob.dof(eig)-eff).abs().max().view(1)))
    assert check.max()<1.e-5 and C[:,:3].abs().max()==0
    return dict(U=U,origin=o,H=H.to(d),C=C,reg=reg,v=v,eig=eig,eff=eff,check=check,
                old=float(eff.sum()),w=eff[:,None]*0.+1.,kind='Fixed',degree=3,factor=1.,rel=0.,mode='High')
def expanded(base,idx,L,q,delta):
    n=len(base['color']);b=base['coeff'].new_zeros(n,sh.width(L),3)
    o=base['origin'].new_zeros(n,sh.width(L))
    b[:,:3]=base['coeff'];o[:,:3]=base['origin']
    if len(idx):
        o[idx]=q['origin']
        b[idx]+=delta
    return opt.basis(base['color'],b,o)
@torch.no_grad()
def run(arm,S,base,mask,op,save,steps=(24,)):
    assert steps and tuple(steps)==tuple(sorted(set(steps))) and all(i in opt.STEPS for i in steps)
    tag,L,mode=ARMS[arm];views,h,bar,adj=S
    assert sh.degree(base)==1 and tuple(mask.shape)==(len(h),)
    clock=lambda:opt.now(h);start=clock()
    idx=torch.as_tensor(np.flatnonzero(mask),device=h.device,dtype=torch.long)
    d,v=opt.source_mapping(S);m=len(idx)
    fixed=[sh.raw(base,t['d']) for t in views[:3]]
    q=prepare(d[idx],v[idx],base['origin'][idx],L,mode) if m else None
    B=h.new_zeros(m,sh.width(L),3);old=h.new_zeros(m,3,3);extr=old
    prep=clock()-start
    info=dict(adjoint=adj,degree=L,params=m*3*(sh.width(L)-(3 if mode=='High' else 0)),prep=prep,
              mode=mode,active=m,explicit=m*3*sh.width(L),sum_angular=float(q['eff'].sum()) if m else 0.,
              local_eff=float(q['eff'].sum()) if m else 0.,inv_error=float(q['check'].max()) if m else 0.,
              mean_angular=float(q['eff'].mean()) if m else 0.,origin_offset=float((base['origin']-bar).abs().max()))
    trace=[];photos=[];fit_s=check_s=write=0.
    norm=3.*views[0]['weight']*views[0]['y'].numel()*2
    for t in range(max(steps)+1):
        if t and m:
            j=t-1;res=torch.zeros_like(extr)
            for i,a in enumerate(views):
                x=fixed[i%3].clone();x[idx]+=extr[:,i%3]
                res[:,i%3]+=op(a,x,True)[idx]*a['weight']
            f,handle=la.advance(q,extr,res)
            extr=f+(j/(j+3.))*(f-old);old=f
        if t not in opt.PROBES and t not in steps:continue
        if t:fit_s+=clock()-start
        a=clock();err=0.
        if t and m:
            B=ob.recover(q,handle)
            err=float((torch.bmm(q['U'],B)-old).abs().max())
            assert err<5.e-4 and torch.isfinite(B).all()
            if mode=='High':assert torch.count_nonzero(B[:,:3])==0
        current=expanded(base,idx,L,q,B)
        row,imgs=opt.metrics(views,op,current,base['color'],0.,0.,t)
        extra=float(ob.penalty(q,B)/norm) if m else 0.
        row['angular_reg']=extra;row['reg']=extra;row['obj']+=extra
        row['delta_peak']=float(B.abs().max()) if m else 0.
        if t in steps:
            other=~torch.as_tensor(mask,device=h.device)
            assert torch.equal(base['color'],current['color'])
            for name in ('coeff','origin'):
                assert torch.equal(current[name][other,:3],base[name][other])
                assert torch.count_nonzero(current[name][other,3:])==0
            if mode=='High':assert torch.equal(current['coeff'][:,:3],base['coeff'])
            err0=max(float((sh.raw(current,vw['d'])[other]-fixed[i][other]).abs().max()) if other.any() else 0. for i,vw in enumerate(views[:3]))
            assert err0<=1.e-5
            info['outside_error']=err0
        check_s+=clock()-a
        row.update(arm=arm,selected=t,selected_obj=row['obj'],recovery_error=err,prep=prep,
                   iterate=fit_s,fit=fit_s+prep,probe=check_s,adj=adj,inv=info['inv_error'])
        trace.append(row);photos+=imgs
        if t in steps:
            a=clock();save(t,current,row,q);write+=clock()-a
        start=clock()
    info.update(iters_s=fit_s,probes_s=check_s,save_s=write)
    return trace,photos,info

def get_gate(s,tag):
    from . import r43_color as col,r43_record as rec
    from pathlib import Path
    import time
    out=rec.path('43F-mask-'+tag,s.n,s.aperture)
    req=dict(**col.request(s,'eligibility',tag),parameters=PARAM)
    req['code'][Path(__file__).name]=rec.sha(Path(__file__).resolve())
    if (out/'verified.json').exists():
        v=rec.verify(out,req)
        with np.load(out/'flags.npz',allow_pickle=False) as fp:
            masks={k:np.unpackbits(fp[k],count=len(s.c0)).astype(bool) for k in ('D','G','R','M')}
        return masks,v['counts'],rec.sha(out/'verified.json')
    start=col.stopwatch()
    _,_,_,K,E,Z=col.eq.state(s.n,'K')
    geom=[];X=sh.numpy(s.field['xyz'])
    for k,e,z in zip(K,E,Z):
        a=sh.rays(s.field,k,e,*z.shape)
        assert np.array_equal(z,sh.numpy(a['z']))
        geom.append(consistent(X,k,e,z,sh.numpy(a['alpha'])))
    r,v=signals(s.s[0],s.field,col.op)
    masks,stats,rows=classify(r,v,sh.numpy(s.pairs[0]),np.stack(geom,axis=1))
    rec.put(out/'request.json',req)
    files=[out/'request.json',out/'flags.npz',out/'counts.json']
    with rec.produce(out/'flags.npz') as f:np.savez(f,**{k:np.packbits(b) for k,b in masks.items()})
    rec.put(out/'counts.json',stats)
    if rows:rec.table(out/'strata.csv',rows);files.append(out/'strata.csv')
    rec.seal(out,req,files,counts=stats,seconds=col.stopwatch()-start)
    rec.verify(out,req)
    print('GATE43F',s.n,stats,rec.sha(out/'verified.json'),flush=True)
    return masks,stats,rec.sha(out/'verified.json')
def fit(s,arm,tag,proof,steps,gate):
    from . import r43_color as col,r43_record as rec
    from pathlib import Path
    n,a=s.n,s.aperture;d=col.root_for(n,a,arm,tag)
    kind,L,mode=ARMS[arm]
    masks,stats,pin=gate
    mask=masks[kind]
    req=dict(**col.request(s,arm,tag),degree=L,ridge=.035,reg=0.,steps=list(steps),
             proof=col.chain(n,a,proof),mode=mode,epsilon=ob.EPS,selection='frozen-K-increment',gate=pin,stratum=kind)
    req['rule']='fixed K with zero-mean added directed residual, per-image MSE, equally weighted scales'
    for name in (__file__,ob.__file__):req['code'][Path(name).name]=rec.sha(Path(name).resolve())
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE43F',n,arm,tag,flush=True);return
    rec.put(d/'request.json',req)
    torch.cuda.reset_peak_memory_stats();start=col.stopwatch();items={};files=[d/'request.json']
    def snapshot(t,current,row,q):
        name='step'+str(t)+'.npz'
        obj=col.materialize(s,d/name,current)
        files.append(d/name);items[str(t)]=obj
        print('SAVE43F',n,arm,t,round(row['obj'],9),round(row['full'],5),round(row['fit'],3),
              round(row['recovery_error'],8),obj['sha'][:12],flush=True)
    trace,sources,diag=run(arm,s.s,s.field,mask,col.op,snapshot,steps)
    diag.update({'gate_'+k:num for k,num in stats.items()})
    total=col.stopwatch()-start
    for name,rows in [('training.csv',trace),('sources.csv',sources),('solver.csv',[diag])]:
        rec.table(d/name,rows);files.append(d/name)
    rec.seal(d,req,files,snapshots=items,history=trace,diagnostics=diag,peak=torch.cuda.max_memory_allocated(),
        io=s.io_s,operator=s.operator_s,total=total,torch_reserved=torch.cuda.max_memory_reserved())
    rec.verify(d,req)
    print('FIT43F',n,arm,len(items),round(total,4),torch.cuda.max_memory_allocated(),
        round(diag['mean_angular'],6),round(trace[-1]['full'],6),diag['active'],flush=True)
def main():
    import gc,os,numpy as np,argparse
    from . import r43_color as col,r43_record as rec
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=rec.DEV)
    p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--steps',type=int,nargs='+',choices=opt.STEPS,default=[24])
    p.add_argument('--tag',required=True);p.add_argument('--proof',default='v1')
    args=p.parse_args()
    assert args.tag.isalnum() and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert len(set(args.arms))==len(args.arms) and len(set(args.scan))==len(args.scan)
    col.precise();torch.manual_seed(601);np.random.seed(601)
    with torch.no_grad():
        for n in args.scan:
            col.chain(n,'K',args.proof);s=col.setup(n,'K')
            print('START43F',n,s.inputs['geometry'],s.io_s,s.operator_s,flush=True)
            gate=get_gate(s,args.tag)
            for arm in args.arms:
                fit(s,arm,args.tag,args.proof,tuple(args.steps),gate)
                gc.collect();torch.cuda.empty_cache()
            del s;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
