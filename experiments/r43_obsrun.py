"""43E. Same source-space steps, visibility and loss. The sole intervention
is a data-dependent prior precision. All deployment snapshots use fixed steps.
"""
import torch,math
from . import r43_points as sh,r43_linear as la,r43_fitter as opt,r43_observable as ob

@torch.no_grad()
def run(arm,S,c0,op,save,steps=(24,)):
    assert steps and tuple(steps)==tuple(sorted(set(steps))) and all(t in opt.STEPS for t in steps)
    mode,L=({**ob.METHODS,'Fixed1':('Fixed',1),'Fixed3':('Fixed',3)})[arm]
    views,h,bar,adj=S;reg=.035;clock=lambda:opt.now(c0)
    start=clock()
    mapping=opt.source_mapping(S)
    q=ob.prepare(*mapping,L,mode,bar1=bar)
    denom=(h+reg)[:,None]
    c=c0.clone();y=c.clone()
    B=c0.new_zeros(len(c0),sh.width(L),3)
    old=c0.new_zeros(len(c0),3,3);extrap=old
    prep=clock()-start
    info=ob.diagnostics(q,h)
    info.update(adjoint=adj,degree=L,params=(1+sh.width(L))*3*len(c0),prep=prep)
    trace=[];photos=[];fit_s=check_s=write=0.
    norm=3.*views[0]['weight']*views[0]['y'].numel()*2
    for t in range(max(steps)+1):
        if t:
            j=t-1;g=reg*(y-c0);residual=torch.zeros_like(extrap)
            for i,m in enumerate(views):
                x=y+extrap[:,i%3]
                dx=m['weight']*op(m,x,True)
                g+=dx
                residual[:,i%3]+=dx
            new=(y-g/denom).clamp(0.,1.)
            mu=j/(j+3.);y=new+mu*(new-c);c=new
            f,handle=la.advance(q,extrap,residual)
            extrap=f+mu*(f-old);old=f
        if t not in opt.PROBES and t not in steps:continue
        if t:fit_s+=clock()-start
        a=clock();err=0.
        if t:
            B=ob.recover(q,handle)
            err=float((torch.bmm(q['U'],B)-old).abs().max())
            assert err<5.e-4 and B.isfinite().all(),(arm,t,err)
        snapshot=opt.basis(c,B,q['origin'])
        # Exclude angular penalty in the common metrics function; add the exact
        # intervention below. This is diagnostic, never the selection variable.
        row,imgs=opt.metrics(views,op,snapshot,c0,0.,reg,t)
        extra=float(ob.penalty(q,B)/norm)
        row['angular_reg']=extra;row['reg']+=extra;row['obj']+=extra
        assert math.isfinite(row['obj'])
        check_s+=clock()-a
        row.update(arm=arm,selected=t,selected_obj=row['obj'],recovery_error=err,prep=prep,
                   iterate=fit_s,fit=fit_s+prep,probe=check_s,adj=adj,inv=info['inv_error'])
        trace.append(row);photos+=imgs
        if t in steps:
            a=clock();save(t,snapshot,row,q);write+=clock()-a
        start=clock()
    info.update(iters_s=fit_s,probes_s=check_s,save_s=write)
    return trace,photos,info

def fit(s,arm,tag,proof,steps):
    from . import r43_color as col,r43_record as rec
    from pathlib import Path
    n,a=s.n,s.aperture;d=col.root_for(n,a,arm,tag)
    mode,L=ob.METHODS[arm]
    req=dict(**col.request(s,arm,tag),degree=L,ridge=.035,reg=.035,steps=list(steps),
             proof=col.chain(n,a,proof),mode=mode,epsilon=ob.EPS,selection='fixed-step')
    for name in (__file__,ob.__file__):req['code'][Path(name).name]=rec.sha(Path(name).resolve())
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE43E',n,arm,tag,flush=True);return
    rec.put(d/'request.json',req)
    torch.cuda.reset_peak_memory_stats();start=col.stopwatch();items={};files=[d/'request.json']
    def snapshot(t,current,row,q):
        name='step'+str(t)+'.npz'
        obj=col.materialize(s,d/name,current)
        files.append(d/name);items[str(t)]=obj
        print('SAVE43E',n,arm,t,round(row['obj'],9),round(row['full'],5),round(row['fit'],3),
              round(row['recovery_error'],8),obj['sha'][:12],flush=True)
    trace,sources,diag=run(arm,s.s,s.c0,col.op,snapshot,steps)
    total=col.stopwatch()-start
    for name,rows in [('training.csv',trace),('sources.csv',sources),('solver.csv',[diag])]:
        rec.table(d/name,rows);files.append(d/name)
    rec.seal(d,req,files,snapshots=items,history=trace,diagnostics=diag,peak=torch.cuda.max_memory_allocated(),
        io=s.io_s,operator=s.operator_s,total=total,torch_reserved=torch.cuda.max_memory_reserved())
    rec.verify(d,req)
    print('FIT43E',n,arm,len(items),round(total,4),torch.cuda.max_memory_allocated(),
        round(diag['mean_angular'],6),round(trace[-1]['full'],6),round(diag['factor'],6),flush=True)
def main():
    import gc,os,numpy as np,argparse
    from . import r43_color as col,r43_record as rec
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=rec.DEV)
    p.add_argument('--arms',nargs='+',choices=list(ob.METHODS),default=list(ob.METHODS))
    p.add_argument('--steps',type=int,nargs='+',choices=opt.STEPS,default=[24])
    p.add_argument('--tag',required=True);p.add_argument('--proof',default='v1')
    args=p.parse_args()
    assert args.tag.isalnum() and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert len(set(args.arms))==len(args.arms) and len(set(args.scan))==len(args.scan)
    col.precise();torch.manual_seed(601);np.random.seed(601)
    with torch.no_grad():
        for n in args.scan:
            col.chain(n,'K',args.proof);s=col.setup(n,'K')
            print('START43E',n,s.inputs['geometry'],s.io_s,s.operator_s,flush=True)
            for arm in args.arms:
                fit(s,arm,args.tag,args.proof,tuple(args.steps))
                gc.collect();torch.cuda.empty_cache()
            del s;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
