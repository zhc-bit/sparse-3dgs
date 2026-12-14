"""Train and export a cardinality-limited, calibrated Gaussian field. No measured depths."""
from .r34_budget import *
from .r33_adapt import axes_digest
from .r33_light import signature
LOCAL='uniform localmass cover ordered'.split()
RULES='regular random opacity mass joint exchange'.split()+LOCAL
def optical_field(n,src):
    # Only positions, rotations and physical scales from the pre-photometric candidate set.
    # Ignore the optimized color and density. They do not influence this solver.
    w,a,init=full_payload(n,src)
    q=receipt(n,src)[1];assert q['type']=='joint'
    key='jointly';m=get(n,src,key);v=T(m['motion']);assert q['states'][key]['shape']=='diffuse'
    H=create(w,a,init,v[0],v,'diffuse')
    assert digest(H[:3])==q['states'][key]['position']
    return w,H,idmap(T(w['z']))
def subset34(G,idx):
    return tuple(v[idx].contiguous() for v in G)
def load_scene(n,tag,k):
    d,q,h=receipt(n,tag)
    if q['type'] not in ('support','compact'):
        from .r34_atlas import restore
        return restore(n,tag,k)
    assert q['lock'][q['parent']][str(n)]==receipt(n,q['parent'])[2]
    if q['type']=='compact':
        w,P,ids=load_scene(n,q['parent'],k);m=get(n,tag,k)
        model=light(P,T(m['c']),T(m['b']),T(m['origin']))
        assert signature(model)==q['states'][k]['digest']
        return w,model,ids
    w,H,ids=optical_field(n,q['parent'])
    O=get(n,tag,k);idx=T(O['indices'],torch.long);G=(*H[:2],H[2]/math.sqrt(q['fraction']),*H[3:])
    assert idx.numel()==q['states'][k]['count'] and (idx[1:]>idx[:-1]).all()
    H1=subset34(G,idx);model=make(H1,reference_cam(w,G)[idx],T(O['axis']),H1[3])
    assert axes_digest(model)==q['states'][k]['digest']
    return w,model,ids[idx]
def existing34(n,tag,keys,lock,fraction):
    if not (scene(n,tag)/'sealed.json').exists():return False
    d,q,h=receipt(n,tag)
    assert q['arms']==keys and q['lock']==lock and q['fraction']==fraction
    for p,k in q['files'].items():io.verified(scoped(d/p),k)
    return True
def verify_stack(n,lock):
    for tag,v in lock.items():assert v[str(n)]==receipt(n,tag)[2]
@torch.no_grad()
def allocate(n,tag,src,photo,keys,lock,fraction):
    precise();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    verify_stack(n,lock)
    if existing34(n,tag,keys,lock,fraction):return
    d=out(n,tag);files={};local=bool(set(keys)&set(LOCAL))
    if local:
        from .r34_cell import engine_cell,check_cell,select_cell
        assert set(keys)<=set(LOCAL)
        engine=engine_cell(d);tests=check_cell(engine)
    else:engine=engine34(d);tests=test_device(engine)
    print('TEST',n,tests,flush=True)
    w,H,ids=optical_field(n,src)
    Y,mask=construct(n,photo,None)[-2]['combined']
    trace=[];info=[];rates=[];states={}
    if local:G,f0,bank,fixed=select_cell(engine,n,w,H,Y,mask,fraction,keys,trace,d)
    else:G,f0,bank,fixed=select34(engine,n,w,H,Y,mask,fraction,keys,trace)
    table(d/'trace.csv',trace)
    print('TARGET',n,int(mask.sum()),len(G[0]),fraction,round(time.monotonic()-t,1),flush=True)
    for key in keys:
        tick=time.monotonic();keep=fixed[key];idx=torch.where(keep)[0];K=len(idx)
        x=seed34(G[0])
        gate,loss=impose(engine,bank,x,K,n,key+'Fit',trace,steps=48,forced=keep.float(),accelerate=True)
        assert torch.equal(gate[2]>0,keep)
        stack=subset34(G,idx);axis=gate[:2,idx].contiguous()
        M=make(stack,f0[idx],axis,stack[3])
        for view in bank:info.append(verify_gate(engine,n,key,M,axis,view,gate))
        block=info[-len(bank):]
        archive(d,files,key,indices=arr(idx.int()),axis=arr(axis))
        states[key]=dict(digest=axes_digest(M),count=K)
        rate=dict(scan=n,arm=key,n=K,ratio=fraction,loss=loss,seconds=time.monotonic()-tick,
            overlap=int((keep&fixed['regular']).sum()),low=float(axis[0].mean()),high=float(axis[1].mean()),
            **{a:sum(row[a] for row in block) for a in 'certificate correct violation covered leak hit'.split()})
        rates.append(rate)
        for k,rows in [('trace',trace),('checks',info),('rates',rates)]:table(d/(k+'.csv'),rows)
        print('SELECT',n,key,rate['n'],rate['overlap'],rate['certificate'],rate['correct'],rate['violation'],
           rate['leak'],round(loss,7),round(time.monotonic()-t,2),flush=True)
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,type='support',parent=src,lock=lock,photo=photo,arms=keys,states=states,
       fraction=fraction,tests=tests,violations=sum(v['violation']+v['leak'] for v in rates),
       seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
@torch.no_grad()
def emit(n,tag,src,keys,lock):
    precise();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    verify_stack(n,lock)
    base=receipt(n,src)[1];assert set(keys)<=set(base['arms'])
    if existing34(n,tag,keys,lock,base['fraction']):return
    d=out(n,tag);files={};trace=[];rows=[];states={};rates=[]
    for key in keys:
        tic=time.monotonic();w,M,ids=load_scene(n,src,key)
        if key==keys[0]:views,hs=capture(n,w)
        ident=dict(lock=lock,source=axes_digest(M),arm=key,code=io.sha(Path(__file__)))
        stamp=d/(key+'-state.json')
        if stamp.exists():
            q=io.read(stamp);assert q['identity']==ident
            io.verified(d/(key+'.npz'),q['file']);files[key+'.npz']=q['file']
        else:
            h=[];pre=prepare_light(views,M,'both')
            c,b,o,it=radiance(n,key,pre,M['base'][3],24,.035,True,h)
            F0=light(M,c,b,o);r,m=replay_cam(w,F0,ids,n,key)
            archive(d,files,key,**m,c=arr(c),b=arr(b),origin=arr(o))
            state=dict(count=len(c),digest=signature(F0),steps=24,selected=it)
            metric=dict(scan=n,arm=key,points=len(c),seconds=time.monotonic()-tic,ms=1000.*(time.monotonic()-tic),
                mse=float(np.mean([u['mse'] for u in r])),psnr=float(np.mean([u['psnr'] for u in r])),
                rgb=15*len(c),model_floats=(3+4+2+1+2+15)*len(c))
            q=dict(identity=ident,state=state,rate=metric,file=files[key+'.npz'],trace=h,source=r)
            io.put(stamp,q)
        files[stamp.name]=io.sha(stamp)
        states[key]=q['state'];rates.append(q['rate']);trace+=q['trace'];rows+=q['source']
        table(d/'source.csv',rows);table(d/'rates.csv',rates);table(d/'fit.csv',trace)
        print('LIGHT',n,key,len(ids),round(rates[-1]['psnr'],4),round(time.monotonic()-t,2),flush=True)
    finish(n,tag,d,files,__file__,type='compact',parent=src,lock=lock,arms=keys,states=states,photos=hs,
       fraction=base['fraction'],seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True);p.add_argument('--photo')
    p.add_argument('--arms',nargs='+',choices=RULES,default=RULES);p.add_argument('--emit',action='store_true')
    p.add_argument('--fraction',type=float,choices=[.25,.75],default=.75);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns) and (a.emit or a.photo is not None)
    lock={s:freeze(s,ns) for s in ([a.src] if a.emit else [a.src,a.photo])}
    for n in a.scan:
        if a.emit:emit(n,a.out,a.src,a.arms,lock)
        else:allocate(n,a.out,a.src,a.photo,a.arms,lock,a.fraction)
