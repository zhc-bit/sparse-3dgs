"""R34. Actual raw calibrated sensor emission fit. The support operator uses 1600 x 1200 photos."""
from .r33_light import *
from .r34_joint import *
def capture(n,w):
    K,rgb,hs=photos(n,w)
    real=[(calibration(k,e,*rgb.shape[1:3]),im) for k,e,im in zip(arr(K),w['E'],rgb)]
    std=cameras(w);low=[]
    for (cam,y),k,e in zip(std,w['K'],w['E']):
        a=y.reshape(168,3,224,3,3).mean((1,3))
        low.append((calibration(lattice(k,1./3.),e,168,224),a))
    d=dict(full=real,std=std,small=low)
    return d,hs
def load_light(n,tag,k):
    _,q,_=receipt(n,tag)
    if q['type']!='light':
        from .r34_fusion import load_visibility
        return load_visibility(n,tag,k)
    meta=q['states'][k];src=q['parent']
    assert receipt(n,src)[2]==q['lock'][str(n)]
    w,M,ids=load_joint(n,src,meta['source'])
    x=get(n,tag,k)
    model=light(M,T(x['albedo']),T(x['b']) if 'b' in x else None,T(x['origin']) if 'origin' in x else None)
    assert signature(model)==meta['digest']
    return w,model,ids
E1=dict(static=('jointly','std',None,True),
        plainrgb=('jointly','both',None,True),
        bothrgb=('jointly','both',.035,True),
        multirgb=('jointly','multi',.035,True),
        simple=('recheck','both',.035,True),
        single=('direct','both',.035,True),
        forwrgb=('forward','both',.035,True),
        noorgb=('noopt','both',.035,True),
        centrgb=('center','both',.035,True))
@torch.no_grad()
def execute(n,tag,src,keys,steps,lock):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    assert receipt(n,src)[2]==lock[str(n)]
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1];assert q['arms']==keys and q['lock']==lock and q['steps']==steps
        for f in q['files']:sealed(n,tag,f)
        return
    d=out(n,tag);files={};w,a,G=full_payload(n,src)
    bank,hs=capture(n,w)
    rows=[];rates=[];history=[];states={};last='';cached={}
    for k in keys:
        name,rule,lam,center=E1[k];tic=time.monotonic()
        if name!=last:
            cached.clear()
            _,M,ids=load_joint(n,src,name);parent=get(n,src,name);last=name
        stamp=d/(k+'-stage.json')
        ident=dict(scan=n,arm=k,shape=axes_digest(M),lock=lock,code=io.sha(Path(__file__)),steps=steps)
        if stamp.exists():
            q=io.read(stamp);assert q['ident']==ident
            io.verified(d/(k+'.npz'),q['hash']);files[k+'.npz']=q['hash']
        else:
            if rule not in cached:cached[rule]=prepare_light(bank,M,rule)
            tr=[];c,b,o,it=radiance(n,k,cached[rule],G[3],steps,lam,center,tr)
            model=light(M,c,b,o);r,pack=replay_cam(w,model,ids,n,k)
            for f in ('z','alpha','share'):np.testing.assert_array_equal(pack[f],parent[f])
            err=abs(pack['rgb'].astype('i2')-parent['rgb'].astype('i2'))
            if k=='static' and steps==24:assert float(err.mean())<.1
            data=dict(albedo=arr(c))
            if b is not None:data.update(b=arr(b),origin=arr(o))
            archive(d,files,k,**pack,**data)
            state=dict(source=name,digest=signature(model),rule=rule,regularization=lam,center=center,chosen=it)
            rate=dict(scan=n,arm=k,seconds=time.monotonic()-tic,source=name,mean_abs_delta=float(err.mean()),
                 max_delta=int(err.max()),fractions=tr[-1]['frac_clip'],at=it,adj=tr[-1]['adj'],inv=tr[-1]['inv'])
            q=dict(ident=ident,hash=files[k+'.npz'],state=state,trace=tr,rows=r,rate=rate)
            io.put(stamp,q)
        states[k]=q['state'];files[stamp.name]=io.sha(stamp);history+=q['trace'];rows+=q['rows'];rates.append(q['rate'])
        for name0,rec in [('color',history),('source',rows),('rates',rates)]:table(d/(name0+'.csv'),rec)
        print('COLOR',n,k,q['state']['chosen'],round(np.mean([x['psnr'] for x in q['rows']]),4),
              round(q['rate']['fractions'],6),round(q['rate']['seconds'],3),round(time.monotonic()-t,2),flush=True)
    finish(n,tag,d,files,__file__,type='light',parent=src,lock=lock,states=states,steps=steps,photos=hs,
         arms=keys,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--src',default='34AJoint');p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',choices=list(E1),default=list(E1));p.add_argument('--steps',type=int,default=24)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:execute(n,a.out,a.src,a.arms,a.steps,lock)