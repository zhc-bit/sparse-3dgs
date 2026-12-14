"""33D3. Recompute the complete footprint graph after each distinct real-photo shape update.
Color, geometry, ray proposals and the actual contribution checks all refer to the same version.
"""
from .r33_refit import *

# Geometry / external evidence / extinction solver. All receive equal RGB budget.
D3=dict(
    recheck=('middle','combined','z'),
    direct=('cycle','combined','z'),
    forward=('raw','combined','z'),
    split=('split','combined','z'),
    simpler=('simple','combined','z'),
    large=('large','combined','z'),
    noopt=('diffuse','combined','constant'),
    old=('diffuse','original','z'),
    append=('diffuse','union','z'),
    center=('diffuse','combined','center'),
    jointly=('diffuse','combined','z'),
    slope=('bend','combined','z'))
def goals33(w,a,p,m,Y):
    # Anchors are observations on the proposal parent. Neither propagated values nor
    # any subsequent rendering is a new observation.
    obs=1000.*T(a['z'])+p['cycle']
    new=p['cycle_valid'];prior=m;agree=(obs-Y).abs()<=2.5
    both=prior&new
    add=new&~prior;modify=new&(~prior|agree)
    goals=dict(original=(Y,prior),union=(torch.where(add,obs,Y),prior|new),
         combined=(torch.where(modify,obs,Y),prior|new))
    info=dict(original=int(prior.sum()),extra=int(add.sum()),joint=int(both.sum()),
         disagree=int((both&~agree).sum()),revised=int((both&agree).sum()))
    return goals,info
def create(w,a,G,dz,x,k):
    if k in ('bend','finite','diffuse','transport'):return apply_change(w,a,G,x,k)
    return shape(w,a,dz)[1]
def load_joint(n,tag,k):
    _,q,_=receipt(n,tag)
    if q['type']!='joint':
        from .r33_light import load_light
        return load_light(n,tag,k)
    assert q['base']==receipt(n,q['parent'])[2]
    w,a,G=payload(n,q['parent'],'middle');x=get(n,tag,k)
    key=q['states'][k]['shape']
    v=T(x['motion']);dz=v[0]
    H=create(w,a,G,dz,v,key)
    M=make(H,reference_cam(w,H),T(x['axis']),T(x['color']))
    assert axes_digest(M)==q['states'][k]['digest']
    return w,M,idmap(dz)

def construct(n,src,large):
    s=source(n)[2];w,a,G=payload(n,s,'middle');p,m=proposals(n,w,a,src)
    g=get(n,source(n)[1],'anchors');Y=T(w['z'])*torch.exp(T(g['delta'])*.001)*1000.
    goals,counts=goals33(w,a,p,m,Y)
    if large:p['large']=proposals(n,w,a,large)[0]['cycle']
    return s,w,a,G,p,m,goals,counts
def reconstruct_all(n,w,a,p,keys,trace):
    q={};plans=[D3[k][0] for k in keys]
    if 'diffuse' in plans or 'bend' in plans:
        motions=chart_moves(n,w,a,p,trace);q.update({k:motions[k] for k in ('diffuse','bend')})
    for name in plans:
        if name not in q:
            dz=p[name];q[name]=torch.stack([dz,dz*0,dz*0])
    return q
def test_and_fit(e,n,w,G,Y,m,k,mode,colors,trace,epochs,lo=.24,lab=8.,cov=2.):
    start=time.monotonic();f0=reference_cam(w,G);cams=cameras(w)
    b=assemble(e,n,w,G,Y,m,(1,-3,3));mix_mats(w,G,f0,b)
    if mode=='constant':lab=cov=0.;mode='z'
    a=coupled(e,n,b,G,k,lo,.86,lab,cov,trace,code=mode)
    M=make(G,f0,a,G[3]);torch.cuda.synchronize();tk=time.monotonic()
    C=invert(n,k,[(c,query(c[0],M)) for c in cams],G[3],epochs,colors)
    U=make(G,f0,a,C);torch.cuda.synchronize();te=time.monotonic()
    v=[check_predictions(e,q,w,query(q['cam'],U),k,n) for q in b]
    err=sum(i['error']+i['invalid'] for i in v);assert not err,(k,err)
    r=dict(scan=n,arm=k,low=float(a[0].mean()),high=float(a[1].mean()),solve_s=tk-start,
        color_s=te-tk,full_s=time.monotonic()-start)
    return U,v,r
@torch.no_grad()
def solve(n,tag,src,large,keys,lock,epochs):
    precise();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    if (scene(n,tag)/'sealed.json').exists():
        r=receipt(n,tag)[1];assert r['lock']==lock and r['arms']==keys and r['epochs']==epochs
        for k0 in r['files']:sealed(n,tag,k0)
        return
    d=out(n,tag);files={}
    s,w,a,G,p,m,goals,counts=construct(n,src,large)
    for k,v in lock.items():assert v[str(n)]==receipt(n,k)[2]
    e=Device(d,PROGRAM,('collect','pick','lines','solve'));test=micro(e)
    trace=[];colors=[];rows=[];checks=[];rates=[];states={};sh=[];metrics=[]
    u=reconstruct_all(n,w,a,p,keys,sh);ids=idmap(m)
    if sh:table(d/'solver.csv',sh)
    print('TARGETS',n,counts,flush=True)
    for k in keys:
        h,g,mode=D3[k];v=u[h];dz=v[0];H=create(w,a,G,dz,v,h)
        if h=='middle':assert digest(H)==digest(G)
        Y,mask=goals[g]
        stamp=d/(k+'-stage.json')
        ident=dict(scan=n,arm=k,geometry=digest(H),lock=lock,code=io.sha(Path(__file__)),epochs=epochs)
        if stamp.exists():
            q=io.read(stamp);assert ident==q['ident']
            io.verified(d/(k+'.npz'),q['hash']);files[k+'.npz']=q['hash']
        else:
            tr=[];cl=[]
            model,b,rates0=test_and_fit(e,n,w,H,Y,mask,k,mode,cl,tr,epochs)
            rates0.update(evidence=g,shape=h)
            y,pack=replay_cam(w,model,ids,n,k)
            archive(d,files,k,**pack,motion=arr(v),axis=arr(model['a']),color=arr(model['base'][3]))
            doc=dict(shape=h,goal=g,mode=mode,count=len(ids),digest=axes_digest(model),position=digest(H[:3]))
            q=dict(ident=ident,hash=files[k+'.npz'],state=doc,trace=tr,color=cl,checks=b,rows=y,rate=rates0,
               move=move_metrics(n,k,dz,m,G,H))
            io.put(stamp,q)
        files[stamp.name]=io.sha(stamp)
        rows+=q['rows'];checks+=q['checks'];rates.append(q['rate'])
        states[k]=q['state'];colors+=q['color'];trace+=q['trace'];metrics.append(q['move'])
        for f,z in [('trace',trace),('source',rows),('rates',rates),('color',colors),('checks',checks),('move',metrics)]:
            if z:table(d/(f+'.csv'),z)
        print('JOINT',n,k,round(np.mean([i['psnr'] for i in q['rows']]),4),sum(i['actual'] for i in q['checks']),
           round(time.monotonic()-t,2),flush=True)
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,type='joint',parent=s,base=receipt(n,s)[2],lock=lock,counts=counts,
        arms=keys,states=states,tests=test,epochs=epochs,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--src',default='33D0r');p.add_argument('--large',default='33D0w11')
    p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--arms',nargs='+',choices=list(D3),default=list(D3));a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    big=a.large if 'large' in a.arms else None
    lock={s:freeze(s,ns) for s in ([a.src,big] if big else [a.src])}
    for n in a.scan:solve(n,a.out,a.src,big,a.arms,lock,a.epochs)