"""31C1. Source-only responses to virtual camera choice and color treatment.
Use their stable, nuisance and matched-amplitude components in calibrated Gaussian training.
"""
from .r30_train import *
from . import r26_train as fit26
from .r31_cameras import out31,b31,verified31
ARMS31=('prior','lock','transfer','reverse','shuffle','wrong','moveall','movesource','support','shiftlock',
         'vector','amplitude','relocate','absbasis','local','randomlocal')
def features(n,d,D):
    mask=D['valid'].bool()
    points=[]
    with np.load(verified31(n,'31A2','three.npz')) as a:z=T(a['z'])
    assert z.shape==(3,504,672) and mask.any()
    data={}
    for k in ('raw','fill','shift'):
        L=[]
        for i in range(16):
            with np.load(verified31(n,'31A2',f'{k}{i}.npz')) as q:t=T(q['z'][:3])
            scale=(t[mask]/z[mask]).median()
            v=((t/scale-z)*1000.).clamp(-24.,24.)
            L.append(v);points.append(dict(scan=n,mode=k,view=i,scale=float(scale),med=float(v.abs().median()),
                                  mean=float(v.abs().mean()),exceed=int((v.abs()>5.).sum())))
        data[k]=torch.stack(L)
    def med(X):return X.median(0)[0]
    x=.5*(data['raw']+data['fill'])
    m=med(x);b=med(data['shift']);mad=med((x-m).abs())
    paint=med((data['raw']-data['fill']).abs())
    trans=med(x[:4])-med(x[8:]);stable=(mad<=2.)&(paint<=2.)&(m.abs()<=8.)
    v=dict(stable=stable,move=m,wrong=b,spread=mad,color=paint,trans=trans)
    io.npz_atomic(d/'basis.npz',**{k:y.cpu().numpy() for k,y in v.items()})
    table(d/'scales.csv',points)
    print('BASIS',n,int(stable.sum()),int(mask.sum()),int((stable&~mask).sum()),float(m.abs().median()),flush=True)
    return v
def plan31(k,m,D,n,B):
    m.flow=[];m.added='render'
    z=m.z*1000.;u0=D['valid'].bool();u=B['stable'];virtual=B['move']
    field=torch.ones_like(z);anchor=torch.stack([m.anchors[j] for j in range(3)])
    support=u0.clone();weights=D['weight'].clamp(.1,1.)
    target=torch.zeros_like(z);new=u&~u0
    if k in ('lock','transfer','reverse','shuffle','wrong','moveall','movesource','support','shiftlock'):
        if k=='shiftlock':u=u.roll((252,336),dims=(1,2))
        if k=='support':u=anchor
        support=u0|u
        weights=torch.where(u0,weights,.5)
        if k in ('transfer','reverse','shuffle','wrong','moveall','movesource'):
            V=B['wrong'] if k=='wrong' else virtual
            chosen=u if k=='moveall' else (u&~u0)
            target=torch.where(chosen,.5*V.clamp(-5.,5.),0.)
        if k=='reverse':target=-target
        if k=='movesource':m.added='both'
    elif k in ('vector','amplitude','relocate','absbasis','local','randomlocal'):
        old=m.direction.abs()
        amp=old[:,2]
        if k in ('local','randomlocal'):
            field=.50+.50*torch.nn.functional.avg_pool2d(u[:,None].float(),11,1,5,count_include_pad=False)[:,0]
            if k=='randomlocal':field=field.roll((252,336),dims=(1,2))
            m.direction=old*field[:,None]
        else:
            v=torch.where(u,virtual,.5*B['trans'])
            response=amp*torch.tanh(v/2.)
            if k=='amplitude':response=response.abs()
            if k=='relocate':
                response=response.abs()*torch.where(v.roll((252,336),dims=(1,2))<0.,-1.,1.)
            if k=='absbasis':response=amp*torch.where(v<0.,-1.,1.)
            m.direction=torch.stack([old[:,0],old[:,1],response],1)
            fit26.ARMS[k]=('signed','gate','cross')
            field=response
    elif k!='prior':raise KeyError(k)
    for i in range(3):
        a=support[i]&anchor[i];g=target[i][a];w=weights[i][a]
        if k=='shuffle':
            nonzero=g!=0.;v=g[nonzero];rng=torch.Generator(device='cuda').manual_seed(31170+n*10+i)
            g[nonzero]=v[torch.randperm(len(v),device='cuda',generator=rng)]
            assert torch.equal(v.sort().values,g[nonzero].sort().values)
        m.flow.append((a,w,g))
    return u,new,u&u0,field
def runner(n,out,arms):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out31(n,out);t0=time.monotonic();fields=scene27(n,'27B0')
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z'];D=collect30(n)
    with np.load(verified28(n,'28C7','full.npz')) as a:
        Z['simple']=a['z_init'];np.testing.assert_array_equal(Z['std'],a['z_std'])
    base=T(Z['simple'])
    B=features(n,d,D)
    ctx={'31A2':b31(n,'31A2')[2],'features':io.sha(d/'basis.npz'),'27B0':b27(n,'27B0')[2],'23A2':old,'28C7':b28(n,'28C7')[2],'30A2':b30(n,'30A2')[2],
         'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__)),'coupling':io.sha(Path(__file__).with_name('r27_train.py'))}
    zc=dict(std=Z['std'],init=Z['simple']);colors={};files=["basis.npz","scales.csv"];A=[];R=[]
    for k in arms:
        TASKS[k]=('simple',None)
        m=setup_fit(n,k,fields,w,rig,gate,gate);start=m.z.cpu().numpy()
        stable,weak,two,field=plan31(k,m,D,n,B)
        for i,(u,wt,g) in enumerate(m.flow):
            R.append(dict(scan=n,arm=k,camera=int(IDS[i]),active=len(g),nonzero=int((g!=0).sum()),weight=float(wt.sum()),
              stable=int((u&stable[i]).sum()),weak=int((u&weak[i]).sum()),two=int((u&two[i]).sum()),
              shift=float(g.abs().sum()),moved=0,free=float(field[i].mean()),field=sha30(field[i]),sorted=sha30(torch.sort(g).values),mask=sha30(u),target=sha30(g),weights=sha30(wt)))
        with patch.object(r23_fit,'coupling',extra):train(m,d,k,180,ctx)
        done=io.read(d/k/'done.json')
        for f,h in done['files'].items():io.verified(d/k/f,h)
        files.append(k+'/done.json')
        with np.load(d/k/'state.npz') as p:
            zc[k]=start+.001*p['delta'];colors[k]=p['rgb']
        move=lambda a,b:float(abs(a-b).mean()*1000.)
        A.append(dict(scan=n,arm=k,active=sum(r['active'] for r in R[-3:]),nonzero=sum(r['nonzero'] for r in R[-3:]),
            moved=sum(r['moved'] for r in R[-3:]),initial=move(start,Z['simple']),step=move(zc[k],start),
            total=move(zc[k],Z['std']),seconds=done['seconds'],state=done['files']['state.npz']))
        table(d/'arms.csv',A);table(d/'updates.csv',R);io.put(d/'trained.json',{a:io.sha(d/a/'done.json') for a in colors})
        print('FIT',n,k,A[-1]['active'],A[-1]['nonzero'],round(A[-1]['step'],5),round(time.monotonic()-t0,2),flush=True)
        del m
    seal23(n,d,w,zc,dict(priors=ctx,arms=arms,steps=180,code=io.sha(Path(__file__)),seconds=time.monotonic()-t0,
        peak=torch.cuda.max_memory_allocated()),files+['arms.csv','updates.csv','trained.json'],colors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    p.add_argument('--out',default='31C1');p.add_argument('--arms',nargs='+',choices=ARMS31,default=list(ARMS31))
    a=p.parse_args()
    for n in a.scan:runner(n,a.out,a.arms)
