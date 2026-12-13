"""30C2. Freeze protected positions before testing high-resolution signed observations.
Control reference-only appearance fitting, movement inside and outside real anchors, and support changes.
"""
from .r30_train import *
from . import r26_train as fit26
ARMS30=('prior','paintonly','rawfixed','axisfixed','opposite','relocate','joined0','joined','newonly',
        'bothparts','directlock','directmove','softlock','softmove','fakegate','outside')
def plan30(k,m,D,n):
    m.flow=[];m.added='render'
    if k=='paintonly':fit26.ARMS[k]=('none','gate','cross')
    z=m.z*1000.;u0=D['valid'].bool()
    ref=D['z_raw'] if k=='rawfixed' else D['z_rawaxis']
    extra0=(ref>0.)&((ref-z).abs()<=16.)
    valid=extra0&u0;extra1=extra0&~u0
    support=u0 if k in ('prior','paintonly','rawfixed','axisfixed','opposite','relocate') else (u0|extra0)
    w=torch.where(u0,D['weight'],D['w_rawaxis']).clamp(.1,1.)
    action=valid
    if k in ('prior','paintonly','joined0','directlock','softlock'):action=torch.zeros_like(valid)
    elif k=='newonly':action=extra1
    elif k in ('bothparts','directmove','softmove','fakegate','outside'):action=extra0
    elif k=='joined':action=valid
    target=torch.where(action,.5*(ref-z).clamp(-5.,5.),0.)
    if k=='opposite':target=-target
    anchor=torch.stack([m.anchors[j] for j in range(3)])
    U=support&anchor
    field=torch.ones_like(z)
    if k in ('directlock','directmove','softlock','softmove','fakegate','outside'):
        field=U.float()
        if k=='outside':field=1.-field
        if k in ('softlock','softmove','fakegate'):
            field=torch.nn.functional.avg_pool2d(field[:,None],11,1,5,count_include_pad=False)[:,0]
            if k=='fakegate':field=field.roll((z.size(-2)//2,z.size(-1)//2),dims=(1,2))
        m.direction=m.direction*field[:,None]
    for i in range(3):
        u=U[i];g=target[i][u];wt=w[i][u]
        if k=='relocate':
            idx=g!=0.;v=g[idx];rng=torch.Generator(device='cuda').manual_seed(301008+n*10+i)
            g[idx]=v[torch.randperm(len(v),generator=rng,device='cuda')]
            assert torch.equal(g!=0.,idx) and torch.equal(torch.sort(g[idx]).values,torch.sort(v).values)
        m.flow.append((u,wt,g))
    assert torch.isfinite(field).all() and torch.isfinite(target).all()
    return valid,extra1,extra0&D['both_rawaxis'].bool(),field
def runner(n,out,arms):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out30(n,out);t0=time.monotonic();fields=scene27(n,'27B0')
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z'];D=collect30(n)
    with np.load(verified28(n,'28C7','full.npz')) as a:
        Z['simple']=a['z_init'];np.testing.assert_array_equal(Z['std'],a['z_std'])
    base=T(Z['simple'])
    ctx={'27B0':b27(n,'27B0')[2],'23A2':old,'28C7':b28(n,'28C7')[2],'30A2':b30(n,'30A2')[2],
         'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__)),'coupling':io.sha(Path(__file__).with_name('r27_train.py'))}
    zc=dict(std=Z['std'],init=Z['simple']);colors={};files=[];A=[];R=[]
    for k in arms:
        TASKS[k]=('simple',None)
        m=setup_fit(n,k,fields,w,rig,gate,gate);start=m.z.cpu().numpy()
        stable,weak,two,field=plan30(k,m,D,n)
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
    p.add_argument('--out',default='30C2');p.add_argument('--arms',nargs='+',choices=ARMS30,default=list(ARMS30))
    a=p.parse_args()
    for n in a.scan:runner(n,a.out,a.arms)
