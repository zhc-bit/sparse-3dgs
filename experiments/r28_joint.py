"""28C7. Factor activation, baseline, true metric position, and antipodal motion in whole Gaussian training."""
from .r28_train import *
from .r20_close import rows as csvrows
PROGRAMS=dict(simple='none',prioronly='base',repeat='base',randomarea='random',alloverlap='all',
       increments='inc',absolute='abs',halfabsolute='half',shuffleabs='perm',inverseabs='inv',
       moved='none',movedguard='abs',
       native='official',nativeflip='official',nativeshuffle='official',nativeraw='ordinary',
       adapter='adapt',adapterflip='adapt',adaptershuffle='adapt',adaptjoint='adapt',anti='adapt',
       rawpair='raw',offsetpair='shift',baseline='baseline',cover='cover',quiet='quiet',alltimes='aggregate')
VIDEO={'official':('official','diff','information'),'ordinary':('official','raw','information'),
       'adapt':('adapter','diff','information'),'raw':('adapter','raw','information'),
       'shift':('adapter','shift','information'),'baseline':('adapter','diff','baseline'),
       'cover':('adapter','diff','cover'),'quiet':('adapter','diff','quiet'),'aggregate':('adapter','diff','aggregate')}

def evidence(n,base):
    sc=geom28(n);s,x,den=measured28(n,sc,'28B7')
    # Use the same four-neighbour and same-surface mask as the predeclared reference.
    valid,inc,weight=upper28(s,x,sc,base)
    raw=sc['Z']*1000.+x
    _,absdepth,_=upper28(s,raw,sc,base)
    delta=torch.where(valid,(absdepth-base*1000.).clamp(-12.,12.),0.)
    D=dict(valid=valid,weight=weight,absolute=delta,increment=inc.clamp(-12.,12.))
    # Verify the common zero direction *before* adding any new observation.
    with np.load(verified28(n,'28C5','evidence.npz')) as q:
        assert np.array_equal(q['fine_valid'],valid.cpu().numpy())
        np.testing.assert_allclose(q['fine_w'],weight.cpu().numpy(),atol=1.e-6)
    I=csvrows(verified28(n,'28C6a','selection.csv'))
    for key,(entry,kind,policy) in VIDEO.items():
        ids=[i for i,r in enumerate(I) if r['entry']==entry and r['camera']=='center' and int(r['seed'])==23 and r['kind']==kind and r['policy']==policy]
        assert len(ids)==1
        v,stage,w=maps28(n,'28C6a',ids[0])
        ok,a,_=upper28(stage>=3,v,sc,base)
        D[key]=torch.where(ok&valid,a.sign(),0.)
    return D

def permute(n,i,x):
    rng=torch.Generator(device='cuda').manual_seed(287100+n*20+i)
    return torch.randperm(len(x),device='cuda',generator=rng)
def setup(n,k,fields,w,rig,gate,D,records):
    which=PROGRAMS[k];init='absmove' if k in ('moved','movedguard') else 'simple'
    TASKS[k]=(init,None);m=setup_fit(n,k,fields,w,rig,gate,gate)
    m.added='none' if which=='none' else 'render'
    m.flow=[];base=T(fields['Z']['simple'])
    for i in range(3):
        valid=D['valid'][i]&m.anchors[i]
        u=valid.clone();weight=D['weight'][i][u].clamp(.1,1.)
        a=D['absolute'][i][u]
        if which=='none':u=torch.zeros_like(u);weight=weight[:0];g=weight
        elif which=='inc':g=D['increment'][i][u]
        elif which=='abs':g=a-(m.z[i][u]-base[i][u])*1000.
        elif which=='inv':g=-a
        elif which=='half':g=.5*a
        elif which=='perm':g=a[permute(n,i,a)]
        elif which=='base':g=torch.zeros_like(weight)
        elif which=='random':
            ids=torch.where(m.anchors[i].ravel())[0]
            keep=ids[permute(n,i,ids)[:len(weight)]]
            u=torch.zeros_like(u);u.view(-1)[keep]=True;g=torch.zeros_like(weight)
        elif which=='all':
            u=m.anchors[i];weight=torch.ones_like(base[i][u]);g=torch.zeros_like(weight)
        elif which in VIDEO:
            v=D[which][i][u]
            if k in ('nativeflip','adapterflip'):g=-v
            elif k in ('nativeshuffle','adaptershuffle'):
                idx=v!=0;g=v.clone();g[idx]=v[idx][permute(n,i,v[idx])]
                assert torch.equal(g!=0,v!=0)
            elif k in ('adaptjoint','anti'):
                g=torch.where((v*a*(1 if k=='adaptjoint' else -1))>0,.5*a,0.)
            else:g=v
        else:raise KeyError(which)
        assert len(weight)==int(u.sum())==len(g)
        m.flow.append((u,weight,g))
        rec=dict(scan=n,arm=k,mode=which,init=init,cam=int(IDS[i]),active=len(g),overlap=int(m.anchors[i].sum()),reference=int(valid.sum()),
            absolute=int((g!=0.).sum()),plus=int((g>0).sum()),minus=int((g<0).sum()),weight=float(weight.sum()),
            move=float(g.abs().sum()),mean=float(g.abs().sum()/max(len(g),1)))
        records.append(rec)
    return m,init

def run_joint(n,out,tasks):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out28(n,out);t=time.monotonic();fields=scene27(n,'27B0')
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z']
    z=T(Z['std']);half=T(Z['half']);basis=pixel_bank(w,z)['depth']
    base=z+.001*ridge27((half-z)*1000.,basis,gate);Z['simple']=base.cpu().numpy()
    D=evidence(n,base);Z['absmove']=(base+.0005*D['absolute']).cpu().numpy()
    io.npz_atomic(d/'evidence.npz',**{k:v.cpu().numpy() for k,v in D.items()})
    ctx={'27B0':b27(n,'27B0')[2],'23A2':old,'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__)),
        '28C5':b28(n,'28C5')[2],'28C6a':b28(n,'28C6a')[2],'28B7':b28(n,'28B7')[2]}
    zc=dict(std=Z['std'],half=Z['half'],init=Z['simple'],initabsolute=Z['absmove']);colors={};files=['evidence.npz'];A=[];R=[]
    for k in tasks:
        m,init=setup(n,k,fields,w,rig,gate,D,R);start=m.z.cpu().numpy()
        with patch.object(r23_fit,'coupling',extra):train(m,d,k,180,ctx)
        done=io.read(d/k/'done.json')
        for f,h in done['files'].items():io.verified(d/k/f,h)
        files.append(k+'/done.json')
        with np.load(d/k/'state.npz') as p:
            zc[k]=start+.001*p['delta'];colors[k]=p['rgb']
        move=lambda a,b:float(abs(a-b).mean()*1000.)
        A.append(dict(scan=n,arm=k,init=init,read=PROGRAMS[k],active=sum(r['active'] for r in R[-3:]),
            nonzero=sum(r['absolute'] for r in R[-3:]),initial=move(start,Z['depth']),step=move(zc[k],start),
            total=move(zc[k],Z['std']),seconds=done['seconds']))
        table(d/'arms.csv',A);table(d/'updates.csv',R);io.put(d/'trained.json',{a:io.sha(d/a/'done.json') for a in colors})
        print('FIT',n,k,A[-1]['active'],A[-1]['nonzero'],round(A[-1]['step'],5),round(time.monotonic()-t,2),flush=True)
        del m
    seal23(n,d,w,zc,dict(priors=ctx,arms=tasks,steps=180,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated()),files+['arms.csv','updates.csv','trained.json'],colors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',default=list(PROGRAMS),choices=list(PROGRAMS));a=p.parse_args()
    for n in a.scan:run_joint(n,a.out,a.arms)

