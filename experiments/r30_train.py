"""30C1. Contrast reproducible input support, disputed positions and geometry updates.
Three photographs only. No generated clips, extra cameras or depth references.
"""
from .r28_joint import *
from .r30_axis import out30,verified30,b30
import hashlib

ARMS30=('simple','prior','rawstay','raw','rawaxisstay','rawaxis','planestay','plane','axisstay','axis','tight','two',
        'same','repeat','stableprotect','stablemove','joint','inverse','shuffle','initialize','continuefit','both','allmove')
def sha30(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def collect30(n):
    names=('axis','base','tight','raw','rawaxis','single')
    D={}
    for i in range(3):
        with np.load(verified30(n,'30A2',f'camera{i}.npz')) as a:
            for k in names:
                for prefix in ('z_','w_','both_'):
                    key=prefix+k
                    D.setdefault(key,[]).append(T(a[key]))
    D={k:torch.stack(v) for k,v in D.items()}
    with np.load(verified28(n,'28C7','evidence.npz')) as a:
        for k in ('valid','weight'):D[k]=T(a[k])
    return D
def policy30(k,D,base,seed):
    z=base*1000.
    u=D['valid'].bool();w=D['weight'].clamp(.1,1.);zero=torch.zeros_like(z);a=zero.clone()
    init=zero.clone();checked=D['z_axis']>0;shared=D['both_axis'].bool()
    raw=D['z_raw'];axis=D['z_rawaxis'];flat=D['z_base']
    # The uncertainty is a disagreement between axes or plane prompts in a real optical pair.
    disputed=(raw>0)&~checked
    seedmatch=(axis>0)&(raw>0)&((raw-axis).abs()<=5.)
    settled=checked|seedmatch
    move=torch.where(checked,D['z_axis'],torch.where(seedmatch,axis,raw))
    possible=(move>0)&((move-z).abs()<=16.)&(z>0.)
    stable=settled&possible
    weak=possible&~stable
    two=shared&checked
    if k=='simple':u=torch.zeros_like(u)
    elif k=='prior':pass
    elif k in ['rawstay','raw','rawaxisstay','rawaxis','planestay','plane','axisstay','axis','tight','two']:
        method=k.replace('stay','').replace('plane','base').replace('two','axis')
        v=D['z_'+method];u=(v>0)&((v-z).abs()<=16.)
        if k=='two':u&=two
        w=D['w_'+method].clamp(.1,1.)
        if not k.endswith('stay'):a=(v-z).clamp(-5.,5.)*.5
    elif k in ('same','repeat','stableprotect','stablemove','joint','inverse','shuffle','initialize','continuefit','both','allmove'):
        # Same support for signed and reversed treatments. The old input gate retains its weight.
        extra0=possible&~u
        u=u|possible
        w=torch.where(extra0,torch.where(checked,D['w_axis'],D['w_raw']).clamp(.1,1.),w)
        small=(move-z).clamp(-6.,6.)*.5
        if k=='stableprotect':u=(D['valid'].bool()|stable)
        elif k=='stablemove':a=torch.where(stable,small,0.)
        elif k=='allmove':a=torch.where(possible,small,0.)
        elif k in ('same','repeat'):pass
        else:
            a=torch.where(weak,small,0.)
            if k=='inverse':a=-a
            elif k=='shuffle':
                rs=torch.Generator(device='cuda').manual_seed(seed)
                for i in range(3):
                    v=weak[i]&(a[i]!=0);val=a[i][v]
                    a[i][v]=val[torch.randperm(len(val),generator=rs,device='cuda')]
            elif k in ('initialize','continuefit'):
                init=a.clone()
                if k=='initialize':u=torch.zeros_like(u)
                a=zero.clone()
    else:raise ValueError(k)
    a=torch.where(u,a,0.);assert torch.isfinite(w).all() and torch.isfinite(a).all()
    return u,w,a,init,stable,weak,two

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
        U,W,Y,delta,stable,weak,two=policy30(k,D,base,300170+n)
        Z['projected30']=(base+.001*delta).cpu().numpy()
        TASKS[k]=('projected30',None)
        m=setup_fit(n,k,fields,w,rig,gate,gate);start=m.z.cpu().numpy()
        m.flow=[];m.added='none' if k in ('simple','initialize') else ('both' if k=='both' else 'render')
        for i in range(3):
            u=U[i]&m.anchors[i];wt=W[i][u];g=Y[i][u];m.flow.append((u,wt,g))
            R.append(dict(scan=n,arm=k,camera=int(IDS[i]),active=len(g),nonzero=int((g!=0).sum()),weight=float(wt.sum()),
              stable=int((u&stable[i]).sum()),weak=int((u&weak[i]).sum()),two=int((u&two[i]).sum()),
              shift=float(g.abs().sum()),moved=int((delta[i]!=0).sum()),mask=sha30(u),target=sha30(g),weights=sha30(wt)))
        if k in ('initialize','continuefit'):zc['proposal']=start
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
    p.add_argument('--out',default='30C1');p.add_argument('--arms',nargs='+',choices=ARMS30,default=list(ARMS30))
    a=p.parse_args()
    for n in a.scan:runner(n,a.out,a.arms)
