"""27B1. Registered real rays constrain the latent source surfels and leave-one-out render jointly.
Only the three measured inputs are available. Standard, matched, dense and signed controls.
"""
from .r27_surface import *
from .r26_train import TASKS,setup_fit,train,r22_fit,patch
from . import r23_fit
from .r22_factor import coupling as ordinary
# initialization, measured position source, support, supervision, mode basis
RUNS=dict(
    replay=('depth','','all','none','old'),
    simple=('simple','','all','none','old'),
    native=('direct','','all','none','old'),
    one=('allone','','all','none','old'),
    twice=('alltwo','','all','none','old'),
    onlynew=('onlynew','','all','none','old'),
    spread=('spread','','all','none','old'),
    matched=('localperm','','all','none','old'),
    larger=('double','','all','none','old'),
    source=('depth','alltwo','all','source','old'),
    project=('depth','alltwo','all','render','old'),
    joined=('depth','alltwo','all','both','old'),
    newonly=('depth','alltwo','new','both','old'),
    check=('depth','alltwo','joint','both','old'),
    directjoint=('depth','direct','all','both','old'),
    onejoint=('depth','allone','all','both','old'),
    wrong=('depth','alltwo','shuffle','both','old'),
    samebase=('depth','alltwo','base','both','old'),
    serial=('alltwo','alltwo','all','both','old'),
    realbasis=('depth','alltwo','all','both','signed'),
    absbasis=('depth','alltwo','all','both','abs'),
    signonly=('depth','alltwo','all','none','signed'),
)
def robust(x):
    rho=(x.square()+1.).sqrt()-1.
    return 6.*rho/(6.+rho)
def extra(m,o,delta,j):
    core=ordinary(m,o,delta,j)
    kind=m.added
    if kind=='none':return core
    u,w,goal=m.flow[j]
    if not u.any():return core
    # Latent source depth and independently rendered depth are observed in the same camera.
    cost=0.;count=0
    if kind in ('both','source'):
        cost=cost+robust(delta[j][u]-goal);count+=1
    if kind in ('both','render'):
        cost=cost+robust((o['expected'][u]-m.z[j][u])*1000.-goal);count+=1
    return core+.003*(cost*w).sum()/w.sum().clamp_min(1.)/count
def make_model(n,k,fields,pri,rig,gate,D):
    initial,measure,scope,loss,basis=RUNS[k]
    TASKS[k]=(initial,None)
    m=setup_fit(n,k,fields,pri,rig,gate,gate);m.added=loss;m.flow=[]
    if not measure:return m,0,0.
    read=lambda key:T(D[measure+'_'+key])
    ok=read('valid').bool();target=read('target');weight=read('w').clamp(.1,1.)
    if scope=='new':ok=ok&~gate
    if scope=='joint':ok=ok&read('joint').bool()
    if scope=='base':target=T(fields['Z']['depth'])
    v=(target-m.z)*1000.
    diff=torch.where(ok,v.clamp(-24,24),0.)
    for j in range(3):
        u=ok[j]&m.anchors[j];w=weight[j][u];goal=diff[j][u]
        if scope=='shuffle':
            rng=torch.Generator(device='cuda').manual_seed(27000+10*n+j)
            perm=torch.randperm(goal.numel(),device='cuda',generator=rng)
            goal=goal[perm];w=w[perm]
        m.flow.append((u,w,goal))
    if basis!='old':
        # Replace a direction with a signed observation while preserving the number and scale bound of controls.
        x=diff.clamp(-16.,16.)
        mag=m.direction.abs().clone();mag[:,2]=torch.where(ok,x if basis=='signed' else x.abs(),mag[:,2])
        m.direction=mag
        r23_fit.ARMS[k]=('signed','gate','cross')
    return m,sum(int(x[0].sum()) for x in m.flow),float(diff.abs().mean())
def test27():
    x=T([-4.,0.,4.]).requires_grad_()
    y=robust(x).sum();y.backward()
    assert x.grad[0]<0 and x.grad[2]>0 and x.grad[1]==0 and abs(x.grad.sum())<1.e-6
def run(n,out,src,tasks):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out27(n,out);t=time.monotonic();fields=scene27(n,src)
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z']
    z=T(Z['std']);half=T(Z['half']);basis=pixel_bank(w,z)['depth']
    # A true no-interventions control, using all input anchors without any rotated-frame mask.
    delta=ridge27((half-z)*1000.,basis,gate)
    Z['simple']=(z+.001*delta).cpu().numpy()
    with np.load(verified27(n,src,'hypotheses.npz')) as a:
        assert np.array_equal(a['gate'],gate.cpu().numpy()) and np.array_equal(a['anchor'],Z['depth'])
        D={k:a[k] for k in a if k.split('_')[0] in ('alltwo','direct','allone')}
    ctx={src:b27(n,src)[2],'23A2':old,'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__))}
    zc=dict(std=Z['std'],half=Z['half'],depth=Z['depth']);colors={};files=[];rows=[]
    for k in tasks:
        m,count,mag=make_model(n,k,fields,w,rig,gate,D);start=m.z.cpu().numpy()
        with patch.object(r23_fit,'coupling',extra):
            train(m,d,k,180,ctx)
        done=io.read(d/k/'done.json')
        for f,h in done['files'].items():io.verified(d/k/f,h)
        files.append(k+'/done.json')
        with np.load(d/k/'state.npz') as p:
            zc[k]=start+.001*p['delta'];colors[k]=p['rgb']
        move=lambda a,b:float(abs(a-b).mean()*1000.)
        rows.append(dict(scan=n,arm=k,init=RUNS[k][0],read=RUNS[k][1],scope=RUNS[k][2],loss=RUNS[k][3],basis=RUNS[k][4],
             active=count,mean_target_mm=mag,initial=move(start,Z['depth']),step=move(zc[k],start),
             total=move(zc[k],Z['std']),seconds=done['seconds']))
        table(d/'arms.csv',rows);io.put(d/'trained.json',{a:io.sha(d/a/'done.json') for a in colors})
        print('FIT',n,k,count,round(rows[-1]['step'],5),round(time.monotonic()-t,2),flush=True)
        del m
    seal23(n,d,w,zc,dict(priors=ctx,arms=tasks,steps=180,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated()),files+['arms.csv','trained.json'],colors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='27B1');p.add_argument('--src',default='27B0')
    p.add_argument('--arms',nargs='+',default=list(RUNS),choices=list(RUNS));a=p.parse_args()
    for n in a.scan:run(n,a.out,a.src,a.arms)
