"""28C5. Full calibrated Gaussian training from image-space depth increments.
Fit on the three measured photographs only, with activation- and magnitude-matched controls.
"""
from .r28_vote import maps28,geom28,out28,b28,verified28,xy,sampler
from .r27_train import *
from .r27_match import scene27,b27
from .r23_state import seal23
RUNS=dict(simple=('simple','','all','none','old'),
    coarse=('coarse','','all','none','old'),fine=('fine','','all','none','old'),
    fullstep=('fullstep','','all','none','old'),checked=('checked','','all','none','old'),
    shuffled=('shuffled','','all','none','old'),inverse=('inverse','','all','none','old'),
    guide=('simple','fine','all','render','old'),coupled=('fine','fine','all','render','old'),
    joined=('simple','fine','all','both','old'),shuffleguide=('simple','fine','shuffle','render','old'),
    coupledcheck=('checked','checked','all','render','old'),prioronly=('simple','fine','base','render','old'),
    bothcheck=('checked','checked','all','both','old'),signed=('simple','fine','all','render','signed'))
def upper28(support,step,sc,x):
    # Upsample only consistent stencils of observations on the same parent surface.
    u=(xy(504,672)/.42+.5);u[...,0]-=200.;u=u*(256./1200.)-.5
    def up(a):return torch.stack([sampler(v.float(),u.contiguous()) for v in a])
    src=sc['Z']
    a=up(support);v=up(step*support)/a.clamp_min(.01)
    z=up(src);gap=(z-x).abs()
    spread=up((src-.85).square())-(z-.85).square()
    mask=(a>.72)&(gap<.003)&(spread<.000025)
    return mask,torch.where(mask,v,0.),a.clamp(0,1)
def measured28(n,sc,stage):
    vals=[maps28(n,stage,i) for i in range(3)]
    z,m,w=[torch.stack([v[0] for v in a]) for a in zip(*vals)]
    ok=m>=3
    assert all(not ok[i,i].any() for i in range(3))
    den=ok.sum(0);mu=(z*ok).sum(0)/den.clamp_min(1)
    width=((z-mu).abs()*ok).amax(0)*2.
    return (den>0)&(width<=4.),mu,den
def evidence28(n,base):
    sc=geom28(n)
    a,x,_=measured28(n,sc,'28B5');b,y,den=measured28(n,sc,'28B7')
    keys={'coarse':(a,x),'fine':(b,y),'checked':(a&b&((x-y).abs()<2.),.5*(x+y))}
    data={};moves={};diag=[]
    for k,(ok,delta) in keys.items():
        u,v,w=upper28(ok,delta,sc,base)
        # Normal transfer of a local correction is independent of a change of the parent's smooth component.
        m=v.clamp(-12.,12.);moves[k]=.5*m
        if k=='fine':
            moves['fullstep']=m;moves['inverse']=-.5*m;rr=m.clone()
            for i in range(3):
                gen=torch.Generator(device='cuda').manual_seed(280000+n*10+i)
                ids=u[i]&(m[i]!=0);raw=m[i,ids]
                rr[i,ids]=raw[torch.randperm(len(raw),generator=gen,device='cuda')]
            assert torch.equal(rr!=0,m!=0)
            torch.testing.assert_close(rr.abs().mean(),m.abs().mean())
            moves['shuffled']=.5*rr
        for label,arr in dict(valid=u,w=w,target=base+.001*m).items():data[k+'_'+label]=arr
        for i,cam in enumerate(IDS):
            diag.append(dict(scan=n,key=k,cam=int(cam),support=int(ok[i].sum()),active=int(u[i].sum()),magnitude=float(m[i].abs().mean())))
    return moves,data,diag
def make_model(n,k,fields,pri,rig,gate,D):
    initial,measure,scope,loss,basis=RUNS[k]
    TASKS[k]=(initial,None)
    m=setup_fit(n,k,fields,pri,rig,gate,gate);m.added=loss;m.flow=[]
    if not measure:return m,0,0.
    read=lambda key:T(D[measure+'_'+key])
    ok=read('valid').bool();target=read('target');weight=read('w').clamp(.1,1.)
    if scope=='new':ok=ok&~gate
    if scope=='joint':ok=ok&read('joint').bool()
    if scope=='base':target=T(fields['Z']['simple'])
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

def run(n,out,src,tasks):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out28(n,out);t=time.monotonic();fields=scene27(n,src)
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z']
    z=T(Z['std']);half=T(Z['half']);basis=pixel_bank(w,z)['depth']
    base=z+.001*ridge27((half-z)*1000.,basis,gate)
    Z['simple']=base.cpu().numpy()
    moves,D,diag=evidence28(n,base)
    for k,v in moves.items():Z[k]=(base+.001*v).cpu().numpy()
    table(d/'motion.csv',diag)
    io.npz_atomic(d/'evidence.npz',**{k:v.cpu().numpy() for k,v in D.items()})
    ctx={src:b27(n,src)[2],'23A2':old,'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__)),
        '28B5':b28(n,'28B5')[2],'28B7':b28(n,'28B7')[2]}
    zc=dict(std=Z['std'],half=Z['half'],init=Z['simple']);colors={};files=['evidence.npz','motion.csv'];rows=[]
    for k in ['fine','coarse','fullstep','checked','shuffled','inverse']:zc['init'+k]=Z[k]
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
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='28C5');p.add_argument('--src',default='27B0')
    p.add_argument('--arms',nargs='+',default=list(RUNS),choices=list(RUNS));a=p.parse_args()
    for n in a.scan:run(n,a.out,a.src,a.arms)
