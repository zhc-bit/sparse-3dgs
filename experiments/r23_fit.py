"""23B1. Cross-view inverse problem with explicit photo-derived surface anchors.
Geometry is in mm during fitting. Every optimization ends at an actual scene state.
"""
from .r23_state import *
from .r22_factor import overlaps,coupling
from .r22_fit import Model,reg,save_ckpt,loss_image
import math
# mode, anchor, replay
ARMS=dict(
    baseline=('span','none','cross'),unbound=('free','none','cross'),
    stay=('span','stay','cross'),globalfit=('span','all','cross'),
    displaced=('span','shift','cross'),regular=('span','gate','cross'),
    tangent=('signed','none','cross'),unsigned=('unsigned','none','cross'),
    both=('signed','gate','cross'),unsigned_reg=('unsigned','gate','cross'),
    selfbase=('span','none','all'),selfreg=('span','gate','all'),
    mixbase=('span','none','mix'),mixreg=('span','gate','mix'),
    mixboth=('signed','gate','mix'))
def attach(m,n,stage):
    d,q,idx=bundle23(n,stage)
    s=charts23(n,'full',stage)
    assert q['context']['inputs']==io.sha(folder('R22')/f'22B3/scan{n}/sealed.json')
    for k in ('K','E','rgb','ids'):np.testing.assert_array_equal(s[k],m.w[k])
    gates=[]
    for a in IDS:
        f=f'proposals{a}.npz'
        with np.load(io.verified(d/f,q['files'][f])) as p:
            # Mask applies to a pre-existing geometric proposal, not to the rendered residual.
            gates.append(T(p['gate']|p['agree']))
    m.gate=torch.stack(gates);assert m.gate.sum()>0
    m.goal=((T(s['Z']['half'])-m.z)*1000.).clamp(-24.,24.)
    fixed=((T(s['Z']['fixed'])-m.z)*1000.).clamp(-16.,16.)
    adaptive=((T(s['Z']['adaptive'])-m.z)*1000.).clamp(-16.,16.)
    span=m.modes.abs().mean(1).clamp(0.,16.)
    m.direction=torch.stack([fixed,adaptive,span],1)
    m.baseline_modes=m.modes
    m.anchors=overlaps(m)
    print('SUPPORT',n,int(m.gate.sum()),round(float(m.goal.abs().mean()),5),idx,flush=True)
    return idx
def anchor(m,delta,kind,j):
    if kind=='none':return delta.new_zeros(())
    w=m.gate;target=m.goal
    if kind=='stay':target=torch.zeros_like(target)
    if kind=='all':w=torch.ones_like(w)
    if kind=='shift':
        target=target.roll((H//2,W//2),dims=(1,2))
        w=w.roll((H//2,W//2),dims=(1,2))
    diff=delta-target
    val=(diff.square()+1.).sqrt()-1.
    return .003*((6.*val/(6.+val))*w).sum()/w.sum().clamp_min(1.)
def train(m,d,k,steps,prior):
    t=time.monotonic();mode,guard,observe=ARMS[k]
    colour=True
    m.modes=m.direction if mode in ('signed','unsigned') else m.baseline_modes
    if mode=='unsigned':m.modes=m.modes.abs()
    if mode in ('signed','unsigned'):mode='atlas'
    a=d/k;a.mkdir(exist_ok=True)
    ident=dict(arm=k,scan=m.n,steps=steps,code=io.sha(Path(__file__)),prior=prior)
    dest=a/'state.npz';finish=a/'done.json'
    if finish.exists():
        w=io.read(finish);assert w['identity']==ident
        for f,h in w['files'].items():io.verified(a/f,h)
        return
    state,pars,geo,paint=m.arm(mode,colour)
    opt=torch.optim.Adam(pars,lr=.045,eps=1.e-8)
    rows=[];trace=[];start=0;cp=a/'latest.pt'
    if cp.exists():
        ck=torch.load(cp,map_location='cuda',weights_only=True)
        assert ck['identity']==ident
        for p,x in zip(pars,ck['params']):p['params'][0].data.copy_(x)
        opt.load_state_dict(ck['opt']);start=int(ck['iteration'])
        s=io.read(a/'progress.json');assert s['step']==start
        rows=s['rows'];trace=s['trace']
    with torch.no_grad():
        if start==0:rows=m.test(0,k,*state()[:2])
    for i in range(start,steps):
        cross=observe=='cross' or (observe=='mix' and (i//3)%2==0)
        j=i%3;opt.zero_grad(set_to_none=True)
        rate=.045*(.1+.9*(1+math.cos(math.pi*i/steps))*.5)
        for p in opt.param_groups:p['lr']=rate
        delta,col,pen=state()
        o=render(m.camera[j],*m.bundle(delta,col,j,cross))
        ok=m.visible[cross,j]
        loss=loss_image(o['rgb'],m.rgb[j],ok)
        lost=((m.reference[cross,j]-o['alpha']).relu()*ok).sum()/ok.sum()
        cyc=coupling(m,o,delta,j) if cross else delta.new_zeros(())
        lock=anchor(m,delta,guard,j)
        total=loss+pen+.05*lost+cyc+lock
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        if i==0:assert float(grad)>0
        opt.step()
        if i<3 or (i+1)%15==0:
            trace.append(dict(step=i+1,view=int(m.ids[j]),lr=rate,loss=float(loss),penalty=float(pen),
                       alpha_loss=float(lost),cycle=float(cyc),lock=float(lock),cross=int(cross),grad=float(grad),move=float(delta.abs().mean())))
        if (i+1)%45==0 or i+1==steps:
            with torch.no_grad():rows.extend(m.test(i+1,k,*state()[:2]))
            io.put(a/'progress.json',dict(step=i+1,rows=rows,trace=trace))
            save_ckpt(cp,pars,opt,i+1,ident)
            table(a/'replay.csv',rows);table(a/'trace.csv',trace)
            print('STEP',m.n,k,i+1,round(np.mean([r['psnr'] for r in rows[-6:-3]]),4),round(rows[-1]['move'],5),
                round(time.monotonic()-t,1),flush=True)
    with torch.no_grad():
        delta,col,pen=state()
        assert torch.isfinite(col).all() and torch.isfinite(delta).all()
        assert float(delta.abs().max())<=24.0001
        io.npz_atomic(dest,delta=delta.cpu().numpy(),rgb=col.cpu().numpy(),
            geo=geo.detach().cpu().numpy() if geo is not None else np.zeros(0),
            paint=paint.detach().cpu().numpy() if paint is not None else np.zeros(0))
        files={f:io.sha(a/f) for f in ['state.npz','trace.csv','replay.csv','latest.pt','progress.json']}
        io.put(finish,dict(identity=ident,files=files,seconds=time.monotonic()-t))
    print('DONEARM',m.n,k,round(time.monotonic()-t,1),flush=True)
def run(n,out,steps,arms,start,src):
    assert steps==180 and steps%6==0
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601)
    d=output(n,out);t=time.monotonic();m=Model(n,start)
    priors={s:io.sha(folder('R22')/s/f'scan{n}'/'sealed.json') for s in ['22B1','22A2','22B3']}
    priors[src]=attach(m,n,src)
    priors['start']=start
    w=m.w;z0=m.z.cpu().numpy()
    zc=dict(std=z0,half=charts23(n,'full',src)['Z']['half']);colors={}
    extras=[];progress={}
    for k in arms:
        train(m,d,k,steps,priors);name=k+'/done.json'
        progress[k]=io.sha(d/name);extras.append(name);io.put(d/'trained.json',progress)
        rec=io.read(d/name)
        for f,h in rec['files'].items():io.verified(d/k/f,h)
        with np.load(d/k/'state.npz') as a:
            zc[k]=z0+.001*a['delta'];colors[k]=a['rgb']
        assert np.min(zc[k])>.01
    seal23(n,d,w,zc,dict(start=start,priors=priors,arms=arms,steps=steps,code=io.sha(Path(__file__)),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),support=int(m.gate.sum())),extras,colors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--steps',type=int,default=180);p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--start',choices=['fix25','c3'],default='fix25');p.add_argument('--out',default='23B1a')
    p.add_argument('--src',default='23A2');a=p.parse_args()
    for n in a.scan:run(n,a.out,a.steps,a.arms,a.start,a.src)
