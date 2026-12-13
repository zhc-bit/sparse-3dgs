"""22C5/7. Crossed, equal-color controls and differentiable overlap consistency."""
from .r22_fit import Model, save_ckpt, loss_image
from .r22_condition import *
import math
ARMS=dict(
    color_span=('span',True,False),color_free=('free',True,False),color_fake=('fake',True,False),
    cross_span=('span',False,True),cx_span=('span',True,True),cx_free=('free',True,True),cx_fake=('fake',True,True),
    depth_atlas=('atlas',True,True),depth_span=('span',True,True),depth_free=('free',True,True),depth_fake=('fake',True,True))
def overlaps(m):
    anchors={}
    with torch.no_grad():
        for j in range(3):
            g=fuse([m.master[i] for i in range(3) if i!=j])
            zr=render(m.camera[j],*g)['expected']
            mask=m.visible[True,j]&((zr-m.z[j]).abs()<=.024)&zr.isfinite()
            assert int(mask.sum())>=500
            anchors[j]=mask
            print('OVERLAP',m.n,j,int(mask.sum()),round(float((zr-m.z[j])[mask].abs().mean()*1.e3),4),flush=True)
    return anchors
def coupling(m,o,delta,j):
    dz=1000.*(o['expected'][m.anchors[j]]-m.z[j][m.anchors[j]])-delta[j][m.anchors[j]]
    point=(dz.square()+1.).sqrt()-1.
    return .0025*(12.*point/(12.+point)).mean()
def train(m,d,k,steps,prior):
    t=time.monotonic();mode,colour,cross=ARMS[k]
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
        j=i%3;opt.zero_grad(set_to_none=True)
        rate=.045*(.1+.9*(1+math.cos(math.pi*i/steps))*.5)
        for p in opt.param_groups:p['lr']=rate
        delta,col,pen=state()
        o=render(m.camera[j],*m.bundle(delta,col,j,cross))
        ok=m.visible[cross,j]
        loss=loss_image(o['rgb'],m.rgb[j],ok)
        lost=((m.reference[cross,j]-o['alpha']).relu()*ok).sum()/ok.sum()
        cyc=coupling(m,o,delta,j) if k.startswith('depth_') else delta.new_zeros(())
        total=loss+pen+.05*lost+cyc
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        if i==0:assert float(grad)>0
        opt.step()
        if i<3 or (i+1)%15==0:
            trace.append(dict(step=i+1,view=int(m.ids[j]),lr=rate,loss=float(loss),penalty=float(pen),
                       alpha_loss=float(lost),cycle=float(cyc),grad=float(grad),move=float(delta.abs().mean())))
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
def run(n,out,steps,arms,start="c3"):
    assert out.isalnum() and steps>0 and steps%3==0
    torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601)
    d=folder('R22')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    t=time.monotonic()
    m=Model(n,start);m.anchors=overlaps(m);priors={s:io.sha(folder('R22')/s/f'scan{n}'/'sealed.json') for s in ['22B1','22A2','22B3']}
    old=io.read(folder('R22')/'22B3'/f'scan{n}'/'sealed.json')
    assert digest(m.p0)==old['states']['full_'+start]['state']
    print('BASE',n,digest(m.p0),flush=True)
    files={}
    for k in arms:
        train(m,d,k,steps,priors);f=k+'/done.json';files[f]=io.sha(d/f);io.put(d/'progress.json',files)
    io.put(d/'sealed.json',dict(scan=n,files=files,steps=steps,priors=priors,start=start,arms=arms,code=io.sha(Path(__file__)),
        runner={k:io.sha(Path(__file__).with_name(k+'.py')) for k in ['r22_surfel','r22_condition','r22_fit']},
        cuda=torch.cuda.get_device_name(),torch=torch.__version__,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(arms),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    q.add_argument('--steps',type=int,default=180);q.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    q.add_argument('--start',choices=['fix25','c3'],default='c3');q.add_argument('--out',default='22C5');a=q.parse_args()
    for n in a.scan:run(n,a.out,a.steps,a.arms,a.start)
