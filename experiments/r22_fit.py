"""22C1. Test reference-induced tangent directions on all calibrated source Gaussians.
No external images, crop truths or scanner labels. Units in metres unless labelled mm.
"""
from .r22_condition import *
import math
ARMS=dict(
    paint=('none',True,False),free=('free',False,False),span=('span',False,False),
    scene=('scene',False,False),fake=('fake',False,False),atlas=('atlas',False,False),
    joint=('atlas',True,False),cross_free=('free',False,True),cross_fake=('fake',False,True),
    cross_atlas=('atlas',False,True),cross_joint=('atlas',True,True))
def reg(t):
    return (t[...,1:,:]-t[...,:-1,:]).abs().mean()+(t[...,:,1:]-t[...,:,:-1]).abs().mean()
def loss_image(x,y,ok):
    e=((x-y).square()+.002**2).sqrt()
    value=(e*ok[...,None]).sum()/(3*ok.sum().clamp_min(1))
    pooled=lambda image:F.avg_pool2d((image*ok[...,None]).permute(2,0,1).unsqueeze(0),4,4)
    return .8*value+.2*(pooled(x)-pooled(y)).abs().mean()
class Model:
    def __init__(self,n,start="c3"):
        w,A,C,N,D=views(n);self.w=w;self.n=n;self.size=tuple(A.shape[-2:])
        self.z=T(w['Z'][start]);self.rgb=T(w['rgb'])/255.;self.ids=w['ids']
        self.modes=(1000*(T(A)-self.z[None])).clamp(-24,24).permute(1,0,2,3).contiguous()
        assert self.modes.shape[:2]==(3,3) and self.z.min()>.01
        self.master=[];self.camera=[];self.dx=[]
        for j,(K,E,z,C0) in enumerate(zip(w['K'],w['E'],self.z,self.rgb)):
            g,ok=form(z,K,E,C0);assert bool(ok.all())
            self.master.append(g)
            center=T(-E[:3,3]@E[:3,:3])
            self.dx.append((g[0]-center)/z.reshape(-1,1)*.001)
            self.camera.append(calibration(K,E,*self.size))
        self.p0=fuse(self.master);self.dx=torch.cat(self.dx)
        self.visible={};self.reference={}
        with torch.no_grad():
            for cross in (False,True):
                for j in range(3):
                    g=self.p0 if not cross else fuse([self.master[i] for i in range(3) if i!=j])
                    o=render(self.camera[j],*g)
                    self.visible[cross,j]=o['alpha']>=.90 if cross else torch.ones_like(o['alpha'],dtype=torch.bool)
                    assert self.visible[cross,j].float().mean()>.02
                    self.reference[cross,j]=o['alpha'].detach()
    def arm(self,mode,colour):
        geo=None;paint=None;params=[];M=self.modes
        if mode!='none':
            # Identical number of smooth controls for signed, span and wrong-location responses.
            if mode=='free':M=torch.ones_like(M)*12
            if mode=='fake':M=M.roll((self.size[0]//2,self.size[1]//2),dims=(2,3))
            if mode=='span':M=M.abs()
            shape=(1,3,1,1) if mode=='scene' else (3,3,16,21)
            geo=torch.zeros(shape,device='cuda',requires_grad=True)
            params.append(dict(params=[geo],lr=.045))
        if colour:
            paint=torch.zeros((3,3,126,168),device='cuda',requires_grad=True)
            params.append(dict(params=[paint],lr=.045))
        def state():
            expand=lambda p:F.interpolate(p,size=self.size,mode='bilinear',align_corners=False)
            delta=(M*expand(geo).tanh()).sum(1)*.5 if geo is not None else torch.zeros_like(self.z)
            c0=expand(paint).tanh().permute(0,2,3,1)*.12 if paint is not None else None
            col=self.rgb if c0 is None else (self.rgb+c0).clamp(0,1)
            pen=.00012*delta.abs().mean()
            if geo is not None and geo.shape[-1]>1:pen=pen+.00025*reg(geo)
            if c0 is not None:pen=pen+.02*c0.abs().mean()+.00025*reg(paint)
            return delta,col,pen
        return state,params,geo,paint
    def bundle(self,delta,col,j,cross):
        X,Q,S,C,A=self.p0;X=X+delta.reshape(-1,1)*self.dx
        result=X,Q,S,col.reshape(-1,3),A
        if not cross:return result
        def omit(u):
            parts=u.chunk(3,dim=0)
            return torch.cat([parts[i] for i in range(3) if i!=j])
        return tuple(omit(u) for u in result)
    def test(self,step,arm,delta,col):
        rec=[]
        for cross in (False,True):
            for j in range(3):
                g=self.bundle(delta,col,j,cross)
                o=render(self.camera[j],*g);z=o['depth'];alpha=o['alpha'];mask=self.visible[cross,j]
                gt=self.rgb[j]
                loss=loss_image(o['rgb'],gt,mask)
                mse=((o['rgb']-gt)[mask].square()).mean()
                diff=(z-self.z[j])*1000
                rec.append(dict(scan=self.n,arm=arm,step=step,cross=int(cross),view=int(self.ids[j]),
                    N=int(mask.sum()),psnr=float(-10*torch.log10(mse)),photo=float(loss),
                    alpha=float(alpha[mask].mean()),lost=int((mask&(alpha<.5)).sum()),
                    early5=int((mask&(alpha>=.5)&(diff<-5)).sum()),late5=int((mask&(alpha>=.5)&(diff>5)).sum()),
                    move=float(delta.abs().mean()),maxmove=float(delta.abs().max()),
                    rgbchange=float((col-self.rgb).abs().mean())))
        return rec
def save_ckpt(path,params,opt,it,ident):
    tmp=path.with_suffix('.partial')
    torch.save(dict(params=[p['params'][0].detach() for p in params],opt=opt.state_dict(),iteration=it,identity=ident),tmp)
    os.replace(tmp,path)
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
        total=loss+pen+.05*lost
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        if i==0:assert float(grad)>0
        opt.step()
        if i<3 or (i+1)%15==0:
            trace.append(dict(step=i+1,view=int(m.ids[j]),lr=rate,loss=float(loss),penalty=float(pen),
                       alpha_loss=float(lost),grad=float(grad),move=float(delta.abs().mean())))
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
    m=Model(n,start);priors={s:io.sha(folder('R22')/s/f'scan{n}'/'sealed.json') for s in ['22B1','22A2','22B3']}
    old=io.read(folder('R22')/'22B3'/f'scan{n}'/'sealed.json')
    assert digest(m.p0)==old['states']['full_'+start]['state']
    print('BASE',n,digest(m.p0),flush=True)
    files={}
    for k in arms:
        train(m,d,k,steps,priors);f=k+'/done.json';files[f]=io.sha(d/f);io.put(d/'progress.json',files)
    io.put(d/'sealed.json',dict(scan=n,files=files,steps=steps,priors=priors,start=start,arms=arms,code=io.sha(Path(__file__)),
        runner={k:io.sha(Path(__file__).with_name(k+'.py')) for k in ['r22_surfel','r22_condition']},
        cuda=torch.cuda.get_device_name(),torch=torch.__version__,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(arms),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    q.add_argument('--steps',type=int,default=180);q.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    q.add_argument('--start',choices=['fix25','c3'],default='c3');q.add_argument('--out',default='22C1');a=q.parse_args()
    for n in a.scan:run(n,a.out,a.steps,a.arms,a.start)
