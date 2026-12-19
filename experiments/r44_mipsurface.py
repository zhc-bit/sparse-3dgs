"""K, three or five source charts. Fit depth and opacity once, freeze for both color arms.
The coarse -3 lattice enumerates complete stride-three centres, no crop in RGB.
All distances used by K are in the training-only reference frame.
"""
import argparse,time,os,math,gc
from pathlib import Path
from itertools import permutations
from unittest.mock import patch
import torch,cv2,numpy as np
import torch.nn.functional as F
from . import r44_mipfront as Q,r43_record as rec,r44_mipdata as data
from .r44_mipfront import k,arr,T,precise
from .r39_repeat import reset39
from .r22_surfel import form,render,calibration,fuse
from .r22_fit import reg,loss_image,save_ckpt
from .r23_fit import anchor
from .r32_sources import io,table
from .r34_photo import sweep
from .r33_challenge import cycle
from .r39_measure import refine39
from . import r33_field as graph, r33_order as rays, r33_adapt as mix
from .r34_risk import Device,PROGRAM_W,verify34,fit_w,quality_w
from .r33_model import cameras
from .r33_order import lattice
N=data.N
class Model:
    def __init__(self,n,w,A,start="base"):
        self.w=w;self.n=n;self.size=tuple(A.shape[-2:])
        self.z=T(w['Z'][start]);self.rgb=T(w['rgb'])/255.;self.ids=w['ids']
        self.modes=(1000*(T(A)-self.z[None])).clamp(-24,24).permute(1,0,2,3).contiguous()
        assert self.modes.shape[:2]==(N,N) and self.z.min()>.01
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
                for j in range(N):
                    g=self.p0 if not cross else fuse([self.master[i] for i in range(N) if i!=j])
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
            shape=(1,N,1,1) if mode=='scene' else (N,N,14,21)
            geo=torch.zeros(shape,device='cuda',requires_grad=True)
            params.append(dict(params=[geo],lr=.045))
        if colour:
            paint=torch.zeros((N,3,112,168),device='cuda',requires_grad=True)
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
            parts=u.chunk(N,dim=0)
            return torch.cat([parts[i] for i in range(N) if i!=j])
        return tuple(omit(u) for u in result)
    def test(self,step,arm,delta,col):
        rec=[]
        for cross in (False,True):
            for j in range(N):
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

class Motion(Model):
    def arm(self,mode,colour):
        state,params,geo,paint=super().arm(mode,colour)
        l,r=self.bound
        def limited():
            req,col,pen=state()
            actual=req.clamp(l,r)
            return actual,col,pen
        self.proposal=state
        return limited,params,geo,paint

def train(m,d,k,steps,prior):
    t=time.monotonic();mode,guard,observe='atlas','none','all'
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
        cross=observe=='cross' or (observe=='mix' and (i//N)%2==0)
        j=i%N;opt.zero_grad(set_to_none=True)
        rate=.045*(.1+.9*(1+math.cos(math.pi*i/steps))*.5)
        for p in opt.param_groups:p['lr']=rate
        delta,col,pen=state()
        o=render(m.camera[j],*m.bundle(delta,col,j,cross))
        ok=m.visible[cross,j]
        loss=loss_image(o['rgb'],m.rgb[j],ok)
        lost=((m.reference[cross,j]-o['alpha']).relu()*ok).sum()/ok.sum()
        assert not cross;cyc=delta.new_zeros(())
        lock=anchor(m,delta,guard,j)
        total=loss+pen+.05*lost+cyc+lock
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        if i==0:assert float(grad)>0
        opt.step()
        if i<N or (i+1)%15==0:
            trace.append(dict(step=i+1,view=int(m.ids[j]),lr=rate,loss=float(loss),penalty=float(pen),
                       alpha_loss=float(lost),cycle=float(cyc),lock=float(lock),cross=int(cross),grad=float(grad),move=float(delta.abs().mean())))
        if (i+1)%45==0 or i+1==steps:
            with torch.no_grad():rows.extend(m.test(i+1,k,*state()[:2]))
            io.put(a/'progress.json',dict(step=i+1,rows=rows,trace=trace))
            save_ckpt(cp,pars,opt,i+1,ident)
            table(a/'replay.csv',rows);table(a/'trace.csv',trace)
            print('STEP',m.n,k,i+1,round(np.mean([r['psnr'] for r in rows[-2*N:-N]]),4),round(rows[-1]['move'],5),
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

def movement(w,mode,d,identity):
    if mode=='N':return dict(z=w['center'],rgb=w['rgb'].astype('f4')/255.)
    precise();reset39()
    x=T(w['center']);cfg=dict(w,Z={'base':arr(x)})
    directions=np.ascontiguousarray(w['basis'].transpose(1,0,2,3))*.001+w['z'][None]
    # Supply in-memory geometry to the same trainable chart constructor as R39.
    m=Motion(0,cfg,directions)
    m.baseline_modes=m.modes.clamp(-15.9,15.9)
    m.bound=(T(w['low']),T(w['high']));m.gate=T(w['keep'])
    m.goal=(T(w['z'])*(.001*T(w['delta'])).exp()-m.z)*1000
    assert (m.bound[0]<=0).all() and (m.bound[1]>=0).all()
    train(m,d,'Atlas',180,identity)
    with np.load(d/'Atlas/state.npz',allow_pickle=False) as a:
        return dict(z=arr(x+.001*T(a['delta'])),rgb=a['rgb'])

@torch.no_grad()
def measure(w,trip,a):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.;z=T(a['z'])
    bank={}
    for i,j in permutations(range(N),2):
        bank[i,j]=sweep(0,w,K,im,z,i,j,49,7)
    for i,j in bank:cycle(z,bank,i,j)
    ds=[];masks=[];witness=[]
    for i in range(N):
        bank_i=[bank[i,j] for j in range(N) if i!=j]
        valid=torch.stack([b['cycle'] for b in bank_i]);dz=torch.stack([b['d'] for b in bank_i])
        cnt=valid.sum(0);mx=dz.masked_fill(~valid,-torch.inf).amax(0);mn=dz.masked_fill(~valid,torch.inf).amin(0)
        use=(cnt>0)&(mx-mn<=1.75)
        dt=dz.masked_fill(~valid,0.).sum(0)/cnt.clamp_min(1)
        ds.append(torch.where(use,dt,0.));masks.append(use)
        witness.append(dict(camera=i,any=int((cnt>0).sum()),multi=int((cnt>=2).sum()),agree=int(use.sum())))
    p=dict(cycle=torch.stack(ds),cycle_valid=torch.stack(masks));trace=[]
    depth,target,mask,summary=refine39(0,w,a,p,trace)
    return dict(z=arr(depth),target=arr(target),mask=arr(mask)),trace,witness,summary
def coords(h,b,s):
    assert s in (-3,1,3)
    if s<0:
        # For 448 x 672, samples (1+3*j,1+3*i) have 149 x 224 valid centres.
        return (h+1)//3,(b+1)//3,lambda u:u[1::3,1::3].contiguous(),1./3.
    return h*s,b*s,lambda u:u,float(s)
def collect(e,w,G,goal,on):
    saved=[]
    def incidence(*a,**kw):
        x,info=rays.incidence(*a,**kw)
        saved.append((x['g'],x['z'],info))
        return x,info
    with patch.object(graph,'incidence',incidence):
        bank=assemble(e,0,w,G,goal,on,(1,-3,3))
    assert len(bank)==len(saved)==3*N
    for q,(g,z,info) in zip(bank,saved):
        q.update(factor=g,depth=z)
        assert g.numel()==z.numel()==q['ids'].numel()
    return bank,[dict(source=j//3,**v[2]) for j,v in enumerate(saved)]
def assemble(e,n,w,G,goal,on,scales,margin=2.5):
    bank=[];h,b=goal.shape[-2:]
    for i in range(N):
        for s in scales:
            x,info=graph.incidence(e,w['K'][i],w['E'][i],h,b,G,s)
            assert info['changed']<.001*info['n'] and info['mean_c']<.0001
            sub=coords(h,b,s)[2]
            y=sub(torch.where(on[i],goal[i],0.)).flatten().contiguous();count=len(y)
            v=x['g'];l,bias,u=(torch.empty_like(v) for _ in range(3))
            e('lines',v.numel(),v,l,bias,u,v.numel())
            ab={}
            for code in ['z','center']:
                off=torch.empty((count,2),dtype=torch.int32,device='cuda')
                score=torch.empty_like(y)
                e('pick',count,x['ptr'],v,x[code],y,off,score,margin,count)
                ab[code]=off
            cover=torch.where(x['aa']>=.5,(-torch.log1p(-x['aa'].clamp_max(.99999))).clamp(.72,1.60),0.)
            q=dict(n=count,view=i,s=s,ptr=x['ptr'],ids=x['ids'],lo=l,offset=bias,hi=u,picks=ab,
                goal=y,coverage=cover,full=x['aa'],base=x['za'],margin=margin)
            bank.append(q)
            print('MATRIX',n,i,s,count,len(v),int((y>0).sum()),int((ab['z'][:,0]>=0).sum()),flush=True)
            del x,v
    return bank

@torch.no_grad()
def opacity(w,a,d):
    z=T(a['z']);Y=T(a['target']);mask=T(a['mask'],torch.bool)
    engine=Device(d,PROGRAM_W,('collect','pick','lines','solve','direct34'))
    sanity=verify34(engine)
    H=fuse([form(z[i],w['K'][i],w['E'][i],T(w['rgb'][i])/255.)[0] for i in range(N)])
    assert len(H[0])==z.numel()==N*448*672
    c0=T(w['rgb']).reshape(-1,3)/255.;assert torch.equal(c0,H[3])
    F0=torch.cat([mix.freq(c[0],v) for c,v in zip(cameras(w),H[0].chunk(N))])
    assert F0.min()>0 and torch.isfinite(F0).all()
    tr=[];ch=[]
    with patch.object(rays,'coords',coords),patch.object(graph,'coords',coords),patch.object(graph,'SOURCES',tuple(range(N))):
        bank,mat=collect(engine,w,H,Y,mask)
        for q in bank:
            i,s=q['view'],q['s'];h,b,sub,ds=coords(*w['z'].shape[-2:],s)
            cam=calibration(lattice(w['K'][i],ds),w['E'][i],h,b)
            q['mix']=mix.blend(cam,H[0],F0);q['cam']=cam
            expected=1. if s>0 else 0.
            assert abs(q['mix'].chunk(N)[i]-expected).max()<.0001
        x0=torch.stack([H[0].new_full((len(H[0]),),p) for p in (.24,.86)])
        coef,rate=fit_w(0,engine,bank,x0,'Risk4',tr)
        field=mix.make(H,F0,coef,c0);scores=quality_w(engine,bank,coef)
        for q in bank:ch.append(graph.check_predictions(engine,q,w,mix.query(q['cam'],field),'K'+str(N),0))
        assert sum(c['invalid']+c['error'] for c in ch)==0,ch
    details=dict(xyz=arr(H[0]),quat=arr(H[1]),scale=arr(H[2]),reference=arr(F0),
                 axis=arr(coef.T.contiguous()),color0=arr(c0))
    assert all(np.isfinite(v).all() for v in details.values())
    rec.table(d/'matrices.csv',mat);rec.table(d/'checks.csv',ch);rec.table(d/'optical.csv',tr)
    rec.put(d/'optics.json',dict(test=sanity,stats=rate,scores=scores))
    Q.save(d/'geometry.npz',**details)
    return rate

def execute(scene,pin,front,tag):
    reset39();precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    par=Q.folder(scene,front);d=Q.folder(scene,tag)
    s=rec.verify(par);trip,meta=Q.read(scene,pin)
    assert s['request']['source']==meta and s['request']['code']==rec.sha(Path(Q.__file__).resolve())
    req=Q.population(pin,scene,tag,__file__,source=meta,parent=rec.sha(par/'verified.json'),steps=[180,49,48],optical='Risk4')
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE5',scene,tag,flush=True);return
    rec.put(d/'request.json',req)
    w=Q.load(par/'front.npz')
    a=movement(w,'K',d,req)
    print('MOVE5',scene,round(time.monotonic()-t,2),flush=True)
    sub=d/'measured'
    if not (sub/'verified.json').exists():
        m,tr,ev,sm=measure(w,trip,a)
        rec.table(sub/'witness.csv',ev);rec.table(sub/'solver.csv',tr);Q.save(sub/'targets.npz',**m)
        rec.seal(sub,req,[sub/x for x in ('witness.csv','solver.csv','targets.npz')],counts=sm)
    m=rec.verify(sub,req)
    print('ANCHOR5',scene,m['counts'],round(time.monotonic()-t,2),flush=True)
    del trip,a;gc.collect();torch.cuda.empty_cache()
    rate=opacity(w,Q.load(sub/'targets.npz'),d)
    torch.cuda.synchronize()
    rec.seal(d,req,[d/x for x in ('request.json','Atlas/done.json','measured/verified.json','geometry.npz',
                 'checks.csv','matrices.csv','optical.csv','optics.json')],seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('GEOM5',scene,rate,round(time.monotonic()-t,2),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=data.SCENES,required=True)
    p.add_argument('--pin',required=True);p.add_argument('--front',default='front1');p.add_argument('--tag',default='geo1')
    a=p.parse_args();Q.M.configure();execute(a.scene,a.pin,a.front,a.tag)
