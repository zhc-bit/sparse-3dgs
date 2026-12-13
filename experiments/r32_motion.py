"""32C3. Calibrated admissible ray motion for three-view Gaussian inverse rendering.
Only construction data from the frozen real-photo stage are visible here.
"""
from .r32_transport import *
STEPS32=(.5,1.,1.5,2.,3.,4.,6.,8.,12.,16.,20.,24.)
# start center, geometry, feasible set, supervision
VAR32=dict(
    paint=('none','open','cross'),free=('free','open','cross'),mid=('atlas','open','cross'),
    fixed=('free','hold','cross'),measured=('free','local','cross'),space=('free','space','cross'),
    joint=('free','joint','cross'),offset=('free','shift','cross'),middle=('atlas','joint','cross'),
    same=('free','joint','all'),size=('free','typical','cross'),penalty=('free','loss','cross'))
@torch.no_grad()
def bounds32(w,measure,f,x):
    # Use the identical accepted pair set as 32C2.
    z=T(w['z']);k=T(w['K']);e=T(w['E']);h,b=z.shape[-2:]
    N=torch.zeros_like(z);limit=torch.full_like(z,24.)
    lo,hi=-limit.clone(),limit.clone()
    front,back=-limit.clone(),limit.clone()
    estimate=z*(.001*f['delta']).exp()
    gates=f['keep'];count=torch.zeros_like(z,dtype=torch.int32);clash=N.clone();invalid=N.clone()
    for i,j in permutations(range(3),2):
        P=geometry32(k,e,i,j,z);m=measure[i,j];read=m['zero']
        use=gates[i]&m['neutral']&(m['cycle_score']>.03)&(abs(1000.*(read/z[i]).log())<105.)
        count[i]+=use.int()
        # Independent image-space constraints in physical pixels. Wider if the measured cycle is poor.
        err=.6+.4*m['fb'].clamp(0.,1.)
        left,okl=recover(P,read,-err);right,okr=recover(P,read,err)
        active=use&okl&okr;invalid[i]+=(use&~active)
        assert ((left[active]<read[active])&(read[active]<right[active])).all()
        lo[i]=torch.where(active,torch.maximum(lo[i],(left-x[i])*1000),lo[i])
        hi[i]=torch.where(active,torch.minimum(hi[i],(right-x[i])*1000),hi[i])
        # Check a moved point against a measured ray in the other source photo.
        # Every footprint center that newly enters a verified free ray is a collision.
        def intrusion(y):
            uv,d=warp(P,y)
            vis=inside(uv,h,b)&(d>.1)&(sample(gates[j].float(),uv)>.999)
            hit=sample(estimate[j],uv)
            return torch.where(vis,(1000*(hit-d)-2.5).relu(),torch.zeros_like(d))
        base=intrusion(x[i]);clash[i]+=base>0
        for sign in (-1,1):
            bound=torch.full_like(base,24.);last=0.
            for step in STEPS32:
                worse=intrusion(x[i]+.001*sign*step)>base+.05
                bound=torch.where(worse&(bound>last),last,bound)
                last=step
            if sign<0:front[i]=torch.maximum(front[i],-bound)
            else:back[i]=torch.minimum(back[i],bound)
    assert torch.equal(count>0,gates) and torch.equal(count==2,f['paired'])
    # Include the fixed parent, even if it violates a correspondence. Never force a snap.
    a=lo.clamp_max(0.);b0=hi.clamp_min(0.)
    low=torch.maximum(a,front);high=torch.minimum(b0,back)
    assert ((low>=-24)&(low<=0)&(high<=24)&(high>=0)).all()
    move=lambda v:v.roll((h//2,b//2),dims=(1,2))
    # Preserve the on/off mask, use one constant on each stratum and sign.
    def typical(r):
        a=r.clone()
        for sel in (gates,~gates):
            if sel.any():a[sel]=r[sel].mean()
        return a
    fix=limit*(~gates)
    modes=dict(open=(-limit,limit),local=(a,b0),space=(front,back),joint=(low,high),
            shift=(move(low),move(high)),hold=(-fix,fix),typical=(typical(low),typical(high)),loss=(-limit,limit))
    meta=dict(points=int(z.numel()),anchors=int(gates.sum()),incompatible=int((lo>hi).sum()),
       outside=int(((lo>0)|(hi<0)).sum()),bad=int(invalid.sum()),already=int((clash>0).sum()),
       block=int(((front>-24)|(back<24)).sum()),blocked_off=int((((front>-24)|(back<24))&~gates).sum()),
       plus=float(high.mean()),minus=float(-low.mean()),offplus=float(high[~gates].mean()),offminus=float(-low[~gates].mean()))
    return modes,meta

ALL32={key:(v[0],v[1],'all') for key,v in VAR32.items() if key!='same'}
class Motion32(r22_fit.Model):
    def arm(self,mode,colour):
        state,params,geo,paint=super().arm(mode,colour)
        l,r=self.bound
        def limited():
            req,col,pen=state()
            actual=req.clamp(l,r)
            return actual,col,pen
        self.proposal=state
        return limited,params,geo,paint
def run(n,src,tag,keys,center,steps):
    precise();torch.manual_seed(601);np.random.seed(601)
    t=time.monotonic();d=out(n,tag);files={};states={};rows=[]
    _,s,ref=receipt(n,src);source=s['inputs'];assert s['source']==receipt(n,source)[2]
    a,bank,mats,interval=bases(n,source)
    w,pairs,parent,g=load32(n,s['response']);assert parent==source and g==s['parent']
    x=T(get(n,src,center)['z']);f,_,_,_=reduce32(w,pairs)
    for key,val in get(n,src,'anchors').items():
        np.testing.assert_allclose(arr(f[key]),val,atol=1.e-5,rtol=1.e-5)
    modes,summary=bounds32(w,pairs,f,x);del pairs
    print('ADMISSIBLE',n,summary,flush=True)
    table(d/'bounds.csv',[dict(scan=n,**summary)])
    archive(d,files,'bounds',**{name+suffix:arr(value) for name in ('local','space','joint')
        for value,suffix in zip(modes[name],('_low','_high'))})
    cfg=dict(a,Z={'base':arr(x)})
    # Displacements of two-photo prediction midpoints and a high-resolution prediction from the SAME parent.
    directions=arr(mats['mid'].transpose(0,1))*.001+a['z'][None]
    with patch.object(r22_fit,'views',return_value=(cfg,directions,None,None,None)):
        m=Motion32(n,'base')
    m.baseline_modes=m.modes.clamp(-15.9,15.9)
    m.gate=f['keep'].float();m.goal=(T(a['z'])*(.001*f['delta']).exp()-m.z)*1000
    c=arr(m.rgb);output32(n,d,a,'raw',x,files,states,color=c,extra=dict(parent=center))
    assert states['raw']['digest']==s['states'][center]['digest']
    for key in keys:
        mode,choice,observe=VAR32[key];m.bound=modes[choice]
        ctx=dict(initial=ref,measure=g,code=io.sha(Path(__file__)),steps=steps,arm=key,center=center,config=list(VAR32[key]))
        guard='gate' if choice=='loss' else 'none'
        with patch.dict(r23_fit.ARMS,{key:(mode,guard,observe)}),patch.object(r23_fit,'coupling',lambda m,o,d,j:d.new_zeros(())):
            r23_fit.train(m,d,key,steps,ctx)
        done=io.read(d/key/'done.json');files[key+'/done.json']=io.sha(d/key/'done.json')
        for f0,h0 in done['files'].items():io.verified(d/key/f0,h0)
        with np.load(d/key/'state.npz',allow_pickle=False) as v:
            delta=T(v['delta']);col=v['rgb'];geo=T(v['geo'])
        with torch.no_grad():
            if mode=='none':req=delta*0.
            else:
                M=m.baseline_modes if mode=='atlas' else torch.ones_like(m.baseline_modes)*12.
                req=.5*(M*F.interpolate(geo,size=m.size,mode='bilinear',align_corners=False).tanh()).sum(1)
            torch.testing.assert_close(req.clamp(*m.bound),delta,rtol=.0001,atol=.0001)
            z=x+.001*delta;output32(n,d,a,key,z,files,states,color=col)
            on=f['keep'];mean=lambda mask:float(delta[mask].abs().mean()) if mask.any() else 0.
            extra=lambda item:int((abs(delta-delta.clamp(*modes[item]))>.001).sum())
            info=dict(scan=n,arm=key,mode=mode,choice=choice,obs=observe,steps=steps,inside=mean(on),outside=mean(~on),
                      move=float(delta.abs().mean()),asked=float(req.abs().mean()),clipped=int((abs(delta-req)>.001).sum()),
                      exceeds=extra('joint'),local=extra('local'),space=extra('space'),seconds=done['seconds'])
            rows.append(info);table(d/'fit.csv',rows)
            print('TRAINED',n,key,info,round(time.monotonic()-t,1),flush=True)
    finish(n,tag,d,files,__file__,inputs=source,source=s['source'],parent=ref,correspondence=src,initial=center,steps=steps,
        states=states,arms=['raw']+list(keys),bounds=summary,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--all-cameras',action='store_true');p.add_argument('--initial',default='cross');p.add_argument('--arms',nargs='+',choices=list(VAR32),default=list(VAR32))
    a=p.parse_args()
    if a.all_cameras:
        # Retain the same surface, trust sets, parameters and iterations; change only the rendered input charts.
        assert all(k in ALL32 for k in a.arms)
        VAR32.update(ALL32)
    for n in a.scan:run(n,a.src,a.out,a.arms,a.initial,180)
