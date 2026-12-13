"""24B3. Freeze the same three sets of Gaussian centers for controlled measurement actions.
All old colors, primitive counts, and camera calibration are fixed. No held-out inputs.
"""
from .r24_response import *
from .r22_surfel import stats
SHARED=('std','fix25','three','copy')
ARMS=('null4','blind','real4','wrong4','simple','nullstep','direct','unscaled','response','no_appearance',
      'reverse','mismatch','matched','axis')
SOURCE_ONLY=('null4','blind','nullstep')
def energy(t,y,limit=6.):
    goal=t.abs().mean()
    lo=torch.zeros_like(goal);hi=lo+4096.
    for _ in range(36):
        factor=(lo+hi)*.5
        less=(y.abs()*factor).clamp_max(limit).mean()<goal
        lo=torch.where(less,factor,lo);hi=torch.where(less,hi,factor)
    return (y*hi).clamp(-limit,limit)
def source_actions(n,w,z,v):
    z0=z['unchanged'];base=depth(n,'base')[:3]
    null=depth(n,'unchanged'+str(v))[:3]
    with np.load(valid24(n,'24B1',f'stimuli{v}.npz')) as x:blind=T(x['interior_response'])
    nullstep=.5*plane(((null-base)*1000.).clamp(-12.,12.),z0)
    return dict(null4=null,blind=z0+.001*blind,nullstep=z0+.001*nullstep)
def actions(n,w,z,v,src):
    z0=z['unchanged'];base=depth(n,'base')[:3]
    state=source_actions(n,w,z,v)
    null,B,U=fields(n,v,z)
    real=depth(n,'real'+str(v),src)[:3]
    wrong=depth(n,'mismatch'+str(v),src)[:3]
    x=signal(real,null,z0);xm=signal(wrong,null,z0)
    m,diag=predicted(B,U,x,z0)
    wmiss,_=predicted(B,U,xm,z0)
    t=m['response'];raw=m['direct']
    match=energy(t,raw)
    assert float((match.abs().mean()-t.abs().mean()).abs())<.0001
    def step(x):return .5*plane(x.clamp(-12.,12.),z0)
    moves=dict(simple=step((real-base)*1000.),direct=raw,unscaled=step(signal(real,null,z0,False)),response=t,
            no_appearance=m['no_appearance'],reverse=-t,mismatch=wmiss['response'],matched=match,
            axis=torch.where(raw<0.,-t.abs(),t.abs()))
    state.update(real4=real,wrong4=wrong)
    state.update({k:z0+.001*u for k,u in moves.items()})
    assert set(state)==set(ARMS)
    return {k:state[k] for k in ARMS},dict(scan=n,cam=v,**diag,
            matched=float((match.abs().mean()-t.abs().mean()).abs()),motion=float(t.abs().mean()),
            wrong=float(wmiss['response'].abs().mean()),miss_cos=float(F.cosine_similarity(t.flatten(),wmiss['response'].flatten(),dim=0)),
            raw_cos=float(F.cosine_similarity(t.flatten(),raw.flatten(),dim=0)),outside=float((x.abs()>12.).float().mean()))
def runstates(n,d,w,z0,states,srcs,aux,locked):
    K,E=w['K'],w['E'];rgb=T(w['rgb'])/255.
    cameras=[calibration(k,e,H,W) for k,e in zip(K,E)]
    signs=[];inputs=[];files={};t=time.monotonic()
    for v,bank in states:
        raw={}
        for k,Z in bank.items():
            assert Z.shape==z0.shape and Z.min()>.01 and Z.isfinite().all()
            obj=build(w,Z);raw[k]=Z.cpu().numpy()
            info=dict(scan=n,cam=v,arm=k,availability='three' if v<0 or k in srcs else 'extra')
            diff=(Z-z0)*1000.
            signs.append(dict(**info,state=digest(obj),N=len(obj[0]),mean=float(diff.abs().mean()),
                    mean_signed=float(diff.mean()),over5=int((diff.abs()>5.).sum()),over20=int((diff.abs()>20.).sum())))
            for i,a in enumerate(IDS):
                r=stats(render(cameras[i],*obj),rgb[i],z0[i])
                inputs.append(dict(**info,view=int(a),**r))
        f='shared.npz' if v<0 else f'states{v}.npz'
        io.npz_atomic(d/f,**raw);files[f]=io.sha(d/f)
        table(d/'states.csv',signs);table(d/'source.csv',inputs)
        if aux:table(d/'diagnostics.csv',aux)
        io.put(d/'progress.json',dict(cam=v,prior=locked,files=files))
        print('WRITE',n,v,len(signs),round(time.monotonic()-t,1),flush=True)
    for f in ('states.csv','source.csv','diagnostics.csv'):
        if (d/f).exists():files[f]=io.sha(d/f)
    assert len(signs)==len(set((x['cam'],x['arm']) for x in signs))
    return signs,files
@torch.no_grad()
def run(n,out,src,prior):
    t=time.monotonic();precision();torch.set_num_threads(2)
    d=outdir(n,out);w,z=scene(n);z0=z['unchanged']
    inputs={'24A1':b24(n,'24A1')[2],'24A2':b24(n,'24A2')[2],'24B1':b24(n,'24B1')[2],src:prior[str(n)]}
    assert b24(n,src)[1]['prior'][str(n)]==inputs['24B1']
    aux=[]
    def gen():
        yield -1,dict(std=z0,fix25=T(charts23(n,'full','23A2')['Z']['std']),three=depth(n,'base')[:3],copy=depth(n,'copy')[:3])
        for v in TARGETS:
            b,x=actions(n,w,z,v,src);aux.append(x)
            yield v,b
    sign,files=runstates(n,d,w,z0,gen(),SOURCE_ONLY,aux,inputs)
    assert sign[0]['state']==b24(n,'24A1')[1]['states']['unchanged']
    assert len(sign)==len(SHARED)+len(ARMS)*len(TARGETS)
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),prior=inputs,arms=list(ARMS),
          shared=list(SHARED),src=src,three=list(SOURCE_ONLY),engine=io.sha(Path(__file__).with_name('r24_response.py')),
          seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(sign),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='24B3');p.add_argument('--src',default='24B2')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    prior=lock24(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)
