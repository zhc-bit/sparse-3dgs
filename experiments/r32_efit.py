"""32E2. Optimize identical chart displacements under original and swept restrictions.
Per image and sign, controls match the residual displacement budget of safe on each stratum.
"""
from .r32_motion import *
TESTS='middle disk filter both retain safe heavy uniform relocate'.split()
@torch.no_grad()
def controls(box,safe,on):
    neutral=[a.clone() for a in box];swap=[a.clone() for a in box];err=[]
    gen=torch.Generator(device='cuda');gen.manual_seed(32022)
    for cam in range(3):
        for j,sign in enumerate((-1.,1.)):
            width=sign*box[j][cam];wanted=sign*safe[j][cam]
            assert ((wanted>=0)&(wanted<=width)).all()
            for part in [on[cam],~on[cam]]:
                ok=part&(width>0)
                cap=width[ok].double();target=wanted[ok].double()
                if len(cap)==0:continue
                ratio=target.sum()/cap.sum()
                neutral[j][cam][ok]=(sign*cap*ratio).float()
                # Randomly relocate shrink fractions, then restore the original total length.
                rel=(target/cap)[torch.randperm(len(cap),device='cuda',generator=gen)]
                budget=target.sum();diff=budget-(rel*cap).sum()
                room=(1.-rel) if float(diff)>0. else rel
                rel=(rel+room*(diff/(room*cap).sum().clamp_min(1.e-12))).clamp(0,1)
                swap[j][cam][ok]=(sign*cap*rel).float()
                for alt in (neutral,swap):
                    out=sign*alt[j][cam][ok].double()
                    assert ((out>=0)&(out<=cap)).all()
                    err.append(float((out.sum()-budget).abs()/len(cap)))
    assert max(err)<1.e-5
    return dict(uniform=neutral,relocate=swap),max(err)

def run32e(n,lim,tag,keys):
    precise();torch.manual_seed(601);np.random.seed(601)
    started=time.monotonic();d=out(n,tag);states={};files={};rows=[]
    _,q,g=receipt(n,lim);original=q['input'];_,old,id0=receipt(n,original)
    assert q['parent']==id0 and old['initial']=='cross'
    src=old['correspondence'];s=receipt(n,src)[1];source=s['inputs']
    assert old['parent']==receipt(n,src)[2] and old['source']==receipt(n,source)[2]
    a,_,mats,_=bases(n,source);x=T(get(n,src,'cross')['z'])
    anchor=get(n,src,'anchors');on=T(anchor['keep'],torch.bool)
    limits=get(n,lim,'bounds')
    modes={k:tuple(T(limits[k+'_'+j]) for j in ['low','high']) for k in 'joint disk filter both retain safe heavy'.split()}
    b=get(n,original,'bounds')
    for h,u in zip(['low','high'],modes['joint']):np.testing.assert_array_equal(arr(u),b['joint_'+h])
    extra,budget=controls(modes['joint'],modes['safe'],on)
    modes.update(extra,middle=modes['joint'])
    cfg=dict(a,Z={'base':arr(x)})
    directions=arr(mats['mid'].transpose(0,1))*.001+a['z'][None]
    with patch.object(r22_fit,'views',return_value=(cfg,directions,None,None,None)):
        m=Motion32(n,'base')
    m.baseline_modes=m.modes.clamp(-15.9,15.9)
    m.gate=on.float();m.goal=(T(a['z'])*(.001*T(anchor['delta'])).exp()-m.z)*1000
    output32(n,d,a,'raw',x,files,states,color=arr(m.rgb))
    assert states['raw']['digest']==old['states']['raw']['digest']
    for key in keys:
        m.bound=modes[key];ctx=dict(initial=id0,limit=g,code=io.sha(Path(__file__)),steps=180,arm=key,config=['atlas',key,'all'])
        with patch.dict(r23_fit.ARMS,{key:('atlas','none','all')}):
            r23_fit.train(m,d,key,180,ctx)
        done=io.read(d/key/'done.json');files[key+'/done.json']=io.sha(d/key/'done.json')
        for name,h0 in done['files'].items():io.verified(d/key/name,h0)
        with np.load(d/key/'state.npz',allow_pickle=False) as v:
            delta=T(v['delta']);col=v['rgb'];geo=T(v['geo'])
        with torch.no_grad():
            req=.5*(m.baseline_modes*F.interpolate(geo,size=m.size,mode='bilinear',align_corners=False).tanh()).sum(1)
            torch.testing.assert_close(req.clamp(*m.bound),delta,rtol=.0001,atol=.0001)
            output32(n,d,a,key,x+.001*delta,files,states,color=col)
            wrong=lambda k:int(((delta-delta.clamp(*modes[k])).abs()>.001).sum())
            row=dict(scan=n,arm=key,seconds=done['seconds'],budget_error=budget,
              inside=float(delta[on].abs().mean()),outside=float(delta[~on].abs().mean()),move=float(delta.abs().mean()),
              clipped=int((abs(delta-req)>.001).sum()),violates_joint=wrong('joint'),disk=wrong('disk'),filter=wrong('filter'),
              retain=wrong('retain'),safe=wrong('safe'),identical=int(states[key]['digest']==old['states']['middle']['digest']))
            assert not row['violates_joint']
            if key in ['heavy','safe']:assert row['safe']==0
            rows.append(row);table(d/'fit.csv',rows)
            print('TRAINED',n,key,row,flush=True)
    finish(n,tag,d,files,__file__,inputs=source,source=old['source'],parent=old['parent'],correspondence=src,initial='cross',steps=180,
        states=states,arms=['raw']+list(keys),sweep=lim,sha=g,seconds=time.monotonic()-started,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-started,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=DEV)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',choices=TESTS,default=TESTS)
    a=p.parse_args()
    for n in a.scan:run32e(n,a.src,a.out,a.arms)
