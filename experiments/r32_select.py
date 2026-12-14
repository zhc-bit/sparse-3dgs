"""32G1. Receiver-triggered, swept-support projection of a three-view Gaussian update.
Only two input-only states, their calibrated source cameras and label-free matching evidence.
Every intervention rebuilds one field, including its tangent frames, then re-renders all views.
"""
from .r32_sweep import Sweep,pairlimit,opacity,project32
from .r32_motion import *
from .r22_surfel import render as draw
CASES='all clean once active front own reset shuffled contributors'.split()

def active32(w,parent,G,cameras):
    z=[]
    for cam in cameras:
        o=draw(cam,*G)
        z.append(torch.where((o['alpha']>=.5)&(o['depth']>.01),o['depth']*1000,torch.inf))
    return torch.stack(z)

def attribute32(cams,G,selected):
    # Sum the actual blend weights on flagged pixels. Do not call this a depth derivative.
    votes=G[0].new_zeros(len(G[0]))
    with torch.enable_grad():
        pigment=G[3].detach().clone().requires_grad_(True)
        for j,cam in enumerate(cams):
            v=draw(cam,*G[:3],pigment,G[4])['rgb']
            grad=torch.autograd.grad(v,pigment,selected[j].float()[...,None].expand_as(v).contiguous())[0]
            votes+=grad[:,0].detach()
    return (votes>.01).reshape_as(selected)

def relocated(gate,wanted):
    gen=torch.Generator(device='cuda');gen.manual_seed(32031)
    marks=torch.zeros_like(gate)
    for j in range(3):
        pool=gate[j].flatten().nonzero().flatten()
        n=int(wanted[j].sum())
        idx=pool[torch.randperm(len(pool),device='cuda',generator=gen)[:n]]
        marks[j].view(-1)[idx]=True
    assert torch.equal(marks.sum((1,2)),wanted.sum((1,2)))
    return marks

@torch.no_grad()
def select32(n,stage,src,keys):
    precise();t=time.monotonic();d=out(n,stage);states={};files={};rows=[];snap=[]
    dd,q,h0=receipt(n,src);source=q['inputs'];field=q['correspondence'];arm='middle'
    assert q['parent']==receipt(n,field)[2] and q['source']==receipt(n,source)[2]
    w,b,G0=payload(n,src,'raw');x=T(b['z'])
    _,m,G1=payload(n,src,arm);color=T(m['rgb'])
    completed=sealed(n,src,arm+'/done.json');state=io.read(completed)
    assert state['identity']['prior']['config'][-1]=='all'
    with np.load(io.verified(completed.parent/'state.npz',state['files']['state.npz']),allow_pickle=False) as f:
        proposal=T(f['delta'])
    assert torch.equal(x+proposal*.001,T(m['z']))
    assert (proposal.abs()<=24.001).all()
    a=get(n,field,'anchors');gate=T(a['keep'],torch.bool)
    measured=T(w['z'])*(.001*T(a['delta'])).exp()*1000.
    assert (measured[gate]>0).all() and measured[gate].isfinite().all()
    cameras=[calibration(k,e,*x.shape[-2:]) for k,e in zip(w['K'],w['E'])]
    baseline=active32(w,x,G0,cameras);trial=active32(w,x,G1,cameras)
    before=abs(baseline-measured)
    clean=gate&(before<=2.5)
    def bad(z):return gate&(abs(z-measured)>2.5)&(abs(z-measured)>before+.25)
    initial=bad(trial)
    for k,rgb,z in [('raw',b['rgb'],x),('middle',m['rgb'],x+.001*proposal)]:
        output32(n,d,w,k,z,files,states,color=rgb)
        assert states[k]['digest']==q['states'][k]['digest']
    engine=Sweep(d)
    lo,hi=proposal.clamp_max(0.),proposal.clamp_min(0.)
    paths={(i,j):project32(w,x,G0,i,j,lo,hi) for i in range(3) for j in range(3)}
    def restrict(mark,current):
        out=current.clone()
        for j in range(3):
            if not mark[j].any():continue
            y=torch.where(mark[j],measured[j],0.).double()
            for i in range(3):
                r=engine(paths[i,j],y,*opacity())
                assert (r[:,10]>=0).all()
                span=pairlimit(r)[:,:3]
                l=span[:,:,0].amax(1).view_as(out[i]).float()
                u=span[:,:,1].amin(1).view_as(out[i]).float()
                out[i]=out[i].clamp(l,u)
        return out
    union=None
    for key in keys:
        now=time.monotonic();cur=proposal;g=G1;rendered=trial;seen=torch.zeros_like(gate)
        limit=1 if key in ('all','clean','once','shuffled') else 4
        for i in range(limit):
            select=bad(rendered)
            if key=='all':select=gate
            if key=='clean':select=clean
            if key=='front':select=select&(rendered<measured)
            if key=='shuffled':
                assert union is not None
                select=relocated(gate,union)
            fresh=select&~seen;seen|=select
            if key=='own':updated=torch.where(select,0.,cur)
            elif key=='contributors':
                hit=attribute32(cameras,G0,select)|attribute32(cameras,g,select)
                updated=torch.where(hit,0.,cur)
            else:
                updated=restrict(fresh,cur)
                if key=='reset':updated=torch.where(abs(updated-cur)>.0001,0.,cur)
            assert ((updated.abs()<=cur.abs()+.0001)&(updated*cur>=0)).all()
            changes=int((abs(cur-updated)>.00001).sum());old=rendered;cur=updated
            g=build(w,x+.001*cur,color)
            rendered=active32(w,x,g,cameras)
            row=dict(scan=n,arm=key,iteration=i+1,prior=int(bad(old).sum()),selected=int(select.sum()),
                new=int(fresh.sum()),union=int(seen.sum()),delta=changes,remaining=int(bad(rendered).sum()),
                repaired=int((initial&~bad(rendered)).sum()),created=int((~initial&bad(rendered)).sum()))
            rows.append(row)
            if changes==0:break
        if key=='active':union=seen.clone()
        info=dict(scan=n,arm=key,rounds=i+1,initial=int(initial.sum()),triggered=int(seen.sum()),
             remaining=int(bad(rendered).sum()),changed=int((abs(proposal-cur)>.001).sum()),
             distance=float(abs(proposal-cur).mean()),inside=float(abs(cur[gate]).mean()),
             outside=float(abs(cur[~gate]).mean()),move=float(abs(cur).mean()),seconds=time.monotonic()-now)
        snap.append(info)
        output32(n,d,w,key,x+.001*cur,files,states,color=color)
        assert digest(g)==states[key]['digest']
        archive(d,files,key+'_scope',receiver=arr(seen),initial=arr(initial),residual=arr(bad(rendered)),delta=arr(cur))
        table(d/'history.csv',rows);table(d/'fit.csv',snap)
        print('UPDATE',n,key,info,flush=True)
    finish(n,stage,d,files,__file__,inputs=source,source=q['source'],parent=q['parent'],correspondence=field,initial=q['initial'],
        states=states,arms=['raw',arm]+keys,src=src,digest=h0,steps=q['steps'],ptx=engine.hash,
        forced_limit=4,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',choices=CASES,default=CASES);a=p.parse_args()
    for n in a.scan:select32(n,a.out,a.src,a.arms)
