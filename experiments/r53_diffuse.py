"""Development replay for changes downstream of the U70 proposal.
R53D. Graph conductivity from local real-image consistency versus a
neighbouring solver estimate. Mask, target and number of measurements fixed.
"""
import sys,gc,torch
from pathlib import Path
from unittest.mock import patch
from experiments import r33_refit as F
from r53_build import A,B,R,T,k,J,load,save,sha,read,parent,size,PIN
P=sha(Path(__file__).resolve());TAGS=['Barrier','Global','Direct']
def edges(rgb,z,valid,real,local,smooth):
    src=F.coeff32(rgb,z,1,False);adaptive=[];control=[];diag=[]
    for ax,g,_ in src:
        pred=smooth.roll(1,ax);obs=local.roll(1,ax)
        a=torch.where(valid,(local-pred).abs(),0.)
        b=torch.where(valid.roll(1,ax),(obs-smooth).abs(),0.)
        change=(1.+(torch.maximum(a,b)/2.5).square()).reciprocal()
        assert torch.isfinite(change).all() and (change>0).all() and (change<=1).all()
        assert torch.equal(change[~valid&~valid.roll(1,ax)],torch.ones_like(change[~valid&~valid.roll(1,ax)]))
        h=g*change
        scale=h.double().sum((1,2),keepdim=True)/g.double().sum((1,2),keepdim=True)
        c=g*scale.float()
        assert float(((c-h).double().sum((1,2)).abs()/g.double().sum((1,2))).max())<1.e-6
        for col,q in [(adaptive,h),(control,c)]:col.append((ax,q,q.roll(-1,ax)))
        diag.append(dict(ax=ax,weight=float(scale.mean()),half=int(((g>0)&(change<.5)).sum()),real=int(real.sum())))
    return adaptive,control,diag
def solve(w,u,d,m,gs=None):
    tr=[];fn=lambda:F.solve_chart(0,w,u,d,m.float(),False,tr)[0]
    if gs is None:a=fn()
    else:
        with patch.object(F,'coeff32',lambda *args:gs):a=fn()
    return a,tr
def method(n,trip,w,src,u,v,b):
    z=T(u['z']);d=T(b['d']);m=T(b['valid']).bool();h=T(v['z'])
    y,trace=solve(w,u,d,m)
    assert torch.equal(z+.001*y,h)
    prior=A.P.evidence(n,w);r=prior['active']
    mm=1000.*(T(w['center'])-z)
    ref=mm+prior['ref'].mean(1)
    local=torch.where(m,d,ref)
    a,c,diag=edges(T(w['rgb']).permute(0,3,1,2)/255.,z,m|r,m,local,y)
    out={}
    for tag,g in zip(TAGS,[a,c,None]):
        if g is None:step=torch.where(m,d/1.004,0.).clamp(-12,12);tr=[]
        else:step,tr=solve(w,u,d,m,g)
        data=dict(v,z=k.arr(z+.001*step))
        info=dict(step=float(step.abs().mean()),change=float(abs(y-step).mean()),
                  trusted=float(abs(y-step)[r].mean()),weak_noread=float(abs(y-step)[~r&~m].mean()),
                  iterations=len(tr),weight1=diag[0]['weight'],weight2=diag[1]['weight'])
        assert data['target'] is v['target'] and data['mask'] is v['mask']
        out[tag]=(data,info)
    return out,dict(baseline=trace,edges=diag,reliable=int(r.sum()),reads=int(m.sum()))
def scene(n,root,guard,names,maker,cap):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    d=root/f'scan{n}';req=dict(scan=n,program=P,protocol=guard,front=h,parent=sha(src/'sealed.json'),seed=601)
    if (d/'sealed.json').exists():
        q=read(d/'sealed.json');assert q['request']==req and set(q['cells'])==set(names)
        for t in names:
            p=d/t;R.match(p/'verified.json',q['cells'][t]);R.verify(p)
        for s,a in q['tables'].items():R.match(d/s,a)
        return
    R.put(d/'request.json',req)
    b=load(src/'stereo-U70'/'measurement.npz')
    start=A.N.sync();values,trace=maker(n,trip,w,src,u,v,b);t0=A.N.sync()-start
    assert list(values)==names
    R.put(d/'solver.json',trace);rows=[];cells={};files=['solver.json','details.csv']
    for tag,(data,info) in values.items():
        gc.collect();torch.cuda.empty_cache()
        assert size(root)<cap and torch.isfinite(T(data['z'])).all() and T(data['z']).min()>.01
        p=d/(tag+'-state.npz')
        if not p.is_file():save(p,**data)
        assert B.sig(load(p))==B.sig(data);files.append(p.name)
        proof=B.field(trip,w,data,d/tag,dict(req,tag=tag,measure=sha(p)))
        cells[tag]=sha(d/tag/'verified.json')
        rows.append(dict(scan=n,tag=tag,**info,preparation_all_s=t0,field_s=proof['time']['field'],mesh_s=proof['time']['mesh'],peak=proof['peak']))
        print('FIELD',n,tag,info,round(t0,4),size(root),flush=True)
    R.table(d/'details.csv',rows)
    R.put(d/'sealed.json',dict(request=req,cells=cells,tables={x:sha(d/x) for x in files}))
@torch.no_grad()
def build(name,program,tags,maker,policy,log,cap):
    before=int((J/f'logs/{log}.log').read_text().split()[0])
    assert before+cap+560000000<=1024000000000 and (J/f'logs/{log}.rc').read_text().strip()=='0'
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    root=J/'results'/name;p=root/'dev.json'
    R.put(p,dict(program=program,implementation=P,base=PIN,tags=tags,scenes=list(A.DEV),backend=B.PROGRAM,
          allocation=cap,prior=before,rule=policy,delta_mm=.005,compare=['U70','C'],seed=601,eval_seed=23))
    for n in A.DEV:
        scene(n,root,sha(p),tags,maker,cap)
        gc.collect();torch.cuda.empty_cache()
    x=root/'dev-sealed.json';R.put(x,{str(n):sha(root/f'scan{n}/sealed.json') for n in A.DEV})
    assert size(root)<cap
    print('SEALED',name,len(tags)*len(A.DEV),sha(x),size(root),flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R53D',P,TAGS,method,'Keep U70, real-image reads and T. Dampen only inconsistent graph edges. Match per source-axis sum of weights. Direct drops propagation.', '53limitD',2000000000)
