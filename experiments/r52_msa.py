"""Separate, source-only grid ablation on the four old development scenes.
R52 stays frozen. No target loading or scoring is implemented here.
"""
import sys,os,gc
from pathlib import Path
import torch,numpy as np
from torch.nn import functional as F
import r50_half as H,r50_project as P,r48_factor as B
from r48_front import R,J,sha,read,init,load,save,k,D,N,sets,PIN
ROOT=J/'results/MSA'
HERE=Path(__file__).resolve()
VERSION=sha(HERE)
T=k.T
DEV=(24,37,40,106)
C=(16,21);X=(32,42);Y=(63,84)
SIZES=dict(C=[C],U70=[C],F32=[X],F63=[Y],B32=[C,X],B63=[C,Y])
TAGS=list(SIZES)
def spec():
    assert tuple(sets['dev'])==DEV and __debug__
    return dict(version=VERSION,base=PIN,scans=list(DEV),tags=TAGS,sizes={a:[list(u) for u in b] for a,b in SIZES.items()},
        plan='https://chatgpt.com/space/page_6847e70ff728819199a3f458aa989e47',
        measured=B.PROGRAM,controller=H.VERSION,observer=P.VERSION,parent=sha(B.BASE/'dev-sealed.json'),
        identity=D.identity(),seed=601,steps=[180,49,48,24],horizon=180,align_corners=False,
        bilateral='mean of upsampled coarse and fine logits before tanh. Mean of the two grid regularizers. All gates one.',
        U70='Multiply the final bounded motion of C by 0.70, same bounds. Recompute the entire read, solve, opacity, SH, mesh.',
        protection='50P source-only masks for reporting only; active, weak (support<2 and max parallax>=1 pixel), rest',
        projection='uniform working-pixel L2. Project upsampled fine logits into the column space of 16x21 bilinear synthesis by separable QR.',
        isolation='Only the four historical development scenes. No unseen cameras, external benchmarks, baseline retraining or completion.',
        evaluation='Only after all 24 prediction seals; fixed23; 25 held views per scene. Seed 520023, 10000 paired resamples.',
        closed=sha(J/'results/52/build/closed.json'))
def up(x):
    return F.interpolate(x,size=(504,672),mode='bilinear',align_corners=False)
def mixed(xs):
    assert 1<=len(xs)<=2
    return xs[0] if len(xs)==1 else (xs[0]+xs[1])*.5
def raw(m,grids):
    lin=mixed([up(g) for g in grids])
    return (m.modes*lin.tanh()).sum(1)*.5
def state_of(m,gs,paint):
    d=raw(m,gs)
    c0=up(paint).tanh().permute(0,2,3,1)*.12
    col=(m.rgb+c0).clamp(0,1)
    pen=.00012*d.abs().mean()+.00025*mixed([H.F22.reg(x) for x in gs])
    pen=pen+.02*c0.abs().mean()+.00025*H.F22.reg(paint)
    return d.clamp(*m.bound),col,pen
def controller(m,tag):
    assert tag!='U70' and tuple(m.size)==(504,672)
    if tag=='C':
        ctx=H.controller(m)
        return ctx,[ctx[2]]
    gs=[torch.zeros((3,3,*shape),device='cuda',requires_grad=True) for shape in SIZES[tag]]
    paint=torch.zeros((3,3,126,168),device='cuda',requires_grad=True)
    pars=[dict(params=[q],lr=.045) for q in [*gs,paint]]
    def state():return state_of(m,gs,paint)
    return (state,pars,gs[0],paint,torch.optim.Adam(pars,lr=.045,eps=1.e-8)),gs
@torch.no_grad()
def project(gs):
    def orth(n,r):
        op=F.interpolate(torch.eye(n,device='cuda',dtype=torch.float64)[None],size=r,mode='linear',align_corners=False)[0].T
        q=torch.linalg.qr(op,mode='reduced')[0]
        assert float((q.T@q-torch.eye(n,device=q.device,dtype=q.dtype)).abs().max())<1.e-8
        return q
    h,w=orth(16,504),orth(21,672)
    fine=up(gs[-1]).double();norm=lambda x:x.square().sum()
    low=h.T@fine@w
    share=float(norm(low)/norm(fine))
    assert 0<=share<=1.+1.e-8
    if gs[-1].shape[-1]==21:assert share>.999999
    angle=None;cancel=None
    if len(gs)==2:
        coarse=up(gs[0]).double()
        angle=float((coarse*fine).sum()/(norm(coarse)*norm(fine)).sqrt())
        cancel=float(norm(coarse+fine)/(norm(coarse)+norm(fine)))
    return dict(low_fraction=share,cosine=angle,combined_energy=cancel,logit_rms=float(fine.square().mean().sqrt()))
def motion(n,w,tag,d,req):
    ident=dict(req,tag=tag)
    src=d.parent/'move-C'
    if tag=='U70':ident.update(parent=sha(src/'verified.json'))
    if (d/'verified.json').exists():
        v=R.verify(d,ident);return load(d/'motion.npz'),v
    R.put(d/'request.json',ident)
    if tag=='U70':
        v=R.verify(src,dict(req,tag='C'))
        x=T(load(src/'motion.npz')['delta'])
        start=N.sync()
        dx=(x*.70).clamp(T(w['low']),T(w['high']))
        assert torch.equal(dx,x*.70)
        stats=dict(v['metrics'],shrink_s=N.sync()-start,trajectory='C',clipped=0)
    else:
        torch.cuda.reset_peak_memory_stats()
        start=N.sync();m=H.model(w);ctx,gs=controller(m,tag);now=N.sync()
        dx,rows,trace=H.train(m,ctx,0,180,180,tag)
        end=N.sync();peak=int(torch.cuda.max_memory_allocated())
        with torch.no_grad():
            output=ctx[0]();y=state_of(m,gs,ctx[3])
            for x,z in zip(output,y):torch.testing.assert_close(x,z,rtol=1.e-6,atol=1.e-6)
            assert torch.equal(dx,output[0]) and torch.equal(m.z,T(w['center']))
            assert len(rows)==30 and len(trace)==15
            assert all(int(ctx[-1].state[p]['step'])==180 for p in [*gs,ctx[3]])
            assert ctx[3].numel()==190512
            vals=dict(paint=k.arr(ctx[3].detach()),**{f'g{i}':k.arr(g.detach()) for i,g in enumerate(gs)})
            final=[u for u in rows if u['step']==180 and not u['cross']]
            assert len(final)==3
            stats=dict(setup_s=now-start,train_s=end-now,shrink_s=0.,trajectory=tag,peak=peak,
                parameters=sum(x.numel() for x in gs),paint=ctx[3].numel(),paint_change=float((output[1]-m.rgb).abs().mean()),
                last_photo=float(np.mean([u['photo'] for u in final])),clipped=int(((raw(m,gs)-dx).abs()>.001).sum()),**project(gs))
        R.table(d/'training.csv',[dict(r,scan=n) for r in rows])
        R.table(d/'loss.csv',trace)
        save(d/'controls.npz',**vals)
    assert torch.isfinite(dx).all() and torch.equal(dx,dx.clamp(T(w['low']),T(w['high'])))
    data=dict(delta=k.arr(dx),z=k.arr(T(w['center'])+.001*dx))
    save(d/'motion.npz',**data)
    v=R.seal(d,ident,B.allfiles(d),metrics=stats,output=B.sig(data))
    R.verify(d,ident)
    print('MSA_MOVE',n,tag,stats['parameters'],stats['train_s'],stats['low_fraction'],flush=True)
    return data,v
@torch.no_grad()
def details(n,tag,z,w,info,a,data,sm):
    ref=T(w['center']);dx=T(a['delta'])
    rel=info['active'];weak=(info['support']<2)&(info['parallax']>=1.)
    touch=(abs(dx-T(w['low']))<1.e-5)|(abs(dx-T(w['high']))<1.e-5)
    valid=T(sm['valid']).bool();conf=T(sm['conflict']).bool()
    used=valid&~conf
    after=(T(data['z'])-ref)*1000.
    guard=lambda x:abs(x-x.clamp(info['low'],info['high']))>P.EPS
    g0,g1=guard(dx),guard(after)
    rows=[]
    for name,i in [('all',torch.ones_like(rel)),('reliable',rel),('weak',weak),('other',~(rel|weak))]:
        assert i.any()
        avg=lambda x:float(x[i].abs().double().mean())
        num=lambda x:int((x&i).sum())
        rows.append(dict(scan=n,tag=tag,region=name,n=int(i.sum()),moved=num(dx.abs()>.001),move=avg(dx),
            final=avg(after),solve=avg(after-dx),bound=num(touch),valid=num(valid),conflict=num(conf),accepted=num(used),
            violated=num(g0),final_violated=num(g1),opposed=num(((after-dx)*dx<0)&(dx.abs()>.001)&((after-dx).abs()>.001)),
            residual0=avg(dx-z)))
    assert sum(x['n'] for x in rows[1:])==rows[0]['n']==1016064
    return rows
def scene(n,sig):
    assert n in DEV
    trip,w,front=B.inputs(n);d=ROOT/f'scan{n}'
    ref=read(B.BASE/'dev-sealed.json')[str(n)]
    req=dict(program=VERSION,protocol=sig,scan=n,front=front,parent=ref,seed=601)
    if (d/'sealed.json').exists():
        v=read(d/'sealed.json');assert v['request']==req
        for folder,key in (('','cells'),('move-','moves'),('stereo-','stereo')):
            assert set(v[key])==set(TAGS)
            for a,h in v[key].items():
                x=d/(folder+a);R.match(x/'verified.json',h);R.verify(x)
        for t,h in v['tables'].items():R.match(d/t,h)
        return
    R.put(d/'request.json',req)
    info=P.evidence(n,w)
    src=B.BASE/f'scan{n}';parent=read(src/'sealed.json',ref)
    R.match(src/'proposal/verified.json',parent['proposal']);R.verify(src/'proposal')
    old=T(load(src/'proposal/Atlas/state.npz')['delta'])
    regs={key:k.arr(t) for key,t in dict(reliable=info['active'],weak=(info['support']<2)&(info['parallax']>=1.)).items()}
    save(d/'regions.npz',**regs)
    assert not np.any(regs['reliable']&regs['weak'])
    rows=[];splits=[];cells={};moves={};stereo={}
    for tag in TAGS:
        gc.collect();torch.cuda.empty_cache()
        m=d/('move-'+tag);a,v=motion(n,w,tag,m,req);moves[tag]=sha(m/'verified.json')
        assert v['output']==B.sig(a)
        gc.collect();torch.cuda.empty_cache()
        s=d/('stereo-'+tag)
        upd,u=B.snapshot(trip,w,a,s,dict(req,step=tag))
        stereo[tag]=sha(s/'verified.json')
        torch.cuda.empty_cache()
        t=B.field(trip,w,upd,d/tag,dict(req,tag=tag,motion=moves[tag],stereo=stereo[tag]))
        cells[tag]=sha(d/tag/'verified.json')
        with np.load(s/'measurement.npz',allow_pickle=False) as sm:
            r=details(n,tag,old,w,info,a,upd,sm)
        splits.extend(r)
        rows.append(dict(scan=n,tag=tag,**v['metrics'],measurement_s=u['measure_s'],solve_s=u['solve_s'],field_s=t['time']['field'],
            rebuild_s=t['time']['mesh'],field_peak=t['peak'],accepted=r[0]['accepted'],avg_move=r[0]['move'],bound=r[0]['bound']))
        print('MSA_FIELD',n,tag,*[round(x['move'],6) for x in r[:3]],r[0]['accepted'],cells[tag][:12],flush=True)
        del upd,a
    assert len(set(cells.values()))==6
    R.table(d/'motion.csv',rows);R.table(d/'regions.csv',splits)
    R.put(d/'sealed.json',dict(request=req,cells=cells,moves=moves,stereo=stereo,
        tables={a:sha(d/a) for a in ['motion.csv','regions.csv','regions.npz']}))
    print('MSA_SCENE',n,sha(d/'sealed.json'),flush=True)
def main():
    assert sys.argv[1:]==['build']
    init();k.precise();k.reset39()
    p=ROOT/'dev.json';R.put(p,spec())
    for n in DEV:
        scene(n,sha(p))
        gc.collect();torch.cuda.empty_cache()
    f=ROOT/'dev-sealed.json'
    R.put(f,{str(n):sha(ROOT/f'scan{n}/sealed.json') for n in DEV})
    print('MSA_SEALED',len(DEV)*len(TAGS),sha(f),flush=True)
if __name__=='__main__':main()
