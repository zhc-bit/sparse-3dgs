"""R55A: validated adjoints for fixed source geometry. Reproduce the measured MSA
and R54C position states. Check the untruncated linear response identity and
its absolute bound. Freeze influence partitions on all scenes before evaluation.
"""
import sys,gc,torch
from pathlib import Path
from experiments import r33_refit as F
import r54_aperture as W,r54_small as G,r52_ms_rays as Y
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN,save
from r52_ms_rays import S,X,eng
P=sha(Path(__file__).resolve());OUT=J/'reports/55Influence'/P[:12]
ROOT='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
TAGS=['Fine','Count']
def stencil(w,z):
    return [(i,g) for i,g,_ in F.coeff32(T(w['rgb']).permute(0,3,1,2)/255.,z,1,False)]
def solve(edge,m,b,eps=3e-10):
    # Multiple independent right hand sides with the same geometry.
    d=.004+m.double();diag=d.clone()
    weights=[]
    for j,g in edge:
        assert j in (1,2) and g.min()>=0
        p=1.5*g.double();diag+=p+p.roll(-1,j);weights.append((j+1,p))
    def op(x):
        q=x*d
        for j,p in weights:
            t=p*(x-x.roll(1,j));q+=t-t.roll(-1,j)
        return q
    def dot(x,y):return (x*y).sum((1,2,3),keepdim=True)
    b=b.double();assert b.ndim==4
    x=torch.zeros_like(b);r=b.clone();u=r/diag;t=u.clone();zr=dot(u,r)
    ref=dot(b,b).clamp_min(1e-25)
    for step in range(1,769):
        g=op(t);alpha=zr/dot(g,t).clamp_min(1e-70)
        x+=alpha*t;r-=alpha*g;u=r/diag;prev=zr;zr=dot(u,r)
        t=u+t*(zr/prev.clamp_min(1e-70))
        if step%32==0:
            err=b-op(x);res=(dot(err,err)/ref).sqrt().max().item()
            if res<eps:break
    assert res<eps and x.isfinite().all(),(res,step)
    return x,res,step
def choose(mask,metric):
    target=torch.zeros_like(mask)
    for i in range(3):
        ix=mask[i].flatten().nonzero().flatten()
        rank=torch.argsort(metric[i].flatten()[ix],descending=True,stable=True)
        target[i].view(-1)[ix[rank[:len(ix)//2]]]=True
    return target
def predict(n,p,req):
    if (p/'verified.json').exists():R.verify(p,req);return
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h);z=T(u['z'])
    b=load(src/'stereo-U70'/'measurement.npz')
    m=T(b['valid']).bool();d=T(b['d'])
    stage=J/'results/R54C';scan=stage/f'scan{n}'
    meta=read(scan/'sealed.json',read(stage/'dev-sealed.json',ROOT)[str(n)])
    proof=read(R.match(scan/'solver.json',meta['tables']['solver.json']))
    obs=G.compare(n,*W.aperture(trip,w,u,b))[0];lab=Y.labels(n,w)
    edge=stencil(w,z)
    def check(y,q,dd):
        act=F.solve_chart(0,w,u,dd,q.float(),False,[])[0]
        assert torch.equal(z+.001*act,y)
        return act.double()
    actual0=check(T(v['z']),m,d)
    base,e0,steps0=solve(edge,m,(m*d)[None]);base=base[0]
    store=dict(z=z,base=base,initial=actual0)
    rows=[];checks=[]
    for tag in TAGS:
        q=obs[tag]['cycle_valid'];dd=obs[tag]['cycle'];a=q&~m
        assert torch.equal(dd[m],d[m]) and not (m&~q).any()
        assert proof[tag]['support']==k.rawsha(k.arr(q)) and proof[tag]['depth']==k.rawsha(k.arr(dd))
        f=tag+'-state.npz'
        actual=check(T(load(R.match(scan/f,meta['tables'][f]))['z']),q,dd)
        reg=dict(weak=lab['weak']&~q,trusted=lab['reliable'],empty=~q,all=torch.ones_like(q))
        impulse=a*(dd.double()-base)
        answers,err,st=solve(edge,q,torch.stack([(dd*q).double(),impulse]+[x.double() for x in reg.values()]))
        final,delta=answers[:2];vmap=dict(zip(reg,answers[2:]))
        eq=abs(final-base-delta).max().item();assert eq<1e-5,eq
        for name,g in reg.items():
            vv=vmap[name]
            lhs=delta[g].sum().item();rhs=(impulse*vv).sum().item()
            bound=(impulse.abs()*vv).sum().item();observed=delta[g].abs().sum().item()
            defect=abs(lhs-rhs)/max(bound,1.)
            assert vv.min()>=-1.e-6 and defect<1e-6 and observed<=bound*1.000001+1.e-6,(vv.min(),defect,observed,bound)
            checks.append(dict(scan=n,tag=tag,part=name,n=int(g.sum()),residual=max(e0,err),steps=max(steps0,st),eq=eq,
                lhs=lhs,rhs=rhs,defect=defect,upper=bound,observed=observed,ratio=observed/bound,
                minv=vv.min().item(),clipped=int((final.abs()>12).sum()),real_err=(actual-final.clamp(-12,12)).abs().mean().item(),
                shift_err=((actual-actual0)-delta).abs().mean().item(),single=(actual0-base.clamp(-12,12)).abs().mean().item()))
        rng=torch.Generator(device=a.device).manual_seed(550001+n)
        scores=dict(reach=vmap['weak'],local=impulse.abs(),random=torch.rand(a.shape,device=a.device,generator=rng),
                    product=vmap['weak']*impulse.abs())
        cuts={key:choose(a,s) for key,s in scores.items()}
        upper={key:float((impulse.abs()*t).sum()) for key,t in vmap.items()}
        # Split only the forcing term. All partitions retain the same H1.
        parts,er,ss=solve(edge,q,torch.stack([x*impulse for x in cuts.values()]))
        store[tag+'final']=final
        for role,g in reg.items():store[tag+role]=g
        for (key,take),part in zip(cuts.items(),parts):
            assert torch.equal(take.sum((1,2)),a.sum((1,2))//2)
            store[tag+key]=part;store[tag+key+'cut']=take
            for mode,mask in [('high',take),('low',a&~take)]:
                response=part if mode=='high' else delta-part
                q0=dict(scan=n,tag=tag,policy=key,half=mode,n=int(mask.sum()),solver=er,steps=ss,
                        local=float(impulse[mask].abs().mean()),innov=float(impulse[mask].abs().sum()/impulse.abs().sum()))
                for name,g in reg.items():
                    vv=vmap[name];bound=float((impulse[mask].abs()*vv[mask]).sum())
                    signed=float((impulse[mask]*vv[mask]).sum())
                    mass=float(response[g].abs().sum())
                    assert abs(float(response[g].sum())-signed)<1e-6*(1.+bound) and mass<bound*1.000001+1e-6
                    q0[name]=100.*bound/upper[name];q0[name+'_mae']=float(response[g].abs().mean())
                rows.append(q0)
        print('PREDICT',n,tag,eq,st,err,flush=True)
    R.table(p/'bounds.csv',checks);R.table(p/'impact.csv',rows)
    save(p/'predictions.npz',**{key:k.arr(x) for key,x in store.items()})
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
def assess(n,p,d,req):
    R.verify(p,req);lock=sha(p/'verified.json')
    h=dict(program=P,lock=lock,mode='fixed matrix, equal count, ideal axial response only')
    if (d/'verified.json').exists():R.verify(d,h);return
    a=load(p/'predictions.npz');w=B.inputs(n)[1]
    truth=T(X.profiles(n,w)[0],torch.float64);valid=truth>0
    read64=lambda key:T(a[key],torch.float64)
    base=read64('base');z=read64('z')*1000.+base
    err=lambda dx:(z+dx-truth).abs().clamp_max(20)
    e0=err(0.);rows=[]
    for tag in TAGS:
        total=read64(tag+'final')-base
        for name in ['reach','local','random','product']:
            hi=read64(tag+name);lo=total-hi
            for key in ['weak','trusted','empty','all']:
                g=T(a[tag+key]).bool()&valid
                for i in range(3):
                    mean=lambda x:float(x[i][g[i]].mean())
                    diff=lambda x:e0-err(x)
                    v=mean(diff(total));x=mean(diff(hi));y=mean(diff(lo))
                    rows.append(dict(scan=n,tag=tag,source=i,part=key,policy=name,valid=int(g[i].sum()),
                        gain=v,hi=x,lo=y,contrast=x-y,shap_hi=(v+x-y)/2,shap_lo=(v+y-x)/2,
                        mag_hi=mean(hi.abs()),mag_lo=mean(lo.abs()),
                        good=100.*mean((diff(hi)>0.01).double()),bad=100.*mean((diff(hi)<-.01).double())))
    R.table(d/'effects.csv',rows);R.seal(d,h,B.allfiles(d));R.verify(d,h)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2)
    read(A.ROOT/'dev-sealed.json',PIN);locks={};spec={}
    for n in S.DEV:
        p=OUT/f'pred{n}';req=dict(code=P,root=ROOT,scan=n,base=PIN,reader=Y.PROG,span=W.P,fine=G.P)
        predict(n,p,req);locks[str(n)]=sha(p/'verified.json');spec[n]=req
        gc.collect();torch.cuda.empty_cache()
    R.put(OUT/'predictions-sealed.json',locks)
    print('FROZEN',sha(OUT/'predictions-sealed.json'),flush=True)
    rows=[];bounds=[];impacts=[]
    for n in S.DEV:
        p=OUT/f'pred{n}';d=OUT/f'audit{n}';R.match(p/'verified.json',locks[str(n)])
        assess(n,p,d,spec[n])
        rows+=S.A.table(d/'effects.csv');bounds+=S.A.table(p/'bounds.csv');impacts+=S.A.table(p/'impact.csv')
        gc.collect();torch.cuda.empty_cache()
    fields='gain hi lo contrast shap_hi shap_lo mag_hi mag_lo good bad'.split()
    by=S.summaries(rows,['scan','tag','policy','part'],fields)
    avg=S.summaries(by,['tag','policy','part'],fields)
    high=S.summaries([x for x in impacts if x['half']=='high'],['tag','policy'],'innov weak trusted empty all weak_mae trusted_mae'.split())
    dst=OUT/'summary'
    for a in avg:a['wins']=sum(b['contrast']>0. for b in by if all(b[l]==a[l] for l in ('tag','part','policy')))
    S.compact(dst/'short','reach','tag policy innov weak trusted empty all weak_mae trusted_mae'.split(),high)
    S.compact(dst/'short','effect','tag policy part gain hi lo contrast wins mag_hi mag_lo'.split(),[r for r in avg if r['part'] in ('weak','trusted','all')],7)
    limits={}
    for key in ['residual','steps','eq','defect','minv','ratio','clipped','real_err','single','shift_err']:
        v=[float(r[key]) for r in bounds];limits[key]=[min(v),max(v)]
    print('LIMITS',limits,flush=True)
    R.put(OUT/'limits.json',limits)
    S.record(dst,dict(program=P,predictions=locks,limits=sha(OUT/'limits.json'),metric='equal views and scenes. Fixed-matrix forcing decomposition. Not a rerun with deleted anchors.'),dict(by=by,avg=avg,high=high))
if __name__=='__main__':main()
