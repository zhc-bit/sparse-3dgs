"""43G1: choose an integer band before fitting. All geometry and two-scale adjoints are common.
Four development scenes only. No access to targets in any action of this program.
"""
from pathlib import Path
from unittest.mock import patch
import argparse,gc,hashlib,math,time
import numpy as np,torch
from . import r46_default as K,r43_color as C,r44_real as R
from .r43_color import rec,sh,la,opt
DEV=(24,37,40,106)
ARMS=('SH0','SH1','SH2','SH3','Spectrum','Shuffle')
TOL=.05
def root(tag):
    assert tag.isalnum() and tuple(rec.DEV)==DEV
    return rec.checked(rec.base(46)/'results/43G-order'/tag)
def signature(*more):
    return K.G.protocol(__file__,K.__file__,C.__file__,C.eq.__file__,C.light.__file__,C.mix.__file__,
                      C.optical.__file__,C.old.__file__,opt.__file__,la.__file__,*more)
def width(degrees):return (degrees.long()+1).square()-1
def counts(x):return torch.bincount(x.long(),minlength=4).cpu().tolist()
def allocation(d,v,bar,n):
    h=[v.new_zeros(len(d),dtype=torch.float64)]
    for L in (1,2,3):
        a=la.prepare(d,v,L,bar1=bar)
        h.append(a['eff']);del a
    df=torch.stack(h,dim=1);support=(v>0).sum(1)
    assert torch.isfinite(df).all() and (df[:,1:]-df[:,:-1]).min()>-1.e-6 and df.max()<2.0001
    chosen=((df[:,-1:]-df)>TOL).sum(1)
    assert chosen.max()<=3 and not (chosen[support<2]>0).any()
    rng=np.random.default_rng(43600+n);perm=np.arange(len(d))
    for i in range(4):
        ix=sh.numpy((support==i).nonzero().flatten())
        perm[ix]=rng.permutation(ix)
    alt=chosen[torch.as_tensor(perm,device=v.device)]
    spec=dict(Spectrum=chosen,Shuffle=alt)
    for i in range(4):assert counts(alt[support==i])==counts(chosen[support==i])
    rows=[]
    for name in ARMS:
        pick=spec[name] if name in spec else chosen.new_full(chosen.shape,int(name[-1]))
        sel=df.gather(1,pick[:,None])[:,0]
        for k in (-1,0,1,2,3):
            mask=(support==k) if k>=0 else (support>=0)
            cnt=counts(pick[mask])
            rows.append(dict(arm=name,support=k,n=sum(cnt),L0=cnt[0],L1=cnt[1],L2=cnt[2],L3=cnt[3],
                 angular=float(sel[mask].sum()),total3=float(df[mask,3].sum()),
                 difference=float((df[mask,3]-sel[mask]).sum())))
    return spec,rows
def mixed(d,v,bar,L,lam):
    # Full design with exactly zeroed upper bands. Apply the same 3-by-3 dual solve
    # as for uniform SH3; no data force or initial value exists beyond the mask.
    assert L.shape==(len(d),) and L.min()>=0 and L.max()<=3
    reg=la.penalty(d.double()[:1],3,lam)
    parts=[]
    for j in range(0,len(d),32768):
        s=slice(j,j+32768)
        x=sh.design(d[s],3);mu=la.center(x.double(),v[s].double()).to(x);mu[:,:3]=bar[s]
        u=x-mu[:,None]
        use=torch.arange(15,device=d.device)[None,:]<width(L[s])[:,None]
        u*=use[:,None]
        D,H,eig,eff,err=la.block(u.double(),v[s].double(),reg)
        parts.append((u,mu,D.to(d),H.to(d),eig,eff,err))
    u,mu,D,H,eig,eff=[torch.cat(g) for g in list(zip(*parts))[:6]]
    check=torch.stack([g[-1] for g in parts]).amax(0)
    assert torch.isfinite(check).all() and check.max()<5.e-5
    return dict(U=u,origin=mu,D=D,H=H,reg=reg.to(d),v=v,eig=eig,eff=eff,check=check)
def uniform(label):return int(label[-1]) if label.startswith('SH') else None
def pieces(a,order,label):
    base=sh.fold(a);dc=sh.numpy(base['color']);coeff=sh.numpy(base['coeff']);idx=sh.numpy(order).astype('u1')
    assert dc.dtype==coeff.dtype==np.float32 and len(idx)==len(dc)
    assert np.isfinite(dc).all() and np.isfinite(coeff).all()
    if uniform(label) is None:yield idx
    else:assert np.all(idx==uniform(label))
    for L in range(4):
        sel=np.flatnonzero(idx==L)
        if not len(sel):continue
        m=sh.width(L);assert not np.count_nonzero(coeff[sel,m:])
        yield np.concatenate((dc[sel,None,:],coeff[sel,:m]),1).astype('<f4',copy=False)
def write(f,a,order,label):
    count=0
    with rec.produce(f) as stream:
        for chunk in pieces(a,order,label):
            data=chunk.tobytes();stream.write(data);count+=len(data)
    assert count==f.stat().st_size==12*int((width(order)+1).sum())+(len(order) if uniform(label) is None else 0)
    return count
def read(f,n,label,device='cuda'):
    assert label in ARMS
    with rec.checked(f).open('rb') as fp:
        if uniform(label) is None:idx=np.fromfile(fp,dtype='u1',count=n)
        else:idx=np.full(n,uniform(label),dtype='u1')
        assert len(idx)==n and idx.max()<=3
        k=3 if uniform(label) is None else uniform(label)
        buf=np.zeros((n,1+sh.width(k),3),np.float32)
        for L in range(4):
            sel=np.flatnonzero(idx==L);m=(1+L)**2
            if not len(sel):continue
            b=np.fromfile(fp,dtype='<f4',count=len(sel)*m*3)
            buf[sel,:m]=b.reshape(len(sel),m,3)
        assert not fp.read(1) and np.isfinite(buf).all()
    raw=torch.from_numpy(buf).to(device=device)
    a=dict(color=raw[:,0].contiguous(),coeff=raw[:,1:].contiguous(),origin=raw.new_zeros((n,sh.width(k))))
    return a,torch.from_numpy(idx).to(device).long()
def test():
    torch.manual_seed(465);N=1200
    d=torch.nn.functional.normalize(torch.randn(N,3,3,dtype=torch.double),dim=2)
    d[9]=d[5,:1];v=torch.rand(N,3,dtype=torch.double)
    v[:120,1:]=0;v[:50]=0
    b=la.center(d,v);s,rows=allocation(d,v,b,24)
    sample=torch.arange(N)%4
    u=mixed(d,v,b,sample,.035)
    y=torch.randn_like(d);r=torch.randn_like(d)*v[:,:,None]
    pred,h=la.advance(u,y,r);c=la.recover(u,h)
    err=float((u['U']@c-pred).abs().max())
    for L in range(4):
        sel=sample==L;w=sh.width(L)
        assert torch.count_nonzero(c[sel,w:])==0
        if L:
            x=la.prepare(d[sel],v[sel],L,bar1=b[sel])
            p,t=la.advance(x,y[sel],r[sel]);z=la.recover(x,t)
            A=torch.diag(la.penalty(d,L))+x['U'].transpose(1,2)@(v[sel,:,None]*x['U'])
            ref=torch.linalg.solve(A,x['U'].transpose(1,2)@h[sel])
            err=max(err,float((z-ref).abs().max()),float((p-pred[sel]).abs().max()),
                float((c[sel,:w]-z).abs().max()))
    assert err<1.e-8
    print('DEG_UNIT',N,counts(s['Spectrum']),err,flush=True)
def compute(s,name,pick,d,goal):
    t=R.now();torch.cuda.reset_peak_memory_stats();report={}
    def saver(step,photo,chosen,row,mapping,arrays):
        assert step==K.STEPS and len(photo['color'])==len(pick)
        p=d/'angular.bin';size=write(p,photo,pick,name)
        q,k=read(p,len(pick),name);assert torch.equal(k,pick)
        centered=sh.fold(photo)
        assert all(torch.equal(q[field],centered[field]) for field in sh.COLOR)
        worst=max(float((sh.raw(q,v['d'])-sh.raw(photo,v['d'])).abs().max()) for v in s.s[0][:3])
        assert worst<1.e-5
        _,im=opt.metrics(s.s[0],C.op,q,s.c0,.035,.035,step)
        rec.table(d/'reloaded.csv',im)
        report.update(bytes=size,order=counts(k),reload=worst,fit=row['fit'],step=step,
             source_psnr=float(np.mean([r['psnr'] for r in im if r['size']=='full'])))
    def cut(S,mapping,c0,L,lam,legacy,preconditioner):
        assert L==3 and lam==.035 and not legacy
        a=mixed(*mapping,S[2],pick,lam)
        return a['origin'],None,a,float(a['check'][0])
    if uniform(name) is None:
        with patch.object(opt,'precondition',cut):
            trace,imgs,diag=opt.run('SH3',s.s,s.c0,C.op,saver,steps=(K.STEPS,))
    else:trace,imgs,diag=opt.run(name,s.s,s.c0,C.op,saver,steps=(K.STEPS,))
    assert abs(diag['sum_angular']-goal)<max(.001,1.e-7*goal)
    for line in trace:line['variant']=name
    for file,tab in [('trace',trace),('raw',imgs),('diag',[diag])]:rec.table(d/(file+'.csv'),tab)
    return dict(**report,elapsed=R.now()-t,peak=torch.cuda.max_memory_allocated(),angular=goal)
def inputs(n):
    d,q=rec.parent(n,K.NATIVE)
    return dict(n=n,config=K.profile(),parent=rec.sha(d/'complete.json'),geometry=q['field']['sha'],
       step=K.STEPS,tolerance=TOL,shuffle=43600+n,order=list(ARMS),**signature())
@torch.no_grad()
def fit(n,t):
    assert n in DEV
    d=root(t)/f'scan{n}';s=C.setup(n,K.NATIVE)
    assert len(s.c0)==1016064 and s.inputs['base_file']==inputs(n)['geometry']
    picks,rows=allocation(*s.pairs,s.s[2],n)
    req=dict(**inputs(n),tag=t,signals=s.inputs)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);rec.table(d/'choice.csv',rows)
    files=[d/'request.json',d/'choice.csv'];records=[]
    for name in ARMS:
        pick=picks[name] if name in picks else torch.full_like(picks['Spectrum'],uniform(name))
        goal,=[x['angular'] for x in rows if x['arm']==name and x['support']==-1]
        r=d/name;sub=dict(**req,arm=name,choice=C.hash_tensor(pick))
        if not (r/'verified.json').exists():
            result=compute(s,name,pick,r,goal)
            rec.seal(r,sub,[r/k for k in ['angular.bin','diag.csv','trace.csv','raw.csv','reloaded.csv']],summary=result)
        m=rec.verify(r,sub)['summary'];assert m['order']==counts(pick)
        files.append(r/'verified.json');records.append(dict(arm=name,**m))
        gc.collect();torch.cuda.empty_cache()
        print('DEG_FIT',n,name,m['bytes'],m['order'],round(m['source_psnr'],6),flush=True)
    rec.seal(d,req,files,records=records)
def lock(t):
    seals={};rows=[]
    for n in DEV:
        d=root(t)/f'scan{n}';q=rec.verify(d)
        expected=inputs(n)
        assert all(q['request'][k]==v for k,v in expected.items()) and q['request']['tag']==t
        for name in ARMS:
            v=rec.verify(d/name)
            assert v['request']['arm']==name and v['request']['geometry']==expected['geometry']
            r=v['summary'];assert r['step']==K.STEPS and sum(r['order'])==1016064
            rows.append(dict(scan=n,arm=name,**r))
        seals[str(n)]=rec.sha(d/'verified.json')
    path=root(t)/'sealed'
    req=dict(tag=t,pins=seals,arms=list(ARMS),**signature())
    rec.table(path/'fit.csv',rows);rec.seal(path,req,[path/'fit.csv'])
    rec.verify(path,req);print('DEG_LOCK',rec.sha(path/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['test','fit','lock'])
    p.add_argument('--scan',type=int,nargs='+',choices=DEV,default=list(DEV));p.add_argument('--tag',default='order1')
    a=p.parse_args();assert __debug__
    if a.action=='test':
        test()
        for n in DEV:print('DEG_PARENT',n,inputs(n)['geometry'],flush=True)
    elif a.action=='lock':lock(a.tag)
    else:
        R.setup()
        for n in a.scan:fit(n,a.tag);gc.collect();torch.cuda.empty_cache()
