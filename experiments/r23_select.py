"""23A2. Source-only ambiguity curves from calibrated depth sweeps.
No labels. Equal source information across the fixed and adaptive regularizers.
"""
from .r23_state import *
def load_pair(d,idx,a,b):
    f=f'v{a}_{b}.npz'
    with np.load(io.verified(d/f,idx['files'][f])) as x:
        np.testing.assert_array_equal(x['steps'],STEPS)
        return T(x['photo']),T(x['gap'])*.5,T(x['tex'])/1500.
def value(x,index):
    return torch.gather(x,0,index[None])[0]
def minimum(cost,support,cap=48.):
    t=T(STEPS)[:,None,None]
    x=torch.where(support&(t.abs()<=cap),cost,5.)
    val,idx=x.min(0);inside=(idx>0)&(idx<len(STEPS)-1)
    l=value(x,(idx-1).clamp_min(0));r=value(x,(idx+1).clamp_max(len(STEPS)-1))
    ok=(val<2.)
    curve=l+r-2*val
    dz=.5*(l-r)/curve.clamp_min(.0001)
    dz=torch.where(inside&ok&(l<2.)&(r<2.)&(curve>.0001),dz.clamp(-.5,.5),0.)
    z=1.5*((idx-32).float()+dz)
    z=torch.where(ok,z.clamp(-cap,cap),0.)
    alt,ii=torch.where((t-z).abs()>=6.,x,6.).min(0)
    best2=torch.where(alt<2.,1.5*(ii-32).float(),0.)
    return z,dict(first=z,second=best2,cost=val,margin=alt-val,curve=curve,improve=x[32]-val,idx=idx,valid=ok,alt=(alt<2.))
def proposals(P,G,TEX,spread):
    t=T(STEPS)[:,None,None]
    ok=P<255
    Q=torch.where(ok,P/254.,.65)
    possible=ok.any(0)
    both=ok.all(0)
    D={}
    D['one0'],_=minimum(Q[0],ok[0])
    D['one1'],_=minimum(Q[1],ok[1])
    D['vote'],_=minimum(Q.mean(0),both)
    D['broad'],_=minimum(Q.mean(0),possible)
    D['narrow'],_=minimum(Q.mean(0),possible,6.)
    D['uniform'],_=minimum(Q.mean(0)+.04*(t/6.)**2,possible)
    # Fixed weights from the unedited source position. No dropping the higher-cost partner after a move.
    start_weight=torch.sigmoid((12.-G[:,32])/3.)*torch.clamp(TEX[:,32]/.04,.25,1.)*ok[:,32]
    w=start_weight/(start_weight.sum(0,keepdim=True).clamp_min(1.e-6))
    good=(ok&(w[:,None]>.1)).any(0)&(start_weight.sum(0)>.04)
    conflict=.12*((G.abs()-12.)/12.).clamp(0,1)
    evidence=((Q+conflict)*w[:,None]).sum(0)
    D['vis'],raw=minimum(evidence,good)
    D['small'],_=minimum(evidence,good,6.)
    D['fixed'],fixed=minimum(evidence+.04*(t/6.)**2,good)
    width=(3.+.75*spread).clamp(3.,15.)
    D['adaptive'],a=minimum(evidence+.04*(t/width)**2,good)
    D['half']=.5*D['adaptive']
    D['shift']=D['adaptive'].roll((H//2,W//2),dims=(0,1))
    D['opposite']=-D['adaptive']
    agree=(D['one0']-D['one1']).abs()<3.
    agree&=(start_weight>.08).all(0)&(a['cost']<.35)&a['valid']
    D['agree']=torch.where(agree,D['adaptive'],0.)
    gate=a['valid']&(a['improve']>.02)&(a['margin']>.05)&(a['cost']<.30)
    D['decisive']=torch.where(gate,D['adaptive'],0.)
    # Save alternative modes also for future active selection, including ambiguity that did not pass the gate.
    book=dict(width=width,weight=start_weight,agree=agree,gate=gate)
    for tag,v in [('raw',raw),('regular',a)]:
        for k,y in v.items():book[tag+'_'+k]=y
    return D,book
def stats23(n,a,k,z):
    return dict(scan=n,view=a,arm=k,move=float(z.abs().mean()),over1=int((z.abs()>1.).sum()),
        over6=int((z.abs()>6.).sum()),over20=int((z.abs()>20.).sum()),early=int((z< -5.).sum()),late=int((z>5.).sum()))
def tests():
    q=T(STEPS)[:,None,None];x=(q-2.13).square()*.01
    y,rec=minimum(x,x<4.);assert abs(float(y)-2.13)<1.e-4
    y,rec=minimum(x,x<0);assert float(y)==0 and not bool(rec['valid'])
    y,rec=minimum(-q*.01,torch.ones_like(q,dtype=torch.bool),6.);assert float(y)==6.
@torch.no_grad()
def run(n,out,stage):
    precision();tests();t0=time.monotonic()
    d=output(n,out);s,q,sign=bundle23(n,stage)
    assert q['reference']==io.sha(folder('R22')/f'22B3/scan{n}/sealed.json')
    # Windows and Linux finals differ by CRLF only for the on-server patch.
    import hashlib
    code=Path(__file__).with_name('r23_sweep.py').read_text().encode()
    assert q['code'] in (hashlib.sha256(code).hexdigest(),io.sha(Path(__file__).with_name('r23_sweep.py')))
    w=charts(n,'full','22B3');Z=w['Z'];z0=T(Z['fix25'])
    A=torch.stack([T(Z['fix'+str(v)]) for v in IDS],0)
    spread=(A.amax(0)-A.amin(0))*1000.
    moves={};extras=[];rows=[]
    for i,a in enumerate(IDS):
        y=[load_pair(s,q,a,b) for b in IDS if b!=a]
        D,book=proposals(*(torch.stack(v) for v in zip(*y)),spread[i])
        for k,r in D.items():
            assert r.isfinite().all() and float(r.abs().max())<=48.001
            moves.setdefault(k,[]).append(r)
            rows.append(stats23(n,a,k,r))
        f=f'proposals{a}.npz';io.npz_atomic(d/f,**{k:r.cpu().numpy() for k,r in book.items()})
        extras.append(f);table(d/'movement.csv',rows)
        print('PICK',n,a,int(book['gate'].sum()),int(book['agree'].sum()),round(time.monotonic()-t0,2),flush=True)
        del y
    zc=dict(std=Z['fix25'],c3=Z['c3'],c3mean=Z['c3mean'])
    zc.update({k:(z0+torch.stack(m)*.001).cpu().numpy() for k,m in moves.items()})
    seal23(n,d,w,zc,dict(inputs=q['reference'],pair=sign,stage=stage,code=io.sha(Path(__file__))),
        extras+['movement.csv'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--out',default='23A2');p.add_argument('--src',default='23A1R')
    a=p.parse_args();torch.set_num_threads(2)
    for n in a.scan:run(n,a.out,a.src)
