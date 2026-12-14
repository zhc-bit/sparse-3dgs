"""34B2. Assess already sealed action rankings. Never imported into a reconstruction."""
from .r34_cause import *
from .r34_nominate import choose_top
def ground34(n,w):
    K,E,_,_=sensor(n,SOURCES)
    Z=[];valid=[];smooth=[];proof={}
    for j,v in enumerate(SOURCES):
        q=axes34(w['K'][j],K[j],504,672)
        a,h=referee(n,v);proof[str(v)]=h
        z,f=linear(a,q)
        gt=(f.min(0)>0)&inside34(q,1200,1600,1.)
        Z.append(z);valid.append(gt);smooth.append(gt&(f.max(0)-f.min(0)<2.))
    return np.stack(Z),np.stack(valid),np.stack(smooth),proof
def decisions34(key,rule,A,B,idx,truth,mask):
    a=abs(A-truth);b=abs(B-truth)
    u=idx&mask
    diff=lambda t:np.minimum(a,t)-np.minimum(b,t)
    valid=mask.sum()
    return dict(arm=key,rule=rule,n=int(valid),k=int(idx.sum()),scored=int(u.sum()),
        rescue=int((u&(a>5.)&(b<=5.)).sum()),lost=int((u&(a<=5.)&(b>5.)).sum()),
        large_win=int((u&(a>5.)&(b<=1.)).sum()),large_loss=int((u&(a<=1.)&(b>5.)).sum()),
        win=int((u&(a>b+.01)).sum()),lose=int((u&(a+.01<b)).sum()),
        delta5=float(diff(5.)[u].sum()),delta200=float(diff(200.)[u].sum()),
        wrong20=int((u&(a<=5.)&(b>20.)).sum()),rescue20=int((u&(b<=5.)&(a>20.)).sum()))
def lock_metric(n,tag,src,h):
    assert receipt(n,src)[2]==h[str(n)]
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1];assert q['lock']==h
        for x in q['files']:sealed(n,tag,x)
        return
    t=time.monotonic();d=out(n,tag);files={}
    q=receipt(n,src)[1];r=get(n,src,'bank');z=get(n,src,'ranking')
    w=get(n,source(n)[0],'full_std')
    Y,valid,smooth,proof=ground34(n,w)
    a,b,eligible,overlap=[r[k] for k in ('A','B','allow','overlap')]
    a=a.astype('f8')*1000;b=b.astype('f8')*1000
    assert int(eligible.sum())==q['candidates'] and (eligible<=overlap).all()
    keep=T(eligible,torch.bool)
    ids={};rows=[]
    for part,selection in [('all',valid),('stable',smooth)]:
        gate=selection&overlap
        total=int(gate.sum());assert total>10000
        store=lambda k,s,x,alt:rows.append(dict(scan=n,part=part,**decisions34(k,s,a,alt,x,Y,gate)))
        for name,other,x in [('keep',a,eligible),('crop',b,eligible),('half',.5*(a+b),eligible),
                ('perfect',b,eligible&(abs(b-Y)<abs(a-Y)))]:store(name,'all',x,other)
        for name,vals in z.items():
            assert vals.shape==(q['candidates'],)
            x=torch.zeros_like(keep,dtype=torch.float32);x[keep]=T(vals)
            for k,size in [('auto',q['k']),('pct01',q['candidates']//100),('pct05',q['candidates']//20),('pct20',q['candidates']//5)]:
                if part=='all':
                    m=arr(choose_top(x,keep,size))
                    if name=='protected' and k=='auto':assert np.array_equal(m,arr((x>0)&keep))
                    ids[k,name]=m
                store(name,k,ids[k,name],b)
        table(d/'compare.csv',rows)
    finish(n,tag,d,files,__file__,src=src,lock=h,proof=proof,rows=len(rows),seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    a=p.parse_args();lock=freeze(a.src,DEV)
    for n in a.scan:lock_metric(n,a.out,a.src,lock)
