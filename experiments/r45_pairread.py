"""R45C2/C3. Evaluation process entered only with a signed-off proposal registry.
The historical 45B2 sensor pixel depth sample is immutable and identity-checked.
"""
from . import r45_pairdepth as H
from .r45_pairdepth import rec,J,P,R,G,A,np,meta,argparse,records,vector,time
PIN='d586edccd1779e7cb44c098248e328071a09204e6bc2cd88e243bb19f049f6fb'
def ref():
    p=rec.base(45)/'results'/'45B-weakread'/'gate1'
    rec.match(p/'verified.json',PIN);v=rec.verify(p)
    assert v['request']['source']==G.LOCK
    return records(p,v,'sampled.csv')
def groups(L):
    for i,k in enumerate(['single','multi','conflict','stable']):yield k,L==i
    yield 'weak',L<2
def score(n,model,fields,pred,who,truth):
    assert len(pred)==len(truth)==len(who)
    for k in ('scan','cls','task'):
        assert np.array_equal(vector(pred,k),vector(truth,k)) and np.array_equal(vector(pred,k),vector(who,k))
    assert len(pred)==len({int(t['task']) for t in pred})
    L=vector(pred,'cls');z=vector(truth,'center');depth=vector(truth,'depth')
    np.testing.assert_allclose(z,vector(who,'K'),atol=3.e-6,rtol=0.)
    e0=abs(z-depth)*1000.;out=[]
    for key in fields:
        delta=vector(pred,key);err=abs(z+delta-depth)*1000.;act=delta!=0.
        for label,group in groups(L):
            yes=group&(depth>.1);e=err[yes];b=e0[yes];x=act&yes
            a=dict(scan=n,model=model,key=key,group=label,N=int(group.sum()),valid=int(yes.sum()),n=int((act&group).sum()),measured=int(x.sum()),
              total_move=float(np.sum(abs(delta[group]))*1000.),changed=float(np.sum(abs(delta[x]))*1000.),
              base=float(b.sum()),total=float(e.sum()),delta=float((b-e).sum()),up=int((b>e).sum()),down=int((b<e).sum()),
              headroom=int(((b>5)&(b<=11)).sum()),p95=float(np.quantile(e,.95)) if len(e) else '')
            for mm in (1,5,10,20):
                suf=str(mm)
                a['base'+suf]=int((b<=mm).sum());a['hit'+suf]=int((e<=mm).sum())
                a['win'+suf]=int(((b>mm)&(e<=mm)).sum());a['loss'+suf]=int(((e>mm)&(b<=mm)).sum())
                assert a['hit'+suf]==a['base'+suf]+a['win'+suf]-a['loss'+suf]
            out.append(a)
    return out
def run(t,h):
    st=time.monotonic();p=H.root(t);rec.match(p/'verified.json',h);v=rec.verify(p)
    assert v['request']['source']==G.LOCK
    data=records(p,v,'proposals.csv');who=records(p,v,'details.csv')
    assert len(data)==len(who)==6969
    truth=ref();qs=[];summary=[]
    fields=list(data[0])[4:];assert len(fields)==31 and fields[0]=='K'
    for n in rec.DEV:
        target=[f for f in truth if int(f['scan'])==n]
        for model in J.MODES:
            sub=lambda rows:[f for f in rows if int(f['scan'])==n and f['model']==model]
            qs+=score(n,model,fields,sub(data),sub(who),target)
    for model in J.MODES:
        for k in fields:
            a=[r for r in qs if r['key']==k and r['model']==model and r['group']=='weak']
            assert len(a)==4 and sum(x['valid'] for x in a)==1459 and sum(x['base5'] for x in a)==1028
            avg=lambda key:float(np.mean([r[key]/r['valid'] for r in a]))
            val={name:sum(r[name] for r in a) for name in list(a[0])[4:] if name!='p95'}
            item=dict(model=model,key=k,**val,mae=avg('total'),change=avg('delta'),rate=(avg('hit5')-avg('base5'))*100.,
              positive=sum(r['delta']>0 for r in a),hit_scenes=sum(r['win5']>r['loss5'] for r in a))
            summary.append(item)
            if k in ['MarLocalQ','LowSelf','JointSelf','PhotoSelf']:
                print('EVAL',model,k,item['n'],item['hit5'],item['win5'],item['loss5'],round(item['change'],5),flush=True)
    assert len(qs)==4*5*31*3
    d=rec.checked(rec.base(45)/'results'/'45C-jointread'/t)
    q=dict(tag=t,pred=h,truth=PIN,**meta(__file__,H.__file__))
    rec.put(d/'request.json',q);rec.table(d/'summary.csv',summary);rec.table(d/'metrics.csv',qs)
    rec.seal(d,q,[d/x for x in ('request.json','summary.csv','metrics.csv')],seconds=time.monotonic()-st)
    rec.verify(d,q);print('TRIAD_READ',rec.sha(d/'verified.json'),len(qs),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--lock',required=True)
    a=p.parse_args();run(a.tag,a.lock)
