"""45C4. Score only after all new points, random draws, methods and controls are immutable."""
from . import r45_freshguide as A,r45_peakread as D,r45_pairread as U
from .r45_freshguide import J,F,H,rec,R,np,argparse,meta,SOURCES,time
def evaluate(t,h):
    start=time.monotonic();p=A.book(t);rec.match(p/'verified.json',h);lock=rec.verify(p)['request']
    assert lock['lock']=='560bd92579b8c279110cb98ff8ece9d790c1e3f053605a527fa2aa17dbea84eb' and lock['n']==1658
    for file,digest in lock['code'].items():rec.match(A.Path(__file__).parent/file,digest)
    raw=[];stats=[];proof={};summary=[]
    for n in rec.DEV:
        d=A.where(n,t);rec.match(d/'verified.json',lock['book'][str(n)]);v=rec.verify(d)
        assert v['request']['lock']==lock['lock'] and v['request']['points']==lock['points']
        r,q=F.get(n,lock['points'],lock['lock'])
        k,e=R.src.camera(n,SOURCES)
        zgt,proof[str(n)]=D.Q.referee(n,25)
        z,y=D.lookup(zgt,k[1],e[1],r['x'])
        truth=[dict(scan=n,task=i,cls=int(l),center=float(z[i]),depth=float(y[i])) for i,l in enumerate(r['label'])]
        raw+=truth
        pred=H.records(d,v,'proposals.csv');who=H.records(d,v,'details.csv')
        fields=list(pred[0])[4:];assert len(fields)==31 and len(pred)==3*len(truth)==len(who)
        for model in J.MODES:
            sub=lambda a:[x for x in a if x['model']==model]
            stats+=U.score(n,model,fields,sub(pred),sub(who),truth)
    assert len(raw)==1658 and sum(x['cls']<2 for x in raw)==634 and len(stats)==1860
    for model in J.MODES:
        for k in fields:
            a=[r for r in stats if r['key']==k and r['model']==model and r['group']=='weak']
            assert len(a)==4 and sum(x['N'] for x in a)==634 and min(x['valid'] for x in a)>0
            avg=lambda key:float(np.mean([r[key]/r['valid'] for r in a]))
            val={name:sum(r[name] for r in a) for name in list(a[0])[4:] if name!='p95'}
            item=dict(model=model,key=k,**val,mae=avg('total'),change=avg('delta'),rate=(avg('hit5')-avg('base5'))*100.,
              positive=sum(r['delta']>0 for r in a),hit_scenes=sum(r['win5']>r['loss5'] for r in a))
            summary.append(item)
            if k in ['MarLocalQ','LowSelf','JointSelf','PhotoSelf']:
                print('FRESH_EVAL',model,k,item['n'],item['hit5'],item['win5'],item['loss5'],round(item['change'],5),flush=True)
    d=rec.checked(rec.base(45)/'results'/'45C-freshread'/t)
    q=dict(tag=t,pred=h,truth=proof,**meta(__file__,H.__file__,A.__file__,U.__file__,D.__file__,D.Q.__file__))
    rec.put(d/'request.json',q)
    for k,rows in [('summary',summary),('metrics',stats),('sampled',raw)]:rec.table(d/(k+'.csv'),rows)
    rec.seal(d,q,[d/x for x in ('request.json','summary.csv','metrics.csv','sampled.csv')],seconds=time.monotonic()-start)
    rec.verify(d,q);print('NEW_EVALUATED',rec.sha(d/'verified.json'),len(stats),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--lock',required=True)
    a=p.parse_args();evaluate(a.tag,a.lock)
