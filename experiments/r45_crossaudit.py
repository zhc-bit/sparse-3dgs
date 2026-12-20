"""45D4c independent validation. Never an input to a write decision."""
from . import r45_crossgate as G,r45_sideaudit as A
from .r45_sideaudit import U,S,P,R,rec,rk,torch,L,np,Path,csv,argparse,gc,cv2
AUDIT='32077e8fb98de03d04ab66563a5c66488648714acb93d4ed3c55d1ff81a9713c'
def reference(n):
    p=U.book(G.PAST,'audit');rec.match(p/'verified.json',AUDIT);q=rec.verify(p)['request']
    assert q['previous']==G.OLD
    d=S.site(n,G.PAST,'audit');v=S.link(n,G.PAST,'audit',q['pins'][str(n)])
    return rk.arr(rec.match(d/'judgment.npz',v['files']['judgment.npz']))
def truth(a,ids,left,fit,test):
    if not len(ids):return [np.empty(0,bool) for _ in range(4)]
    b,c=[A.ideal(a['x'][ids],u) for u in (fit,test)]
    same=lambda z:np.where(left,z['left'],z['right'])
    bad=b['conflict']|c['conflict']
    return same(b),same(c),bad,same(b)&same(c)&~bad
def lock(t,h):
    d=U.book(t,'veto');rec.match(d/'verified.json',h);q=rec.verify(d)['request']
    assert q['tag']==t and q['models']==list(G.ARMS) and q['old']==G.OLD and q['depth']==G.prior(t)[1]
    assert q['previous']==G.previous()[2]
    return q
@torch.no_grad()
def run(n,t,h):
    v=lock(t,h);p=S.site(n,t,'veto');a=S.link(n,t,'veto',v['pins'][str(n)])
    assert a['request']['depth']==v['depth'] and a['request']['old']==G.OLD
    origin=reference(n);q,b,z=G.previous()
    fit=P.actual(n,'fit','D1');test=P.actual(n,'check','D1')
    req=S.request(n,t,'audit',__file__,A.__file__,G.__file__,U.__file__,P.side.__file__,Path(fit[4][0]),
        previous=h,baseline=AUDIT,query=z,source=fit[3],test=test[3])
    d,done=S.start(n,t,'audit',req)
    if done:return
    rows=[];parts=[];dest={};obs={}
    for key in ('NativeLayer','MatchedLayer'):
        x,ids,left,rgb,proof=G.original(n,q,b,key)
        a0,a1,bad,good=truth(x,ids,left,fit,test)
        for j,val in [('eligible',ids),('accepted',rgb),('sameFit',a0),('sameCheck',a1),
                       ('same',good),('conflict',bad&rgb)]:
            assert np.array_equal(origin[key+'_'+j],val)
        obs[key]=(x,ids,left,rgb,good,bad,a0,a1)
    for k in G.ARMS:
        x,ids,left,rgb,good,bad,a0,a1=obs[G.proposal(k)]
        f=k+'.npz';r=rk.arr(rec.match(p/f,a['files'][f]));assert a['digest'][k]==L.digest(r)
        assert np.array_equal(ids,r['eligible']) and np.array_equal(r['rgb'],rgb)
        vote=np.where(left,r['left_yes'],r['right_yes']);ex=np.isin(ids,r['exchange'])
        assert np.array_equal(r['accepted'],ids[vote]);new=vote&~rgb;lost=~vote&rgb
        flags=dict(chosen=np.ones(len(ids),bool),sameFit=a0,sameCheck=a1,same=good,unsafe=bad,
            accepted=vote,correct=vote&good,conflict=vote&bad,unproven=vote&~good&~bad,
            rgb=rgb,base_ok=rgb&good,base_bad=rgb&bad,overlap=vote&rgb,new=new,lost=lost,
            new_ok=new&good,new_bad=new&bad,lost_ok=lost&good,lost_bad=lost&bad,
            exchange=ex,exchange_ok=ex&good,exchange_bad=ex&bad,center=r['center'],
            center_ok=r['center']&good,center_bad=r['center']&bad)
        row,detail=U.counts(n,k,x['task'][ids],flags)
        assert row['accepted']==row['correct']+row['conflict']+row['unproven']
        assert row['correct']==row['base_ok']+row['new_ok']-row['lost_ok']
        assert row['conflict']==row['base_bad']+row['new_bad']-row['lost_bad']
        for r0 in detail:r0['clean']=int(r0['correct']>0 and not r0['conflict'])
        row['clean']=sum(r0['clean'] for r0 in detail)
        dest.update({k+'_'+s:u for s,u in flags.items()})
        dest[k+'_eligible']=ids;dest[k+'_task']=x['task'][ids]
        rows.append(row);parts+=detail
        print('D4_AUDIT',n,k,row['accepted'],row['correct'],row['conflict'],row['unproven'],row['clean'],flush=True)
    rec.table(d/'summary.csv',rows);rec.table(d/'tasks.csv',parts)
    rk.pack(d/'judgment.npz',**dest);assert L.digest(dest)==L.digest(rk.arr(d/'judgment.npz'))
    rec.seal(d,req,[d/f for f in ('request.json','summary.csv','tasks.csv','judgment.npz')]);S.link(n,t,'audit')
def seal(t,h):
    lock(t,h);rows=[];tasks=[];pins={};out=[]
    for n in rec.DEV:
        v=S.link(n,t,'audit');q=v['request'];assert q['previous']==h and q['baseline']==AUDIT
        d=S.site(n,t,'audit');pins[str(n)]=rec.sha(d/'verified.json')
        with (d/'summary.csv').open() as f:rows+=list(csv.DictReader(f))
        with (d/'tasks.csv').open() as f:tasks+=list(csv.DictReader(f))
    for k in G.ARMS:
        r=[x for x in rows if x['arm']==k];a=[x for x in tasks if x['arm']==k]
        assert len(r)==len(rec.DEV) and len(a)==24*len(r)
        z=dict(arm=k)
        for key in r[0]:
            if key in ('scan','arm'):continue
            z[key]=sum(int(x[key]) for x in r)
            if not key.endswith('Tasks'):assert z[key]==sum(int(x[key]) for x in a)
        out.append(z)
    p=U.book(t,'audit')
    req=dict(tag=t,stage='audit',balls=S.Z.REACH,previous=h,models=list(G.ARMS),pins=pins,
             **S.meta(__file__,S.__file__,A.__file__,G.__file__))
    rec.put(p/'request.json',req);rec.table(p/'summary.csv',out);rec.table(p/'scenes.csv',rows);rec.table(p/'tasks.csv',tasks)
    rec.seal(p,req,[p/f for f in ('request.json','summary.csv','scenes.csv','tasks.csv')]);rec.verify(p,req)
    print('D4_RESULT',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['audit','seal']);p.add_argument('--tag',default='mv2')
    p.add_argument('--pin',required=True);a=p.parse_args();assert __debug__ and a.tag.startswith('mv2');cv2.setNumThreads(1)
    if a.mode=='seal':seal(a.tag,a.pin)
    else:
        R.setup()
        for n in rec.DEV:run(n,a.tag,a.pin);gc.collect();torch.cuda.empty_cache()
