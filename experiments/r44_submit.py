"""Seal source-only R44 edits for all 4 development scenes before scoring.
The book records every attempted candidate, including zero gains after rollback.
No held-out observations, labels, or geometry evaluation code are used here.
"""
import argparse,csv,re
from . import r44_real as R,r44_trial as trial,r43_record as rec,r43_submit as prev
from .r44_trial import A,T

def folder(tag):
    assert re.fullmatch('[a-zA-Z0-9]+',tag)
    return rec.checked(rec.base(44)/'results'/'44A-books'/tag)

def rows(d):
    with rec.checked(d/'reload.csv').open(newline='') as f:return list(csv.DictReader(f))

def inspect(n,tag,cap,key,parent,s):
    d=trial.root(n,tag,cap,key)
    m=rec.read(d/'verified.json')
    request=m['request']
    assert request['parent']==parent
    z,q=trial.archive(n,tag,cap,key,s)
    assert q['scan']==n and q['budget']==cap and q['method']==key
    assert q['net']+q['rejected']==q['eligibility']<=q['requested']<=cap
    assert q['account']['net']==q['net']
    assert q['account']['after']==len(z.ids['uid']) and q['account']['before']==1016064
    tests=rows(d)
    assert len({t['view'] for t in tests})==len(tests)==36
    assert sum(t['role']=='source' for t in tests)==12
    assert sum(t['role']=='near' for t in tests)==24
    for t in tests:
        assert t['passed']=='True' and all(int(t[k])==0 for k in ('hits','ids','z','bad'))
        assert all(0.<=float(t[k])<=.01 for k in ('alpha','rgb'))
    assert sum(int(t['stable']) for t in tests)==sum(q['guard'][k]['stable'] for k in ('source','near'))
    return dict(receipt=rec.sha(d/'verified.json'),field=z.fingerprint,commit=request['commit'],
                net=q['net'],selection=request['selection'],requested=q['requested'],
                eligible=q['eligibility'],account=q['account'],rejected=q['rejected'],guard=q['guard'],
                elapsed=q['elapsed'],peak=q['peak'],fit=q['fit_seconds'])

def parent(n,a):
    support=R.location(n,a.parent)
    h,s,part=R.load_saved(support)
    source=h['request']
    assert source['scan']==n and source['book']==a.book and source['prediction']==a.key
    assert source['lock']==a.seal and source['field']==s.fingerprint
    vote=trial.B.tally_path(n,a.order)
    v=rec.verify(vote)
    lock={k:v['request'][k] for k in ('scan','parent','source','partition','stage','base')}
    assert all(source[k]==x for k,x in lock['source'].items())
    assert lock['parent']==rec.sha(support/'verified.json') and lock['scan']==n
    assert lock['stage']==a.order and lock['base']==a.parent and lock['partition']==h['partition']
    return s,dict(**lock,votes=rec.sha(vote/'verified.json'))

def lock(a):
    assert __debug__ and a.budget in T.BUDGETS and a.arms
    assert len(set(a.arms))==len(a.arms) and set(a.arms)<=set(A.NAMES)
    assert a.book=='anchor' and a.key=='Parent'
    b=prev.book_read(a.book)
    assert b['stamp']==a.seal and b['request']['arm']=='K'
    dest=folder(a.tag)
    req=dict(tag=a.tag,parent=a.parent,book=a.book,key=a.key,seal=a.seal,order=a.order,edit=a.edit,
             cap=a.budget,arms=a.arms,scans=list(rec.DEV),**R.meta(__file__,trial.__file__,A.__file__))
    scenes={};table=[]
    for n in rec.DEV:
        s,proof=parent(n,a)
        assert proof['source']['proof']==b['scenes'][str(n)]['candidates'][a.key]['receipt']
        assert proof['source']['parent']['field']==b['scenes'][str(n)]['base']['field']
        sel={}
        for k in a.arms:
            z=inspect(n,a.edit,a.budget,k,proof,s)
            sel[k]=z
            table.append(dict(scan=n,arm=k,cap=a.budget,**{u:v for u,v in z.items() if u not in ('account','guard')},
                         **{u:v for u,v in z['account'].items() if u!='net'}))
            print('REGISTER44',n,k,z['requested'],z['net'],z['receipt'],flush=True)
        scenes[str(n)]=dict(parent=proof,base=s.fingerprint,candidates=sel)
    for k in a.arms:
        assert len({w['candidates'][k]['commit'] for w in scenes.values()})==1
    rec.put(dest/'inventory.json',dict(request=req,scenes=scenes))
    rec.table(dest/'edits.csv',table)
    rec.seal(dest,req,[dest/'inventory.json',dest/'edits.csv'])
    x=read(a.tag)
    assert x['scenes']==scenes
    print('BOOK44',a.tag,len(table),x['stamp'],flush=True)

def read(tag,pin=None):
    d=folder(tag);stamp=rec.sha(d/'verified.json')
    if pin is not None:assert stamp==pin
    v=rec.verify(d);b=rec.read(d/'inventory.json')
    r=b['request'];assert r==v['request'] and r['tag']==tag and r['scans']==list(rec.DEV)
    assert set(b['scenes'])==set(map(str,rec.DEV)) and r['arms']
    for scene in b['scenes'].values():assert set(scene['candidates'])==set(r['arms'])
    b['stamp']=stamp
    return b

def base(b,n):
    r=b['request'];sc=b['scenes'][str(n)]
    p=R.location(n,r['parent']);rec.match(p/'verified.json',sc['parent']['parent'])
    _,s,_=R.load_saved(p)
    assert sc['base']==s.fingerprint
    return s

def recover(b,n,k,s):
    if b['request'].get('constant_count',False):
        from . import r44_samesize as fixed
        return fixed.recover(b,n,k,s)
    r=b['request'];sc=b['scenes'][str(n)];spec=sc['candidates'][k]
    assert s.fingerprint==sc['base']
    d=trial.root(n,r['edit'],r['cap'],k)
    rec.match(d/'verified.json',spec['receipt'])
    z,q=trial.archive(n,r['edit'],r['cap'],k,s)
    assert z.fingerprint==spec['field'] and q['net']==spec['net']
    return z

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for j in ('tag','parent','book','key','seal','order','edit'):p.add_argument('--'+j,required=True)
    p.add_argument('--budget',type=int,choices=T.BUDGETS,required=True)
    p.add_argument('--arms',nargs='+',choices=A.NAMES,required=True)
    lock(p.parse_args())
