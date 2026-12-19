"""Seal the R46B3 proposals with original ownership, ranked list and rollback history."""
from . import r46_split as Z
from .r46_split import G,T,R,P,F,L,rec,torch,np,cv2,gc,argparse,Path,vote,METHODS,SIX,PARENTS,CAP,time
RUN='b56a4a93a8abc20b489c742b86ed07e323a09dcd'
def root(a,t):
    assert a in PARENTS and t.isalnum()
    return rec.checked(rec.base(46)/'results'/'46B-splitlock'/a/t)
def strict(d):
    q=rec.verify(d);u=q['request']
    assert u['commit']==RUN
    for name,digest in u['code'].items():rec.match(Path(__file__).parent/name,digest)
    return q,rec.sha(d/'verified.json')
def prepare(n,a,t):
    scene=Z.source(n,a)
    support=G.place(n,a,'move1')
    v,state,part=R.load_saved(support);assert state.fingerprint==scene['parent']
    with G.scope(a,'move1'):
        src=vote.tally_path(n,t);reg,pin=strict(src)
    assert reg['root']==state.fingerprint and reg['request']['parent']==scene['source']
    assert reg['request']['source']['aperture']==a and reg['request']['scan']==n
    items=[];spec=dict(scan=n,source=scene['source'],field=scene['field'],parent=scene['parent'],median=scene['median'],
       votes=pin,eligible=reg['eligible'],branches={})
    for key in METHODS:
        y,r,d=Z.replay(n,a,t,key,state);j,h=strict(d)
        b=j['request'];assert b['parent']['votes']==pin and b['selection']==L.digest(vote.arr(d/'selection.npz'))
        assert r['net']==len(y.ids['uid'])-len(state.ids['uid']) and r['requested']==CAP
        assert r['eligibility']-r['rejected']==r['net']==j['net']
        spec['branches'][key]=dict(receipt=h,identity=y.fingerprint,selection=b['selection'],net=r['net'])
        item=dict(scan=n,aperture=a,key=key,eligible=reg['eligible'],voting=reg['voting_seconds'],rank_wall=reg['elapsed'],receipt=h,identity=y.fingerprint)
        for label in ['requested','eligibility','rejected','net','proposed','initial_invisible','fit_seconds','elapsed','peak']:item[label]=r[label]
        for role in ('source','near'):
            for name,value in r['guard'][role].items():item[role+'_'+name]=value
        items.append(item)
    print('PROVEN',n,a,reg['eligible'],*[r['net'] for r in items],flush=True)
    return spec,items
def seal(a,t):
    start=time.monotonic();book={};ledger=[]
    for n in SIX:
        spec,items=prepare(n,a,t);book[str(n)]=spec;ledger+=items
    d=root(a,t);q=dict(arm=a,tag=t,source=Z.PINS[a],run=RUN,scenes=book,**G.protocol(__file__,Z.__file__,T.__file__,vote.__file__))
    rec.put(d/'request.json',q);rec.table(d/'ledger.csv',ledger)
    rec.seal(d,q,[d/'request.json',d/'ledger.csv'],seconds=time.monotonic()-start)
    rec.verify(d,q);print('SPLIT_LOCK',rec.sha(d/'verified.json'),a,flush=True)
def locked(a,t,pin):
    d=root(a,t);rec.match(d/'verified.json',pin);q=rec.verify(d)['request']
    assert q['arm']==a and q['tag']==t and q['run']==RUN and q['source']==Z.PINS[a]
    for name,digest in q['code'].items():rec.match(Path(__file__).parent/name,digest)
    return q
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--aperture',choices=PARENTS,required=True)
    a=ap.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1);seal(a.aperture,a.tag)
