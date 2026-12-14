"""Seal all R33 transfer-only predictions and admissible alternatives before evaluation."""
from .r33_optical import *
import csv
from concurrent.futures import ThreadPoolExecutor
STAGES='33TBase 33TPhoto 33TJoint 33TLight 33TBound 33TAdd 33TPeerF 33TPeerR 33TPeerN'.split()
JA='recheck direct forward noopt old center jointly'.split()
LA='static plainrgb bothrgb multirgb simple single forwrgb noorgb centrgb'.split()
AA='all sample near low projection simple greedy weighted reliable stable slantflat flat'.split()
R32STAMP='5d016fb372026ea63142726c7df8930e6cadcf60f8c94265721faadbff15ed82'
def seal():
    d=home()/'33TSeal';d.mkdir(exist_ok=True)
    previous=io.read(io.verified(scoped(folder('R32')/'32DSeal/frozen.json'),R32STAMP))
    assert previous['transfer']==list(TRANSFER)
    refs={s:freeze(s,TRANSFER) for s in STAGES}
    rows=[];items={};sizes=[]
    def one(t):
        n,s=t;folder0,q,h=receipt(n,s);assert refs[s][str(n)]==h
        assert (home()/'meta'/(s+'.rc')).read_text().strip()=='0'
        length=sum(io.verified(scoped(folder0/p),key).stat().st_size for p,key in q['files'].items())
        return dict(scan=n,stage=s,signature=h,code=q['code'],files=len(q['files']),bytes=length)
    with ThreadPoolExecutor(max_workers=6) as e:
        for r in e.map(one,[(n,s) for n in TRANSFER for s in STAGES]):
            rows.append(r)
            print('VERIFIED',r['scan'],r['stage'],r['files'],r['bytes'],flush=True)
    for n in TRANSFER:
        for s in ['32DInput','32DField','32DSolve']:
            assert previous['stages'][s][str(n)]==receipt(n,s)[2]
        Q={s:receipt(n,s)[1] for s in STAGES}
        a,b,j,l,m,p=[Q[s] for s in STAGES[:6]]
        assert a['states']['middle']['digest']==previous['proof'][str(n)]['primary']
        assert b['width']==7 and b['steps']==49 and b['reference']==receipt(n,'32DSolve')[2]
        assert j['arms']==JA and j['epochs']==24 and j['lock']=={'33TPhoto':refs['33TPhoto']}
        assert l['arms']==LA and l['steps']==24 and l['lock']==refs['33TJoint']
        assert l['states']['bothrgb']['source']=='jointly' and l['states']['bothrgb']['rule']=='both'
        assert m['violations']==0 and m['chroma']==.0058 and m['lock']==refs['33TLight']
        assert p['arms']==AA and p['admission']==refs['33TBound']
        for tag,arm in [('33TAdd','bothrgb'),('33TPeerF','forwrgb'),('33TPeerR','simple'),('33TPeerN','noorgb')]:
            u=Q[tag];assert u['base_arm']==arm and u['budget']==11760 and u['lock']==refs['33TLight']
            with sealed(n,tag,'replay.csv').open() as f:r=list(csv.DictReader(f))
            assert len(r)==len(u['arms'])*9 and all(int(x['bad'])==0 for x in r)
            a0=get(n,'33TLight',arm);v=get(n,tag,'near')
            assert len(v['X'])==11760
            np.testing.assert_array_equal(v['z'],a0['z'])
        items[str(n)]=dict(body=j['states']['jointly']['digest'],appearance=l['states']['bothrgb']['digest'],
                           extension=p['states']['near']['digest'])
        print('CHECK',n,flush=True)
    table(d/'inventory.csv',rows)
    record=dict(stages=refs,previous=R32STAMP,entries=items,scenes=list(TRANSFER),table=io.sha(d/'inventory.csv'),
        code=io.sha(Path(__file__)),primary=['33TJoint/jointly','33TLight/bothrgb','33TAdd/near'],arms=[JA,LA,AA])
    dest=d/'frozen.json'
    if dest.exists():assert io.read(dest)==record
    else:io.put(dest,record)
    print('FROZEN',io.sha(dest),len(rows),sum(x['files'] for x in rows),sum(x['bytes'] for x in rows),flush=True)
if __name__=='__main__':seal()
