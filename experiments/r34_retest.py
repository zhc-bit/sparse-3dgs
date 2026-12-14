"""Transfer the unchanged U and V interventions without reading any evaluation data."""
from .r34_questions import *
from concurrent.futures import ThreadPoolExecutor
import argparse
U='DAFix DAFit CrossFix CrossFit MidFix MidFit FieldFix FieldFit Reflect'.split()
V='Self Mean Shift DASelf DAReflect'.split()

def runv(ns):
    assert set(ns)<=set(TRANSFER)
    b=parents34(TRANSFER)
    lock={s:freeze(s,TRANSFER) for s in b+['34U']}
    for n in ns:runq(n,'34V',b,V,lock,'34U','34U')

def validate(a):
    n,p,arms,lock=a
    d,q,h=receipt(n,p)
    assert q['arms']==arms and q['lock']==lock
    program='r34_step' if p=='34U' else 'r34_questions'
    assert q['code']==io.sha(scoped(Path(__file__).with_name(program+'.py')))
    assert q['pixels']==receipt(n,'34ETInput')[1]['pixels']
    def rows(k):
        import csv
        with sealed(n,p,k+'.csv').open() as f:return list(csv.DictReader(f))
    size=sum(io.verified(scoped(d/k),v).stat().st_size for k,v in q['files'].items())
    probes=rows('probe');checks=rows('checks');rates=rows('rates')
    assert [r['arm'] for r in rates]==arms
    assert len(probes)==3*len(arms) and len(checks)==9*len(arms)
    assert not q['violations'] and not any(int(r['error'])+int(r['invalid']) for r in checks)
    assert all(float(r[t])==0. for r in probes for t in ('rgb','z','alpha'))
    assert all(q['states'][u]['count']==3*672*504 for u in arms)
    if p=='34U':
        base=receipt(n,'34ETJoint')[1]['states']
        for k,v in [('FieldFit','jointly'),('MidFit','recheck')]:
            r,=[x for x in rates if x['arm']==k]
            assert r['geom']==base[v]['position'],(k,v,n,r['geom'],base[v]['position'])
    else:
        import csv
        with sealed(n,'34U','rates.csv').open() as f:parent={x['arm']:x for x in csv.DictReader(f)}
        for r in rates:
            k='DAFit' if r['arm'].startswith('DA') else 'FieldFit'
            assert r['geom']==parent[k]['geom']
            assert int(r['inliers'])==int(r['base'])+int(r['better'])-int(r['worse'])
    return dict(scan=n,stage=p,models=len(arms),probes=len(probes),checks=len(checks),
        receipt=h,bytes=size,files=len(q['files']))

def lockup():
    b=parents34(TRANSFER);d=home()/'34UVSeal'
    d.mkdir(exist_ok=True)
    locks={s:freeze(s,TRANSFER) for s in b+['34U','34V']}
    jobs=[]
    for s,arms,p in [('34U',U,b),('34V',V,b+['34U'])]:
        assert int((home()/'meta'/(s+'.rc')).read_text())==0
        jobs.extend((n,s,arms,{v:locks[v] for v in p}) for n in TRANSFER)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(validate,jobs))
    table(d/'inventory.csv',records)
    obj=dict(stages=locks,scenes=list(TRANSFER),inventory=io.sha(d/'inventory.csv'),
        code=io.sha(Path(__file__)),arms=[U,V])
    f=d/'frozen.json'
    if f.exists():assert io.read(f)==obj
    else:io.put(f,obj)
    print('SEALED',io.sha(f),*(sum(x[k] for x in records) for k in ['models','checks','probes','files','bytes']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=TRANSFER)
    p.add_argument('--out',choices=['34V']);p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:lockup()
    else:
        assert a.scan and a.out=='34V'
        runv(a.scan)