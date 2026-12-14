"""R34Y verification of both arms on the six historical scenes. No referee imports."""
from .r34_risk import *
from concurrent.futures import ThreadPoolExecutor
import csv
def audit(job):
    n,stage,locks=job;d,q,h=receipt(n,stage)
    assert q['arms']==NAMES34W
    assert q['code']==io.sha(Path(__file__).with_name('r34_risk.py'))
    assert q['lock']=={u:v for u,v in locks.items() if u not in ('34YD','34YF')}
    assert q['pixels']==receipt(n,'34ETInput')[1]['pixels'] and q['violations']==0
    def records(f):
        with sealed(n,stage,f+'.csv').open() as fp:return list(csv.DictReader(fp))
    geom='Field' if stage=='34YF' else 'DA'
    with sealed(n,'34U','rates.csv').open() as fp:
        v,=[x for x in csv.DictReader(fp) if x['arm']==geom+'Fit']
    rates=records('rates')
    assert all(r['geom']==v['geom'] and r['field']==geom for r in rates)
    assert [u['arm'] for u in rates]==NAMES34W
    p=records('probe');a=records('checks')
    assert len(p)==21 and all(float(r[k])==0. for r in p for k in ('rgb','z','alpha'))
    assert len(a)==63 and all(int(r['invalid'])+int(r['error'])==0 for r in a)
    b=sum(io.verified(scoped(d/f),v).stat().st_size for f,v in q['files'].items())
    return dict(scan=n,stage=stage,models=len(rates),checks=len(a),probes=len(p),files=len(q['files']),bytes=b,receipt=h)
def run():
    d=home()/'34YSeal';d.mkdir(exist_ok=True)
    stages=['34YF','34YD']
    locks={k:freeze(k,TRANSFER) for k in parents34(TRANSFER)+['34U']+stages}
    assert all((home()/('meta/'+s+'.rc')).read_text().strip()=='0' for s in stages)
    with ThreadPoolExecutor(4) as t:
        rows=list(t.map(audit,[(n,s,locks) for n in TRANSFER for s in stages]))
    table(d/'inventory.csv',rows)
    data=dict(stages=locks,scenes=list(TRANSFER),inventory=io.sha(d/'inventory.csv'),code=io.sha(Path(__file__)))
    f=d/'frozen.json'
    if f.exists():assert io.read(f)==data
    else:io.put(f,data)
    print('SEALED',io.sha(f),*(sum(r[k] for r in rows) for k in ['models','checks','probes','files','bytes']),flush=True)
if __name__=='__main__':run()