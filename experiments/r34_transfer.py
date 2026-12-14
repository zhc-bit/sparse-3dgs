"""R34C. Verify and lock full triplet, matched triplet, and both official reconstructions.
Only predictions, raw training cameras and their declared provenance are inspected here.
"""
from .r34_photo import *
from .r34_matcha import identification
from .r33_transfer import JA,LA
from concurrent.futures import ThreadPoolExecutor
import csv
FAMILIES=('34T','34ET')
NAMES=dict(Input='r34_front',Probe='r32_probe',Response='r32_response',Field='r32_transport',
    Solve='r32_motion',Photo='r34_photo',Joint='r34_joint',Light='r34_light')
STAGES={f+s:k for f in FAMILIES for s,k in NAMES.items()}
STAGES['34MT']='r34_matcha'
def verify_one(work):
    n,stage,refs=work
    d,q,h=receipt(n,stage)
    assert h==refs[stage][str(n)]
    assert q['code']==io.sha(scoped(Path(__file__).with_name(STAGES[stage]+'.py'))),stage
    assert (home()/'meta'/(stage+'.rc')).read_text().strip()=='0'
    size=sum(io.verified(scoped(d/f),key).stat().st_size for f,key in q['files'].items())
    return dict(scan=n,stage=stage,signature=h,code=q['code'],files=len(q['files']),bytes=size)
def validate(n,f,refs):
    matched=f=='34ET'
    ids=[f+k for k in NAMES]
    key=lambda k:refs[f+k][str(n)]
    a,b,c,d,e,p,j,l=[receipt(n,item)[1] for item in ids]
    (_,_,_,pixels),size,origin=original34(n,matched)
    assert a['pixels']==pixels and a['matched']==matched and a['size']==list(size)
    assert a['rows']==10 and a['identity']==origin
    assert b['inputs']==f+'Input' and b['source']==key('Input') and b['init']=='full_std'
    assert c['probes']==f+'Probe' and c['parent']==key('Probe') and c['source']==key('Input')
    assert d['response']==f+'Response' and d['parent']==key('Response') and d['arms']==['raw','cross']
    assert e['parent']==key('Field') and e['source']==key('Input') and e['steps']==180
    assert e['initial']=='cross' and e['states']['raw']['digest']==d['states']['cross']['digest']
    assert p['reference']==key('Solve') and p['steps']==49 and p['width']==7 and p['source']==pixels
    assert p['states']['middle']['digest']==e['states']['middle']['digest']
    assert j['arms']==JA and j['lock']=={f+'Photo':refs[f+'Photo']} and j['epochs']==24
    assert l['arms']==LA and l['lock']==refs[f+'Joint'] and l['photos']==pixels and l['steps']==24
    assert l['states']['bothrgb']['source']=='jointly' and l['states']['bothrgb']['rule']=='both'
    assert l['states']['bothrgb']['regularization']==.035
    with sealed(n,f+'Joint','checks.csv').open() as r:rows=list(csv.DictReader(r))
    assert len(rows)==len(JA)*9 and all(int(x['error'])==0 for x in rows)
    for g in LA:
        y=get(n,f+'Light',g);x=get(n,f+'Joint',l['states'][g]['source'])
        for k in ('z','alpha','share'):np.testing.assert_array_equal(x[k],y[k])
    return dict(native=matched,camera_hashes=pixels,size=list(size),
       middle=e['states']['middle']['digest'],geometry=j['states']['jointly']['digest'],
       appearance=l['states']['bothrgb']['digest'])
def lock34(wide=False):
    families=FAMILIES[:1] if wide else FAMILIES
    stages=[s for s in STAGES if not wide or s.startswith('34T')]
    entries={};rows=[]
    folder0=home()/('34TSnapshot' if wide else '34TSeal')
    folder0.mkdir(exist_ok=True)
    refs={s:freeze(s,TRANSFER) for s in stages}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(verify_one,[(n,s,refs) for n in TRANSFER for s in stages]):
            rows.append(row)
            print('DIGEST',row['scan'],row['stage'],row['files'],row['bytes'],flush=True)
    for n in TRANSFER:
        info={s:validate(n,s,refs) for s in families}
        if not wide:
            rec=receipt(n,'34MT')[1]
            models=identification(n,'34MT')[1]
            assert rec['models']==models and rec['raw']==info['34T']['camera_hashes']
            info['official']={k:dict(points=v['count'],checkpoint=v['ckpt'],mesh=v['sha']) for k,v in models.items()}
        print('VERIFIED',n,flush=True);entries[str(n)]=info
    table(folder0/'inventory.csv',rows)
    dataset=dict(code=io.sha(Path(__file__)),stages=refs,entries=entries,scenes=list(TRANSFER),
        official=not wide,arms=[JA,LA],inventory=io.sha(folder0/'inventory.csv'),
        primary=[s+q for s in families for q in ['Joint/jointly','Light/bothrgb']])
    dest=folder0/('wide.json' if wide else 'frozen.json')
    if dest.exists():assert io.read(dest)==dataset
    else:io.put(dest,dataset)
    print('SEALED',io.sha(dest),len(rows),sum(x['files'] for x in rows),sum(x['bytes'] for x in rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wide',action='store_true')
    lock34(p.parse_args().wide)
