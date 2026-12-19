"""R46A. Seal all six seen scenes with identical proposals before evaluation."""
from . import r46_transfer as G
from .r46_transfer import rec,SIX,PARENTS,ARMS,CAP,R,B,P,sh,L,F,ind,k,rk,torch,np,Path,meta,argparse
import csv,time
RUN='c23108d3818750bde4a065923be9f89117550c8d'
def root(arm,tag):
    assert arm in PARENTS and tag.isalnum()
    return rec.checked(rec.base(46)/'results'/'46A-seal'/arm/tag)
def fetch(f):
    with f.open() as h:return list(csv.DictReader(h))
def prove(d):
    v=rec.verify(d);q=v['request'];assert q['commit']==RUN
    for name,h in q['code'].items():rec.match(Path(__file__).parent/name,h)
    return v,rec.sha(d/'verified.json')
def prep(n,arm,tag):
    field,med,q0,h=G.files(n,arm)
    d=G.place(n,arm,tag);u,pin=prove(d)
    x=u['request'];assert x['scan']==n and x['aperture']==arm and x['manifest']==h
    assert x['parent']['field']==q0['field']['sha'] and x['parent']['mesh']==q0['mesh']['sha']
    assert x['parent']['median']==q0['files']['median.npz'] and x['parent']['rgb']==q0['inputs']['rgb']
    v,base,part=R.load_saved(d)
    assert base.fingerprint==x['field'] and sh.geo_digest(base.field)==x['geometry']
    assert u['counts']['stable2']==int(part['stable2'].sum())
    c=fetch(d/'replay.csv');assert len(c)==36 and all(y['ok']=='True' and y['swaps']=='0' for y in c)
    b=ind.pathsaved(n,tag);co,stamp=prove(b);a=co['request']
    assert a['source']=={k:x[k] for k in a['source']} and a['parent']==pin and a['book']==G.ROOT
    assert len(fetch(b/'votes.csv'))==72 and a['draws']==16 and a['seed']==370000+n
    orders=rk.arr(b/'ranking.npz');assert L.digest(orders)==co['order_digest']
    spec=dict(scan=n,arm=arm,source=pin,field=q0['field']['sha'],mesh=q0['mesh']['sha'],pool=stamp,
        median=x['parent']['median'],geometry=x['geometry'],stable=u['counts']['stable2'],parent=base.fingerprint,branches={})
    summary=[];selection=None
    for name in ARMS:
        p=B.outdir(n,tag,CAP,name);v,receipt=prove(p);r=v['request']
        assert r['source']==a['source'] and r['name']==name and r['budget']==CAP and r['order']=='Pivot'
        assert r['parent']==pin and r['pool_sha']==stamp and v['parent_unchanged']==base.fingerprint
        assert r['release']==['Local'] and r['clearance_mm']==5 and r['limit']==8
        raw=rk.arr(p/'layer.npz');z=B.restore(raw,'cpu')
        assert L.digest(raw)==v['identity'] and z['scan']==n and len(raw['row'])<=CAP
        assert (z.get('law')=='CapLive')==(name=='CapLive')
        proof=rk.arr(p/'proposal.npz');counts=rk.arr(p/'contribution.npz')
        assert np.array_equal(counts['row'],raw['row']) and np.array_equal(proof['selection'],np.sort(orders['Pivot'][:CAP]))
        assert np.array_equal(proof['selection_id'][np.searchsorted(proof['selection'],raw['ix'])],raw['row'])
        if selection is None:selection=proof['selection']
        else:np.testing.assert_array_equal(proof['selection'],selection)
        assert np.isin(raw['ix'],selection[~proof['denied']]).all()
        uid=B.table(1016064,raw['row']).ids['uid']
        assert np.array_equal(uid[:1016064],base.ids['uid']) and len(np.unique(uid))==len(uid)
        assert len(fetch(p/'virtual.csv'))==72
        checks=fetch(p/'reload.csv');assert len(checks)==36 and all(w['passed'] in ('1','True','1.0') for w in checks)
        summary0,=v['summary'];assert summary0['valid'] and summary0['live']==len(raw['row'])
        assert summary0['source_all_z']==0 and summary0['source_gained']==0 and summary0['source_lost']==0
        spec['branches'][name]=dict(receipt=receipt,identity=v['identity'],asset=v['files']['layer.npz'],count=len(raw['row']),order=r['selection'])
        summary.append(dict(aperture=arm,**summary0,stable=u['counts']['stable2'],weak=u['counts']['weak'],candidate=co['rows']['picked'],
            prep=u['seconds'],pool=co['seconds'],release_s=v['seconds'],peak=max(u['peak'],co['peak'],v['peak']),receipt=receipt,identity=v['identity']))
    assert spec['branches']['Pivot']['order']==spec['branches']['CapLive']['order']
    print('R46A_SEAL',arm,n,*[r['live'] for r in summary],flush=True)
    return spec,summary
def run(arm,t):
    start=time.monotonic();scenes={};rows=[]
    with G.scope(arm,t):
        for n in SIX:
            s,items=prep(n,arm,t);scenes[str(n)]=s;rows+=items
    d=root(arm,t);req=dict(arm=arm,tag=t,budget=CAP,previous=G.ROOT,run=RUN,scenes=scenes,**G.protocol(__file__))
    rec.put(d/'request.json',req);rec.table(d/'summary.csv',rows)
    rec.seal(d,req,[d/'request.json',d/'summary.csv'],seconds=time.monotonic()-start)
    rec.verify(d,req);print('TRANSFER_LOCK',arm,rec.sha(d/'verified.json'),flush=True)
def verify(arm,t,h):
    p=root(arm,t);rec.match(p/'verified.json',h);q=rec.verify(p)['request']
    assert q['arm']==arm and q['tag']==t and q['previous']==G.ROOT and q['run']==RUN
    for name,digest in q['code'].items():rec.match(Path(__file__).parent/name,digest)
    return q
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True)
    ap.add_argument('--aperture',choices=PARENTS,required=True);a=ap.parse_args()
    torch.set_num_threads(2);run(a.aperture,a.tag)
